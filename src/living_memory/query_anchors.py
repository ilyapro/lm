"""Query anchors connect remembered questions to their grounded memory sources.

An anchor's identity is its exact whitespace-normalized query and scope.
Semantic matching ranks independent anchors at retrieval time. Positive
consumptions reinforce weighted edges; negative feedback resolves the same
identity without reinforcing it.

Edges follow genuine corrections and exact compatible duplicate replacements.
The batch sweep uses the same resolution for existing anchor edges and historical
backfills. Explicit callers can migrate edges between known replacement targets.
Storage owns the additive anchor tables and transactional edge migration hooks.
"""

from __future__ import annotations

from array import array
from bisect import bisect_right
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from heapq import nsmallest
from typing import Any, NamedTuple, Protocol
import math

from living_memory.embeddings import EncodedVector, trim_process_heap
from living_memory.models import Connection, ConnectionType, Node
from living_memory.scope import ScopePlan, normalize_scope
from living_memory.storage import (
    MemoryStore,
    QueryAnchor,
    QueryAnchorEdge,
    QueryAnchorState,
    recall_fingerprint,
    unpack_chunk_embedding,
)
from living_memory.temporal import parse_timestamp

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - numpy is a normal runtime dep
    _np = None  # type: ignore[assignment]


#: Retrieval-only cosine floor. Similarity ranks independent query anchors;
#: it never changes their exact identities.
ANCHOR_MATCH_COSINE_THRESHOLD = 0.60

#: Maximum number of anchors returned by default.
ANCHOR_MATCH_LIMIT = 5

#: Weight one grounded consumption contributes to an anchor -> node edge.
#: Four independent consumptions of the same (query, node) pair saturate it at
#: 1.0, so a link the operator's work keeps re-confirming reaches full strength
#: while a single accident stays weak.
ANCHOR_EDGE_WEIGHT = 0.25

#: Hard stop when walking a replacement chain. Cycles are already impossible
#: to loop on (the walk carries a visited set); this only bounds a pathological
#: chain length.
MAX_SUPERSEDES_CHAIN_DEPTH = 32


class AnchorMatch[T: QueryAnchor | QueryAnchorState](NamedTuple):
    """One matched anchor: ``(anchor, similarity, [(target_id, weight), ...])``.

    A tuple rather than a dataclass because the retrieval caller destructures
    it, and its third element is already the shape a graph seed list wants.
    ``targets`` is ordered heaviest-first and holds live targets only.
    """

    anchor: T
    similarity: float
    targets: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class AnchorUpsert:
    """Outcome of one :func:`upsert_anchor` call.

    ``matched_by`` is ``"fingerprint"`` when the exact (query, scope) identity
    already existed, and ``None`` when the anchor is new — which is exactly
    when ``created`` is true.
    """

    anchor: QueryAnchor
    created: bool
    matched_by: str | None
    similarity: float
    edges: tuple[QueryAnchorEdge, ...]
    skipped_targets: tuple[str, ...]

    @property
    def reinforced(self) -> bool:
        return not self.created


@dataclass(frozen=True)
class AnchorEdgeSweep:
    """What one :func:`sweep_anchor_edge_migration` pass moved."""

    targets_examined: int
    targets_migrated: int
    edges_moved: int
    #: ``old_target -> new_target`` for every re-point performed.
    migrations: tuple[tuple[str, str], ...]


# ----------------------------------------------------------------------
# Anchor upsert
# ----------------------------------------------------------------------


def upsert_anchor(
    store: MemoryStore,
    query: str,
    scope: str,
    embedding: Sequence[float],
    targets: Iterable[Any] = (),
    now: str | datetime | None = None,
    *,
    edge_weight: float = ANCHOR_EDGE_WEIGHT,
    resolved: QueryAnchor | None = None,
    absent: bool = False,
) -> AnchorUpsert:
    """Create or reinforce the anchor for ``query`` in ``scope``, with edges.

    Identity is :func:`storage.recall_fingerprint` over the whitespace-collapsed
    query and scope, resolved by an indexed ``UNIQUE(scope, fingerprint)``
    probe. Case, token order, conditions and identifiers remain significant.
    Similarity is used only by :func:`match_anchors` to rank retrieval seeds.

    ``resolved`` may carry an exact-identity row the caller has already read
    from this store, such as the authoritative revalidation that precedes a
    feedback write. A reinforcing upsert then reuses that row instead of
    probing the unique key again; a row for another identity is ignored and
    resolved normally.

    ``absent`` asserts that the caller already probed this exact identity in
    the current store transaction and found no row. Such a call skips the
    repeated unique-key probe and inserts directly; the unique constraint
    still rejects a conflicting row. It is ignored when ``resolved`` is
    supplied. Callers outside a transaction must not set it, because another
    writer can insert the anchor between the caller's read and this call.

    A reinforcing upsert keeps the stored query text, vector, and fingerprint.
    The same question in two scopes keeps independent anchors and edges.

    ``targets`` accepts node ids, ``(node_id, weight)`` pairs, or mappings with
    a ``node_id``/``id`` key and an optional ``weight``. Targets are resolved
    through :func:`resolve_replacement` before the edge is written, so a fresh
    anchor cannot be born pointing at a node that has already been replaced;
    ones that resolve to nothing live are reported in ``skipped_targets``
    rather than written, which keeps the edge table free of dead ends instead
    of relying on readers to filter them.
    """

    anchor_scope = normalize_scope(scope)
    stamp = _timestamp(now)
    if len(embedding) == 0:
        raise ValueError("anchor embedding must not be empty")

    fingerprint = recall_fingerprint(query, anchor_scope)
    matched_by: str | None = None
    similarity = 0.0

    anchor = resolved
    if anchor is None:
        if not absent:
            anchor = store.find_query_anchor(anchor_scope, fingerprint)
    elif anchor.scope != anchor_scope or anchor.fingerprint != fingerprint:
        anchor = store.find_query_anchor(anchor_scope, fingerprint)
    if anchor is not None:
        matched_by = "fingerprint"
        similarity = 1.0

    if anchor is None:
        anchor = store.insert_query_anchor(
            scope=anchor_scope,
            query=query,
            fingerprint=fingerprint,
            embedding=embedding,
            now=stamp,
        )
        created = True
    else:
        reinforced = store.reinforce_query_anchor(anchor.id, now=stamp)
        anchor = reinforced if reinforced is not None else anchor
        created = False

    edges, skipped = _write_anchor_edges(
        store, anchor.id, targets, weight=edge_weight, now=stamp
    )
    return AnchorUpsert(
        anchor=anchor,
        created=created,
        matched_by=matched_by,
        similarity=similarity,
        edges=edges,
        skipped_targets=skipped,
    )


def _write_anchor_edges(
    store: MemoryStore,
    anchor_id: str,
    targets: Iterable[Any],
    *,
    weight: float,
    now: str,
) -> tuple[tuple[QueryAnchorEdge, ...], tuple[str, ...]]:
    written: dict[str, QueryAnchorEdge] = {}
    skipped: list[str] = []
    for raw in targets:
        target_id, target_weight = _normalize_target(raw, weight)
        if not target_id:
            continue
        resolved = _live_target(store, target_id)
        if resolved is None:
            skipped.append(target_id)
            continue
        written[resolved] = store.upsert_query_anchor_edge(
            anchor_id, resolved, weight=target_weight, now=now
        )
    return tuple(written.values()), tuple(skipped)


def _normalize_target(raw: Any, default_weight: float) -> tuple[str, float]:
    if isinstance(raw, Mapping):
        node_id = raw.get("node_id") or raw.get("id") or raw.get("target_id")
        weight = raw.get("weight", default_weight)
        return ("" if node_id is None else str(node_id)), float(weight)
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        return str(raw[0]), float(raw[1])
    return str(raw), float(default_weight)


def resolve_query_anchor(
    store: MemoryStore,
    query: str,
    scope: str,
    embedding: Sequence[float],
    now: str | datetime | None = None,
    *,
    resolved: QueryAnchor | None = None,
) -> QueryAnchor:
    """The anchor ``query`` in ``scope`` belongs to, created if absent.

    Uses the same exact (query, scope) fingerprint as :func:`upsert_anchor`,
    so a caller keying data on the returned id lands on exactly the anchor a
    grounded consumption of the same question reinforces. Unlike
    :func:`upsert_anchor` it neither reinforces an existing anchor nor writes an edge: a negative signal
    (``living_memory.irrelevance``) must not count as a use of the anchor.
    A new anchor is born with no edges, so it seeds nothing.

    ``resolved`` may carry an exact-identity row the caller has already read
    from this store. A matching row is returned without probing the unique
    key again; a row for another identity is ignored and resolved normally.
    A missing row still probes, so this also recovers an anchor a partially
    failed positive write may have inserted.
    """

    anchor_scope = normalize_scope(scope)
    if len(embedding) == 0:
        raise ValueError("anchor embedding must not be empty")
    fingerprint = recall_fingerprint(query, anchor_scope)
    anchor = resolved
    if (
        anchor is None
        or anchor.scope != anchor_scope
        or anchor.fingerprint != fingerprint
    ):
        anchor = store.find_query_anchor(anchor_scope, fingerprint)
    if anchor is not None:
        return anchor
    return store.insert_query_anchor(
        scope=anchor_scope,
        query=query,
        fingerprint=fingerprint,
        embedding=embedding,
        now=_timestamp(now),
    )


def _live_target(store: MemoryStore, node_id: str) -> str | None:
    """The live node an edge to ``node_id`` should actually point at."""

    replacement = resolve_replacement(store, node_id)
    candidate = replacement or node_id
    endpoint = store.get_node_endpoints([candidate]).get(candidate)
    if endpoint is None or endpoint.decayed:
        return None
    return candidate


# ----------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------


def match_anchors(
    store: MemoryStore,
    query_embedding: Sequence[float],
    scope_plan: ScopePlan | Sequence[str] | str | None = None,
    limit: int = ANCHOR_MATCH_LIMIT,
    *,
    min_similarity: float = ANCHOR_MATCH_COSINE_THRESHOLD,
    include_targets: bool = True,
    encoder_id: str | None = None,
    historical_scores: Mapping[str, tuple[str, float]] | None = None,
) -> list[AnchorMatch[QueryAnchor]]:
    """Match a query vector against the live anchors of the planned scopes.

    Stored cosines use the prepared query's encoder and width. Historical
    candidates may contribute a fresh score for their observed source text.
    A query without producer identity supplies no semantic evidence.

    Read-path callers cache the prepared matrix and re-validate it with
    :meth:`MemoryStore.query_anchor_revision`, a transactional SQLite counter
    covering membership and vector changes. Reinforcement of a live anchor
    preserves this revision. Stores without it use the uncached scan.

    Selected and ranked by descending similarity, then anchor id, including
    ties at the limit. ``targets`` holds live targets only, heaviest first; an anchor whose
    every target has decayed still matches, with an empty target list, so a
    caller can tell "no anchor" from "anchor with nothing live to offer".

    Returns an empty list on a pre-v7 database, on an empty query vector, and
    when no anchor clears ``min_similarity``.
    """

    return _match_anchors(
        store, query_embedding, scope_plan, limit=limit, min_similarity=min_similarity,
        include_targets=include_targets, encoder_id=encoder_id, historical_scores=historical_scores,
        full=True,
    )


def _match_anchors(
    store: MemoryStore,
    query_embedding: Sequence[float],
    scope_plan: ScopePlan | Sequence[str] | str | None,
    *,
    limit: int,
    min_similarity: float,
    include_targets: bool,
    encoder_id: str | None,
    historical_scores: Mapping[str, tuple[str, float]] | None,
    full: bool = False,
) -> list[AnchorMatch]:
    """Rank once and revalidate in rank order, projecting the rows for recall."""
    vector = [float(value) for value in query_embedding]
    if not vector or limit <= 0:
        return []
    scopes = _scope_list(scope_plan)
    if scopes is not None and not scopes:
        return []

    if isinstance(query_embedding, EncodedVector):
        encoder_id = query_embedding.encoder_id
    if not encoder_id:
        return []
    space = (encoder_id, True)
    ranked = _rank_anchors(
        store, vector, scopes, min_similarity=min_similarity, limit=limit, space=space,
    )
    candidates = [(key, score, None) for key, score in ranked]
    if historical_scores:
        candidates.extend(
            (key, score, text) for key, (text, score) in historical_scores.items()
            if score >= min_similarity
        )
        candidates.sort(key=lambda item: (-item[1], item[0]))

    read_states = None if full else getattr(store, "get_query_anchor_states", None)
    selected = []
    offset = 0
    while offset < len(candidates) and len(selected) < limit:
        # Never validate rows beyond a filled limit. Stale nominations may
        # leave room for a later candidate from the merged ranking.
        batch = candidates[offset:offset + limit - len(selected)]
        offset += len(batch)
        if read_states is None:
            get_anchor = store.get_query_anchor
        else:
            get_anchor = read_states(
                (key for key, _, _ in batch),
                historical_ids={key for key, _, text in batch if text is not None},
            ).get
        for anchor_id, similarity, historical_text in batch:
            anchor = get_anchor(anchor_id)
            if anchor is None or anchor.decayed:
                continue
            if scopes is not None and anchor.scope not in scopes:
                continue
            if historical_text is None:
                if anchor.encoder_id != encoder_id:
                    continue
            elif anchor.query != historical_text or anchor.encoder_id == encoder_id:
                continue
            selected.append((anchor, similarity))

    targets = {}
    if selected and include_targets:
        read_targets = getattr(store, "get_query_anchor_targets", None)
        if read_targets is not None:
            targets = read_targets(anchor.id for anchor, _ in selected)
        else:
            for anchor, _ in selected:
                targets[anchor.id] = [
                    (edge.target_id, edge.weight)
                    for edge in store.list_query_anchor_edges(anchor_id=anchor.id, active_targets_only=True)
                ]
    return [AnchorMatch(anchor, score, tuple(targets.get(anchor.id, ()))) for anchor, score in selected]


def _rank_anchors(
    store: MemoryStore,
    vector: Sequence[float],
    scopes: Sequence[str] | None,
    *,
    min_similarity: float,
    limit: int,
    space: tuple[str | None, bool] | None = None,
) -> list[tuple[str, float]]:
    """Top ``limit`` live anchors at or above ``min_similarity``, best first.

    NumPy computes scores, threshold admission and the cutoff without Python
    score tuples. If a tie crosses the cutoff, the smallest anchor IDs fill
    its remaining slots. Only the selected scores become Python candidates;
    their final ordering uses the same similarity-descending, ID comparator.
    """

    if _np is not None:
        query = _np.asarray(vector, dtype="<f4")
        query_norm = float(_np.linalg.norm(query))
    else:
        query_squared_norm = 0.0
        for value in vector:
            query_squared_norm += float(value) * float(value)
        query_norm = math.sqrt(query_squared_norm)
    if query_norm <= 0.0:
        return []

    prepared = getattr(store, "query_anchor_corpus", None)
    if prepared is None:
        corpus = _prepare_anchor_vectors(
            store.iter_query_anchor_vectors(scopes, dimensions=len(vector), space=space), len(vector),
        )
        indices = slice(None)
    else:
        corpus = prepared(len(vector), scopes, space=space)
        if corpus is None:
            return []
        indices = corpus.select(scopes)
    if not corpus.ids:
        return []

    if _np is not None:
        # Contiguous compact selections are already zero-copy and give the
        # reference BLAS result. Segmented scoring avoids gathering disjoint
        # scopes or an incremental corpus; ambiguous float32 boundaries are
        # recomputed against the exact monolithic selection below.
        segmented = len(corpus.ids) >= 1024 and (
            corpus._origins is not None or not isinstance(indices, slice)
        )
        if segmented:
            scores = corpus._segment_scores(indices, query, query_norm)
            if corpus._scores_ambiguous(scores, min_similarity, limit):
                scores = corpus._dense_scores(indices, query, query_norm)
        else:
            scores = corpus._dense_scores(indices, query, query_norm)
        surviving = _np.flatnonzero(scores >= min_similarity)
        if surviving.size == 0:
            return []
        selected_ids = (
            range(len(corpus.ids))[indices] if isinstance(indices, slice) else indices
        )
        if surviving.size > limit:
            kept = surviving[
                _np.argpartition(-scores[surviving], limit - 1)[:limit]
            ]
            cutoff = scores[kept].min()
            stronger = kept[scores[kept] > cutoff]
            remaining = limit - stronger.size
            tied = _np.flatnonzero(scores == cutoff)
            if tied.size > remaining:
                boundary = nsmallest(
                    remaining, tied, key=lambda index: corpus.ids[selected_ids[index]],
                )
                kept = _np.concatenate((stronger, boundary))
        else:
            kept = surviving
        candidates = [
            (corpus.ids[selected_ids[index]], float(scores[index])) for index in kept
        ]
    else:
        candidates = []
        selected_ids = (
            range(len(corpus.ids))[indices] if isinstance(indices, slice) else indices
        )
        for index in selected_ids:
            row = corpus.matrix[index]
            squared_norm = corpus.safe_norms[index]
            dot = 0.0
            for left, right in zip(vector, row):
                dot += float(left) * right
            similarity = (
                0.0 if squared_norm <= 0.0 else
                dot / math.sqrt(query_squared_norm * squared_norm)
            )
            if similarity >= min_similarity:
                candidates.append((corpus.ids[index], similarity))

    candidates.sort(key=lambda item: (-item[1], item[0]))
    return candidates[:limit]


_INCREMENTAL_MIN_ROWS = 1024
_INCREMENTAL_DELTA_LIMIT = 512
_SCORE_BOUNDARY_EPSILON = 1e-5


@dataclass(frozen=True, slots=True)
class _IncrementalIds:
    """Persistent membership with bounded additions and tombstones."""

    base: frozenset[str]
    added: frozenset[str] = frozenset()
    removed: frozenset[str] = frozenset()

    def __contains__(self, anchor_id: str) -> bool:
        return anchor_id not in self.removed and (
            anchor_id in self.base or anchor_id in self.added
        )

    def add(self, ids: Collection[str]) -> _IncrementalIds:
        added = frozenset(ids)
        return _IncrementalIds(
            self.base, self.added | added, self.removed - added,
        )

    def remove(self, ids: Collection[str]) -> _IncrementalIds:
        removed = frozenset(ids)
        return _IncrementalIds(
            self.base, self.added - removed, self.removed | removed,
        )


class _IncrementalScopes(Mapping[str, Any]):
    """Exact scope indices materialized only for scopes consumed by a query."""

    __slots__ = ("codes", "names", "_lookup")

    def __init__(self, codes: Any, names: tuple[str, ...], lookup: dict[str, int]):
        self.codes = codes
        self.names = names
        self._lookup = lookup

    @classmethod
    def from_compact(cls, by_scope: Mapping[str, Any], count: int) -> _IncrementalScopes:
        names = tuple(by_scope)
        codes = _np.empty(count, dtype=_np.int32)
        for code, scope in enumerate(names):
            codes[by_scope[scope]] = code
        return cls(codes, names, {scope: code for code, scope in enumerate(names)})

    def insert(self, positions: Any, scopes: Sequence[str]) -> _IncrementalScopes:
        names = self.names
        lookup = self._lookup
        if any(scope not in lookup for scope in scopes):
            names = tuple(dict.fromkeys((*names, *scopes)))
            lookup = {scope: code for code, scope in enumerate(names)}
        inserted = _np.asarray([lookup[scope] for scope in scopes], dtype=_np.int32)
        codes = _np.empty(len(self.codes) + len(inserted), dtype=_np.int32)
        src = 0
        dst = 0
        for position, code in zip(positions, inserted, strict=True):
            position = int(position)
            chunk = position - dst
            if chunk:
                codes[dst:position] = self.codes[src:src + chunk]
                src += chunk
            codes[position] = code
            dst = position + 1
        if src < len(self.codes):
            codes[dst:] = self.codes[src:]
        return _IncrementalScopes(codes, names, lookup)

    def remove(self, mask: Any) -> _IncrementalScopes:
        return _IncrementalScopes(self.codes[mask], self.names, self._lookup)

    def __getitem__(self, scope: str) -> Any:
        if scope not in self._lookup:
            raise KeyError(scope)
        indices = _np.flatnonzero(self.codes == self._lookup[scope])
        if not indices.size:
            raise KeyError(scope)
        return indices

    def __iter__(self):
        return iter(self.materialize())

    def __len__(self) -> int:
        return len(self.materialize())

    def materialize(self) -> dict[str, Any]:
        indices: dict[str, list[int]] = {}
        for index, code in enumerate(self.codes):
            indices.setdefault(self.names[int(code)], []).append(index)
        return {
            scope: _np.asarray(rows, dtype=_np.intp) for scope, rows in indices.items()
        }


@dataclass(frozen=True, slots=True)
class _AnchorVectorBlock:
    """Immutable appended rows; ``start`` is their overlay-linear offset."""

    start: int
    matrix: Any
    safe_norms: Any
    nonzero: Any


@dataclass(frozen=True, slots=True)
class _PreparedAnchorVectors:
    """One width's ordered corpus, with reusable norms and scope row indices.

    Large small-delta corpora retain their base arrays and map live scan-order
    rows to base or appended blocks. ``matrix`` remains the compact matrix for
    ordinary corpora and the immutable base matrix for incremental ones.
    """

    ids: tuple[str, ...]
    matrix: Any
    safe_norms: Any
    nonzero: Any
    by_scope: Mapping[str, Any] = field(default_factory=dict)
    _blocks: tuple[_AnchorVectorBlock, ...] = ()
    _origins: Any = None
    _tombstones: int = 0
    _known_ids: _IncrementalIds | None = None

    @property
    def _overlay_rows(self) -> int:
        if not self._blocks:
            return 0
        last = self._blocks[-1]
        return last.start + len(last.matrix)

    def _physical_rows(self, indices: Any) -> Any:
        if isinstance(indices, slice):
            positions = _np.arange(len(self.ids), dtype=_np.intp)[indices]
        else:
            positions = _np.asarray(indices, dtype=_np.intp)
        return positions if self._origins is None else self._origins[positions]

    def _iter_runs(self, indices: Any) -> Any:
        """Yield consecutive physical rows as zero-copy array views."""

        physical = self._physical_rows(indices)
        if not physical.size:
            return
        if physical.size == 1:
            boundaries = (0, 1)
        else:
            base = physical[:-1] >= 0
            continuous = ((physical[1:] >= 0) == base) & (
                _np.diff(physical) == _np.where(base, 1, -1)
            )
            boundaries = _np.concatenate((
                _np.asarray((0,), dtype=_np.intp),
                _np.flatnonzero(~continuous) + 1,
                _np.asarray((physical.size,), dtype=_np.intp),
            ))
        starts = tuple(block.start for block in self._blocks)
        for first, last in zip(boundaries[:-1], boundaries[1:], strict=True):
            offset = int(first)
            stop = int(last)
            while offset < stop:
                origin = int(physical[offset])
                run = stop - offset
                if origin >= 0:
                    matrix = self.matrix
                    norms = self.safe_norms
                    nonzero = self.nonzero
                    row = origin
                else:
                    linear = -origin - 1
                    block = self._blocks[bisect_right(starts, linear) - 1]
                    row = linear - block.start
                    run = min(run, len(block.matrix) - row)
                    matrix = block.matrix
                    norms = block.safe_norms
                    nonzero = block.nonzero
                yield offset, matrix[row:row + run], norms[row:row + run], nonzero[row:row + run]
                offset += run

    def _dense_selection(self, indices: Any) -> tuple[Any, Any, Any]:
        if self._origins is None:
            return self.matrix[indices], self.safe_norms[indices], self.nonzero[indices]
        count = len(range(len(self.ids))[indices]) if isinstance(indices, slice) else len(indices)
        width = self.matrix.shape[1]
        matrix = _np.empty((count, width), dtype="<f4")
        norms = _np.empty(count, dtype="<f4")
        nonzero = _np.empty(count, dtype=bool)
        for offset, rows, row_norms, row_nonzero in self._iter_runs(indices):
            stop = offset + len(rows)
            matrix[offset:stop] = rows
            norms[offset:stop] = row_norms
            nonzero[offset:stop] = row_nonzero
        return matrix, norms, nonzero

    def _dense_scores(self, indices: Any, query: Any, query_norm: float) -> Any:
        matrix, norms, nonzero = self._dense_selection(indices)
        return _np.where(nonzero, (matrix @ query) / (norms * query_norm), 0.0)

    def _segment_scores(self, indices: Any, query: Any, query_norm: float) -> Any:
        count = len(range(len(self.ids))[indices]) if isinstance(indices, slice) else len(indices)
        scores = _np.empty(count, dtype="<f4")
        for offset, rows, norms, nonzero in self._iter_runs(indices):
            stop = offset + len(rows)
            scores[offset:stop] = _np.where(
                nonzero, (rows @ query) / (norms * query_norm), 0.0,
            )
        return scores

    @staticmethod
    def _scores_ambiguous(scores: Any, min_similarity: float, limit: int) -> bool:
        """Whether segmentation could affect admission, membership or ties."""

        if _np.any(_np.abs(scores - min_similarity) <= _SCORE_BOUNDARY_EPSILON):
            return True
        surviving = _np.flatnonzero(scores >= min_similarity)
        if not surviving.size:
            return False
        kept = surviving
        if surviving.size > limit:
            kept = surviving[_np.argpartition(-scores[surviving], limit - 1)[:limit]]
            cutoff = scores[kept].min()
            near_cutoff = _np.abs(scores[surviving] - cutoff) <= _SCORE_BOUNDARY_EPSILON
            if _np.count_nonzero(near_cutoff) > _np.count_nonzero(
                _np.abs(scores[kept] - cutoff) <= _SCORE_BOUNDARY_EPSILON
            ):
                return True
        ordered = _np.sort(scores[kept])
        return bool(ordered.size > 1 and _np.any(
            _np.diff(ordered) <= _SCORE_BOUNDARY_EPSILON
        ))

    def _compact(self) -> _PreparedAnchorVectors:
        """Materialize live rows only when the bounded overlay needs rebuilding."""

        if self._origins is None:
            return self
        matrix, norms, nonzero = self._dense_selection(slice(None))
        by_scope = (
            self.by_scope.materialize() if isinstance(self.by_scope, _IncrementalScopes)
            else self.by_scope
        )
        return _PreparedAnchorVectors(
            self.ids, matrix, norms, nonzero, by_scope,
            _known_ids=(
                _IncrementalIds(frozenset(self.ids)) if self._known_ids is not None else None
            ),
        )

    def _find_insert_positions(
        self,
        prepared: _PreparedAnchorVectors,
        layout: Sequence[tuple[str, str]],
    ) -> list[tuple[int, int, str]]:
        """Return ``(merged_pos, prep_idx, scope)`` in scan order for full or partial layouts."""

        new_map = {anchor_id: index for index, anchor_id in enumerate(prepared.ids)}
        old_ids = self.ids
        old_len = len(old_ids)
        old_idx = 0
        inserts: list[tuple[int, int, str]] = []
        for anchor_id, scope in layout:
            if old_idx < old_len and anchor_id == old_ids[old_idx]:
                old_idx += 1
            elif anchor_id in new_map:
                inserts.append((old_idx + len(inserts), new_map[anchor_id], scope))
        return inserts if old_idx == old_len and len(inserts) == len(new_map) else []

    def extend(
        self,
        prepared: _PreparedAnchorVectors,
        layout: Sequence[tuple[str, str]],
        *,
        insert_positions: Sequence[tuple[int, int, str]] | None = None,
    ) -> _PreparedAnchorVectors:
        """Merge prepared rows once, keeping the width's original scan order."""

        if not prepared.ids:
            return self
        if (
            _np is not None
            and self.ids
            and self.by_scope
            and len(self.ids) >= _INCREMENTAL_MIN_ROWS
            and prepared._origins is None
            and len(prepared.ids) <= 64
            and self._overlay_rows + len(prepared.ids) < _INCREMENTAL_DELTA_LIMIT
            and self._tombstones < _INCREMENTAL_DELTA_LIMIT
            and len(self.ids) + len(prepared.ids) <= len(layout)
        ):
            known_ids = self._known_ids or _IncrementalIds(frozenset(self.ids))
            if not any(anchor_id in known_ids for anchor_id in prepared.ids):
                inserts = (
                    list(insert_positions)
                    if insert_positions is not None
                    else self._find_insert_positions(prepared, layout)
                )
                if len(inserts) == len(prepared.ids):
                    total = len(self.ids) + len(prepared.ids)
                    old_origins = (
                        _np.arange(len(self.ids), dtype=_np.intp)
                        if self._origins is None else self._origins
                    )
                    origins = _np.empty(total, dtype=_np.intp)
                    ids_list: list[str] = []
                    overlay_start = self._overlay_rows
                    src = 0
                    dst = 0
                    for pos, prep_idx, _scope in inserts:
                        chunk = pos - dst
                        if chunk:
                            origins[dst:pos] = old_origins[src:src + chunk]
                            ids_list.extend(self.ids[src:src + chunk])
                            src += chunk
                        origins[pos] = -(overlay_start + prep_idx) - 1
                        ids_list.append(prepared.ids[prep_idx])
                        dst = pos + 1
                    if src < len(self.ids):
                        origins[dst:] = old_origins[src:]
                        ids_list.extend(self.ids[src:])
                    blocks = self._blocks + (_AnchorVectorBlock(
                        overlay_start, prepared.matrix, prepared.safe_norms, prepared.nonzero,
                    ),)
                    ins_pos = _np.asarray([pos for pos, _, _ in inserts], dtype=_np.intp)
                    scope_map = (
                        self.by_scope if isinstance(self.by_scope, _IncrementalScopes)
                        else _IncrementalScopes.from_compact(self.by_scope, len(self.ids))
                    )
                    by_scope = scope_map.insert(
                        ins_pos, [scope for _pos, _prep_idx, scope in inserts],
                    )
                    return _PreparedAnchorVectors(
                        tuple(ids_list), self.matrix, self.safe_norms, self.nonzero, by_scope,
                        blocks, origins, self._tombstones, known_ids.add(prepared.ids),
                    )
        if _np is not None and (self._origins is not None or prepared._origins is not None):
            self = self._compact()
            prepared = prepared._compact()
        available = set(self.ids) | set(prepared.ids)
        if hasattr(layout, "ids") and len(available) == len(layout):
            ids = layout.ids
            if not self.ids and ids == prepared.ids:
                return replace(prepared, ids=ids)
            rows = list(layout)
        else:
            rows = [(anchor_id, scope) for anchor_id, scope in layout if anchor_id in available]
            ids = tuple(anchor_id for anchor_id, _scope in rows)
            if not self.ids and ids == prepared.ids:
                return replace(prepared, ids=ids)
        positions = {anchor_id: index for index, anchor_id in enumerate(ids)}
        by_scope: dict[str, Any] = {}
        for index, (_anchor_id, scope) in enumerate(rows):
            by_scope.setdefault(scope, []).append(index)
        if _np is not None:
            matrix = _np.empty((len(ids), prepared.matrix.shape[1]), dtype="<f4")
            norms = _np.empty(len(ids), dtype="<f4")
            nonzero = _np.empty(len(ids), dtype=bool)
            for block in (self, prepared):
                if block.ids:
                    target = _np.asarray([positions[anchor_id] for anchor_id in block.ids], dtype=_np.intp)
                    matrix[target] = block.matrix
                    norms[target] = block.safe_norms
                    nonzero[target] = block.nonzero
            return _PreparedAnchorVectors(
                ids, matrix, norms, nonzero,
                {scope: _np.asarray(indices, dtype=_np.intp) for scope, indices in by_scope.items()},
            )
        matrix = [None] * len(ids)
        norms = [0.0] * len(ids)
        for block in (self, prepared):
            for index, anchor_id in enumerate(block.ids):
                target = positions[anchor_id]
                matrix[target] = block.matrix[index]
                norms[target] = block.safe_norms[index]
        return _PreparedAnchorVectors(
            ids, tuple(matrix), tuple(norms), (),
            {scope: tuple(indices) for scope, indices in by_scope.items()},
        )

    def remove_ids(self, removed_ids: Collection[str]) -> _PreparedAnchorVectors:
        """Drop rows in ``removed_ids`` while preserving exact relative scan order."""

        if not self.ids or not removed_ids:
            return self
        removed = removed_ids if isinstance(removed_ids, (set, frozenset)) else set(removed_ids)
        if len(removed) <= 4:
            removed_positions = []
            for anchor_id in removed:
                try:
                    removed_positions.append(self.ids.index(anchor_id))
                except ValueError:
                    pass
            removed_positions.sort()
        else:
            removed_positions = [
                index for index, anchor_id in enumerate(self.ids) if anchor_id in removed
            ]
        if not removed_positions:
            return self
        if len(removed_positions) == len(self.ids):
            return _PreparedAnchorVectors((), (), (), ())
        if _np is not None:
            mask = _np.ones(len(self.ids), dtype=bool)
            mask[removed_positions] = False
            if (
                len(self.ids) >= _INCREMENTAL_MIN_ROWS
                and len(removed_positions) <= 64
                and self._tombstones + len(removed_positions) < _INCREMENTAL_DELTA_LIMIT
            ):
                ids_list = list(self.ids)
                for position in reversed(removed_positions):
                    ids_list.pop(position)
                ids = tuple(ids_list)
                origins = (
                    _np.arange(len(self.ids), dtype=_np.intp)
                    if self._origins is None else self._origins
                )
                scope_map = (
                    self.by_scope if isinstance(self.by_scope, _IncrementalScopes)
                    else _IncrementalScopes.from_compact(self.by_scope, len(self.ids))
                )
                return _PreparedAnchorVectors(
                    ids, self.matrix, self.safe_norms, self.nonzero, scope_map.remove(mask),
                    self._blocks, origins[mask], self._tombstones + len(removed_positions),
                    (self._known_ids or _IncrementalIds(frozenset(self.ids))).remove(removed),
                )
            ids = tuple(anchor_id for anchor_id in self.ids if anchor_id not in removed)
            new_pos = _np.cumsum(mask, dtype=_np.intp) - 1
            by_scope: dict[str, Any] = {}
            for scope, indices in self.by_scope.items():
                kept = indices[mask[indices]]
                if kept.size:
                    by_scope[scope] = new_pos[kept]
            if self._origins is not None:
                self = self._compact()
            return _PreparedAnchorVectors(
                ids,
                self.matrix[mask],
                self.safe_norms[mask],
                self.nonzero[mask],
                by_scope,
            )
        keep_positions = [index for index, anchor_id in enumerate(self.ids) if anchor_id not in removed]
        old_to_new = {old: new for new, old in enumerate(keep_positions)}
        ids = tuple(self.ids[index] for index in keep_positions)
        matrix = tuple(self.matrix[index] for index in keep_positions)
        norms = tuple(self.safe_norms[index] for index in keep_positions)
        by_scope = {}
        for scope, indices in self.by_scope.items():
            remapped = tuple(old_to_new[index] for index in indices if index in old_to_new)
            if remapped:
                by_scope[scope] = remapped
        return _PreparedAnchorVectors(ids, matrix, norms, (), by_scope)

    def select(self, scopes: Sequence[str] | None) -> Any:
        """Select query scopes in plan order, using a view when contiguous.

        Large disjoint selections are scored as contiguous physical runs. Small
        compact selections retain the monolithic gather and exact matmul shape.
        No selected matrix is retained alongside the prepared corpus.
        """

        if scopes is None:
            return slice(None)
        groups = []
        for scope in dict.fromkeys(normalize_scope(scope) for scope in scopes):
            try:
                groups.append(self.by_scope[scope])
            except KeyError:
                pass
        if not groups:
            return slice(0, 0)
        start = stop = int(groups[0][0])
        for group in groups:
            if int(group[0]) != stop or int(group[-1]) - stop + 1 != len(group):
                break
            stop += len(group)
        else:
            return slice(start, stop)
        if len(groups) == 1:
            return groups[0]
        if _np is not None:
            return _np.concatenate(groups)
        return tuple(index for group in groups for index in group)


def _prepare_anchor_vectors(
    rows: Iterable[tuple[str, str, int, Any]],
    width: int,
    *,
    index_scopes: bool = False,
) -> _PreparedAnchorVectors:
    """Prepare one width in scan order, streaming BLOBs directly into one buffer."""

    ids: list[str] = []
    by_scope: dict[str, Any] = {}
    if _np is not None:
        slabs: list[bytearray] = []
        slab = bytearray()
        slab_cap = 4 * 1024 * 1024
        scope_intern: dict[str, str] = {}
        for anchor_id, scope, dimensions, blob in rows:
            if dimensions == width:
                if index_scopes:
                    interned = scope_intern.setdefault(scope, scope)
                    by_scope.setdefault(interned, []).append(len(ids))
                ids.append(anchor_id)
                if slab and len(slab) + len(blob) > slab_cap:
                    slabs.append(slab)
                    slab = bytearray()
                slab += blob
        if not ids:
            return _PreparedAnchorVectors((), (), (), ())
        if slab:
            slabs.append(slab)
        row_count = len(ids)
        total_bytes = sum(len(part) for part in slabs)
        expected_bytes = row_count * width * 4
        if total_bytes != expected_bytes:
            raise ValueError(
                f"anchor vector payload size {total_bytes} does not match ({row_count}, {width}) float32"
            )
        matrix = _np.empty((row_count, width), dtype="<f4")
        dst = matrix.view(_np.uint8).ravel()
        offset = 0
        for idx in range(len(slabs)):
            part = slabs[idx]
            end = offset + len(part)
            dst[offset:end] = _np.frombuffer(part, dtype=_np.uint8)
            offset = end
            slabs[idx] = None  # type: ignore[call-overload]
        del slabs, slab, dst
        # Compute L2 norms in bounded slices to match np.linalg.norm bit-for-bit
        # without allocating a second full-corpus (N, width) float32 temporary.
        norms = _np.empty(row_count, dtype="<f4")
        for offset in range(0, row_count, 4096):
            stop = min(offset + 4096, row_count)
            norms[offset:stop] = _np.linalg.norm(matrix[offset:stop], axis=1)
        nonzero = norms > 0.0
        prepared = _PreparedAnchorVectors(
            tuple(ids), matrix, _np.where(nonzero, norms, 1.0), nonzero,
            {scope: _np.asarray(indices, dtype=_np.intp) for scope, indices in by_scope.items()},
        )
        if len(ids) >= 4096:
            trim_process_heap()
        return prepared

    blobs: list[Any] = []
    for anchor_id, scope, dimensions, blob in rows:
        if dimensions == width:
            if index_scopes:
                by_scope.setdefault(scope, []).append(len(ids))
            ids.append(anchor_id)
            blobs.append(blob)
    if not ids:
        return _PreparedAnchorVectors((), (), (), ())
    matrix = tuple(array("f", unpack_chunk_embedding(blob, width)) for blob in blobs)
    squared_norms = []
    for row in matrix:
        squared_norm = 0.0
        for value in row:
            squared_norm += value * value
        squared_norms.append(squared_norm)
    return _PreparedAnchorVectors(
        tuple(ids), matrix, tuple(squared_norms), (),
        {scope: tuple(indices) for scope, indices in by_scope.items()},
    )


def _scope_list(
    scope_plan: ScopePlan | Sequence[str] | str | None,
) -> list[str] | None:
    if scope_plan is None:
        return None
    if isinstance(scope_plan, ScopePlan):
        return list(scope_plan.scopes) if scope_plan.restricted else None
    if isinstance(scope_plan, str):
        return [normalize_scope(scope_plan)]
    return [normalize_scope(str(scope)) for scope in scope_plan]


# ----------------------------------------------------------------------
# Edge migration
# ----------------------------------------------------------------------


class _ReplacementReader(Protocol):
    def get_node(self, node_id: str) -> Node | None: ...

    def list_connections(
        self, *, target_id: str, relation_type: ConnectionType,
    ) -> list[Connection]: ...

    def list_duplicate_replacements(self, node_id: str) -> list[Node]: ...


def resolve_replacement(
    store: _ReplacementReader, node_id: str, *, max_depth: int = MAX_SUPERSEDES_CHAIN_DEPTH
) -> str | None:
    """Follow corrections and exact copies to the current replacement of ``node_id``.

    An edge ``S -supersedes-> T`` means S replaces T, so the walk climbs from
    target to source and repeats: A superseded by B superseded by C resolves to
    C in one call. If no live correction exists, compatible exact-copy
    bookkeeping can supply a replacement. Only live replacements are followed.

    Returns ``None`` when nothing replaces ``node_id``, and stops (returning
    the last live node reached) on a replacement cycle or at ``max_depth``.
    A cycle cannot be resolved into a "latest" node, so the walk refuses to
    guess rather than looping.
    """

    current = str(node_id)
    seen = {current}
    for _ in range(max_depth):
        successor = _direct_replacement(store, current)
        if successor is None or successor in seen:
            break
        seen.add(successor)
        current = successor
    return None if current == str(node_id) else current


def _direct_replacement(store: _ReplacementReader, node_id: str) -> str | None:
    """The strongest live correction, otherwise an exact compatible copy."""

    edges = store.list_connections(target_id=node_id, relation_type="supersedes")
    for edge in edges:  # already ordered by weight DESC, created_at DESC
        if edge.source_id == node_id:
            continue
        source = store.get_node(edge.source_id)
        if source is not None and not source.decayed:
            return source.id
    replacements = store.list_duplicate_replacements(node_id)
    return replacements[0].id if replacements else None


def migrate_anchor_edges(
    store: MemoryStore,
    from_target: str,
    to_target: str,
    *,
    now: str | datetime | None = None,
) -> int:
    """Re-point every anchor edge on ``from_target`` onto ``to_target``.

    The explicit entry point, for callers that know the replacement without
    having written a ``supersedes`` edge — explicit derivative displacement,
    backfills, repair.
    The write paths that *do* write such an edge are covered automatically by
    ``MemoryStore._insert_connection``.

    Refuses a no-op or unsafe move rather than performing it: identical
    endpoints, a missing or decayed destination, and a destination that
    ``supersedes``-resolves back to the source (which would bounce the edges
    between two nodes forever) all return 0. Weights merge on collision — the
    contract of :meth:`MemoryStore.repoint_query_anchor_edges` — so an anchor
    already pointing at the replacement keeps both claims.

    Returns the number of edge rows moved.
    """

    source = str(from_target)
    destination = str(to_target)
    if source == destination:
        return 0
    endpoint = store.get_node_endpoints([destination]).get(destination)
    if endpoint is None or endpoint.decayed:
        return 0
    if _reaches(store, destination, source):
        return 0
    with store.connection:
        return store.repoint_query_anchor_edges(source, destination, now=_timestamp(now))


def _reaches(store: MemoryStore, start: str, goal: str) -> bool:
    """Whether following replacements from ``start`` arrives at ``goal``."""

    current = str(start)
    seen = {current}
    for _ in range(MAX_SUPERSEDES_CHAIN_DEPTH):
        if current == str(goal):
            return True
        successor = _direct_replacement(store, current)
        if successor is None or successor in seen:
            return False
        seen.add(successor)
        current = successor
    return current == str(goal)


def sweep_anchor_edge_migration(
    store: MemoryStore, *, now: str | datetime | None = None
) -> AnchorEdgeSweep:
    """Re-point every anchor edge whose target has since been replaced.

    The batch form, for the retro-backfill (which writes edges from historical
    consumptions, some of whose targets were superseded long ago) and for
    repairing a database written before the write-path hook existed.
    Idempotent: a second pass over a swept database moves nothing, because
    after the first pass no anchor edge has a live superseder.

    Drives off the distinct targets actually present in the edge table, so its
    cost scales with the anchor graph rather than with the node corpus.
    """

    stamp = _timestamp(now)
    targets = store.list_anchor_edge_targets()
    migrations: list[tuple[str, str]] = []
    edges_moved = 0
    for target_id in targets:
        replacement = resolve_replacement(store, target_id)
        if replacement is None:
            continue
        moved = migrate_anchor_edges(store, target_id, replacement, now=stamp)
        if moved:
            migrations.append((target_id, replacement))
            edges_moved += moved
    return AnchorEdgeSweep(
        targets_examined=len(targets),
        targets_migrated=len(migrations),
        edges_moved=edges_moved,
        migrations=tuple(migrations),
    )


# ----------------------------------------------------------------------
# Time helpers
# ----------------------------------------------------------------------


def _moment(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        parsed = _parse(value)
        if parsed is not None:
            return parsed
    return datetime.now(UTC)


def _timestamp(value: str | datetime | None) -> str:
    if isinstance(value, str) and value:
        return value
    return _iso(_moment(value))


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse(value: str | None) -> datetime | None:
    return parse_timestamp(value)
