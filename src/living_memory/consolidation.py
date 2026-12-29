"""Learning and maintenance loop for Living Memory.

Cluster promotion floor
-----------------------
A cluster of similar traces is promoted into a concept once it holds at
least ``min_cluster_size`` members. That floor is **adaptive by default**:
``adaptive_merge_floor`` scales it with the number of active traces the pass
actually loaded, so a young corpus grows concepts over mid-sized clusters
instead of waiting for the hundreds a mature one accumulates.

``LM_CONSOLIDATE_MERGE_FLOOR`` is the rollback valve, read on every pass —
by the auto-consolidation path in ``server.py`` and by a manual
``memory_consolidate`` call alike:

* unset, empty or ``adaptive`` — the ladder above (shipped default);
* ``fixed`` — the pre-adaptive behaviour, floor ``DEFAULT_MIN_CLUSTER_SIZE``
  (100) on both paths;
* a positive integer — that literal floor, for pinning one by hand.

Anything else falls back to ``adaptive`` rather than failing a maintenance
pass. An explicit ``min_cluster_size=`` argument always wins over the valve
and stays validated as positive.
"""

from __future__ import annotations

from array import array
from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import islice
from math import ceil, log1p
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence
import logging
import os
import re

from living_memory.digest import record_selections
from living_memory.decay import DecayResult, apply_decay
from living_memory.chunking import TextChunk
from living_memory.edge_derivation import DERIVED_FROM_ANNOTATION, DERIVED_FROM_KIND
from living_memory.embeddings import EncodedVector, LocalEmbeddingModel, copy_vector, cosine_similarity
from living_memory.feedback import ImplicitRecallFeedback, apply_pending_recall_feedback
from living_memory.models import Connection, ConnectionType, Node, string_list
from living_memory.query_anchors import MAX_SUPERSEDES_CHAIN_DEPTH, resolve_replacement
from living_memory.relations import (
    CLUSTER_MEMBERSHIP_WEIGHT,
    DERIVED_FROM_WEIGHT,
    is_correction,
)
from living_memory.scope import normalize_scope
from living_memory.storage import (
    MemoryStore,
    _node_read_batches,
    _record_embedding_space,
    new_ulid,
)
from living_memory.source_text import PASSAGE_SEPARATOR, format_evidence, passage_spans
from living_memory.temporal import parse_timestamp

_LOG = logging.getLogger(__name__)

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - numpy is a normal runtime dep
    _np = None  # type: ignore[assignment]

DEFAULT_MIN_CLUSTER_SIZE = 100
_ENCODE_BATCH = 8
_CACHE_READ_BATCH = 500
_CLUSTER_OWNER_LIMIT = 100_000
MERGE_FLOOR_ENV = "LM_CONSOLIDATE_MERGE_FLOOR"
# (active traces below, floor to apply). Falls through to
# DEFAULT_MIN_CLUSTER_SIZE once the corpus is mature.
ADAPTIVE_MERGE_FLOOR_LADDER: tuple[tuple[int, int], ...] = (
    (25, 3),
    (100, 5),
    (1000, 25),
)
DEFAULT_RECENT_LIMIT = 10_000
JACCARD_SIMILARITY_THRESHOLD = 0.58
EMBEDDING_SIMILARITY_THRESHOLD = 0.65
CROSS_SCOPE_PROMOTION_THRESHOLD = 0.7
_PROMOTION_READ_BATCH = 500
PROCEDURAL_MIN_CLUSTER_SIZE = 3
_STEP_TEXT_KEYS = ("step_description", "step_content")
DIGEST_MAX_CHARS = 1200
DIGEST_LEAD_MAX_CHARS = 600

_STOP_WORDS = {
    "a",
    "about",
    "after",
    "again",
    "and",
    "are",
    "but",
    "because",
    "before",
    "being",
    "between",
    "could",
    "during",
    "from",
    "have",
    "into",
    "only",
    "should",
    "than",
    "that",
    "their",
    "there",
    "these",
    "this",
    "through",
    "trace",
    "under",
    "when",
    "where",
    "which",
    "with",
    "would",
    "а",
    "без",
    "бы",
    "в",
    "во",
    "для",
    "до",
    "его",
    "ее",
    "если",
    "же",
    "за",
    "и",
    "из",
    "или",
    "им",
    "их",
    "к",
    "как",
    "ко",
    "ли",
    "на",
    "не",
    "но",
    "о",
    "об",
    "от",
    "по",
    "под",
    "при",
    "с",
    "со",
    "так",
    "то",
    "у",
    "уже",
    "что",
    "это",
    "этот",
    "эти",
    "эту",
}


@dataclass(slots=True)
class ConsolidationResult:
    """Summary of one consolidation pass."""

    concepts_created: list[Node] = field(default_factory=list)
    concepts_updated: list[Node] = field(default_factory=list)
    concepts_promoted: list[Node] = field(default_factory=list)
    schemas_created: list[Node] = field(default_factory=list)
    schemas_updated: list[Node] = field(default_factory=list)
    decayed: list[Node] = field(default_factory=list)
    clusters_considered: int = 0
    traces_considered: int = 0

    @property
    def concepts(self) -> list[Node]:
        return [*self.concepts_created, *self.concepts_updated, *self.concepts_promoted]

    @property
    def schemas(self) -> list[Node]:
        return [*self.schemas_created, *self.schemas_updated]


@dataclass(slots=True)
class TeachResult:
    """Result of teaching a correction to the memory."""

    corrective_trace: Node
    supersedes: Connection
    original: Node
    implicit_feedback: ImplicitRecallFeedback | None = None


@dataclass(slots=True)
class _TraceCluster:
    scope: str
    traces: list[Node]
    token_counts: Counter[str]
    embedding_sum: list[float] | None = None
    embedding_count: int = 0
    embeddings_by_trace_id: dict[str, list[float]] = field(default_factory=dict)
    strategy: str = "token-jaccard"

    @property
    def representative_tokens(self) -> set[str]:
        if not self.traces:
            return set()
        threshold = max(1, len(self.traces) // 2)
        common = {token for token, count in self.token_counts.items() if count >= threshold}
        if common:
            return common
        return set(self.token_counts)

    @property
    def representative_embedding(self) -> list[float] | None:
        if self.embedding_sum is None or self.embedding_count <= 0:
            return None
        return [value / self.embedding_count for value in self.embedding_sum]

    def add_trace(self, trace: Node, tokens: set[str], embedding: list[float] | None) -> None:
        self.traces.append(trace)
        self.token_counts.update(tokens)
        if embedding is None:
            return
        self.embeddings_by_trace_id[trace.id] = copy_vector(embedding)
        if self.embedding_sum is None:
            self.embedding_sum = [0.0] * len(embedding)
        for index, value in enumerate(embedding):
            if index < len(self.embedding_sum):
                self.embedding_sum[index] += value
        self.embedding_count += 1


@dataclass(frozen=True, slots=True)
class _ProcedureKey:
    """Compound key for procedural distillation.

    `group_*` is the stable identifier used to cluster traces into one schema —
    `task_pattern` is preferred because real consumers (e.g. cross-tree
    consolidator) write a constant sha-derived hash there while the
    `procedure_id` label can vary across instances of the same pattern.

    `trigger`/`field`/`raw` is the human-readable label used for the schema's
    trigger string — `procedure_id` is preferred so retrieval can match natural
    language queries against the schema's trigger.
    """

    field: str
    raw: str
    trigger: str
    group_field: str
    group_raw: str
    group_id: str


@dataclass(slots=True)
class _SourceSelection:
    """Current inputs and explicit exclusions for one derivation candidate."""

    members: list[Node]
    live: list[Node]
    excluded: dict[str, str]

    def provenance(self) -> dict[str, Any]:
        return {
            "policy": "current-sources",
            "excluded_sources": dict(sorted(self.excluded.items())),
            "assessed_at": _utc_now(),
        }


def _is_superseded(store: MemoryStore | _SourceObservation, node_id: str) -> bool:
    return bool(store.list_connections(target_id=node_id, relation_type="supersedes"))


def adaptive_merge_floor(trace_count: int) -> int:
    """Cluster size required to promote a concept in a corpus this size.

    The single owner of the floor ladder: both the auto-consolidation path in
    ``server.py`` and a manual ``memory_consolidate`` call reach it through
    ``resolve_min_cluster_size``.
    """

    for ceiling, floor in ADAPTIVE_MERGE_FLOOR_LADDER:
        if trace_count < ceiling:
            return floor
    return DEFAULT_MIN_CLUSTER_SIZE


def resolve_min_cluster_size(min_cluster_size: int | None, *, trace_count: int) -> int:
    """Pick the promotion floor for one pass, honouring the rollback valve.

    An explicit caller value wins outright. Otherwise ``MERGE_FLOOR_ENV``
    decides, as documented in the module docstring: adaptive by default,
    ``fixed`` for the pre-adaptive floor of ``DEFAULT_MIN_CLUSTER_SIZE``, a
    positive integer to pin one. An unparseable value must not break a
    maintenance pass, so it reads as the default.
    """

    if min_cluster_size is not None:
        return min_cluster_size

    raw = os.environ.get(MERGE_FLOOR_ENV, "").strip().lower()
    if raw == "fixed":
        return DEFAULT_MIN_CLUSTER_SIZE
    if raw and raw != "adaptive":
        try:
            pinned = int(raw)
        except ValueError:
            pinned = 0
        if pinned >= 1:
            return pinned
    return adaptive_merge_floor(trace_count)


class ConsolidationService:
    """Service facade for consolidation and correction ingestion."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        min_cluster_size: int | None = None,
        recent_limit: int = DEFAULT_RECENT_LIMIT,
    ) -> None:
        if min_cluster_size is not None and min_cluster_size < 1:
            raise ValueError("min_cluster_size must be positive")
        self.store = store
        # None keeps the service on the adaptive default; a number pins the
        # floor for every pass this service runs.
        self.min_cluster_size = min_cluster_size
        self.recent_limit = recent_limit

    def memory_consolidate(
        self,
        *,
        scope: str | None = None,
        force: bool = False,
        min_cluster_size: int | None = None,
        guard: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> ConsolidationResult:
        return memory_consolidate(
            self.store,
            scope=scope,
            force=force,
            min_cluster_size=(
                self.min_cluster_size if min_cluster_size is None else min_cluster_size
            ),
            recent_limit=self.recent_limit,
            guard=guard,
        )

    def memory_teach(
        self,
        trace_id: str,
        correction: str | Mapping[str, Any],
        *,
        confidence: float | None = None,
        context: Mapping[str, Any] | None = None,
        preparation: _TeachPreparation | None = None,
    ) -> TeachResult:
        return memory_teach(
            self.store,
            trace_id,
            correction,
            confidence=confidence,
            context=context,
            preparation=preparation,
        )

    def memory_forget(
        self, node_id: str, reason: str | None = None,
        *, preparation: _DerivationPreparation | None = None,
    ) -> Node:
        return memory_forget(self.store, node_id, reason, preparation=preparation)


def memory_consolidate(
    store: MemoryStore,
    *,
    scope: str | None = None,
    force: bool = False,
    min_cluster_size: int | None = None,
    recent_limit: int = DEFAULT_RECENT_LIMIT,
    guard: Callable[[], AbstractContextManager[Any]] | None = None,
) -> ConsolidationResult:
    """Cluster similar active traces, promote stable clusters, and run decay.

    Leaving ``min_cluster_size`` unset means the adaptive promotion floor of
    the module docstring, sized from the active traces this pass loaded — the
    scope's own trace count when ``scope`` is given, the whole corpus when it
    is not.

    ``guard`` lets a caller that shares ``store`` across threads run the pass
    beside other work: every step that touches the store runs inside
    ``guard()``, one atomic owner at a time. Encoding and clustering the
    loaded snapshot run outside it; the embedder serializes its shared model.
    """

    if min_cluster_size is not None and min_cluster_size < 1:
        raise ValueError("min_cluster_size must be positive")
    step = guard if guard is not None else nullcontext

    with step():
        trace_limit = max(recent_limit, min_cluster_size or 0) if force else recent_limit
        traces = store.list_nodes(
            level="trace",
            scope=scope,
            include_decayed=False,
            limit=trace_limit,
        )
        merge_floor = resolve_min_cluster_size(min_cluster_size, trace_count=len(traces))
        embedder = LocalEmbeddingModel(model_name=store.config.embedding_model)
    embeddings = _trace_embeddings(store, traces, embedder, step)
    clusters = _cluster_traces(
        traces, embeddings=embeddings, retain_vectors_min_size=merge_floor,
    )
    result = ConsolidationResult(
        clusters_considered=len(clusters),
        traces_considered=len(traces),
    )

    for schema, created in _materialize_procedural_schemas(
        store, traces, min_cluster_size=PROCEDURAL_MIN_CLUSTER_SIZE, step=step
    ):
        if created:
            result.schemas_created.append(schema)
        else:
            result.schemas_updated.append(schema)

    del traces
    big_clusters = [cluster for cluster in clusters if len(cluster.traces) >= merge_floor]
    del clusters
    del embeddings

    pass_state = _ConsolidationPassState() if big_clusters else None
    for cluster in big_clusters:
        materialized = _materialize_cluster(
            store, cluster, min_cluster_size=merge_floor, step=step, pass_state=pass_state,
        )
        for concept, created in materialized:
            if created:
                result.concepts_created.append(concept)
            else:
                result.concepts_updated.append(concept)
    del big_clusters
    del pass_state

    unique_projects: dict[str, Node] = {}
    for node in (*result.concepts_created, *result.concepts_updated):
        if node.scope.startswith("project:") and node.embedding:
            unique_projects[node.id] = node
    projects = list(unique_projects.values())
    if projects:
        candidates = _promotion_matches(store, projects, step=step)
        for concept in projects:
            result.concepts_promoted.extend(
                _cross_scope_promotion(store, concept, matches=candidates[concept.id], step=step)
            )

    # Existing promotions consume current project digests even if no new
    # group has sufficient evidence for admission.
    _refresh_promoted_global_concepts(store, step=step)
    with step():
        decay_result: DecayResult = apply_decay(store, scope=scope)
    result.decayed.extend(decay_result.nodes)
    _drain_decayed_embeddings(store, step=step)
    _drain_decayed_connections(store, step=step)
    return result


DEFAULT_DECAYED_EMBEDDING_PURGE_BATCH = 500
DEFAULT_DECAYED_EMBEDDING_PURGE_STEPS = 4


def _drain_decayed_embeddings(
    store: MemoryStore,
    *,
    step: Callable[[], AbstractContextManager[Any]],
    batch_limit: int = DEFAULT_DECAYED_EMBEDDING_PURGE_BATCH,
    max_steps: int = DEFAULT_DECAYED_EMBEDDING_PURGE_STEPS,
) -> dict[str, int]:
    """Drain historical derived embeddings for decayed nodes in bounded guarded steps."""

    total_chunks = 0
    total_consolidation = 0
    for _ in range(max_steps):
        with step():
            purged = store.purge_decayed_embeddings(limit=batch_limit)
        chunks = purged["chunks"]
        consolidation = purged["consolidation"]
        total_chunks += chunks
        total_consolidation += consolidation
        if chunks < batch_limit and consolidation < batch_limit:
            break
    return {"chunks": total_chunks, "consolidation": total_consolidation}


def _drain_decayed_connections(
    store: MemoryStore,
    *,
    step: Callable[[], AbstractContextManager[Any]],
    batch_limit: int = DEFAULT_DECAYED_EMBEDDING_PURGE_BATCH,
    max_steps: int = DEFAULT_DECAYED_EMBEDDING_PURGE_STEPS,
) -> int:
    """Drain dead non-correction connections for decayed nodes in bounded guarded steps."""

    total = 0
    for _ in range(max_steps):
        with step():
            purged = store.purge_decayed_connections(limit=batch_limit)
        total += purged
        if purged < batch_limit:
            break
    return total


consolidate = memory_consolidate


@dataclass(slots=True)
class _PreparedDigest:
    sources: tuple[tuple[str, str], ...]
    best_id: str
    selections: list[tuple[int, str, int]]
    content: str
    cluster_key: str
    scope: str
    chunks: tuple[tuple[TextChunk, Sequence[float]], ...] | None = None
    output_identity: tuple[Any, ...] | None = None

    def matches(self, members: Sequence[Node], best: Node, scope: str) -> bool:
        return self.scope == scope and self.best_id == best.id and self.sources == tuple(
            (member.id, member.content) for member in members
        )

    def refresh_selections(self, store: MemoryStore, existing: Node, members: Sequence[Node]) -> Node:
        """Refresh only recorded provenance when the materialization is otherwise unchanged."""
        if "digest_version" not in existing.provenance:
            return existing
        provenance = dict(existing.provenance)
        record_selections(provenance, self.scope, self.content, members, existing.materializer_sources, self.selections)
        if provenance == existing.provenance:
            return existing
        return store.update_node(existing.id, provenance=provenance)


_ContentIndex = tuple[list[float] | None, list[tuple[TextChunk, Sequence[float]]] | None]


@dataclass(slots=True)
class _DerivationPreparation:
    source_inputs: dict[str, _DigestSource]
    digests: dict[str | tuple[Any, ...], _PreparedDigest]
    # Caller-owned transactions without a detached retry leave indexing to recall.
    procedures: dict[str, _ContentIndex] | None = field(default=None, kw_only=True)


def _output_key(kind: str, scope: str, members: Sequence[Node], existing: Node | None) -> str | tuple[Any, ...]:
    return existing.id if existing is not None else (kind, scope, tuple(member.id for member in members))


def _output_identity(scope: str, members: Sequence[Node], existing: Node | None) -> tuple[Any, ...]:
    def identity(node: Node) -> tuple[Any, ...]:
        return (node.id, node.level, node.scope, node.content, node.materializer,
                node.derivation_identity, node.decayed, node.corrections,
                tuple(node.embedding or ()), _embedding_space(node))

    return scope, identity(existing) if existing is not None else None, tuple(map(identity, members))


class _DerivedOutputRequired(Exception):
    """Return detached inputs to the caller's existing preparation boundary.

    This must escape every enclosing write transaction and store guard before
    preparation. The caller then runs the ordinary writer against current
    knowledge again; no tentative node, edge or feedback survives the retry.
    """

    def __init__(self, key: str | tuple[Any, ...]) -> None:
        super().__init__("derived output changed; prepare outside the write transaction")
        self.key = key
        self.additional: list[_DerivedOutputRequired] = []

    def prepare(self, store: MemoryStore, preparation: _DerivationPreparation) -> None:
        for needed in (self, *self.additional):
            needed._prepare(store, preparation)

    def _prepare(self, store: MemoryStore, preparation: _DerivationPreparation) -> None:
        raise NotImplementedError


class _ProcedureIndexRequired(_DerivedOutputRequired):
    def __init__(self, store: MemoryStore, content: str, existing: Node | None) -> None:
        super().__init__(existing.id if existing else ("procedural", content))
        self.content = content
        self.previous = existing
        try:
            self.chunks = store.list_node_chunks(existing.id) if existing else []
        except (TypeError, ValueError):
            self.chunks = []

    def _prepare(self, store: MemoryStore, preparation: _DerivationPreparation) -> None:
        assert preparation.procedures is not None
        if self.content in preparation.procedures:
            return
        try:
            preparation.procedures[self.content] = store.prepare_content_index(
                self.content, self.previous, self.chunks, batch_size=_ENCODE_BATCH,
            )
        except Exception as error:
            # Search is optional. Commit the knowledge without stale windows
            # and let ordinary recall repair it when the encoder recovers.
            _LOG.warning("procedural indexing deferred (%s)", type(error).__name__)
            preparation.procedures[self.content] = (None, None)


class _DigestRequired(_DerivedOutputRequired):
    def __init__(
        self, kind: str, scope: str, members: Sequence[Node], best: Node,
        existing: Node | None, digest: _PreparedDigest | None, chunks: bool,
        current_content: str | None = None,
    ) -> None:
        super().__init__(_output_key(kind, scope, members, existing))
        self.scope, self.members, self.best = scope, list(members), best
        self.identity = _output_identity(scope, members, existing)
        self.digest, self.chunks = digest, chunks
        self.current_content = current_content

    def _prepare(self, store: MemoryStore, preparation: _DerivationPreparation) -> None:
        digest = self.digest
        if digest is None:
            digest = _prepare_digest(
                self.scope, self.members, self.best,
                _digest_sources(self.members, preparation.source_inputs),
            )
        chunks = None
        if self.chunks and digest.content != self.current_content:
            chunks = tuple(store._chunk_embeddings_for(digest.content, None, require_complete=True))
            if not chunks:
                raise ValueError("derived output requires complete content chunks")
        preparation.digests[self.key] = replace(digest, chunks=chunks, output_identity=self.identity)


def _raise_required_outputs(required: Mapping[Any, _DerivedOutputRequired]) -> None:
    """Unwind one atomic writer with all independently current requirements."""
    if required:
        first, *rest = required.values()
        first.additional = rest
        raise first


def _derived_digest(
    store: MemoryStore, kind: str, scope: str, members: Sequence[Node], best: Node,
    existing: Node | None, representative: Sequence[float] | None,
    prepared: _PreparedDigest | None,
    source_inputs: dict[str, _DigestSource] | None,
    *, check_chunks: bool = True,
) -> _PreparedDigest:
    if prepared is None or not prepared.matches(members, best, scope):
        if not representative:
            return _prepare_digest(scope, members, best, _digest_sources(members, source_inputs))
        current_content = existing.content if (
            representative and existing is not None and (
                kind == "cross-scope-promotion" or store.node_chunks_are_current(existing.id)
            )
        ) else None
        raise _DigestRequired(
            kind, scope, members, best, existing, None, bool(representative), current_content,
        )
    if not check_chunks:
        return prepared
    needs_chunks = bool(representative) and (
        existing is None or existing.content != prepared.content or not store.node_chunks_are_current(existing.id)
    )
    if needs_chunks and (
        prepared.chunks is None or prepared.output_identity != _output_identity(scope, members, existing)
    ):
        raise _DigestRequired(kind, scope, members, best, existing, prepared, True)
    return prepared if needs_chunks else replace(prepared, chunks=None)


@dataclass(slots=True)
class _TeachPreparation(_DerivationPreparation):
    corrective_id: str


def prepare_teach(
    store: MemoryStore,
    trace_id: str,
    correction: str | Mapping[str, Any],
    *,
    confidence: float | None = None,
    context: Mapping[str, Any] | None = None,
    guard: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> _TeachPreparation:
    """Prepare digests and independent output chunks without a transaction.

    Only reads use the shared-store guard. The atomic writer resolves the graph
    again and accepts each prepared digest only for its actual content inputs
    and best source. Changed descendants and concurrent writes use the normal
    writer; this snapshot never supplies stats, provenance or edge weights.
    """

    with guard():
        original = store.get_node_feedback_stats(trace_id)
        if original is None:
            raise KeyError(trace_id)
        content = _correction_text(correction)
        if not content:
            raise ValueError("correction must be non-empty")
        corrective = Node(
            id=new_ulid(), level="trace", content=content,
            scope=normalize_scope(str(dict(context or {}).get("scope", original.scope)
                                      or store.config.default_scope)),
            confidence=min(0.5, 0.5 if confidence is None else float(confidence)),
            usefulness_score=max(1.0, original.usefulness_score + 1.0),
        )
        nested = store.connection.in_transaction
        snapshots = _derivation_snapshots(store, trace_id, replacement=corrective)

    prepared = _prepare_derivation_digests(snapshots, store)
    return _TeachPreparation(
        prepared.source_inputs, prepared.digests, corrective.id, procedures=None if nested else {},
    )


def prepare_forget(
    store: MemoryStore, node_id: str,
    *, guard: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> _DerivationPreparation:
    """Prepare detached outputs; the atomic forget revalidates current inputs."""

    with guard():
        if store.get_node(node_id) is None:
            raise KeyError(node_id)
        nested = store.connection.in_transaction
        snapshots = _derivation_snapshots(store, node_id)
    preparation = _prepare_derivation_digests(snapshots, store)
    if not nested:
        preparation.procedures = {}
    return preparation


@dataclass(slots=True)
class _DerivationSnapshot:
    node: Node
    members: list[Node]
    changing_inputs: bool
    chunks_current: bool


def _derivation_snapshots(
    store: MemoryStore, source_id: str, *, replacement: Node | None = None,
) -> list[_DerivationSnapshot]:
    affected = _affected_derivatives(store, source_id)
    owners = [
        node for node in affected.values()
        if node.materializer in ("cluster", "cross-scope-promotion")
    ]
    observation = _SourceObservation(store, (
        source for node in owners for source in _derivation_sources(store, node)
    ))
    snapshots = []
    for node in owners:
        members = []
        for member in _current_derivation(store, node, observation=observation).live:
            if member.id == source_id:
                if replacement is None:
                    continue
                member = replacement
            members.append(member)
        if members:
            changing_inputs = any(member.id in affected for member in members)
            snapshots.append(_DerivationSnapshot(
                node, members, changing_inputs,
                not changing_inputs and store.node_chunks_are_current(node.id),
            ))
    return snapshots


def _prepare_derivation_digests(
    snapshots: Sequence[_DerivationSnapshot], store: MemoryStore,
) -> _DerivationPreparation:
    source_inputs = {
        source.id: source
        for source in _prepare_digest_sources(list({
            member.id: member for snapshot in snapshots for member in snapshot.members
        }.values()))
    }
    digests = {}
    preparation = _DerivationPreparation(source_inputs, digests)
    for snapshot in snapshots:
        node, members = snapshot.node, snapshot.members
        prepared = [source_inputs[member.id] for member in members]
        best = (
            max(members, key=lambda member: (_trace_quality(member), member.id))
            if node.materializer == "cluster" else _highest_confidence_source(members)
        )
        digest = _prepare_digest(node.scope, members, best, prepared)
        digests[node.id] = digest
        # Changing derivatives must first be written by the source-first writer.
        # Do not encode their old content or invent projected node metadata here.
        # A promotion may be a complete no-op even with absent chunks; only its
        # authoritative writer can decide whether unchanged content needs repair.
        if not snapshot.changing_inputs and best.embedding and (
            digest.content != node.content
            or (node.materializer == "cluster" and not snapshot.chunks_current)
        ):
            _DigestRequired(
                node.materializer, node.scope, members, best, node, digest, True,
            )._prepare(store, preparation)
    return preparation


def memory_connect(
    store: MemoryStore,
    id_a: str,
    id_b: str,
    relation_type: ConnectionType,
    *,
    weight: float = 1.0,
    metadata: dict[str, Any] | None = None,
    guard: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> Connection:
    """Connect existing nodes and atomically refresh explicit correction consumers.

    The edge retains replacement-write semantics. Only a live, distinct explicit
    replacement changes derivation inputs; internal materializers keep using the
    storage writer. Detached preparation and retries share teach/forget's refresh.
    """

    with guard():
        if not is_correction(relation_type, metadata or {}) or id_a == id_b:
            return store.create_connection(id_a, id_b, relation_type, weight=weight, metadata=metadata)
        replacement = store.get_node(id_a)
        if replacement is None:
            raise KeyError(id_a)
        if replacement.decayed:
            return store.create_connection(id_a, id_b, relation_type, weight=weight, metadata=metadata)
        if store.get_node(id_b) is None:
            raise KeyError(id_b)
        nested = store.connection.in_transaction
        snapshots = [] if nested else _derivation_snapshots(store, id_b, replacement=replacement)

    preparation = _prepare_derivation_digests(snapshots, store)
    if not nested:
        preparation.procedures = {}
    while True:
        try:
            with guard(), store.transaction():
                connection = store.create_connection(
                    id_a, id_b, relation_type, weight=weight, metadata=metadata,
                )
                # Preparation is advisory: replacement validity and the entire
                # recorded derivation graph belong to this write transaction.
                if not store.get_node(id_a).decayed:
                    _refresh_derived_from(store, id_b, preparation=preparation)
                return connection
        except _DerivedOutputRequired as needed:
            if nested:
                raise
            needed.prepare(store, preparation)


def memory_forget(
    store: MemoryStore, node_id: str, reason: str | None = None,
    *, preparation: _DerivationPreparation | None = None,
) -> Node:
    """Atomically forget a source and refresh its recorded derivatives."""

    nested = store.connection.in_transaction
    preparation = preparation or _DerivationPreparation({}, {}, procedures=None if nested else {})
    while True:
        try:
            with store.transaction():
                forgotten = store.soft_delete_node(node_id, reason or "manual forget")
                _refresh_derived_from(store, node_id, preparation=preparation)
                return forgotten
        except _DerivedOutputRequired as needed:
            if nested:
                raise
            needed.prepare(store, preparation)


def memory_teach(
    store: MemoryStore,
    trace_id: str,
    correction: str | Mapping[str, Any],
    *,
    confidence: float | None = None,
    context: Mapping[str, Any] | None = None,
    preparation: _TeachPreparation | None = None,
) -> TeachResult:
    """Atomically correct a source and refresh its recorded derivatives."""

    nested = store.connection.in_transaction
    preparation = preparation or _TeachPreparation({}, {}, new_ulid(), procedures=None if nested else {})
    while True:
        try:
            with store.transaction():
                original = store.get_node(trace_id)
                if original is None:
                    raise KeyError(trace_id)

                correction_text = _correction_text(correction)
                if not correction_text:
                    raise ValueError("correction must be non-empty")

                # Preserve the subject and step location, but identity belongs to the
                # current correction call, never to the author of the corrected source.
                current_identity = {"agent", "task", "session_id", "session", "transport_session_id"}
                context_data = {
                    key: value for key, value in original.context.items()
                    if key not in _STEP_TEXT_KEYS and key not in current_identity
                }
                context_data.update(dict(context or {}))
                context_data.setdefault("scope", original.scope)
                context_data["timestamp"] = _utc_now()
                teacher = str(context_data.get("agent") or "teacher")
                context_data["agent"] = teacher

                requested_confidence = 0.5 if confidence is None else float(confidence)
                feedback = {
                    "confidence": requested_confidence,
                    "unique_agents": 1,
                    "usefulness_score": max(1.0, original.usefulness_score + 1.0),
                }
                corrective_trace = store._insert_node(
                    level="trace", content=correction_text, context=context_data, stats=feedback,
                    node_id=preparation.corrective_id,
                )

                supersedes = store.create_connection(
                    corrective_trace.id,
                    original.id,
                    "supersedes",
                    merge=True,
                    weight=1.0,
                    metadata={"by": teacher, "correction": correction_text},
                )

                corrected_original = store.add_correction(
                    original.id,
                    _existing=original,
                    old=original.content,
                    new=correction_text,
                    by=teacher,
                    stats={
                        "confidence": min(original.confidence, 0.25),
                        "unique_agents": original.unique_agents,
                        "usefulness_score": min(original.usefulness_score, -0.25),
                    },
                )
                _refresh_derived_from(store, original.id, preparation=preparation)
                implicit_feedback = apply_pending_recall_feedback(
                    store,
                    corrective_trace,
                    reinforce_results=False,
                )
                corrective_trace = implicit_feedback.trace
                return TeachResult(
                    corrective_trace=corrective_trace,
                    supersedes=supersedes,
                    original=corrected_original,
                    implicit_feedback=implicit_feedback,
                )
        except _DerivedOutputRequired as needed:
            if nested:
                raise
            needed.prepare(store, preparation)


def _derivation_sources(store: MemoryStore | _SourceObservation, node: Node) -> list[str]:
    """Read recorded materializer inputs, never incidental recall lineage."""

    if node.materializer:
        return node.materializer_sources
    return [
        edge.target_id
        for edge in store.list_connections(source_id=node.id, relation_type="related")
        if edge.metadata.get("kind") == DERIVED_FROM_KIND
    ]


class _SourceObservation:
    """Share current reads only within one guarded phase of derivation work.

    The source-first writer finalizes changing sources on demand, including
    replacement candidates, before their content or validity is consumed.
    Supersedes edges do not change during refresh; their endpoint validity is
    always checked against the current node values.
    Related inputs are shared until a writer updates their source node.
    """

    def __init__(
        self, store: MemoryStore, source_ids: Iterable[str], *, changing: Iterable[str] = (),
        refresh: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store
        self.changing = set(changing)
        self.refresh = refresh
        ids = set(source_ids) - self.changing
        self.nodes: dict[str, Node | None] = dict.fromkeys(ids)
        if ids:
            self.nodes.update(store.get_nodes(ids))
        self.edges: dict[tuple[str | None, str | None, ConnectionType | None], list[Connection]] = {}
        self.duplicate_replacements: dict[str, list[Node]] = {}
        self.duplicate_predecessors: dict[str, list[Node]] = {}

    def get_node(self, node_id: str) -> Node | None:
        if node_id in self.changing:
            if self.refresh is None:
                return self.store.get_node(node_id)
            self.refresh(node_id)
        if node_id not in self.nodes:
            self.nodes[node_id] = self.store.get_node(node_id)
        return self.nodes[node_id]

    def get_nodes(self, source_ids: Iterable[str]) -> dict[str, Node]:
        ids = list(source_ids)
        missing = {
            source for source in ids
            if source not in self.nodes and source not in self.changing
        }
        if missing:
            self.nodes.update(dict.fromkeys(missing))
            self.nodes.update(self.store.get_nodes(missing))
        return {
            source: node
            for batch in _node_read_batches(ids) for source in batch
            if (node := self.get_node(source)) is not None
        }

    def list_connections(
        self, *, source_id: str | None = None, target_id: str | None = None,
        relation_type: ConnectionType | None = None,
    ) -> list[Connection]:
        key = (source_id, target_id, relation_type)
        if key not in self.edges:
            self.edges[key] = self.store.list_connections(
                source_id=source_id, target_id=target_id, relation_type=relation_type,
            )
        return self.edges[key]

    def prime_connections(
        self,
        node_ids: Iterable[str],
        *,
        by: Literal["source", "target"],
        relation_type: ConnectionType = "supersedes",
    ) -> None:
        missing = [
            node_id for node_id in dict.fromkeys(node_ids)
            if ((node_id, None, relation_type) if by == "source" else (None, node_id, relation_type))
            not in self.edges
        ]
        if not missing:
            return
        fetched = self.store.list_connections_for_endpoints(
            missing, by=by, relation_type=relation_type,
        )
        for node_id, edges in fetched.items():
            key = (node_id, None, relation_type) if by == "source" else (None, node_id, relation_type)
            self.edges[key] = edges

    def list_duplicate_replacements(self, node_id: str) -> list[Node]:
        if node_id not in self.duplicate_replacements:
            self.duplicate_replacements[node_id] = self.store.list_duplicate_replacements(node_id)
        replacements = self.duplicate_replacements[node_id]
        changing = [node.id for node in replacements if node.id in self.changing]
        if changing and self.refresh is not None:
            for source in changing:
                self.get_node(source)
            # A refreshed copy can decay or cease to be byte/source-identical.
            # Copy bookkeeping does not grant semantic correction authority.
            replacements = self.store.list_duplicate_replacements(node_id)
            self.duplicate_replacements[node_id] = replacements
        return replacements

    def prime_duplicate_replacements(self, node_ids: Iterable[str]) -> None:
        missing = [
            node_id for node_id in dict.fromkeys(node_ids)
            if node_id not in self.duplicate_replacements and node_id not in self.changing
        ]
        if not missing:
            return
        fetched = self.store.list_duplicate_replacements_batch(missing)
        self.duplicate_replacements.update(fetched)
        for replacements in fetched.values():
            for node in replacements:
                if node.id not in self.changing:
                    self.nodes.setdefault(node.id, node)

    def list_duplicate_predecessors(self, node_id: str) -> list[Node]:
        if node_id not in self.duplicate_predecessors:
            self.duplicate_predecessors[node_id] = self.store.list_duplicate_predecessors(node_id)
        return self.duplicate_predecessors[node_id]

    def prime_duplicate_predecessors(self, node_ids: Iterable[str]) -> None:
        missing = [
            node_id for node_id in dict.fromkeys(node_ids)
            if node_id not in self.duplicate_predecessors and node_id not in self.changing
        ]
        if not missing:
            return
        self.duplicate_predecessors.update(self.store.list_duplicate_predecessors_batch(missing))

    def prime_replacements(
        self, node_ids: Iterable[str], *, max_depth: int = MAX_SUPERSEDES_CHAIN_DEPTH,
    ) -> None:
        """Batch-load replacement hops without triggering on-demand refreshes."""
        frontier = [str(node_id) for node_id in dict.fromkeys(node_ids)]
        visited: set[str] = set()
        for _ in range(max_depth):
            batch = [
                node_id for node_id in frontier
                if node_id not in visited and node_id not in self.changing
            ]
            if not batch:
                break
            visited.update(batch)
            self.prime_connections(batch, by="target", relation_type="supersedes")
            candidates = [
                edge.source_id
                for node_id in batch
                for edge in self.edges[(None, node_id, "supersedes")]
                if edge.source_id != node_id
                and edge.source_id not in self.nodes
                and edge.source_id not in self.changing
            ]
            if candidates:
                self.get_nodes(candidates)
            next_frontier: list[str] = []
            need_duplicates: list[str] = []
            for node_id in batch:
                successor: str | None = None
                deferred = False
                for edge in self.edges[(None, node_id, "supersedes")]:
                    if edge.source_id == node_id:
                        continue
                    if edge.source_id in self.changing:
                        deferred = True
                        break
                    source = self.nodes.get(edge.source_id)
                    if source is not None and not source.decayed:
                        successor = source.id
                        break
                if deferred:
                    continue
                if successor is not None:
                    if successor not in visited:
                        next_frontier.append(successor)
                else:
                    need_duplicates.append(node_id)
            if need_duplicates:
                self.prime_duplicate_replacements(need_duplicates)
                for node_id in need_duplicates:
                    replacements = self.duplicate_replacements.get(node_id)
                    if not replacements:
                        continue
                    rep_id = replacements[0].id
                    if rep_id not in self.changing and rep_id not in visited:
                        next_frontier.append(rep_id)
            frontier = next_frontier

    def updated(self, node: Node) -> None:
        self.changing.discard(node.id)
        self.nodes[node.id] = node
        # Writers connect the owner to its inputs, co-accessed input pairs,
        # and promotion inputs to their global concept.
        for source_id in (node.id, *node.materializer_sources):
            self.edges.pop((source_id, None, "related"), None)
        # Content or decay changes can alter exact-copy eligibility.
        self.duplicate_replacements.clear()
        self.duplicate_predecessors.clear()


def _can_prime(reader: Any) -> bool:
    return callable(getattr(reader, "prime_connections", None))


def _current_derivation(
    store: MemoryStore, node: Node | None, *, additional: Iterable[Node] = (),
    observation: _SourceObservation | None = None,
) -> _SourceSelection:
    """Resolve recorded and newly admitted inputs with the same source policy."""

    recorded = _derivation_sources(observation or store, node) if node else []
    return _current_sources(
        store, [*recorded, *(member.id for member in additional)],
        observation=observation,
    )


def _current_sources(
    store: MemoryStore, source_ids: Iterable[str], *, observation: _SourceObservation | None = None,
) -> _SourceSelection:
    """Resolve the same source identities for lookup, refresh and writing."""

    reader = observation or store
    members = list(reader.get_nodes(source_ids).values())
    if _can_prime(reader):
        reader.prime_replacements(member.id for member in members)
    live: dict[str, Node] = {}
    excluded: dict[str, str] = {}
    for member in members:
        replacement_id = resolve_replacement(reader, member.id)
        current = reader.get_node(replacement_id) if replacement_id else member
        if replacement_id:
            excluded[member.id] = f"replaced-by:{replacement_id}"
        if current is not None and not current.decayed and not current.corrections:
            live[current.id] = current
        else:
            excluded.setdefault(member.id, "no current source")
    # Superseding a recorded derivative explicitly rejects its cited inputs.
    # This does not reject independently current sources merely because they
    # have the same age or appear in the same clustering pass.
    if _can_prime(reader) and live:
        reader.prime_connections(live.keys(), by="source", relation_type="supersedes")
        all_targets = [
            edge.target_id
            for member_id in live
            for edge in reader.edges[(member_id, None, "supersedes")]
            if edge.target_id not in reader.changing
        ]
        missing_targets = [target_id for target_id in all_targets if target_id not in reader.nodes]
        if missing_targets:
            reader.get_nodes(missing_targets)
        related_targets = [
            target_id for target_id in dict.fromkeys(all_targets)
            if (target := reader.nodes.get(target_id)) is not None and not target.materializer
        ]
        if related_targets:
            reader.prime_connections(related_targets, by="source", relation_type="related")
    displaced: dict[str, str] = {}
    for member in live.values():
        for edge in reader.list_connections(source_id=member.id, relation_type="supersedes"):
            target = reader.get_node(edge.target_id)
            if target is not None:
                for source in set(_derivation_sources(reader, target)) & live.keys() - {member.id}:
                    displaced[source] = f"displaced-via:{target.id}"
    for source, reason in displaced.items():
        del live[source]
        excluded[source] = reason
    return _SourceSelection(members, list(live.values()), excluded)


def _affected_derivatives(store: MemoryStore, source_id: str) -> dict[str, Node]:
    """Discover recorded consumers, including earlier source identities."""
    affected: dict[str, Node] = {}
    pending = [source_id]
    visited: set[str] = set()
    discovered: dict[str, list[Node]] = {}
    while pending:
        changed = pending.pop()
        if changed in visited:
            continue
        visited.add(changed)
        # A materializer may still cite an earlier version of this source.
        pending.extend(
            edge.target_id
            for edge in store.list_connections(source_id=changed, relation_type="supersedes")
        )
        pending.extend(node.id for node in store.list_duplicate_predecessors(changed))
        if changed not in discovered:
            # Keep one bounded lookahead group while retaining stack order.
            # New descendants use individual reads until that group drains;
            # depth must not accumulate groups of waiting sibling results.
            batch = [changed]
            if not discovered:
                batch.extend(dict.fromkeys(islice((
                    source for source in reversed(pending) if source not in visited
                ), 63)))
            discovered.update(store.nodes_referencing_sources(batch))
        for node in discovered.pop(changed):
            if node.id == source_id or node.id in affected:
                continue
            if changed not in _derivation_sources(store, node):
                continue
            if node.corrections or _is_superseded(store, node.id):
                continue
            affected[node.id] = node
            pending.append(node.id)
    return affected


def _refresh_derived_from(
    store: MemoryStore, source_id: str, *, preparation: _DerivationPreparation | None = None,
) -> None:
    """Refresh the current derivation subgraph, sources before their consumers.

    Discover it before changing membership so diamonds and cross-scope
    descendants see all of their updated inputs in one atomic source change.
    """

    affected = _affected_derivatives(store, source_id)

    source_inputs = dict(preparation.source_inputs) if preparation is not None else {}

    visiting: set[str] = set()
    refreshed: set[str] = set()
    blocked: dict[str, _DerivedOutputRequired] = {}

    def refresh(node_id: str) -> None:
        if node_id in refreshed:
            return
        if node_id in blocked:
            raise blocked[node_id]
        if node_id in visiting:
            # A cycle has no source-first evaluation. Keep its evidence by id,
            # but it cannot remain current after one of its inputs changed.
            observation.updated(store.soft_delete_node(node_id, "derivation: cyclic sources"))
            return
        visiting.add(node_id)
        try:
            # Reading current inputs drives the traversal through the same bounded
            # replacement resolution that selects the writer's actual sources.
            assessment = _current_derivation(store, affected[node_id], observation=observation)
            # Resolving an input can close a cycle and decay this owner.
            node = store.get_node(node_id)
            if node is not None and not node.decayed:
                observation.updated(_refresh_derived_node(
                    store, node, assessment=assessment, source_inputs=source_inputs,
                    preparation=preparation,
                    observation=observation,
                ))
        except _DerivedOutputRequired as needed:
            # Keep discovering independent outputs, but never consume an unwritten
            # source. Every successful write in this pass will also roll back.
            blocked[node_id] = needed
            raise
        finally:
            visiting.remove(node_id)
        refreshed.add(node_id)

    observation = _SourceObservation(store, (
        source for node in affected.values() for source in _derivation_sources(store, node)
    ), changing=affected, refresh=refresh)
    required = {}
    for node_id in affected:
        try:
            refresh(node_id)
        except _DerivedOutputRequired as needed:
            required[needed.key] = needed
    _raise_required_outputs(required)


def _refresh_derived_node(
    store: MemoryStore, node: Node,
    *, source_inputs: dict[str, _DigestSource] | None = None,
    preparation: _DerivationPreparation | None = None,
    observation: _SourceObservation | None = None,
    assessment: _SourceSelection | None = None,
) -> Node:
    if assessment is None:
        assessment = _current_derivation(store, node, observation=observation)
    members = assessment.live
    if not members:
        return store.soft_delete_node(node.id, "derivation: no current sources")

    prepared_digest = preparation.digests.get(node.id) if preparation else None
    materializer = node.materializer
    if materializer == "procedural":
        # Keep the recorded group and its retrieval label. A correction is an
        # explicit replacement even when its writer changes its context.
        key = _procedure_key(node)
        if key is not None:
            key = replace(key, trigger=str(node.context.get("trigger") or key.trigger))
            declared = [member for member in members if _declares_step(member)]
            binding = node.level == "schema" and len(declared) == len(members)
            updated, _ = _create_or_update_schema(
                store, node.scope, key, members, node,
                selection=assessment, binding=binding,
                observation=observation, preparation=preparation,
            )
            _connect_schema_to_traces(store, updated, members)
            return updated
    elif materializer == "cluster":
        return _write_cluster_concept(
            store, node.scope, assessment, existing=node,
            strategy=str(node.provenance.get("strategy") or "token-jaccard"),
            source_inputs=source_inputs,
            prepared_digest=prepared_digest,
        )
    elif materializer == "cross-scope-promotion":
        return _write_global_promotion(
            store, members, existing=node, prepared_digest=prepared_digest,
            source_inputs=source_inputs, observation=observation,
        )

    # An explicit derived_from edge proves dependency, but cannot specify how
    # to rewrite an arbitrary expression. Its sources and old content remain
    # available through exact lookup with the normal decay validity.
    return store.soft_delete_node(node.id, "derivation: changed source requires rederivation")


def _materialize_procedural_schemas(
    store: MemoryStore,
    traces: Iterable[Node],
    *,
    min_cluster_size: int,
    step: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> list[tuple[Node, bool]]:
    """Group procedural traces by their stable group key; one node per group.

    Each trace's stable group key is its `task_pattern` if present, otherwise
    its `procedure_id`. Traces sharing a `task_pattern` cluster together even
    when their `procedure_id` labels differ between instances.

    Only writer-declared steps make a procedure schema. A group without them gets
    an evidence carrier instead: a concept that the group's trigger finds and
    that holds its current records whole as evidence, never as steps. A schema
    the replaced mechanism built from such a group, visited or not, becomes
    that carrier in place.
    """

    # A node belongs to its scope and recorded group key, never to a label:
    # groups share labels, and matching on one let a group take over another's
    # node (recall's dedup reads the title instead). The oldest node of
    # a group is its node, a later one a duplicate. A taught or superseded node
    # is historical; updating it would resurrect corrected content.
    assigned: set[str] = set()

    def discover() -> tuple[list[Node], dict[tuple[str, str], list[Node]]]:
        triggered = store.get_nodes([
            node_id for node_id, _trigger in store.schema_triggers(None, strategy="procedural")
            if node_id not in assigned
        ])
        trigger_observation = _SourceObservation(store, ())
        if _can_prime(trigger_observation):
            trigger_observation.prime_connections(
                (node.id for node in triggered.values()
                 if node.provenance.get("strategy") == "procedural" and not node.corrections),
                by="target", relation_type="supersedes",
            )
        owners = [
            node for node in triggered.values()
            if node.provenance.get("strategy") == "procedural"
            and not node.corrections and not _is_superseded(trigger_observation, node.id)
        ]
        nodes: dict[tuple[str, str], list[Node]] = {}
        for node in sorted(owners, key=lambda node: (node.created_at, node.id)):
            assigned.add(node.id)
            nodes.setdefault((node.scope, _schema_group_id(node)), []).append(node)
        return owners, nodes

    with step():
        revision = _store_revision(store)
        owners, nodes = discover()
        # Repair a legacy owner even when no visited trace reaches its group.
        legacy = {group: owned[0] for group, owned in nodes.items() if owned[0].level == "schema"}
        legacy_sources = {source for node in legacy.values() for source in node.source_traces}
        # Preserve the full reader's identity order before selecting bodies:
        # set-derived batches sort within 999 IDs, and first-seen source groups
        # determine write order. A subset can have a different batch order.
        cited_order = store.get_node_scopes([
            source for node in owners if node.level == "schema" for source in node.source_traces
        ])
        cited = store.get_nodes(source for source in cited_order if source in legacy_sources)
    # Owner selection and cited records share one guarded snapshot. Each write
    # reads its current facts again; a cited record joins its own source group.
    groups: dict[tuple[str, str], dict[str, Node]] = {group: {} for group in legacy}
    for trace in [*traces, *(cited[source] for source in cited_order if source in cited)]:
        key = _procedure_key(trace)
        if key and not trace.decayed:
            groups.setdefault((trace.scope, key.group_id), {})[trace.id] = trace
    schemas: list[tuple[Node, bool]] = []
    for (group_scope, group_id), by_id in groups.items():
        existing, *duplicates = nodes.get((group_scope, group_id)) or [None]
        if len(by_id) < min_cluster_size and existing is None:
            continue

        def write(existing: Node | None, preparation: _DerivationPreparation | None) -> None:
            # The pass can yield between loading its snapshot and writing this
            # group. A committed correction and the group's current sources
            # are authoritative at the write boundary.
            if existing is not None:
                existing = store.get_node(existing.id)
                if (
                    existing is None or existing.decayed or existing.corrections
                    or existing.materializer != "procedural"
                    or (existing.scope, _schema_group_id(existing)) != (group_scope, group_id)
                    or _is_superseded(store, existing.id)
                ):
                    return
            observation = _SourceObservation(store, ())
            if existing is not None and _can_prime(observation):
                observation.nodes[existing.id] = existing
                observation.edges[(None, existing.id, "supersedes")] = []
            # A newly admitted record can change group during encoding.
            # Recorded citations and explicit replacements keep their own policy.
            additional = (
                member for member in observation.get_nodes(by_id).values()
                if _cluster_group(member) == (group_scope, group_id)
            )
            assessment = _current_derivation(
                store, existing, additional=additional, observation=observation,
            )
            group_traces = assessment.live
            declared = [trace for trace in group_traces if _declares_step(trace)]
            # Admission counts the declared inputs; replacement can reduce
            # their number without erasing a supported recipe's remaining steps.
            binding = bool(declared) and (
                sum(_declares_step(trace) for trace in assessment.members) >= min_cluster_size
                or len(declared) >= min_cluster_size
                or bool(existing and existing.level == "schema" and len(declared) == len(group_traces))
            )
            inputs = declared if binding else group_traces
            if not inputs:
                # No current input remains to support this group.
                if existing is not None and existing.level == "schema":
                    store.soft_delete_node(existing.id, "procedural: no current records")
                return
            label = existing.context.get("trigger") if existing else None
            procedure_key = _select_group_procedure_key(inputs, label)
            schema, created = _create_or_update_schema(
                store, group_scope, procedure_key, inputs, existing,
                selection=assessment, binding=binding, observation=observation,
                preparation=preparation,
            )
            _connect_schema_to_traces(store, schema, inputs)
            for duplicate in duplicates:
                current = store.get_node(duplicate.id)
                # A changed record no longer supports the snapshot's duplicate
                # decision. Supersedes edges can also change independently.
                if current == duplicate and not _is_superseded(store, duplicate.id):
                    store.soft_delete_node(duplicate.id, "procedural: duplicate group")
            if created:
                assigned.add(schema.id)
            if created or schema is not existing:
                schemas.append((schema, created))

        preparation = _DerivationPreparation({}, {}, procedures={})
        while True:
            try:
                with step():
                    nested = store.connection.in_transaction
                    with store.transaction():
                        # A concurrent pass can claim a new group while its
                        # windows are being encoded. A repaired legacy owner
                        # already assigned to another group cannot claim it.
                        if existing is None and (current := _store_revision(store)) != revision:
                            revision = current
                            _, candidates = discover()
                            nodes = candidates | nodes
                            existing, *duplicates = nodes.get((group_scope, group_id)) or [None]
                        write(existing, None if nested else preparation)
                        if existing is None:
                            revision = _store_revision(store)
                break
            except _ProcedureIndexRequired as needed:
                needed.prepare(store, preparation)
    return schemas


def _select_group_procedure_key(traces: list[Node], label: str | None = None) -> _ProcedureKey:
    """Pick the best trigger label for a group of traces sharing one group_id."""

    keys = [key for trace in traces if (key := _procedure_key(trace))]
    procedure_id_keys = [key for key in keys if key.field == "procedure_id"]
    pool = procedure_id_keys or keys
    counts = Counter((key.field, key.raw, key.trigger) for key in pool)
    # A node keeps the trigger it is found by while a current record carries it.
    kept = [entry for entry in counts if entry[2] == label]
    trigger_field, trigger_raw, trigger = kept[0] if kept else counts.most_common(1)[0][0]
    representative = keys[0]
    return _ProcedureKey(
        field=trigger_field,
        raw=trigger_raw,
        trigger=trigger,
        group_field=representative.group_field,
        group_raw=representative.group_raw,
        group_id=representative.group_id,
    )


def _procedure_key(trace: Node) -> _ProcedureKey | None:
    """Extract group + trigger info from a trace's context.

    Grouping prefers `task_pattern` (stable across procedure_id variations);
    the trigger prefers `procedure_id` (human-readable for query matching).
    """

    context = trace.context or {}
    procedure_id_raw = str(context.get("procedure_id") or "").strip()
    task_pattern_raw = str(context.get("task_pattern") or "").strip()

    if not procedure_id_raw and not task_pattern_raw:
        return None

    if task_pattern_raw:
        group_field = "task_pattern"
        group_raw = task_pattern_raw
    else:
        group_field = "procedure_id"
        group_raw = procedure_id_raw
    group_id = _normalize_trigger(group_raw)
    if not group_id:
        return None

    if procedure_id_raw:
        trigger_field = "procedure_id"
        trigger_raw = procedure_id_raw
    else:
        trigger_field = group_field
        trigger_raw = group_raw
    trigger = _normalize_trigger(trigger_raw) or group_id
    if trigger == group_id:
        trigger_field = group_field
        trigger_raw = group_raw

    return _ProcedureKey(
        field=trigger_field,
        raw=trigger_raw,
        trigger=trigger,
        group_field=group_field,
        group_raw=group_raw,
        group_id=group_id,
    )


def _source_coverage(
    existing: Node | None, sources: Iterable[str], covered_at: str,
) -> dict[str, str | None]:
    """Keep each current source's continuous coverage start for this owner.

    Source IDs name append-only traces; a correction has a new ID. Retained
    membership keeps its recorded start, including an unknown start. Neither
    an owner's creation nor its latest maintenance dates an existing source.
    Removed entries disappear, so a later readmission starts at that write.
    """

    previous = set(existing.source_traces) if existing else set()
    recorded = existing.provenance.get("source_coverage") if existing else None
    recorded = recorded if isinstance(recorded, dict) else {}
    coverage = {}
    for source in sources:
        moment = recorded.get(source) if source in previous else covered_at
        coverage[source] = moment if isinstance(moment, str) and parse_timestamp(moment) else None
    return coverage


def _source_selection_matches(existing: Node, selection: _SourceSelection) -> bool:
    recorded = existing.provenance.get("source_selection")
    return (
        isinstance(recorded, dict)
        and recorded.get("policy") == "current-sources"
        and recorded.get("excluded_sources") == dict(sorted(selection.excluded.items()))
    )


def _create_or_update_schema(
    store: MemoryStore,
    scope: str,
    procedure_key: _ProcedureKey,
    traces: list[Node],
    existing: Node | None,
    *,
    selection: _SourceSelection,
    binding: bool,
    observation: _SourceObservation | None = None,
    preparation: _DerivationPreparation | None = None,
) -> tuple[Node, bool]:
    trigger = procedure_key.trigger
    group_id = procedure_key.group_id
    steps = _procedure_steps(traces)

    unique_agents = _unique_agent_count(traces)
    confidence = _consensus_confidence(traces, unique_agents)
    usefulness = sum(max(0.0, trace.usefulness_score) for trace in traces) / len(traces)

    source_ids = {trace.id for trace in traces}
    if existing is not None and len(traces) < len(selection.live):
        # Only previously cited, still current evidence may accompany declared steps.
        source_ids.update({trace.id for trace in selection.live}.intersection(existing.source_traces))
    sources = sorted(source_ids.difference(selection.excluded))
    reader = observation or store
    content = (
        _format_schema_content(trigger, steps)
        if binding
        else _format_evidence_content(reader, trigger, reader.get_nodes(sources).values())
    )
    level = "schema" if binding else "concept"
    provenance_fields = {
        "procedure_key": group_id,
        "procedure_field": procedure_key.field,
        "procedure_pattern": procedure_key.raw,
        "group_field": procedure_key.group_field,
        "group_pattern": procedure_key.group_raw,
        "strategy": "procedural",
    }
    stats = {
        "confidence": confidence,
        "unique_agents": unique_agents,
        "usefulness_score": usefulness,
    }
    context_fields: dict[str, Any] = {
        "scope": scope,
        "agent": "memory_consolidate",
        "procedure_key": group_id,
        procedure_key.group_field: procedure_key.group_raw,
        procedure_key.field: procedure_key.raw,
        "trigger": trigger,
    }
    if binding:
        context_fields["procedure"] = steps

    if existing is not None:
        effective_confidence = min(confidence, 0.5) if unique_agents <= 1 else confidence
        existing_context = {k: v for k, v in existing.context.items() if k != "timestamp"}
        if (
            existing.level == level
            and existing.content == content
            and existing.source_traces == sources
            and existing.provenance.get("cluster_size") == len(sources)
            and existing.provenance.get("source_coverage") == _source_coverage(existing, sources, "")
            and all(existing.provenance.get(key) == value for key, value in provenance_fields.items())
            and _source_selection_matches(existing, selection)
            and existing.confidence == effective_confidence
            and existing.unique_agents == unique_agents
            and existing.usefulness_score == usefulness
            and existing_context == context_fields
        ):
            return existing, False

    # Re-render from current sources on every retry. Only the exact text
    # determines the index. Recompute context, provenance and membership.
    embedding = chunks = None
    indices = preparation.procedures if preparation else None
    if indices is not None and (existing is None or existing.content != content):
        if content not in indices:
            raise _ProcedureIndexRequired(store, content, existing)
        embedding, chunks = indices[content]

    now = _utc_now()
    base_provenance = {
        **provenance_fields,
        "consolidated_at": now,
        "source_selection": selection.provenance(),
    }
    context = {**context_fields, "timestamp": now}
    provenance = {
        **(existing.provenance if existing else {}),
        **base_provenance,
        "source_traces": sources,
        "source_coverage": _source_coverage(existing, sources, now),
        "cluster_size": len(sources),
    }
    if existing is None:
        schema = store.create_node(
            level=level,
            content=content,
            context=context,
            stats=stats,
            embedding=embedding, prepared_chunks=chunks,
            provenance=provenance,
        )
        return schema, True
    schema = store.update_node(
        existing.id,
        content=content,
        context=context,
        stats=stats,
        embedding=embedding, prepared_chunks=chunks,
        provenance=provenance,
        level=level,
    )
    return schema, False


def _schema_group_id(schema: Node) -> str:
    group = schema.context.get("procedure_key") or schema.provenance.get("procedure_key")
    if group is not None and str(group).strip():
        return _normalize_trigger(str(group))
    # A schema written before procedure_key was recorded carries its group
    # the way its source traces did.
    key = _procedure_key(schema)
    return key.group_id if key else ""


def _normalize_trigger(procedure_id: str) -> str:
    cleaned = procedure_id.replace("_", " ").replace("-", " ").replace("/", " ")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _procedure_steps(traces: Iterable[Node]) -> list[str]:
    """Keep each declared position, restated by its latest record.

    Text-only declarations follow in write order, omitting already present text.
    """

    written = sorted(
        traces, key=lambda trace: (trace.timestamp or "", trace.created_at or "", trace.id)
    )
    slots: dict[tuple[int, int], str] = {}
    for index, trace in enumerate(written):
        step = _step_description(trace)
        if not step:
            continue
        position = _step_order(trace)
        slots[(0, position) if position is not None else (1, index)] = step
    steps: list[str] = []
    seen: set[str] = set()
    for slot in sorted(slots):
        step = slots[slot]
        if slot[0] == 0 or step not in seen:
            steps.append(step)
            seen.add(step)
    return steps


def _declares_step(trace: Node) -> bool:
    context = trace.context or {}
    return _step_order(trace) is not None or any(context.get(key) for key in _STEP_TEXT_KEYS)


def _step_order(trace: Node) -> int | None:
    context = trace.context or {}
    for key in ("step_order", "step"):
        value = context.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
    return None


def _step_description(trace: Node) -> str:
    context = trace.context or {}
    for key in _STEP_TEXT_KEYS:
        value = context.get(key)
        if value:
            return str(value).strip()
    return (trace.content or "").strip()


def _format_schema_content(trigger: str, steps: Iterable[str]) -> str:
    lines = [f"Procedure: {trigger}" if trigger else "Procedure"]
    for index, step in enumerate(steps, start=1):
        lines.append(f"{index}. {step}")
    return "\n".join(lines)


def _format_evidence_content(
    store: MemoryStore | _SourceObservation, trigger: str, records: Iterable[Node],
) -> str:
    ordered = sorted(records, key=lambda node: (node.timestamp or "", node.id), reverse=True)
    return format_evidence(trigger, (
        (record.id, record.content) for record in ordered
        if not record.decayed and not _is_superseded(store, record.id)
    ))


def _connect_schema_to_traces(
    store: MemoryStore, schema: Node, traces: Iterable[Node]
) -> None:
    trace_list = list(traces)
    if not trace_list:
        return
    procedure_pattern = (
        schema.context.get("procedure_id")
        or schema.context.get("task_pattern")
        or schema.context.get("procedure_key")
    )
    metadata = {
        "basis": "procedural",
        "procedure_key": schema.context.get("procedure_key"),
        "procedure_id": procedure_pattern,
        # R5a: schema→source-trace edges are provenance ground truth
        # (typed-edge-rules.md §R5a). The metadata merge in
        # storage writer annotates existing edges on the
        # next pass without adding rows; the kind drives asymmetric
        # traversal factors in retrieval._traversal. Concept edges
        # (cluster/co_access bases) stay unannotated by design.
        **DERIVED_FROM_ANNOTATION,
    }
    store.merge_related_edges([
        (schema.id, trace.id, DERIVED_FROM_WEIGHT, metadata) for trace in trace_list
    ])


def _embedding_space(node: Node) -> str | None:
    space = node.provenance.get("embedding_space")
    return space[0] if space else None


def _stored_vector(node: Node) -> list[float] | None:
    space = _embedding_space(node)
    if space and node.embedding:
        return EncodedVector(node.embedding, space)
    return node.embedding


def _float32_vector(vector: Sequence[float]) -> list[float]:
    """Narrow freshly encoded vectors to float32 to match cached float32 reads bit-for-bit."""

    narrowed = list(array("f", (float(v) for v in vector)))
    encoder_id = getattr(vector, "encoder_id", None)
    return EncodedVector(narrowed, encoder_id) if encoder_id is not None else narrowed


def _trace_embeddings(
    store: MemoryStore,
    traces: Sequence[Node],
    embedder: LocalEmbeddingModel | None,
    step: Callable[[], AbstractContextManager[Any]],
) -> dict[str, list[float]]:
    """Prepare comparable representatives for one detached source set.

    Reuse a shared known space. Otherwise resolve the active producer and
    recover missing evidence from fingerprinted whole-content cache rows or
    text. Model calls and fallback retries run outside guarded store steps.
    """

    if embedder is None or not traces:
        return {}
    spaces = {_embedding_space(node) if node.embedding else None for node in traces}
    if len(spaces) == 1 and None not in spaces:
        return {node.id: _stored_vector(node) for node in traces}

    encoder = embedder.encoder_id()
    vectors = {node.id: _stored_vector(node) for node in traces
               if node.embedding and _embedding_space(node) == encoder}
    missing = [node for node in traces if node.id not in vectors]
    for start in range(0, len(missing), _CACHE_READ_BATCH):
        batch = missing[start:start + _CACHE_READ_BATCH]
        with step():
            reused = store.get_single_chunk_embeddings(batch, encoder)
            vectors.update(reused)
            still_missing = [node for node in batch if node.id not in reused]
            if still_missing:
                vectors.update(store.get_consolidation_embeddings(still_missing, encoder))

    fresh = {}
    pending = [node for node in missing if node.id not in vectors]
    while pending:
        for start in range(0, len(pending), _ENCODE_BATCH):
            batch = pending[start:start + _ENCODE_BATCH]
            encoded = embedder.embed_batch([node.content for node in batch])
            for node, raw_vector in zip(batch, encoded, strict=True):
                vector = _float32_vector(raw_vector)
                vectors[node.id] = vector
                fresh[node.id] = (node, vector)
        final = embedder.encoder_id()
        if final == encoder:
            break
        # Keep outputs already produced by the fallback. Earlier stored
        # representatives, cache hits and fresh outputs need the new space.
        encoder = final
        vectors = {key: v for key, v in vectors.items() if getattr(v, "encoder_id", None) == encoder}
        fresh = {key: entry for key, entry in fresh.items() if key in vectors}
        pending = [node for node in traces if node.id not in vectors]

    # The resolved producer qualifies a stable call; an explicit per-vector
    # identity takes precedence, including within scalar fallback batches.
    vectors = {key: v for key, v in vectors.items() if getattr(v, "encoder_id", encoder) == encoder}
    if fresh:
        with step():
            try:
                store.put_consolidation_embeddings([entry for key, entry in fresh.items() if key in vectors], encoder)
            except Exception:
                _LOG.warning("could not cache consolidation embeddings", exc_info=True)
    return vectors


def _cluster_traces(
    traces: Iterable[Node],
    *,
    embeddings: Mapping[str, list[float]],
    retain_vectors_min_size: int | None = None,
) -> list[_TraceCluster]:
    """Greedy single-pass clustering in trace order.

    Each trace joins the first same-scope cluster with the highest
    ``_cluster_similarity`` if that score clears its strategy's threshold,
    else starts a cluster. ``_cluster_traces_indexed`` computes exactly this
    with array arithmetic and a token index; the loop below is the reference
    it is checked against and the fallback without numpy or with ragged
    vectors.
    """

    prepared: list[tuple[Node, set[str], list[float] | None]] = []
    for trace in traces:
        tokens = _significant_tokens(trace.content)
        embedding = embeddings.get(trace.id)
        if not tokens and embedding is None:
            continue
        prepared.append((trace, tokens, embedding))
    if _np is not None:
        dimensions = {len(embedding) for _, _, embedding in prepared if embedding is not None}
        if len(dimensions) <= 1:
            return _cluster_traces_indexed(
                prepared, next(iter(dimensions), 0), retain_vectors_min_size=retain_vectors_min_size,
            )
    return _cluster_prepared_reference(prepared)


def _cluster_prepared_reference(
    prepared: Iterable[tuple[Node, set[str], list[float] | None]],
) -> list[_TraceCluster]:
    clusters: list[_TraceCluster] = []
    for trace, tokens, embedding in prepared:

        best_cluster: _TraceCluster | None = None
        best_score = 0.0
        best_strategy = "token-jaccard"
        for cluster in clusters:
            if _cluster_group(cluster.traces[0]) != _cluster_group(trace):
                continue
            score, strategy = _cluster_similarity(tokens, embedding, cluster)
            if score > best_score:
                best_score = score
                best_strategy = strategy
                best_cluster = cluster

        if best_cluster is not None and _accept_cluster_match(best_score, best_strategy):
            best_cluster.strategy = best_strategy
            best_cluster.add_trace(trace, tokens, embedding)
        else:
            clusters.append(
                _TraceCluster(
                    trace.scope,
                    [trace],
                    Counter(tokens),
                    embedding_sum=copy_vector(embedding) if embedding is not None else None,
                    embedding_count=1 if embedding is not None else 0,
                    embeddings_by_trace_id={trace.id: copy_vector(embedding)}
                    if embedding is not None
                    else {},
                    strategy="embedding-cosine" if embedding is not None else "token-jaccard",
                )
            )
    return clusters


class _ScopeIndex:
    """Per-scope clustering state for ``_cluster_traces_indexed``."""

    __slots__ = (
        "max_capacity",
        "dimensions",
        "clusters",
        "sums",
        "reps",
        "rep_norms",
        "has_rep",
        "rep_tokens",
        "using_fallback",
        "postings",
    )

    def __init__(self, capacity: int, dimensions: int) -> None:
        self.max_capacity = max(1, capacity)
        self.dimensions = dimensions
        initial = min(self.max_capacity, 64)
        self.clusters: list[_TraceCluster] = []
        self.sums = _np.zeros((initial, dimensions), dtype=_np.float64)
        self.reps = _np.zeros((initial, dimensions), dtype=_np.float64)
        self.rep_norms = _np.zeros(initial, dtype=_np.float64)
        self.has_rep = _np.zeros(initial, dtype=bool)
        self.rep_tokens: list[set[str]] = []
        self.using_fallback: list[bool] = []
        self.postings: dict[str, set[int]] = {}

    def _ensure_capacity(self, index: int) -> None:
        current = len(self.sums)
        if index < current:
            return
        new_cap = min(self.max_capacity, max(index + 1, current * 2))
        sums = _np.zeros((new_cap, self.dimensions), dtype=_np.float64)
        sums[:current] = self.sums
        self.sums = sums
        reps = _np.zeros((new_cap, self.dimensions), dtype=_np.float64)
        reps[:current] = self.reps
        self.reps = reps
        rep_norms = _np.zeros(new_cap, dtype=_np.float64)
        rep_norms[:current] = self.rep_norms
        self.rep_norms = rep_norms
        has_rep = _np.zeros(new_cap, dtype=bool)
        has_rep[:current] = self.has_rep
        self.has_rep = has_rep

    def set_rep_tokens(self, index: int, tokens: set[str]) -> None:
        old = self.rep_tokens[index]
        postings = self.postings
        for token in old - tokens:
            bucket = postings.get(token)
            if bucket is not None:
                bucket.discard(index)
                if not bucket:
                    del postings[token]
        for token in tokens - old:
            postings.setdefault(token, set()).add(index)
        self.rep_tokens[index] = tokens

    def update_rep_tokens(self, index: int, cluster: _TraceCluster, added_tokens: set[str]) -> None:
        """Incrementally maintain exact ``cluster.representative_tokens`` and postings."""
        count = len(cluster.traces)
        old_threshold = max(1, (count - 1) // 2)
        new_threshold = max(1, count // 2)
        token_counts = cluster.token_counts
        old = self.rep_tokens[index]
        postings = self.postings

        if not self.using_fallback[index]:
            if new_threshold == old_threshold:
                for token in added_tokens:
                    if token not in old and token_counts[token] >= new_threshold:
                        old.add(token)
                        postings.setdefault(token, set()).add(index)
                return
            to_remove = [token for token in old if token_counts[token] < new_threshold]
            if len(to_remove) == len(old):
                self.set_rep_tokens(index, set(token_counts))
                self.using_fallback[index] = True
            else:
                for token in to_remove:
                    old.remove(token)
                    bucket = postings.get(token)
                    if bucket is not None:
                        bucket.discard(index)
                        if not bucket:
                            del postings[token]
            return

        promoted = {token for token in added_tokens if token_counts[token] >= new_threshold}
        if promoted:
            self.set_rep_tokens(index, promoted)
            self.using_fallback[index] = False
        else:
            for token in added_tokens:
                if token not in old:
                    old.add(token)
                    postings.setdefault(token, set()).add(index)

    def set_rep(self, index: int, count: int) -> None:
        rep = self.sums[index] / count
        self.reps[index] = rep
        self.rep_norms[index] = float(rep @ rep)
        self.has_rep[index] = True


def _cluster_traces_indexed(
    prepared: Sequence[tuple[Node, set[str], list[float] | None]],
    dimensions: int,
    *,
    retain_vectors_min_size: int | None = None,
) -> list[_TraceCluster]:
    """``_cluster_prepared_reference`` without the per-cluster Python loop.

    The reference scores every trace against every same-scope cluster, one
    384-wide pure-Python cosine and one representative-token rebuild per pair:
    O(traces x clusters) interpreted work, minutes on a 6600-trace scope. Here
    the cosines of one trace against all clusters are one matrix-vector
    product, Jaccard uses exact prefix filtering over postings (only clusters
    capable of reaching ``max(best_cosine, JACCARD_SIMILARITY_THRESHOLD)`` are
    evaluated), and each cluster's representative vector and token set are
    maintained incrementally. Selection keeps the reference's exact rule: the
    first cluster holding the maximum score, only if that score is positive.
    """

    clusters: list[_TraceCluster] = []
    group_sizes = Counter(_cluster_group(trace) for trace, _, _ in prepared)
    width = max(1, dimensions)
    scopes: dict[tuple[str, str | None], _ScopeIndex] = {}
    embeddings_by_id: dict[str, list[float]] = {}
    for trace, tokens, embedding in prepared:
        if embedding is not None:
            embeddings_by_id[trace.id] = embedding
        group = _cluster_group(trace)
        state = scopes.get(group)
        if state is None:
            state = scopes[group] = _ScopeIndex(group_sizes[group], width)
        size = len(state.clusters)
        best = -1
        best_score = 0.0
        best_strategy = "token-jaccard"
        vector = _np.asarray(embedding, dtype=_np.float64) if embedding is not None else None
        if size:
            cosine = None
            if vector is not None:
                norm = float(vector @ vector)
                if norm > 0.0:
                    cosine = _np.zeros(size, dtype=_np.float64)
                    dots = state.reps[:size] @ vector
                    products = state.rep_norms[:size] * norm
                    valid = state.has_rep[:size] & (products > 0.0)
                    _np.divide(dots, _np.sqrt(products), out=cosine, where=valid)
                    cos_candidate = int(_np.argmax(cosine))
                    cos_score = float(cosine[cos_candidate])
                    if cos_score > 0.0:
                        best = cos_candidate
                        best_score = cos_score
                        best_strategy = "embedding-cosine"
            if tokens:
                min_needed = (
                    best_score if best_score > JACCARD_SIMILARITY_THRESHOLD else JACCARD_SIMILARITY_THRESHOLD
                )
                if min_needed <= 1.0:
                    token_len = len(tokens)
                    min_inter = max(1, ceil(min_needed * token_len - 1e-12))
                    prefix_len = token_len - min_inter + 1
                    postings = state.postings
                    non_empty: list[set[int]] = []
                    empty_count = 0
                    for token in tokens:
                        posting = postings.get(token)
                        if posting:
                            non_empty.append(posting)
                        else:
                            empty_count += 1
                    if empty_count < prefix_len:
                        need = prefix_len - empty_count
                        if need < len(non_empty):
                            non_empty.sort(key=len)
                            probe = non_empty[:need]
                        else:
                            probe = non_empty
                        candidates: set[int] = set()
                        for posting in probe:
                            candidates.update(posting)
                        max_rep = int(token_len / min_needed + 1e-12)
                        rep_tokens = state.rep_tokens
                        for index in candidates:
                            rep = rep_tokens[index]
                            rep_len = len(rep)
                            if rep_len < min_inter or rep_len > max_rep:
                                continue
                            inter = len(tokens & rep)
                            if inter < min_inter:
                                continue
                            j_score = inter / (token_len + rep_len - inter)
                            if cosine is not None and float(cosine[index]) >= j_score:
                                continue
                            if j_score > best_score or (
                                j_score == best_score and (best < 0 or index < best)
                            ):
                                best = index
                                best_score = j_score
                                best_strategy = "token-jaccard"
        if best >= 0 and _accept_cluster_match(best_score, best_strategy):
            cluster = state.clusters[best]
            cluster.strategy = best_strategy
            cluster.traces.append(trace)
            cluster.token_counts.update(tokens)
            if vector is not None:
                state.sums[best] += vector
                cluster.embedding_count += 1
                state.set_rep(best, cluster.embedding_count)
            state.update_rep_tokens(best, cluster, tokens)
            continue
        cluster = _TraceCluster(
            trace.scope,
            [trace],
            Counter(tokens),
            embedding_count=1 if vector is not None else 0,
            strategy="embedding-cosine" if vector is not None else "token-jaccard",
        )
        index = len(state.clusters)
        state._ensure_capacity(index)
        state.clusters.append(cluster)
        rep_set = set(tokens)
        state.rep_tokens.append(rep_set)
        state.using_fallback.append(not rep_set)
        for token in rep_set:
            state.postings.setdefault(token, set()).add(index)
        if vector is not None:
            state.sums[index] = vector
            state.set_rep(index, 1)
        clusters.append(cluster)
    for state in scopes.values():
        for index, cluster in enumerate(state.clusters):
            if retain_vectors_min_size is not None and len(cluster.traces) < retain_vectors_min_size:
                continue
            if cluster.embedding_count:
                if retain_vectors_min_size is None:
                    cluster.embedding_sum = state.sums[index].tolist()
                cluster.embeddings_by_trace_id = {
                    t.id: embeddings_by_id[t.id] for t in cluster.traces if t.id in embeddings_by_id
                }
    return clusters


def _cluster_group(node: Node) -> tuple[str, str | None]:
    key = _procedure_key(node)
    return node.scope, key.group_id if key else None


def _source_ancestors(
    store: MemoryStore, members: Sequence[Node],
    *, observation: _SourceObservation | None = None,
) -> dict[str, set[str]]:
    """Map recorded input versions to the current members replacing them."""

    reader = observation or _SourceObservation(store, ())
    if _can_prime(reader):
        frontier = [member.id for member in members]
        primed: set[str] = set()
        while frontier:
            batch = [sid for sid in dict.fromkeys(frontier) if sid not in primed]
            if not batch:
                break
            primed.update(batch)
            reader.prime_connections(batch, by="source", relation_type="supersedes")
            reader.prime_duplicate_predecessors(batch)
            next_frontier: list[str] = []
            for sid in batch:
                next_frontier.extend(
                    edge.target_id
                    for edge in reader.list_connections(source_id=sid, relation_type="supersedes")
                    if edge.target_id not in primed
                )
                next_frontier.extend(
                    node.id
                    for node in reader.list_duplicate_predecessors(sid)
                    if node.id not in primed
                )
            frontier = next_frontier

    ancestors: dict[str, set[str]] = {}
    for member in members:
        pending = [member.id]
        seen: set[str] = set()
        while pending:
            source_id = pending.pop()
            if source_id in seen:
                continue
            seen.add(source_id)
            ancestors.setdefault(source_id, set()).add(member.id)
            pending.extend(
                edge.target_id for edge in reader.list_connections(
                    source_id=source_id, relation_type="supersedes",
                )
            )
            pending.extend(node.id for node in reader.list_duplicate_predecessors(source_id))
    return ancestors


def _partition_sources(
    owners: Sequence[Node], members: Sequence[Node], ancestors: Mapping[str, set[str]],
) -> tuple[dict[str, set[str]], set[str]]:
    """Partition by recorded inputs, keeping ambiguous owners independent."""

    assigned: dict[str, set[str]] = {}
    unowned = {member.id for member in members}
    for owner in owners:
        owned = set().union(*(ancestors.get(source, set()) for source in owner.materializer_sources))
        if owned:
            assigned[owner.id] = owned
            unowned.difference_update(owned)
    return assigned, unowned


def _cluster_sources(
    store: MemoryStore, cluster: _TraceCluster,
    *, observation: _SourceObservation | None = None,
) -> tuple[_SourceSelection, dict[str, set[str]]]:
    reader = observation or _SourceObservation(store, (member.id for member in cluster.traces))
    current = _current_sources(store, (member.id for member in cluster.traces), observation=reader)
    return current, _source_ancestors(store, current.live, observation=reader)


def _active_cluster_owner(
    store: MemoryStore | _SourceObservation, node: Node, scope: str,
) -> bool:
    return (node.scope == scope and node.materializer == "cluster"
            and not node.decayed and not node.corrections and not _is_superseded(store, node.id))


def _cluster_admission(
    store: MemoryStore, scope: str, current: _SourceSelection, ancestors: Mapping[str, set[str]],
    *, observation: _SourceObservation | None = None,
) -> tuple[list[Node], dict[str, set[str]], dict[tuple[str, str | None], list[Node]]]:
    """Select current recorded owners and compatible unowned evidence."""

    members = {member.id: member for member in current.live}
    if not members:
        return [], {}, {}
    candidates = store.list_nodes(
        level="concept", scope=scope, source_ids=ancestors, limit=_CLUSTER_OWNER_LIMIT,
    )
    reader = observation or store
    if _can_prime(reader):
        reader.prime_connections(
            (node.id for node in candidates
             if node.source_traces and node.scope == scope and node.materializer == "cluster"
             and not node.decayed and not node.corrections),
            by="target", relation_type="supersedes",
        )
    owners = [
        node for node in candidates
        if node.source_traces and _active_cluster_owner(reader, node, scope)
    ]
    assigned, unowned = _partition_sources(owners, current.live, ancestors)

    if len(assigned) == 1:
        owner = next(owner for owner in owners if owner.id in assigned)
        compatible = {source for source in unowned if _cluster_group(members[source]) == _cluster_group(owner)}
        assigned[owner.id].update(compatible)
        unowned.difference_update(compatible)

    groups: dict[tuple[str, str | None], list[Node]] = {}
    for source in sorted(unowned):
        member = members[source]
        groups.setdefault(_cluster_group(member), []).append(member)
    return owners, assigned, groups


def _store_revision(store: MemoryStore) -> tuple[int, int]:
    """Snapshot token invalidated by any local or cross-connection write."""
    data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
    return store.connection.total_changes, data_version


@dataclass(slots=True)
class _ConsolidationPassState:
    """Pass-local caches invalidated immediately by any external write."""

    preparation: _DerivationPreparation = field(default_factory=lambda: _DerivationPreparation({}, {}))
    observation: _SourceObservation | None = None
    observation_rev: tuple[int, int] | None = None
    expected_rev: tuple[int, int] | None = None
    # owner_id -> (verified_sources, strategy, missing_rep_trace_id)
    verified_owners: dict[str, tuple[frozenset[str], str, str | None]] = field(default_factory=dict)

    def sync_revision(self, rev: tuple[int, int]) -> None:
        """Invalidate all pass caches if any write outside this pass occurred."""
        if self.expected_rev != rev:
            self.observation = None
            self.observation_rev = None
            self.verified_owners.clear()
            self.expected_rev = rev

    def get_observation(
        self, store: MemoryStore, seed_ids: Iterable[str] = (),
    ) -> tuple[_SourceObservation, tuple[int, int]]:
        rev = _store_revision(store)
        self.sync_revision(rev)
        if self.observation is None or self.observation_rev != rev:
            self.observation = _SourceObservation(store, seed_ids)
            self.observation_rev = rev
        elif seed_ids:
            self.observation.get_nodes(seed_ids)
        return self.observation, rev

    def is_owner_verified(
        self,
        owner_id: str,
        rev: tuple[int, int],
        inputs: Iterable[str],
        strategy: str,
        cluster_embeddings: Mapping[str, list[float]],
    ) -> bool:
        if self.expected_rev != rev:
            return False
        entry = self.verified_owners.get(owner_id)
        if entry is None:
            return False
        verified_sources, verified_strategy, missing_rep_trace_id = entry
        if verified_strategy != strategy:
            return False
        if missing_rep_trace_id is not None and missing_rep_trace_id in cluster_embeddings:
            return False
        return set(inputs) <= verified_sources

    def acknowledge_own_write(
        self,
        after_rev: tuple[int, int],
        updated_nodes: Sequence[Node] = (),
    ) -> None:
        """Advance expected revision for writes made by this pass under the guard."""
        if self.observation is not None:
            for node in updated_nodes:
                self.observation.updated(node)
            self.observation_rev = after_rev
        if updated_nodes and self.verified_owners:
            changed_ids = {node.id for node in updated_nodes}
            stale = [
                oid for oid, (sources, _, _) in self.verified_owners.items()
                if sources & changed_ids
            ]
            for oid in stale:
                del self.verified_owners[oid]
        self.expected_rev = after_rev

    def record_verified_owner(
        self,
        owner_id: str,
        sources: Iterable[str],
        strategy: str,
        missing_rep_trace_id: str | None,
    ) -> None:
        self.verified_owners[owner_id] = (frozenset(sources), strategy, missing_rep_trace_id)


def _cluster_owner_inputs(
    store: MemoryStore, cluster: _TraceCluster, owner: Node, other_id: str | None,
    *, observation: _SourceObservation | None = None,
    cluster_sources: tuple[_SourceSelection, dict[str, set[str]]] | None = None,
) -> set[str]:
    reader = observation or _SourceObservation(store, (member.id for member in cluster.traces))
    current, ancestors = (
        cluster_sources
        if cluster_sources is not None
        else _cluster_sources(store, cluster, observation=reader)
    )
    # Two current owners establish ambiguity. Only this owner's recorded
    # overlap can join it. Both must fit in the ordinary search prefix.
    if other_id is not None:
        other = reader.get_node(other_id)
        if (other is not None and _active_cluster_owner(reader, other, owner.scope)
                and any(source in ancestors for source in other.source_traces)
                and not store.active_concepts_exceed(owner.scope, _CLUSTER_OWNER_LIMIT)):
            return {member for source in owner.source_traces for member in ancestors.get(source, ())}
    _, assigned, _ = _cluster_admission(store, cluster.scope, current, ancestors, observation=reader)
    return assigned.get(owner.id, set())


def _materialize_cluster(
    store: MemoryStore, cluster: _TraceCluster, *, min_cluster_size: int,
    step: Callable[[], AbstractContextManager[Any]] = nullcontext,
    pass_state: _ConsolidationPassState | None = None,
) -> list[tuple[Node, bool]]:
    """Continue recorded owners and materialize only the unowned remainder.

    Clustering admits related new evidence. Recorded inputs decide which node
    owns it: overlapping owners retain their separate derivations, and a new
    member is never broadcast across them. Neither a lexical label nor a lossy
    digest identifies the sources of another derivation. Admission is planned
    from one guarded observation. Each independent owner then commits its full
    current union, digest and edges together, releasing the guard between
    owners. A failed pass can resume without exposing a partial owner.
    """

    preparation = pass_state.preparation if pass_state is not None else _DerivationPreparation({}, {})
    source_inputs = preparation.source_inputs
    cluster_trace_ids = {member.id for member in cluster.traces}
    cached_rev: tuple[int, int] | None = None
    cached_obs: _SourceObservation | None = None
    cached_assigned: dict[str, set[str]] = {}
    cluster_sources_cache: tuple[tuple[int, int], _SourceSelection, dict[str, set[str]]] | None = None
    pending: list[tuple[str, str | None]] = []
    while True:
        try:
            with step():
                nested = store.connection.in_transaction
                with store.transaction():
                    if pass_state is not None:
                        observation, admission_rev = pass_state.get_observation(
                            store, (member.id for member in cluster.traces),
                        )
                    else:
                        observation = _SourceObservation(store, (member.id for member in cluster.traces))
                        admission_rev = _store_revision(store)
                    fresh, ancestors = _cluster_sources(store, cluster, observation=observation)
                    owners, assigned, groups = _cluster_admission(
                        store, cluster.scope, fresh, ancestors, observation=observation,
                    )
                    if _can_prime(observation):
                        for owner in owners:
                            observation.nodes[owner.id] = owner
                    all_updates = [owner.id for owner in owners if owner.id in assigned]
                    # New owners and their admission share the same observation. No other
                    # materializer can claim these sources between selection and creation.
                    created: list[tuple[Node, bool]] = []
                    required = {}
                    for (scope, _group), new_members in groups.items():
                        if len(new_members) < min_cluster_size and (
                            assigned or len(groups) > 1 or len(cluster.traces) < min_cluster_size
                        ):
                            continue
                        assessment = replace(fresh, live=new_members)
                        try:
                            created.append((_write_cluster_concept(
                                store, scope, assessment, strategy=cluster.strategy,
                                embeddings=cluster.embeddings_by_trace_id,
                                source_inputs=source_inputs,
                                prepared_digest=preparation.digests.get(_output_key("cluster", scope, new_members, None)),
                            ), True))
                        except _DerivedOutputRequired as needed:
                            required[needed.key] = needed
                    _raise_required_outputs(required)
                    post_admission_rev = _store_revision(store)
                    unchanged_since_admission = post_admission_rev == admission_rev
                    if pass_state is not None and not unchanged_since_admission:
                        pass_state.acknowledge_own_write(
                            post_admission_rev, [node for node, _ in created],
                        )
                    pending = [
                        (owner_id, all_updates[idx - 1] if len(all_updates) > 1 else None)
                        for idx, owner_id in enumerate(all_updates)
                        if not (
                            pass_state is not None
                            and pass_state.is_owner_verified(
                                owner_id, post_admission_rev, assigned[owner_id],
                                cluster.strategy, cluster.embeddings_by_trace_id,
                            )
                        )
                    ]
                    if unchanged_since_admission:
                        cached_rev = post_admission_rev
                        cached_obs = observation
                        cached_assigned = assigned
                        cluster_sources_cache = (post_admission_rev, fresh, ancestors)
                    else:
                        cached_rev = None
                        cached_obs = None
                        cached_assigned = {}
                        cluster_sources_cache = None
            break
        except _DerivedOutputRequired as needed:
            if nested:
                raise
            needed.prepare(store, preparation)

    result: list[tuple[Node, bool]] = []
    for owner_id, other_id in pending:
        while True:
            try:
                with step():
                    nested = store.connection.in_transaction
                    with store.transaction():
                        rev = _store_revision(store)
                        if pass_state is not None:
                            pass_state.sync_revision(rev)
                        if (
                            cached_rev is not None
                            and rev == cached_rev
                            and pass_state is not None
                            and pass_state.is_owner_verified(
                                owner_id, rev, cached_assigned.get(owner_id, ()),
                                cluster.strategy, cluster.embeddings_by_trace_id,
                            )
                        ):
                            break
                        if pass_state is not None:
                            observation, _ = pass_state.get_observation(store)
                        elif cached_obs is not None and rev == cached_rev:
                            observation = cached_obs
                        else:
                            observation = _SourceObservation(store, ())
                        owner = observation.get_node(owner_id)
                        if owner is None or not _active_cluster_owner(observation, owner, cluster.scope):
                            break
                        if cached_rev is not None and rev == cached_rev:
                            inputs = cached_assigned.get(owner_id, set())
                        else:
                            if cluster_sources_cache is not None and cluster_sources_cache[0] == rev:
                                cs = (cluster_sources_cache[1], cluster_sources_cache[2])
                            else:
                                cs = _cluster_sources(store, cluster, observation=observation)
                                cluster_sources_cache = (rev, cs[0], cs[1])
                            inputs = _cluster_owner_inputs(
                                store, cluster, owner, other_id,
                                observation=observation, cluster_sources=cs,
                            )
                        if (
                            pass_state is not None
                            and pass_state.is_owner_verified(
                                owner_id, rev, inputs, cluster.strategy,
                                cluster.embeddings_by_trace_id,
                            )
                        ):
                            break
                        assessment = _current_derivation(
                            store, owner,
                            additional=observation.get_nodes(sorted(inputs)).values(),
                            observation=observation,
                        )
                        if not assessment.live:
                            store.soft_delete_node(owner_id, "derivation: no current sources")
                            break
                        if not inputs:
                            break
                        concept = _write_cluster_concept(
                            store, owner.scope, assessment, existing=owner, strategy=cluster.strategy,
                            embeddings=cluster.embeddings_by_trace_id,
                            source_inputs=source_inputs,
                            prepared_digest=preparation.digests.get(owner_id),
                        )
                        after_rev = _store_revision(store)
                        if after_rev != rev:
                            updated_nodes = (concept,) if concept is not owner else ()
                            if pass_state is not None:
                                pass_state.acknowledge_own_write(after_rev, updated_nodes)
                            if cached_rev == rev and owner.id not in cluster_trace_ids:
                                cached_rev = after_rev
                                if cluster_sources_cache is not None and cluster_sources_cache[0] == rev:
                                    cluster_sources_cache = (
                                        after_rev, cluster_sources_cache[1], cluster_sources_cache[2],
                                    )
                        if pass_state is not None:
                            missing_rep_id: str | None = None
                            if (
                                store._node_embedding_column_present()
                                and concept.provenance.get("embedding_space") is None
                            ):
                                best = max(
                                    assessment.live,
                                    key=lambda trace: (_trace_quality(trace), trace.id),
                                )
                                missing_rep_id = best.id
                            pass_state.record_verified_owner(
                                owner_id, concept.source_traces, cluster.strategy, missing_rep_id,
                            )
                        if concept is not owner:
                            result.append((concept, False))
                break
            except _DerivedOutputRequired as needed:
                if nested:
                    raise
                needed.prepare(store, preparation)
    return [*result, *created]


def _representative_matches(
    store: MemoryStore, existing: Node, representative: Sequence[float] | None,
) -> bool:
    if representative is None:
        return True
    if not store._node_embedding_column_present():
        # Without the legacy nodes.embedding column, _node_from_row discards
        # provenance["embedding_space"] because there is no stored node vector
        # to pair it with; chunk currency is checked separately.
        return True
    rep_vector = copy_vector(representative)
    if existing.embedding != rep_vector:
        return False
    probe: dict[str, Any] = {}
    _record_embedding_space(probe, rep_vector)
    return existing.provenance.get("embedding_space") == probe.get("embedding_space")


def _existing_cluster_digest_current(
    existing: Node, members: Sequence[Node], best_trace: Node,
) -> bool:
    """Fast guard avoiding full digest re-synthesis on unchanged append-only clusters."""
    if not existing.provenance.get("consolidated_at"):
        return False
    if any(member.level != "trace" for member in members):
        return False
    # Identical leads can come from different traces as access counts change.
    spans = existing.provenance.get("digest_spans")
    if spans and spans[0][1] != existing.source_traces.index(best_trace.id):
        return False
    existing_key = existing.provenance.get("cluster_key")
    if not isinstance(existing_key, str) or not existing_key:
        return False
    key_tokens = existing_key.split()
    if existing_key != " ".join(sorted(key_tokens)):
        return False
    best_tokens = _significant_tokens(best_trace.content)
    if best_tokens and not (best_tokens & set(key_tokens)):
        return False
    if len(existing.content) > DIGEST_MAX_CHARS or "\n• " in existing.content:
        return False
    if (
        existing.content == best_trace.content
        and len(best_trace.content) <= DIGEST_MAX_CHARS
        and all(member.content == best_trace.content for member in members)
    ):
        return True
    lead = _digest_lead(best_trace.content)
    if not lead:
        return False
    return existing.content == lead or existing.content.startswith(lead + PASSAGE_SEPARATOR)


def _write_cluster_concept(
    store: MemoryStore, scope: str, assessment: _SourceSelection,
    *, existing: Node | None = None, strategy: str,
    embeddings: Mapping[str, list[float]] | None = None,
    source_inputs: dict[str, _DigestSource] | None = None,
    prepared_digest: _PreparedDigest | None = None,
) -> Node:
    """Write one owner's digest, retrieval label, inputs and edges atomically."""

    members = assessment.live
    best_trace = max(members, key=lambda trace: (_trace_quality(trace), trace.id))
    representative = (embeddings or {}).get(best_trace.id) or _stored_vector(best_trace)
    source_traces = sorted({trace.id for trace in members})
    unique_agents = _unique_agent_count(members)
    confidence = _consensus_confidence(members, unique_agents)
    usefulness = sum(max(0.0, trace.usefulness_score) for trace in members) / len(members)
    stats = {
        "confidence": confidence,
        "unique_agents": unique_agents,
        "usefulness_score": usefulness,
    }

    metadata_unchanged = False
    if existing is not None:
        effective_confidence = min(confidence, 0.5) if unique_agents <= 1 else confidence
        metadata_unchanged = (
            existing.source_traces == source_traces
            and existing.provenance.get("cluster_size") == len(source_traces)
            and existing.provenance.get("strategy") == strategy
            and existing.provenance.get("source_coverage") == _source_coverage(existing, source_traces, "")
            and _source_selection_matches(existing, assessment)
            and existing.confidence == effective_confidence
            and existing.unique_agents == unique_agents
            and existing.usefulness_score == usefulness
            and _representative_matches(store, existing, representative)
            and (not representative or store.node_chunks_are_current(existing.id))
        )
        if metadata_unchanged and _existing_cluster_digest_current(existing, members, best_trace):
            with store.transaction():
                _update_edge_weights_from_co_access(store, existing, members)
            return existing

    prepared_digest = _derived_digest(
        store, "cluster", scope, members, best_trace, existing, representative, prepared_digest, source_inputs,
    )
    digest = prepared_digest.content
    cluster_key = prepared_digest.cluster_key
    if (
        existing is not None
        and metadata_unchanged
        and existing.content == digest
        and existing.provenance.get("cluster_key") == cluster_key
    ):
        with store.transaction():
            concept = prepared_digest.refresh_selections(store, existing, members)
            _update_edge_weights_from_co_access(store, concept, members)
        return concept

    consolidated_at = _utc_now()
    provenance = {
        **(existing.provenance if existing else {}),
        "source_traces": source_traces,
        "source_coverage": _source_coverage(existing, source_traces, consolidated_at),
        "cluster_key": cluster_key,
        "cluster_size": len(source_traces),
        "consolidated_at": consolidated_at,
        "strategy": strategy,
    }
    record_selections(provenance, scope, digest, members, source_traces, prepared_digest.selections)
    provenance["source_selection"] = assessment.provenance()
    with store.transaction():
        if existing is None:
            context = {"scope": scope, "agent": "memory_consolidate", "timestamp": _utc_now()}
            key = _procedure_key(members[0])
            if key is not None:
                context[key.group_field] = key.group_raw
            concept = store.create_node(
                level="concept", content=digest, context=context,
                representative_embedding=representative, stats=stats, provenance=provenance,
                prepared_chunks=prepared_digest.chunks,
            )
        else:
            concept = store.update_node(
                existing.id, content=digest, representative_embedding=representative,
                prepared_chunks=prepared_digest.chunks,
                stats=stats, provenance=provenance,
            )
        _update_edge_weights_from_co_access(store, concept, members)
    return concept


@dataclass(slots=True)
class _DigestSource:
    """Pure text signals; owner writes obtain metadata from current members."""

    id: str
    content: str
    tokens: set[str]
    passages: list[tuple[str, set[str], int]]


def _digest_sources(
    members: Sequence[Node], source_inputs: dict[str, _DigestSource] | None,
) -> list[_DigestSource]:
    inputs = source_inputs if source_inputs is not None else {}
    missing = [
        member for member in members
        if member.id not in inputs or inputs[member.id].content != member.content
    ]
    if missing:
        inputs.update((source.id, source) for source in _prepare_digest_sources(missing))
    return [inputs[member.id] for member in members]


def _prepare_digest(
    scope: str, members: Sequence[Node], best: Node, sources: Sequence[_DigestSource],
) -> _PreparedDigest:
    tokens: Counter[str] = Counter()
    for source in sources:
        tokens.update(source.tokens)
    selections: list[tuple[int, str, int]] = []
    return _PreparedDigest(
        sources=tuple((member.id, member.content) for member in members),
        best_id=best.id,
        selections=selections,
        content=_synthesize_digest(members, best=best, prepared_sources=sources, selections=selections),
        cluster_key=_cluster_key(_TraceCluster(scope, list(members), tokens)),
        scope=scope,
    )


def _prepare_digest_sources(sources: Sequence[Node]) -> list[_DigestSource]:
    """Extract whole-source and passage signals together for one materialization."""

    prepared = []
    for source in sources:
        tokens: set[str] = set()
        passages = []
        for start, end, _ in passage_spans(source.content):
            passage = source.content[start:end]
            passage_tokens: set[str] = set()
            for raw in _raw_tokens(passage):
                token = _significant_token(raw)
                if token is not None:
                    tokens.add(token)
                    passage_tokens.add(token)
            passages.append((passage, {token for token in passage_tokens if token}, start))
        # Keep the whole-source insertion order used by _significant_tokens:
        # Counter's equal-count ordering also determines the retrieval label.
        prepared.append(_DigestSource(source.id, source.content, {token for token in tokens if token}, passages))
    return prepared


def _synthesize_digest(
    sources: Sequence[Node],
    *,
    best: Node,
    max_chars: int = DIGEST_MAX_CHARS,
    prepared_sources: Sequence[_DigestSource] | None = None,
    selections: list[tuple[int, str, int]] | None = None,
) -> str:
    """Select complete source passages within a deterministic digest budget.

    Exact repeated passages share a slot. Token novelty ranks the remaining
    passages but never establishes identity; conditions and contrasting claims
    remain eligible even when their token sets or embeddings are identical.
    Selected passages retain their literal text, separated by blank paragraphs.
    Source identities and complete contents remain available through provenance.
    Persisted digests change only through source-based materialization; reading
    them cannot recover lost boundaries from ambiguous soft newlines.
    """

    if max_chars <= 0:
        return ""
    if len({source.content for source in sources}) <= 1 and len(best.content) <= max_chars:
        if selections is not None and best.content:
            selections.append((len(best.content), best.id, 0))
        return best.content

    prepared = prepared_sources if prepared_sources is not None else _prepare_digest_sources(sources)
    token_counts: Counter[str] = Counter()
    for source in prepared:
        token_counts.update(source.tokens)
    lead = _digest_lead(best.content, max_chars=max_chars)
    covered_significant = _significant_tokens(lead)
    covered_raw = set(_raw_tokens(lead))
    included_passages = {lead[start:end] for start, end, _ in passage_spans(lead)}
    ordered = sorted(
        prepared,
        key=lambda source: (
            source.id == best.id, -_token_centrality(source.tokens, token_counts), source.id,
        ),
    )

    lines = [lead] if lead else []
    length = len(lead)
    if selections is not None and lead:
        selections.append((length, best.id, len(best.content) - len(best.content.lstrip())))
    while True:
        added = False
        for source in ordered:
            separator_length = len(PASSAGE_SEPARATOR) if lines else 0
            remaining = max_chars - length - separator_length
            if remaining <= 0:
                break
            choice = _most_distinctive_passage(
                source.passages, covered_significant, covered_raw, included_passages,
                max_chars=remaining,
            )
            if choice is None:
                continue
            passage, offset = choice
            lines.append(passage)
            length += separator_length + len(passage)
            if selections is not None:
                selections.append((length, source.id, offset))
            covered_significant |= _significant_tokens(passage)
            covered_raw.update(_raw_tokens(passage))
            included_passages.add(passage)
            added = True
        if not added:
            break
    if lines:
        return PASSAGE_SEPARATOR.join(lines)
    notice = "Full source lookup required."
    return notice if len(notice) <= max_chars else ""


def _digest_lead(content: str, *, max_chars: int = DIGEST_MAX_CHARS) -> str:
    text = content.strip()
    lead_limit = min(DIGEST_LEAD_MAX_CHARS, max_chars)
    if len(text) <= lead_limit:
        return text
    spans = passage_spans(text)
    if not spans or spans[0][1] > max_chars:
        return ""
    end = spans[0][1]
    for _, next_end, _ in spans[1:]:
        if next_end > lead_limit:
            break
        end = next_end
    return text[:end]


def _most_distinctive_passage(
    passages: Sequence[tuple[str, set[str], int]],
    covered_significant: set[str],
    covered_raw: set[str],
    included_passages: set[str],
    *,
    max_chars: int,
) -> tuple[str, int] | None:
    best_passage: tuple[str, int] | None = None
    best_rank: tuple[int, int, int] | None = None
    for index, (passage, tokens, offset) in enumerate(passages):
        if passage in included_passages or len(passage) > max_chars:
            continue
        raw = set(_raw_tokens(passage))
        rank = (-len(tokens - covered_significant), -len(raw - covered_raw), index)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_passage = passage, offset
    return best_passage


def _token_centrality(tokens: set[str], token_counts: Counter[str]) -> float:
    if not tokens:
        return 0.0
    return sum(token_counts[token] for token in tokens) / len(tokens)


def _raw_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def _promotion_candidates(
    store: MemoryStore, *, step: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> Iterator[Node]:
    """Stream existing representatives once, releasing between bounded pages."""
    after = ("", "")
    through_rowid = None
    while True:
        with step():
            page, through_rowid = store.promotion_candidate_page(
                limit=_PROMOTION_READ_BATCH, after=after, through_rowid=through_rowid,
            )
        if not page:
            return
        after = (page[-1].scope, page[-1].id)
        yield from (node for node in page if _promotion_source(node))


def _score_promotion_bucket(
    seeds: Sequence[Node],
    seed_vecs: Sequence[Sequence[float]],
    cands: Sequence[tuple[int, Node]],
    cand_vecs: Sequence[Sequence[float]],
    hits: list[tuple[int, Node, Node, float]],
    *,
    skip_shared_spaces: Mapping[str, str | None] | None = None,
) -> None:
    """Append all cross-scope pairs clearing CROSS_SCOPE_PROMOTION_THRESHOLD."""
    if not seeds or not cands:
        return
    if _np is not None:
        s_dims = {len(v) for v in seed_vecs}
        c_dims = {len(v) for v in cand_vecs}
        if len(s_dims) == 1 and s_dims == c_dims and next(iter(s_dims)) > 0:
            sm = _np.asarray(seed_vecs, dtype=_np.float64)
            cm = _np.asarray(cand_vecs, dtype=_np.float64)
            s_norms = _np.sum(sm * sm, axis=1)
            c_norms = _np.sum(cm * cm, axis=1)
            dots = sm @ cm.T
            products = s_norms[:, None] * c_norms[None, :]
            sims = _np.zeros_like(dots)
            _np.divide(dots, _np.sqrt(products), out=sims, where=products > 0.0)
            rows, cols = _np.nonzero(sims >= CROSS_SCOPE_PROMOTION_THRESHOLD)
            for r, c_idx in zip(rows.tolist(), cols.tolist()):
                seed = seeds[r]
                cand_pos, candidate = cands[c_idx]
                if seed.scope == candidate.scope:
                    continue
                if skip_shared_spaces is not None:
                    space = skip_shared_spaces.get(seed.id)
                    if space and space == _embedding_space(candidate):
                        continue
                hits.append((cand_pos, seed, candidate, float(sims[r, c_idx])))
            return

    for seed, s_vec in zip(seeds, seed_vecs, strict=True):
        for (cand_pos, candidate), c_vec in zip(cands, cand_vecs, strict=True):
            if seed.scope == candidate.scope:
                continue
            if skip_shared_spaces is not None:
                space = skip_shared_spaces.get(seed.id)
                if space and space == _embedding_space(candidate):
                    continue
            similarity = cosine_similarity(s_vec, c_vec)
            if similarity >= CROSS_SCOPE_PROMOTION_THRESHOLD:
                hits.append((cand_pos, seed, candidate, similarity))


def _promotion_matches(
    store: MemoryStore, concepts: Sequence[Node],
    *, step: Callable[[], AbstractContextManager[Any]] = nullcontext,
    candidates: Iterable[Node] | None = None,
) -> dict[str, list[tuple[Node, float]]]:
    """Score detached candidates in bounded pages, keeping the best per scope."""
    selected: dict[str, dict[str, tuple[Node, float]]] = {node.id: {} for node in concepts}
    groups: dict[str | None, list[Node]] = {}
    seed_spaces: dict[str, str | None] = {}
    for concept in concepts:
        groups.setdefault(_cluster_group(concept)[1], []).append(concept)
        seed_spaces[concept.id] = _embedding_space(concept)
    model = LocalEmbeddingModel(model_name=store.config.embedding_model)
    stream = iter(_promotion_candidates(store, step=step) if candidates is None else candidates)
    while page := list(islice(stream, _PROMOTION_READ_BATCH)):
        cands_by_group: dict[str | None, list[tuple[int, Node]]] = {}
        for pos, candidate in enumerate(page):
            if _promotion_source(candidate):
                group_key = _cluster_group(candidate)[1]
                if group_key in groups:
                    cands_by_group.setdefault(group_key, []).append((pos, candidate))
        if not cands_by_group:
            continue

        # Reuse original representatives with a shared producer. Prepare the
        # remaining evidence together without retaining every candidate pair.
        repair: dict[str, Node] = {}
        for group_key, group_cands in cands_by_group.items():
            group_seeds = groups[group_key]
            for _, candidate in group_cands:
                cand_space = _embedding_space(candidate)
                for seed in group_seeds:
                    if seed.scope != candidate.scope:
                        space = seed_spaces[seed.id]
                        if not (space and space == cand_space):
                            repair[seed.id] = seed
                            repair[candidate.id] = candidate
        vectors = _trace_embeddings(store, list(repair.values()), model, step) if repair else {}

        for group_key, group_cands in cands_by_group.items():
            group_seeds = groups[group_key]
            hits: list[tuple[int, Node, Node, float]] = []

            seeds_by_space: dict[str, list[Node]] = {}
            for seed in group_seeds:
                space = seed_spaces[seed.id]
                if space and seed.embedding:
                    seeds_by_space.setdefault(space, []).append(seed)
            cands_by_space: dict[str, list[tuple[int, Node]]] = {}
            for pos, candidate in group_cands:
                space = _embedding_space(candidate)
                if space and space in seeds_by_space and candidate.embedding:
                    cands_by_space.setdefault(space, []).append((pos, candidate))
            for space, space_cands in cands_by_space.items():
                space_seeds = seeds_by_space[space]
                _score_promotion_bucket(
                    space_seeds,
                    [seed.embedding for seed in space_seeds],
                    space_cands,
                    [cand.embedding for _, cand in space_cands],
                    hits,
                )

            if vectors:
                rep_seeds = [seed for seed in group_seeds if seed.id in vectors]
                rep_cands = [(pos, cand) for pos, cand in group_cands if cand.id in vectors]
                if rep_seeds and rep_cands:
                    _score_promotion_bucket(
                        rep_seeds,
                        [vectors[seed.id] for seed in rep_seeds],
                        rep_cands,
                        [vectors[cand.id] for _, cand in rep_cands],
                        hits,
                        skip_shared_spaces=seed_spaces,
                    )

            hits.sort(key=lambda item: item[0])
            for _, seed, candidate, similarity in hits:
                best = selected[seed.id].get(candidate.scope)
                if best is None or (similarity, candidate.confidence, candidate.usefulness_score) > (
                    best[1], best[0].confidence, best[0].usefulness_score
                ):
                    selected[seed.id][candidate.scope] = candidate, similarity
    return {key: list(matches.values()) for key, matches in selected.items()}


def _promotion_source(node: Node | None) -> bool:
    return bool(node is not None and node.level == "concept"
                and node.scope.startswith("project:") and node.embedding
                and not node.decayed and not node.corrections)


def _cross_scope_promotion(
    store: MemoryStore, concept: Node, *, candidates: Sequence[Node] | None = None,
    matches: Sequence[tuple[Node, float]] | None = None,
    step: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> list[Node]:
    if matches is None:
        with step():
            concept = store.get_node(concept.id)
            if not _promotion_source(concept) or _is_superseded(store, concept.id):
                return []
            if candidates is not None:
                candidates = list(store.get_nodes(n.id for n in candidates).values())
        matches = _promotion_matches(store, [concept], candidates=candidates, step=step)[concept.id]
    scored = {node.id: (node, score) for node, score in matches}
    scored[concept.id] = (concept, 1.0)
    if len(scored) < 3:
        return []

    preparation = _DerivationPreparation({}, {})
    while True:
        try:
            with step():
                nested = store.connection.in_transaction
                with store.transaction():
                    observation = _SourceObservation(store, scored)
                    concept = observation.get_node(concept.id)
                    if not _promotion_source(concept) or _is_superseded(observation, concept.id):
                        return []
                    group = _cluster_group(concept)[1]
                    current = _current_sources(store, scored, observation=observation).live
                    members = {}
                    for source in current:
                        match = scored.get(source.id)
                        if match is None or not _promotion_source(source) or _is_superseded(observation, source.id):
                            continue
                        previous, _ = match
                        if (source.scope == previous.scope and _cluster_group(source)[1] == group
                                and source.content == previous.content and source.embedding == previous.embedding
                                and _embedding_space(source) == _embedding_space(previous)):
                            members[source.id] = source
                    if concept.id not in members or len(_source_scopes(members.values())) < 3:
                        return []
                    similarities = {key: scored[key][1] for key in members}
                    sources = list(members.values())
                    ancestors = _source_ancestors(store, sources, observation=observation)
                    owner_candidates = store.list_nodes(
                        level="concept", scope="global", source_ids=ancestors, limit=100_000,
                    )
                    if _can_prime(observation):
                        observation.prime_connections(
                            (node.id for node in owner_candidates
                             if node.materializer == "cross-scope-promotion" and not node.corrections),
                            by="target", relation_type="supersedes",
                        )
                    owners = [
                        node for node in owner_candidates
                        if node.materializer == "cross-scope-promotion"
                        and not node.corrections and not _is_superseded(observation, node.id)
                    ]
                    assigned, unowned = _partition_sources(owners, sources, ancestors)
                    if len(assigned) == 1:
                        owner = next(owner for owner in owners if owner.id in assigned)
                        if _cluster_group(owner)[1] == group:
                            assigned[owner.id].update(unowned)
                            unowned.clear()
                    result = []
                    required = {}
                    for owner in owners:
                        if owner.id not in assigned:
                            continue
                        current = _current_derivation(
                            store, owner,
                            additional=(members[source] for source in sorted(assigned[owner.id])),
                            observation=observation,
                        ).live
                        try:
                            updated = _write_global_promotion(
                                store, current, existing=owner, similarities=similarities,
                                source_inputs=preparation.source_inputs,
                                prepared_digest=preparation.digests.get(owner.id),
                                observation=observation,
                            )
                        except _DerivedOutputRequired as needed:
                            required[needed.key] = needed
                            continue
                        if updated != owner:
                            observation.updated(updated)
                            result.append(updated)
                    remaining = [members[source] for source in sorted(unowned)]
                    if len(_source_scopes(remaining)) >= 3:
                        try:
                            promoted = _write_global_promotion(
                                store, remaining, similarities=similarities, source_inputs=preparation.source_inputs,
                                prepared_digest=preparation.digests.get(
                                    _output_key("cross-scope-promotion", "global", remaining, None),
                                ),
                                observation=observation,
                            )
                            observation.updated(promoted)
                            result.append(promoted)
                        except _DerivedOutputRequired as needed:
                            required[needed.key] = needed
                    _raise_required_outputs(required)
                    return result
        except _DerivedOutputRequired as needed:
            if nested:
                raise
            needed.prepare(store, preparation)


def _write_global_promotion(
    store: MemoryStore,
    project_sources: list[Node],
    *,
    existing: Node | None = None,
    similarities: Mapping[str, float] | None = None,
    prepared_digest: _PreparedDigest | None = None,
    source_inputs: dict[str, _DigestSource] | None = None,
    observation: _SourceObservation | None = None,
) -> Node:
    """One writer for a promotion's content, current inputs and validity stats."""

    best_source = _highest_confidence_source(project_sources)
    prepared_digest = _derived_digest(
        store, "cross-scope-promotion", "global", project_sources, best_source,
        existing, best_source.embedding, prepared_digest, source_inputs, check_chunks=False,
    )
    digest = prepared_digest.content
    source_scopes = _source_scopes(project_sources)
    source_concepts = _source_concept_ids(project_sources)
    source_traces = _source_trace_ids(project_sources)
    promoted_at = _utc_now()
    provenance = dict(existing.provenance) if existing else {}
    provenance.update({
        "source_traces": source_traces,
        "source_coverage": _source_coverage(existing, source_traces, promoted_at),
        "promoted_from": source_scopes,
        "source_concepts": source_concepts,
        "strategy": "cross-scope-promotion",
    })
    provenance.setdefault("promoted_at", promoted_at)
    unique_agents = _promoted_unique_agents(store, project_sources, observation=observation)
    stats = {
        "confidence": _active_promotion_confidence(project_sources, unique_agents),
        "unique_agents": unique_agents,
        "usefulness_score": _promoted_usefulness(project_sources),
    }
    if existing is not None and existing.content == digest and all(
        existing.provenance.get(key) == provenance[key]
        for key in ("source_concepts", "promoted_from", "source_coverage")
    ) and existing.source_traces == provenance["source_traces"] and all(
        getattr(existing, key) == value for key, value in stats.items()
    ):
        return prepared_digest.refresh_selections(store, existing, project_sources)
    record_selections(provenance, "global", digest, project_sources, source_concepts, prepared_digest.selections)
    provenance.pop("active_promoted_from", None)
    provenance.pop("active_source_concepts", None)
    prepared_digest = _derived_digest(
        store, "cross-scope-promotion", "global", project_sources, best_source,
        existing, best_source.embedding, prepared_digest, source_inputs,
    )
    if similarities is not None and (
        existing is None or set(existing.materializer_sources) != set(source_concepts)
    ):
        events = list(provenance.get("promotion_events", []))
        events.append(_promotion_event(project_sources, similarities=similarities, promoted_at=promoted_at))
        provenance["promotion_events"] = events
        provenance["last_promoted_at"] = promoted_at
    with store.transaction():
        if existing is None:
            context = {"scope": "global", "agent": "memory_consolidate", "timestamp": promoted_at}
            key = _procedure_key(best_source)
            if key is not None:
                context[key.group_field] = key.group_raw
            global_concept = store.create_node(
                level="concept", content=digest,
                context=context,
                representative_embedding=_stored_vector(best_source), stats=stats, provenance=provenance,
                prepared_chunks=prepared_digest.chunks,
            )
        else:
            global_concept = store.update_node(
                existing.id, content=digest, representative_embedding=_stored_vector(best_source),
                prepared_chunks=prepared_digest.chunks,
                stats=stats, provenance=provenance,
            )
        _connect_project_concepts_to_global(
            store, project_sources, global_concept, similarities=similarities or {},
        )
    return global_concept


def _connect_project_concepts_to_global(
    store: MemoryStore,
    project_sources: Iterable[Node],
    global_concept: Node,
    *,
    similarities: Mapping[str, float],
) -> None:
    for source in project_sources:
        store.create_connection(
            source.id,
            global_concept.id,
            "related",
            merge=True,
            weight=max(0.1, similarities.get(source.id, CROSS_SCOPE_PROMOTION_THRESHOLD)),
            metadata={
                "basis": "cross_scope_promotion",
                "source_scope": source.scope,
                "target_scope": "global",
                "similarity": round(similarities.get(source.id, 0.0), 6),
            },
        )


def _highest_confidence_source(project_sources: Iterable[Node]) -> Node:
    return max(
        project_sources,
        key=lambda source: (
            source.confidence,
            source.unique_agents,
            source.usefulness_score,
            _node_quality(source),
            source.id,
        ),
    )


def _source_scopes(project_sources: Iterable[Node]) -> list[str]:
    return sorted({source.scope for source in project_sources})


def _source_concept_ids(project_sources: Iterable[Node]) -> list[str]:
    return sorted({source.id for source in project_sources})


def _source_trace_ids(project_sources: Iterable[Node]) -> list[str]:
    return sorted({trace_id for source in project_sources for trace_id in source.source_traces})


def _promotion_event(
    project_sources: Iterable[Node],
    *,
    similarities: Mapping[str, float],
    promoted_at: str,
) -> dict[str, Any]:
    sources = list(project_sources)
    return {
        "promoted_at": promoted_at,
        "source_scopes": _source_scopes(sources),
        "source_concepts": _source_concept_ids(sources),
        "similarities": {
            source.id: round(similarities.get(source.id, 0.0), 6) for source in sources
        },
    }


def _promoted_confidence(project_sources: Iterable[Node]) -> float:
    sources = list(project_sources)
    if not sources:
        return 0.0
    base = max(source.confidence for source in sources)
    scope_bonus = min(0.12, 0.02 * max(0, len(_source_scopes(sources)) - 1))
    return round(min(0.99, base + scope_bonus), 6)



def _promoted_unique_agents(
    store: MemoryStore, project_sources: Iterable[Node],
    *, observation: _SourceObservation | None = None,
) -> int:
    """Union current original authors through the recorded derivation graph.

    An unresolved identity retains the existing maximum declared support policy;
    neither aggregate counts nor missing inputs establish disjoint author sets.
    Materializer identities never contribute an original author.
    """

    sources = list(project_sources)
    reader = observation or _SourceObservation(store, (
        source for node in sources for source in _derivation_sources(store, node)
    ))
    resolved: dict[str, tuple[set[str], int]] = {}

    def evidence(node: Node) -> tuple[set[str], int]:
        if node.id in resolved:
            return resolved[node.id]
        # A cycle cannot establish identities, but does not prove no support.
        resolved[node.id] = (set(), max(1, node.unique_agents))
        inputs = _derivation_sources(reader, node)
        agents: set[str] = set()
        unknown = 0
        if inputs:
            current = _current_sources(store, inputs, observation=reader)
            if set(inputs) - {source.id for source in current.members}:
                unknown = 1
            for source in current.live:
                authors, declared = evidence(source)
                agents.update(authors)
                unknown = max(unknown, declared)
        elif not node.materializer and node.agent and node.agent != "memory_consolidate":
            agents.add(node.agent)
            if node.unique_agents > 1:
                unknown = node.unique_agents
        else:
            unknown = 1
        if unknown:
            unknown = max(unknown, node.unique_agents)
        resolved[node.id] = (agents, unknown)
        return agents, unknown

    agents: set[str] = set()
    declared = 1
    for source in sources:
        authors, unknown = evidence(source)
        agents.update(authors)
        declared = max(declared, unknown)
    return max(len(agents), declared)


def _promoted_usefulness(project_sources: Iterable[Node]) -> float:
    sources = list(project_sources)
    if not sources:
        return 0.0
    return round(sum(source.usefulness_score for source in sources) / len(sources), 6)


def _refresh_promoted_global_concepts(
    store: MemoryStore, *, step: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> list[Node]:
    with step():
        owners = []
        with store.stream_global_concept_provenance(limit=100_000) as provenances:
            for node_id, provenance in provenances:
                reference = Node(id=node_id, level="concept", content="", provenance=provenance)
                if reference.materializer == "cross-scope-promotion":
                    owners.append(node_id)
    preparation = _DerivationPreparation({}, {})
    result = []
    for selected in owners:
        while True:
            try:
                with step():
                    nested = store.connection.in_transaction
                    with store.transaction():
                        node = store.get_node(selected)
                        if (node is None or node.decayed or node.corrections
                                or node.scope != "global" or node.level != "concept"
                                or node.materializer != "cross-scope-promotion"
                                or _is_superseded(store, node.id)):
                            break
                        updated = _refresh_derived_node(
                            store, node, source_inputs=preparation.source_inputs,
                            preparation=preparation,
                        )
                result.append(updated)
                break
            except _DerivedOutputRequired as needed:
                if nested:
                    raise
                needed.prepare(store, preparation)
    return result


def _active_promotion_confidence(project_sources: Iterable[Node], unique_agents: int) -> float:
    sources = list(project_sources)
    if not sources:
        return 0.5
    if len(_source_scopes(sources)) < 3:
        confidence = round(max(source.confidence for source in sources), 6)
    else:
        confidence = _promoted_confidence(sources)
    # Compare the effective stored value so a capped promotion remains a no-op.
    return min(confidence, 0.5) if unique_agents <= 1 else confidence


def _cluster_similarity(
    tokens: set[str],
    embedding: list[float] | None,
    cluster: _TraceCluster,
) -> tuple[float, str]:
    embedding_score = 0.0
    representative_embedding = cluster.representative_embedding
    if embedding is not None and representative_embedding is not None:
        embedding_score = cosine_similarity(embedding, representative_embedding)

    jaccard_score = _jaccard(tokens, cluster.representative_tokens)
    if embedding_score >= jaccard_score:
        return embedding_score, "embedding-cosine"
    return jaccard_score, "token-jaccard"


def _accept_cluster_match(score: float, strategy: str) -> bool:
    if strategy == "embedding-cosine":
        return score >= EMBEDDING_SIMILARITY_THRESHOLD
    return score >= JACCARD_SIMILARITY_THRESHOLD


def _update_edge_weights_from_co_access(
    store: MemoryStore, concept: Node, traces: Iterable[Node]
) -> None:
    trace_list = list(traces)
    if not trace_list:
        return

    max_access = max((trace.access_count for trace in trace_list), default=0)
    edges = [
        (
            concept.id,
            trace.id,
            _source_edge_weight(trace, max_access),
            {"basis": "cluster", "co_access": trace.access_count},
        )
        for trace in trace_list
    ]

    co_accessed = sorted(
        (trace for trace in trace_list if trace.access_count > 0),
        key=lambda trace: (-trace.access_count, trace.id),
    )[:20]
    for index, left in enumerate(co_accessed):
        for right in co_accessed[index + 1 :]:
            source_id, target_id = sorted((left.id, right.id))
            edges.append((
                source_id,
                target_id,
                _pair_edge_weight(left, right, max_access),
                {"basis": "co_access", "left": left.access_count, "right": right.access_count},
            ))
    store.merge_related_edges(edges)


def _source_edge_weight(trace: Node, max_access: int) -> float:
    access = trace.access_count / max_access if max_access > 0 else 0.0
    usefulness = min(1.0, max(0.0, trace.usefulness_score))
    return CLUSTER_MEMBERSHIP_WEIGHT + 0.55 * access + 0.2 * usefulness + 0.05 * trace.confidence


def _pair_edge_weight(left: Node, right: Node, max_access: int) -> float:
    if max_access <= 0:
        return 0.0
    co_access = min(left.access_count, right.access_count) / max_access
    return 0.25 + 0.75 * co_access


def _consensus_confidence(traces: Iterable[Node], unique_agents: int) -> float:
    trace_list = list(traces)
    if not trace_list:
        return 0.0
    if unique_agents <= 1:
        return 0.5

    average_usefulness = sum(max(0.0, trace.usefulness_score) for trace in trace_list) / len(
        trace_list
    )
    average_confidence = sum(trace.confidence for trace in trace_list) / len(trace_list)
    agent_signal = min(0.2, 0.05 * (unique_agents - 1))
    support_signal = min(0.2, len(trace_list) / 500)
    confidence = 0.5 + agent_signal + support_signal + 0.15 * average_usefulness
    return round(min(0.95, max(confidence, average_confidence)), 6)


def _unique_agent_count(traces: Iterable[Node]) -> int:
    agents = {trace.agent for trace in traces if trace.agent}
    declared = max((trace.unique_agents for trace in traces), default=0)
    return max(len(agents), declared, 1)


def _trace_quality(trace: Node) -> float:
    return (max(0.0, trace.usefulness_score) + 0.1) * (
        log1p(trace.access_count) + 1.0
    ) * max(trace.confidence, 0.1)


def _node_quality(node: Node) -> float:
    return (max(0.0, node.usefulness_score) + 0.1) * (
        log1p(node.access_count) + 1.0
    ) * max(node.confidence, 0.1)


def _cluster_key(cluster: _TraceCluster) -> str:
    tokens = [
        token
        for token, _count in cluster.token_counts.most_common(12)
        if token in cluster.representative_tokens
    ]
    if not tokens:
        tokens = [token for token, _count in cluster.token_counts.most_common(8)]
    return " ".join(sorted(tokens))


def _significant_tokens(content: str) -> set[str]:
    tokens = set()
    for raw in _raw_tokens(content):
        token = _significant_token(raw)
        if token is not None:
            tokens.add(token)
    return {token for token in tokens if token}


def _significant_token(raw: str) -> str | None:
    token = raw.strip("_")
    if len(token) < 3 or token.isdigit() or token in _STOP_WORDS:
        return None
    return _normalize_token(token)


def _normalize_token(token: str) -> str:
    if not _is_latin_token(token):
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _is_latin_token(token: str) -> bool:
    return all(("a" <= char <= "z") or char.isdigit() or char == "_" for char in token)


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _correction_text(correction: str | Mapping[str, Any]) -> str:
    if isinstance(correction, str):
        return correction.strip()
    for key in ("content", "new", "correction"):
        value = correction.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
