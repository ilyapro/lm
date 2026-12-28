"""Provenance-derived typed-edge rules applied at write time.

Derives shared-commit/file, schema-source and content reference relations.
Text, context labels and chronology never establish causality or supersession;
these require explicit typed connections or memory_teach corrections.

Rule functions are pure: they take the new node plus explicitly passed
candidate rows and return :class:`DerivedEdge` specs, so the write path and
the corpus backfill CLI share one implementation with identical caps and
exclusions. :func:`derive_edges_for_new_trace` performs the bounded candidate
lookups (primary-key fetches for content ULIDs, an indexed commit-prefix
lookup and grouped citation lookups over the files-bearing subset) and persists
results through the shared storage writer: weight max-merge and metadata merge. Edges to decayed nodes are never created; both-rejected-alternative
pairs are skipped for the undirected rules.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from itertools import batched
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from living_memory.file_evidence import (
    FILE_OWNER_CONTEXT_KEYS,
    file_citations,
    file_key,
    file_owner_for_context,
)
from living_memory.models import Connection, ConnectionType, Node
from living_memory.relations import CONTENT_REFERENCE_WEIGHT, shared_files_weight
from living_memory.storage import (
    NodeEndpoint,
    _decode_projected_json_object,
    _json_exact_value_sql,
    _json_object_projection_sql,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from living_memory.storage import MemoryStore

# ULID node ids as they appear verbatim inside trace content (Crockford base32).
ULID_RE = re.compile(r"\b01[0-9A-HJKMNP-TV-Z]{24}\b")

MAX_COMMIT_GROUP = 10
MAX_FILE_FANOUT = 20
_FILE_CITATION_BATCH_SIZE = 32
COMMIT_PREFIX_LENGTH = 7

# Edge metadata kinds/bases emitted by the rules. retrieval._traversal keys
# its kind-specific factors on these and consolidation reuses the R5a
# annotation, so they live here as the single source of truth.
DERIVED_FROM_KIND = "derived_from"
CONTENT_REFERENCE_KIND = "content_reference"
SAME_COMMIT_BASIS = "same_commit"
SHARED_FILES_BASIS = "shared_files"

# R5a is metadata-only: existing schema→source-trace edges gain this
# annotation (no new rows); concept edges are excluded (typed-edge-rules.md
# §R5a: concept clusters scored 0/16 as derived-from).
DERIVED_FROM_ANNOTATION: dict[str, str] = {"kind": DERIVED_FROM_KIND, "rule": "R5a"}


@dataclass(frozen=True, slots=True)
class DerivedEdge:
    """One provenance-derived edge emission, before upsert."""

    source_id: str
    target_id: str
    type: ConnectionType
    weight: float
    metadata: dict[str, Any]
    rule: str


@dataclass(frozen=True, slots=True)
class _RuleCandidate:
    """Identity, decay and selected context facts consumed by the R4 rules."""

    id: str
    decayed: bool
    context: dict[str, Any]


_COMMIT_CONTEXT_KEYS: tuple[str, ...] = ("commit", "is_rejected_alternative")
_FILE_CANDIDATE_CONTEXT_KEYS: tuple[str, ...] = ("is_rejected_alternative",)
_COMMIT_PROJECTION_SQL = _json_object_projection_sql("context", _COMMIT_CONTEXT_KEYS)
_EXACT_COMMIT_SQL = _json_exact_value_sql("context", "commit")
_FILE_OWNER_NO_NUL_SQL = _json_object_projection_sql("n.context", FILE_OWNER_CONTEXT_KEYS, has_nul=False)
_FILE_OWNER_NUL_SQL = _json_object_projection_sql("n.context", FILE_OWNER_CONTEXT_KEYS, has_nul=True)
_FILE_REJECTED_PROJECTION_SQL = _json_object_projection_sql("candidate.context", _FILE_CANDIDATE_CONTEXT_KEYS)


def _candidate_from_row(row: sqlite3.Row | Mapping[str, Any]) -> _RuleCandidate:
    # Projected JSON preserves Python truthiness and commit normalization,
    # including false empty containers, the true string "false", and big ints.
    keys = row.keys()
    if "context_fields" in keys:
        context = _decode_projected_json_object(
            row["context_fields"], _COMMIT_CONTEXT_KEYS, strict=True,
        )
    else:
        context = {}
        for key in _COMMIT_CONTEXT_KEYS:
            if key in keys and row[key] is not None:
                context.update(
                    _decode_projected_json_object(row[key], (key,), strict=True)
                )
    return _RuleCandidate(str(row["id"]), bool(row["decayed"]), context)


# --- node predicates and extractors -------------------------------------------


def is_rejected_alternative(node: Node | _RuleCandidate) -> bool:
    return bool(node.context.get("is_rejected_alternative"))


def commit_prefix(node: Node | _RuleCandidate) -> str | None:
    """Normalized 7-char commit prefix, or None when too short/absent."""

    commit = str(node.context.get("commit") or "").strip().lower()
    if len(commit) < COMMIT_PREFIX_LENGTH:
        return None
    return commit[:COMMIT_PREFIX_LENGTH]


# --- pure rule functions -------------------------------------------------------


def rule_r6_content_reference(
    node: Node, candidates: Mapping[str, Node | NodeEndpoint]
) -> list[DerivedEdge]:
    """R6: content ULID reference ⇒ directed ``related``.

    Referrer → referee stored as source → target, independent of wording.
    """

    if node.decayed or node.level != "trace":
        return []
    edges: list[DerivedEdge] = []
    for ulid in dict.fromkeys(ULID_RE.findall(node.content or "")):
        if ulid == node.id:
            continue
        target = candidates.get(ulid)
        if target is None or target.decayed:
            continue
        edges.append(
            DerivedEdge(
                source_id=node.id,
                target_id=target.id,
                type="related",
                weight=CONTENT_REFERENCE_WEIGHT,
                metadata={"rule": "R6", "kind": CONTENT_REFERENCE_KIND},
                rule="R6",
            )
        )
    return edges


def rule_r4a_same_commit(
    node: Node,
    others: Sequence[Node | _RuleCandidate],
    *,
    max_group: int = MAX_COMMIT_GROUP,
) -> list[DerivedEdge]:
    """R4a: same 7-char commit prefix ⇒ undirected ``related``.

    ``others`` are the other active nodes sharing the prefix; groups larger
    than ``max_group`` (including ``node``) emit nothing, both-RA pairs are
    skipped, and pairs are stored in sorted-id canonical direction.
    """

    if node.decayed:
        return []
    prefix = commit_prefix(node)
    if prefix is None:
        return []
    members: list[Node | _RuleCandidate] = []
    seen_ids: set[str] = set()
    for other in others:
        if other.id == node.id or other.id in seen_ids:
            continue
        seen_ids.add(other.id)
        if not other.decayed and commit_prefix(other) == prefix:
            members.append(other)
    if not members or len(members) + 1 > max_group:
        return []
    node_is_ra = is_rejected_alternative(node)
    edges: list[DerivedEdge] = []
    for other in members:
        if node_is_ra and is_rejected_alternative(other):
            continue
        source_id, target_id = sorted((node.id, other.id))
        edges.append(
            DerivedEdge(
                source_id=source_id,
                target_id=target_id,
                type="related",
                weight=CONTENT_REFERENCE_WEIGHT,
                metadata={
                    "rule": "R4a",
                    "basis": SAME_COMMIT_BASIS,
                    "commit": prefix,
                },
                rule="R4a",
            )
        )
    return edges


def rule_r4b_shared_files(
    node: Node,
    citing_by_file: Mapping[str, Sequence[Node | _RuleCandidate]],
    *,
    max_fanout: int = MAX_FILE_FANOUT,
) -> list[DerivedEdge]:
    """R4b: shared ``context.files`` entry ⇒ undirected ``related``.

    ``citing_by_file`` maps each source-qualified file identity to every citing
    occurrence row (one entry per occurrence, the new node's own occurrences
    included — the fanout cap counts occurrences exactly like the miner).
    Files cited more than ``max_fanout`` times are topic-dilute and skipped
    entirely. Weight grows with the number of shared files:
    ``min(0.95, 0.5 + 0.15 × n_shared)``.
    """

    if node.decayed:
        return []
    shared_by_other: dict[str, list[str]] = {}
    node_is_ra = is_rejected_alternative(node)
    for key, fname in dict(file_citations(node.scope, node.context)).items():
        rows = citing_by_file.get(key) or ()
        if not 2 <= len(rows) <= max_fanout:
            continue
        seen_ids: set[str] = set()
        for other in rows:
            if other.id == node.id or other.id in seen_ids:
                continue
            seen_ids.add(other.id)
            if other.decayed:
                continue
            if node_is_ra and is_rejected_alternative(other):
                continue
            shared_by_other.setdefault(other.id, []).append(fname)

    edges: list[DerivedEdge] = []
    for other_id in sorted(shared_by_other):
        shared = shared_by_other[other_id]
        source_id, target_id = sorted((node.id, other_id))
        edges.append(
            DerivedEdge(
                source_id=source_id,
                target_id=target_id,
                type="related",
                weight=shared_files_weight(shared),
                metadata={
                    "rule": "R4b",
                    "basis": SHARED_FILES_BASIS,
                    "files": list(shared),
                },
                rule="R4b",
            )
        )
    return edges


def rule_r5a_derived_from_annotations(
    schema: Node, connections: Iterable[Connection]
) -> list[Connection]:
    """R5a: select existing schema→source-trace edges to annotate.

    Metadata-only — callers merge :data:`DERIVED_FROM_ANNOTATION` into the
    returned connections' metadata; no new rows are ever created. Concepts
    are excluded by requiring ``schema.level == "schema"``; already-annotated
    edges are filtered out so re-runs are no-ops.
    """

    if schema.decayed or schema.level != "schema":
        return []
    sources = set(schema.source_traces)
    eligible: list[Connection] = []
    for connection in connections:
        if (
            connection.source_id != schema.id
            or connection.type != "related"
            or connection.target_id not in sources
        ):
            continue
        if all(
            connection.metadata.get(key) == value
            for key, value in DERIVED_FROM_ANNOTATION.items()
        ):
            continue
        eligible.append(connection)
    return eligible


# --- persistence ---------------------------------------------------------------


def upsert_derived_edge(store: "MemoryStore", edge: DerivedEdge) -> Connection:
    """Apply this rule's contribution through the graph writer."""

    return store.create_connection(
        edge.source_id,
        edge.target_id,
        edge.type,
        weight=edge.weight,
        metadata=edge.metadata,
        merge=True,
    )


# --- orchestrator: bounded candidate lookups + rules --------------------------


def derive_edges_for_new_trace(store: "MemoryStore", node: Node) -> list[Connection]:
    """Run every write-path go-rule for one newly written trace.

    All lookups are bounded: primary-key fetches for content ULIDs, an
    expression-indexed commit-prefix probe capped at the group limit,
    grouped citation probes capped per file at the fanout limit over the partial
    files-present index.
    """

    if node is None or node.decayed or node.level != "trace":
        return []

    edges: list[DerivedEdge] = []

    ulids = [ulid for ulid in dict.fromkeys(ULID_RE.findall(node.content or "")) if ulid != node.id]
    if ulids:
        candidates = store.get_node_endpoints(ulids)
        edges.extend(rule_r6_content_reference(node, candidates))

    prefix = commit_prefix(node)
    if prefix is not None:
        others = _commit_group_candidates(store, node, prefix)
        if others:
            edges.extend(rule_r4a_same_commit(node, others))

    files = dict(file_citations(node.scope, node.context))
    if files:
        citing = _file_citation_candidates(store, files)
        edges.extend(rule_r4b_shared_files(node, citing))

    written: list[Connection] = []
    for batch in batched(edges, 32):
        failure = None
        with store.transaction(immediate=True):
            endpoints = store.get_node_endpoints(
                node_id for edge in batch for node_id in (edge.source_id, edge.target_id)
            )
            try:
                for edge in batch:
                    source, target = endpoints[edge.source_id], endpoints[edge.target_id]
                    if not source.decayed and not target.decayed:
                        written.append(upsert_derived_edge(store, edge))
            except Exception as exc:
                # The graph writer rolls back the failed edge's savepoint.
                # Commit the completed prefix before reporting the optional failure.
                failure = exc
        if failure is not None:
            raise failure
    return written


def _commit_group_candidates(
    store: "MemoryStore", node: Node, prefix: str
) -> list[_RuleCandidate]:
    """Other active nodes sharing the commit prefix, capped at the group limit.

    The ordinary branch matches ``idx_nodes_commit_prefix`` verbatim for rows
    without JSON ``\\u0000`` escapes; the disjoint second branch scans
    ``idx_nodes_context_nul`` with exact key lookup before ``LIMIT``. Fetching
    ``MAX_COMMIT_GROUP`` others is enough to detect an oversized group (node
    itself included makes it ``MAX_COMMIT_GROUP + 1``), which the rule rejects.
    """

    rows = store.connection.execute(
        f"""
        SELECT id, decayed, {_COMMIT_PROJECTION_SQL} AS context_fields
        FROM nodes
        WHERE substr(lower(trim(json_extract(context, '$.commit'))), 1, 7) = ?
          AND json_extract(context, '$.commit') IS NOT NULL
          AND decayed = 0
          AND id != ?
          AND instr(context, '\\u0000') = 0
        UNION ALL
        SELECT id, decayed, {_COMMIT_PROJECTION_SQL} AS context_fields
        FROM nodes
        WHERE instr(context, '\\u0000') > 0
          AND decayed = 0
          AND id != ?
          AND ({_EXACT_COMMIT_SQL}) IS NOT NULL
          AND substr(lower(trim({_EXACT_COMMIT_SQL})), 1, 7) = ?
        LIMIT ?
        """,
        (prefix, node.id, node.id, prefix, MAX_COMMIT_GROUP),
    ).fetchall()
    return [_candidate_from_row(row) for row in rows]


def _file_citation_candidates(
    store: "MemoryStore", files: Iterable[str]
) -> dict[str, list[_RuleCandidate]]:
    """Cap postings per source-qualified file, including repeated occurrences."""
    citing: dict[str, list[_RuleCandidate]] = {key: [] for key in files}
    keys = list(citing)
    for start in range(0, len(keys), _FILE_CITATION_BATCH_SIZE):
        batch = keys[start:start + _FILE_CITATION_BATCH_SIZE]
        remaining = dict.fromkeys(batch, MAX_FILE_FANOUT + 1)

        tails = {key.rpartition("\0")[-1].rpartition("/")[-1] for key in batch}

        @lru_cache(maxsize=128)
        def owner(scope, fields):
            context = _decode_projected_json_object(
                fields, FILE_OWNER_CONTEXT_KEYS, strict=True,
            )
            return file_owner_for_context(scope, context)

        def admit(name, scope, fields):
            if name.rpartition("/")[-1] not in tails:
                return False
            key = file_key(owner(scope, fields), name)
            if remaining.get(key, 0):
                remaining[key] -= 1
                return True
            return False

        store.connection.create_function("_lm_file_citation_admit", 3, admit)
        try:
            # Stream one owner projection per node before expanding its files.
            # LIMIT -1 prevents flattening the subquery into the join.
            rows = store.connection.execute(
                f"""
                SELECT candidate.id, candidate.decayed, entry.value, candidate.scope,
                       candidate.owner_fields,
                       {_FILE_REJECTED_PROJECTION_SQL} AS is_rejected_alternative
                FROM (
                    SELECT n.id, n.decayed, n.scope, n.context,
                           {_FILE_OWNER_NO_NUL_SQL} AS owner_fields,
                           json_extract(n.context, '$.files') AS files
                    FROM nodes AS n
                    WHERE json_extract(n.context, '$.files') IS NOT NULL
                      AND n.decayed = 0
                      AND instr(n.context, '\\u0000') = 0
                      AND json_type(n.context, '$.files') = 'array'
                    UNION ALL
                    SELECT n.id, n.decayed, n.scope, n.context,
                           {_FILE_OWNER_NUL_SQL},
                           (SELECT CASE WHEN f.type = 'array' THEN f.value END
                            FROM json_each(n.context) AS f
                            WHERE f.key = 'files' LIMIT 1)
                    FROM nodes AS n
                    WHERE instr(n.context, '\\u0000') > 0
                      AND n.decayed = 0
                      AND json_type(n.context) = 'object'
                    LIMIT -1
                ) AS candidate CROSS JOIN json_each(candidate.files) AS entry
                WHERE entry.type = 'text'
                  AND _lm_file_citation_admit(entry.value, candidate.scope, candidate.owner_fields)
                LIMIT ?
                """,
                (len(batch) * (MAX_FILE_FANOUT + 1),),
            )
            try:
                for row in rows:
                    key = file_key(owner(row["scope"], row["owner_fields"]), row["value"])
                    citing[key].append(_candidate_from_row(row))
            finally:
                rows.close()
        finally:
            store.connection.create_function("_lm_file_citation_admit", 3, None)
    return citing
