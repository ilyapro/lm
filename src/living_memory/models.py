"""Data models shared by storage, retrieval, and server layers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
import re
import json

NodeLevel = Literal["trace", "concept", "schema"]
ConnectionType = Literal["related", "caused", "contradicts", "supersedes", "requires"]

NODE_LEVELS: tuple[str, ...] = ("trace", "concept", "schema")
CONNECTION_TYPES: tuple[str, ...] = (
    "related",
    "caused",
    "contradicts",
    "supersedes",
    "requires",
)
REJECTED_ALTERNATIVE_KIND = "rejected_alternative"


def content_identity(node: Node) -> tuple[Any, ...] | None:
    """Exact content within its scope and recorded source identity.

    Materialized knowledge needs known inputs and group. For ordinary nodes,
    source context and provenance stay part of identity; timestamps and recall
    bookkeeping do not make a repeated write a new source. Level is a separate
    storage lifecycle boundary; delivery may share identical ordinary content.
    """
    if node.materializer is not None:
        source = node.derivation_identity
        return (node.scope, node.content, source) if source is not None else None
    context = {key: value for key, value in node.context.items() if key != "timestamp"}
    # Scope is represented by node.scope, including on in-memory callers.
    context.pop("scope", None)
    session_id = context.get("session_id")
    if isinstance(session_id, str) and session_id.strip():
        context.pop("transport_session_id", None)
    provenance = {key: value for key, value in node.provenance.items()
                  if key not in ("prior_recalls", "source_traces", "corrections")}
    source = json.dumps(
        [context, provenance, sorted(node.source_traces), node.corrections],
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return node.scope, node.content, source, node.decision_inputs


def duplicate_bearers(
    nodes: Iterable[Any],
    *,
    resolve: Callable[[Sequence[Any]], Sequence[Node]] | None = None,
) -> Iterator[str | None]:
    """Yield the first prior bearer only for exact scope/content/source twins.

    Compare source identities only when a second node with the same non-empty
    scope and content is actually consumed. Empty content and unknown
    derivations never share a bearer. Identity evaluation follows consumption
    order, so callers can stop at their selected cut without loading or
    serializing unused sources.
    """
    first_by_key: dict[tuple[str, str], Any] = {}
    bearers: dict[tuple[str, str], dict[tuple[Any, ...], str]] = {}
    for node in nodes:
        if not node.content:
            yield None
            continue
        key = (node.scope, node.content)
        first = first_by_key.get(key)
        if first is None:
            first_by_key[key] = node
            yield None
            continue
        group_bearers = bearers.get(key)
        if group_bearers is None:
            group_bearers = {}
            bearers[key] = group_bearers
            if resolve is not None:
                first, node = resolve((first, node))
            first_identity = content_identity(first)
            if first_identity is not None:
                group_bearers[first_identity] = first.id
        elif resolve is not None:
            (node,) = resolve((node,))
        identity = content_identity(node)
        bearer = group_bearers.get(identity) if identity is not None else None
        if identity is not None and bearer is None:
            group_bearers[identity] = node.id
        yield bearer


_DERIVATION_GROUP_RE = re.compile(r"[\s_/-]+")


def node_materializer(level: str, provenance: Mapping[str, Any]) -> str | None:
    """The recorded writer, distinct from incidental recall citations."""

    if level not in ("concept", "schema"):
        return None
    strategy = provenance.get("strategy")
    if strategy in ("procedural", "cross-scope-promotion"):
        return strategy
    if level == "concept" and (
        strategy in ("token-jaccard", "embedding-cosine")
        or (strategy is None and "cluster_key" in provenance)
    ):
        return "cluster"
    return None


def node_materializer_sources(
    level: str, provenance: Mapping[str, Any], source_traces: list[str],
) -> list[str]:
    materializer = node_materializer(level, provenance)
    if materializer == "cross-scope-promotion":
        return string_list(provenance.get("source_concepts"))
    return source_traces if materializer else []


def node_derivation_identity(
    level: str,
    provenance: Mapping[str, Any],
    context: Mapping[str, Any],
    source_traces: list[str],
) -> tuple[str, str, frozenset[str]] | None:
    """Recorded writer, group and inputs; content and labels are not keys."""

    materializer = node_materializer(level, provenance)
    if materializer is None:
        return None
    sources = (
        string_list(provenance.get("source_concepts"))
        if materializer == "cross-scope-promotion"
        else source_traces
    )
    if not sources:
        return None
    raw = (
        context.get("procedure_key") or provenance.get("procedure_key")
        or context.get("task_pattern") or context.get("procedure_id") or ""
    )
    group = _DERIVATION_GROUP_RE.sub(" ", str(raw)).strip().lower()
    return materializer, group, frozenset(sources)


@dataclass(slots=True)
class Node:
    """Uniform memory node used for traces, concepts, and schemas."""

    id: str
    level: NodeLevel
    content: str
    context: dict[str, Any] = field(default_factory=dict)
    # Legacy whole-node similarity: materializers can retain a source representative.
    # Content search reads independently encoded node_chunk_embeddings.
    embedding: list[float] | None = None
    scope: str = "global"
    agent: str | None = None
    task: str | None = None
    timestamp: str = ""
    decayed: bool = False
    decay_reason: str | None = None
    access_count: int = 0
    last_accessed: str | None = None
    usefulness_score: float = 0.0
    confidence: float = 0.5
    unique_agents: int = 1
    temporal_hint: str | None = None
    source_traces: list[str] = field(default_factory=list)
    corrections: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    # Only populated for comparison. Decision evidence stays on its own edges.
    decision_inputs: tuple[Any, ...] = ()

    @property
    def materializer(self) -> str | None:
        """The recorded writer, distinct from incidental recall citations."""

        return node_materializer(self.level, self.provenance)

    @property
    def materializer_sources(self) -> list[str]:
        return node_materializer_sources(self.level, self.provenance, self.source_traces)

    @property
    def derivation_identity(self) -> tuple[str, str, frozenset[str]] | None:
        """Recorded writer, group and inputs; content and labels are not keys."""

        return node_derivation_identity(
            self.level, self.provenance, self.context, self.source_traces,
        )

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
            "usefulness_score": self.usefulness_score,
            "confidence": self.confidence,
            "unique_agents": self.unique_agents,
            "temporal_hint": self.temporal_hint,
        }

    def to_dict(self) -> dict[str, Any]:
        provenance = dict(self.provenance)
        provenance["source_traces"] = list(self.source_traces)
        provenance["corrections"] = list(self.corrections)
        return {
            "id": self.id,
            "level": self.level,
            "content": self.content,
            "embedding": self.embedding,
            "context": dict(self.context),
            "stats": self.stats,
            "provenance": provenance,
            "decayed": self.decayed,
            "decay_reason": self.decay_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class SourcePassage:
    """Character address in one exact content version, without a text copy."""

    content_fingerprint: str
    char_start: int
    char_end: int


@dataclass(slots=True)
class NodeChunkEmbedding:
    """One embedding window of a node, stored as a float32 little-endian BLOB.

    A node owns zero or more of these, ordered by ``chunk_index`` starting at 0
    with no gaps. ``dimensions`` is recorded per row and is the only authority
    on the vector's shape — never infer it from ``len(blob) // 4`` and never
    assume 384. ``content_fingerprint`` is the parent's
    ``nodes.content_fingerprint`` as it stood when the chunk was embedded, so a
    reader can tell a current chunk from one left behind by an edit.

    ``token_start``/``token_end`` are the half-open token span of the parent's
    content covered by this window, carried over from
    :class:`living_memory.chunking.TextChunk`; consecutive chunks overlap.
    """

    id: str
    node_id: str
    chunk_index: int
    dimensions: int
    embedding: list[float]
    token_start: int
    token_end: int
    content_fingerprint: str
    created_at: str = ""
    updated_at: str = ""
    char_start: int | None = None
    char_end: int | None = None
    encoder_id: str | None = None

    @property
    def token_count(self) -> int:
        return self.token_end - self.token_start


@dataclass(slots=True)
class Connection:
    """Adjacency edge between two memory nodes."""

    id: str
    source_id: str
    target_id: str
    type: ConnectionType
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class RecallEventHeader:
    """Current event identity and query context for delivery feedback."""

    id: str
    query: str
    scope: str


@dataclass(slots=True)
class RecallQueryInputs(RecallEventHeader):
    """Current pending query and qualified result identities and versions."""

    results: list[dict[str, Any]] = field(default_factory=list)

    @property
    def result_ids(self) -> list[str]:
        return [str(item["node_id"]) for item in self.results if item.get("node_id")]


@dataclass(slots=True)
class RecallEvent(RecallEventHeader):
    """Durable provenance record for one recall interaction."""

    requested_scope: str
    resolved_scopes: list[str] = field(default_factory=list)
    ambient_context: dict[str, Any] = field(default_factory=dict)
    depth: str | None = None
    max_results: int = 10
    results: list[dict[str, Any]] = field(default_factory=list)
    agent: str | None = None
    task: str | None = None
    session_id: str | None = None
    transport_session_id: str | None = None
    feedback_applied: bool = False
    feedback_trace_id: str | None = None
    feedback_applied_at: str | None = None
    created_at: str = ""

    @property
    def result_ids(self) -> list[str]:
        ids: list[str] = []
        for item in self.results:
            node_id = item.get("node_id")
            if node_id:
                ids.append(str(node_id))
        return ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "scope": self.scope,
            "requested_scope": self.requested_scope,
            "resolved_scopes": list(self.resolved_scopes),
            "ambient_context": dict(self.ambient_context),
            "depth": self.depth,
            "max_results": self.max_results,
            "result_ids": self.result_ids,
            "results": [dict(item) for item in self.results],
            "agent": self.agent,
            "task": self.task,
            "session_id": self.session_id,
            "transport_session_id": self.transport_session_id,
            "feedback_applied": self.feedback_applied,
            "feedback_trace_id": self.feedback_trace_id,
            "feedback_applied_at": self.feedback_applied_at,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class RetrievalWeights:
    """Self-tuning retrieval policy weights for a scope family."""

    scope: str
    bm25: float
    vector: float
    graph: float
    learning_rate: float = 0.05
    updated_at: str = ""

    def normalized(self) -> "RetrievalWeights":
        total = self.bm25 + self.vector + self.graph
        if total <= 0:
            return RetrievalWeights(self.scope, 1.0, 0.0, 0.0, self.learning_rate, self.updated_at)
        return RetrievalWeights(
            self.scope,
            self.bm25 / total,
            self.vector / total,
            self.graph / total,
            self.learning_rate,
            self.updated_at,
        )


@dataclass(frozen=True, slots=True)
class RetrievalPolicyFloors:
    """Minimum retrieval-channel policy for an active scope family."""

    bm25_max: float
    vector_min: float
    graph_min: float
    bm25_min: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("bm25_max", self.bm25_max),
            ("vector_min", self.vector_min),
            ("graph_min", self.graph_min),
            ("bm25_min", self.bm25_min),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
        if self.bm25_min > self.bm25_max:
            raise ValueError("bm25_min must not exceed bm25_max")
        if self.vector_min + self.graph_min + self.bm25_min > 1.0:
            raise ValueError("vector_min + graph_min + bm25_min must be at most 1.0")


def string_list(value: Any) -> list[str]:
    """Return a string list from JSON-like provenance values."""

    if not isinstance(value, list):
        return []
    return [str(item) for item in value]
