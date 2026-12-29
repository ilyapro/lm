"""Pure recall-delivery shaping: dedup, snippet, and diet ranked recall results.

``shape_recall_results`` maps ranked :class:`~living_memory.retrieval.RecallResult`
objects to delivered knowledge or diagnostics. MCP ``memory_recall`` requests
``view="knowledge"`` by default: flat identity/content/validity records with
``delivery`` and ``content_ref``. ``view="full"`` returns diagnostic node
wrappers and scores. Direct offline callers default to that diagnostic view.
Both views share all content selection and duplicate rules; the metadata diet
below applies only to diagnostics. Exact-id lookup uses the same knowledge
projection and restores original metadata with ``context_key`` or ``view="full"``.

Rules, applied in this order per ranked result:

1. Twin dedup — byte-identical content within the same scope and recorded
   source identity shares the highest-ranked content-bearer. Other copies
   become ``delivery: "twin_duplicate"`` stubs; independent sources stay distinct.
2. Session dedup — when enabled and this version's complete content or the
   excerpt about to be offered was shaped on this transport session, it becomes
   a ``delivery: "session_duplicate"`` stub. Only content-bearers are considered: a twin of a session-duplicate
   stays a twin stub, never re-classified or promoted to full.
3. Snippeting — the content budget of a would-be-full result comes from the
   snippet ladder indexed by its content-bearer position (stubs of every
   class don't consume ladder slots): the first bearer has a finite 2400-char
   budget, lower-ranked bearers get descending budgets, and oversized content
   is selected at paragraph and conservative sentence boundaries. Found source
   passages take priority over surrounding context; omitted context and partial
   passages are marked. Schema recipes ship
   complete. With the ladder disabled (``snippet_ladder=None``) every bearer shares the
   uniform ``snippet_max_chars`` budget (``0`` disables snippeting) — the
   legacy contract.
4. Otherwise ``delivery: "full"`` with complete ``content``.

Before all four, a result the score gate marked ``withheld="below_threshold"``
(``score_gate``) becomes a
``delivery: "below_threshold"`` stub: empty ``content`` (the key stays), a
``content_ref`` naming the node for ``memory_lookup``, no ladder slot, and it
never becomes a twin bearer -- its text was not delivered, so a later twin
must not point at it. Without the gate no result carries ``withheld`` and
nothing below changes.

Diagnostic diet, applied per full-view entry (each lever has its own valve):

* Stubs and snippets preserve every key of the full node dict
  (``resources.node_to_dict``). Duplicate stubs carry the complete content
  up to 160 characters and empty content above that limit. Non-full
  results always gain a ``content_ref`` for re-fetching full content and validity.
* Provenance is summarized on every delivery class: ``prior_recalls``
  collapses to ``{"count": n}`` and any other oversized provenance value is
  compacted per key exactly like context values. ``corrections`` keep one
  structured entry per correction with every key present (``by``/``timestamp``
  and other short values verbatim) and only oversized texts truncated — the
  supersedes signal (that, when, and by whom a node was corrected, plus the
  correction gist) always survives delivery.
* Oversized ``context`` values are compacted per key — strings truncated at
  a clean boundary, lists/objects replaced by ``{"count": n, "chars": m}``
  (a procedural schema's ``context.procedure`` would otherwise re-ship the
  node's whole content alongside a 31-char stub).
* Full deliveries whose provenance or context lost anything to the diet gain
  a minimal ``content_ref`` hint (``{"node_id": ...}``) marking that
  ``memory_lookup`` can retrieve the omitted context by key or full view.
* ``stats`` drop bookkeeping and default-valued fields (``last_accessed``,
  null ``temporal_hint``, default ``confidence``/``unique_agents``, zero
  counts) and round ``usefulness_score``.
* Sparse entries keep every score field present (zeros included, floats
  rounded to 6 decimals — wire consumers see a predictable schema with
  fidelity far inside any sane tolerance) and drop the per-entry
  ``recall_event_id`` copy (the envelope carries it once), empty ``path``,
  null ``agent``/``task``/``decay_reason``, ``decayed: false``,
  ``timestamp``/``updated_at`` equal to ``created_at``, and the
  ``content_ref.fetch`` boilerplate.

The ``memory_lookup`` re-fetch path stays byte-complete: every removal above
is wire-only and reversible per entry via the advertised lookup.

Env knobs (read by the server wiring, not by the pure function):

- ``LM_DELIVERY_SNIPPET_LADDER`` — per-bearer-position content budgets,
  comma-separated ``full`` or char counts (default ``2400,1000,700,500,300,200``;
  positions past the end reuse the last entry; ``off`` falls back to the
  uniform legacy budget below).
- ``LM_DELIVERY_SNIPPET_CHARS`` — uniform max chars delivered inline
  (default 1200, ``0`` disables snippeting). Setting it explicitly while the
  ladder is unset selects the uniform legacy mode.
- ``LM_DELIVERY_SESSION_DEDUP`` — default on; ``"0"`` disables (rollback valve).
- ``LM_DELIVERY_CONTEXT_VALUE_CHARS`` — max chars a single context value may
  occupy on dieted results (default 160, ``0`` disables context compaction).
- ``LM_DELIVERY_FULL_NODE_DIET`` — default on; ``"0"`` restores byte-untouched
  provenance/context on ``delivery: "full"`` entries (rollback valve).
- ``LM_DELIVERY_PROVENANCE_VALUE_CHARS`` — max chars a single provenance value
  may occupy on dieted results (default 160, ``0`` limits provenance shaping
  to the legacy ``prior_recalls`` summarization).
- ``LM_DELIVERY_STATS_COMPACTION`` — default on; ``"0"`` restores complete
  ``stats`` dicts (rollback valve).
- ``LM_DELIVERY_SPARSE`` — default on; ``"0"`` restores zero/null/duplicate
  entry fields and full float precision (rollback valve).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import Any

from .embeddings import _EVIDENCE_STOP_WORDS, surface_words
from .models import Node, SourcePassage, duplicate_bearers
from .resources import node_to_dict
from .retrieval import RecallResult, _LexicalMatcher, _lexical_terms, _query_terms
from .source_text import evidence_spans, passage_spans
from .validity import validity_fields

DELIVERY_FULL = "full"
DELIVERY_SNIPPET = "snippet"
DELIVERY_SESSION_DUPLICATE = "session_duplicate"
DELIVERY_TWIN_DUPLICATE = "twin_duplicate"
# Same string as score_gate.WITHHELD_BELOW_THRESHOLD, the withheld reason.
DELIVERY_BELOW_THRESHOLD = "below_threshold"

SNIPPET_CHARS_ENV = "LM_DELIVERY_SNIPPET_CHARS"
SESSION_DEDUP_ENV = "LM_DELIVERY_SESSION_DEDUP"
CONTEXT_VALUE_CHARS_ENV = "LM_DELIVERY_CONTEXT_VALUE_CHARS"
SNIPPET_LADDER_ENV = "LM_DELIVERY_SNIPPET_LADDER"
FULL_NODE_DIET_ENV = "LM_DELIVERY_FULL_NODE_DIET"
PROVENANCE_VALUE_CHARS_ENV = "LM_DELIVERY_PROVENANCE_VALUE_CHARS"
STATS_COMPACTION_ENV = "LM_DELIVERY_STATS_COMPACTION"
SPARSE_ENV = "LM_DELIVERY_SPARSE"

DEFAULT_SNIPPET_MAX_CHARS = 1200
# 160 keeps short files/tags lists verbatim while collapsing longer lists and
# multi-KB procedure dumps to counters (the pre-ladder default 240 is
# restorable via LM_DELIVERY_CONTEXT_VALUE_CHARS).
DEFAULT_CONTEXT_VALUE_MAX_CHARS = 160
# 160 keeps short provenance values (strategy markers, small id lists)
# verbatim while collapsing recalled_nodes/source_traces id dumps to counters.
DEFAULT_PROVENANCE_VALUE_MAX_CHARS = 160
# Budget 0 delivers complete content at that ladder position.
LADDER_COMPLETE = 0
DEFAULT_SNIPPET_LADDER = (2400, 1000, 700, 500, 300, 200)
DUPLICATE_MAX_CHARS = 160
ELLIPSIS = "…"

_DISABLED_FLAGS = frozenset({"0", "false", "no", "off"})
_LADDER_OFF_FLAGS = frozenset({"off", "false", "no", "none", "uniform"})
_CLEAN_BOUNDARIES = ("\n\n", "\n", ". ", " ")
_SPARSE_SCORE_KEYS = ("score", "bm25_score", "vector_score", "graph_score", "trigger_score")
_SPARSE_NULL_NODE_KEYS = ("agent", "task", "decay_reason")


def snippet_max_chars_from_env() -> int:
    """Read ``LM_DELIVERY_SNIPPET_CHARS`` (0 disables snippeting, invalid -> default)."""

    return _chars_from_env(SNIPPET_CHARS_ENV, DEFAULT_SNIPPET_MAX_CHARS)


def context_value_max_chars_from_env() -> int:
    """Read ``LM_DELIVERY_CONTEXT_VALUE_CHARS`` (0 disables compaction, invalid -> default)."""

    return _chars_from_env(CONTEXT_VALUE_CHARS_ENV, DEFAULT_CONTEXT_VALUE_MAX_CHARS)


def provenance_value_max_chars_from_env() -> int:
    """Read ``LM_DELIVERY_PROVENANCE_VALUE_CHARS`` (0 disables, invalid -> default)."""

    return _chars_from_env(PROVENANCE_VALUE_CHARS_ENV, DEFAULT_PROVENANCE_VALUE_MAX_CHARS)


def snippet_ladder_from_env() -> tuple[int, ...] | None:
    """Read ``LM_DELIVERY_SNIPPET_LADDER`` into per-bearer-position budgets.

    Unset ladder: the default ladder — unless ``LM_DELIVERY_SNIPPET_CHARS`` is
    explicitly set, which selects the uniform legacy mode (``None``) so the
    pre-ladder contract (including ``0`` disables snippeting) survives.
    ``off``/``uniform``/``none``/``false``/``no`` force the uniform mode.
    Entries are ``full``/``complete`` (deliver complete content) or char
    budgets; any malformed entry falls back to the default ladder.
    """

    raw = os.environ.get(SNIPPET_LADDER_ENV, "").strip().lower()
    if not raw:
        if os.environ.get(SNIPPET_CHARS_ENV, "").strip():
            return None
        return DEFAULT_SNIPPET_LADDER
    if raw in _LADDER_OFF_FLAGS:
        return None
    entries: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part in ("full", "complete"):
            entries.append(LADDER_COMPLETE)
            continue
        try:
            value = int(part)
        except ValueError:
            return DEFAULT_SNIPPET_LADDER
        if value < 0:
            return DEFAULT_SNIPPET_LADDER
        entries.append(value)
    return tuple(entries) if entries else DEFAULT_SNIPPET_LADDER


def _chars_from_env(env_var: str, default: int) -> int:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(0, value)


def _enabled_from_env(env_var: str) -> bool:
    raw = os.environ.get(env_var, "").strip().lower()
    if not raw:
        return True
    return raw not in _DISABLED_FLAGS


def session_dedup_enabled_from_env() -> bool:
    """Read ``LM_DELIVERY_SESSION_DEDUP`` (default on; "0"/"false"/"no"/"off" disable)."""

    return _enabled_from_env(SESSION_DEDUP_ENV)


def full_node_diet_enabled_from_env() -> bool:
    """Read ``LM_DELIVERY_FULL_NODE_DIET`` (default on; "0"/"false"/"no"/"off" disable)."""

    return _enabled_from_env(FULL_NODE_DIET_ENV)


def stats_compaction_enabled_from_env() -> bool:
    """Read ``LM_DELIVERY_STATS_COMPACTION`` (default on; "0"/"false"/"no"/"off" disable)."""

    return _enabled_from_env(STATS_COMPACTION_ENV)


def sparse_entries_enabled_from_env() -> bool:
    """Read ``LM_DELIVERY_SPARSE`` (default on; "0"/"false"/"no"/"off" disable)."""

    return _enabled_from_env(SPARSE_ENV)


def _content_digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class DeliveryHistory:
    """Bounded request-local evidence of full text or excerpts actually shaped.

    Selection can recognize a previously offered version; compaction additionally
    requires the complete content or the exact excerpt it would offer now.
    Metadata timestamps, legacy selections and duplicate stubs prove neither.
    """

    def __init__(
        self, results: Iterable[Mapping[str, Any]] = (), *,
        pool: Sequence[RecallResult] | None = None, cut_size: int | None = None,
    ) -> None:
        self._versions: dict[tuple[str, str], set[str]] = {}
        # Only strings actually hashed in this request enter the cache.
        self.digest = cache(_content_digest)
        if pool is not None:
            # Keep evidence for replacements, but only the initial cut needs
            # full proof. A covered twin cannot release its slot.
            if cut_size is None:
                cut_size = len(pool)
            positions = {}
            remaining = 0
            for index, candidate in enumerate(pool):
                if not candidate.withheld:
                    positions[candidate.node_id] = index
                    if index < cut_size:
                        remaining += 1
            if not remaining:
                return
        for result in results:
            delivery = result.get("delivery")
            if not isinstance(delivery, Mapping) or delivery.get("kind") not in (
                DELIVERY_FULL, DELIVERY_SNIPPET,
            ):
                continue
            node_id = result.get("node_id")
            source = delivery.get("content_sha256")
            body = delivery.get("delivered_sha256")
            if not node_id or not isinstance(source, str) or not isinstance(body, str):
                continue
            node_id = str(node_id)
            if pool is not None:
                position = positions.get(node_id)
                if position is None or source != self.digest(pool[position].node.content):
                    continue
            bodies = self._versions.setdefault((node_id, source), set())
            if source in bodies:
                continue
            if body != source:
                bodies.add(body)
                continue
            # A full body absorbs every other receipt for this candidate version.
            bodies.clear()
            bodies.add(source)
            if pool is not None and position < cut_size:
                remaining -= 1
                if remaining == 0:
                    break

    def has_content(self, node: Node) -> bool:
        if not self._versions:
            # In-memory Node strings still owe the strict UTF-8 error contract.
            node.content.encode("utf-8")
            return False
        return (node.id, self.digest(node.content)) in self._versions

    def _excerpt_digests(self, node: Node) -> Collection[str] | None:
        """None means the full current body was delivered, otherwise match excerpts."""
        if not self._versions:
            node.content.encode("utf-8")
            return ()
        source = self.digest(node.content)
        bodies = self._versions.get((node.id, source), ())
        return None if source in bodies else bodies

    def covers(self, node: Node, excerpt: str) -> bool:
        bodies = self._excerpt_digests(node)
        if bodies is None:
            return True
        if not bodies:
            if excerpt is not node.content:
                excerpt.encode("utf-8")
            return False
        return self.digest(excerpt) in bodies

    def uncovered_excerpt(
        self, node: Node, budget: int, query: str | None, passage: SourcePassage | None,
        proofs: Collection[str],
    ) -> str | None:
        excerpt = _relevant_excerpt(node.content, budget, query, passage, digest=self.digest)
        return None if proofs and self.digest(excerpt) in proofs else excerpt


@dataclass(frozen=True, slots=True)
class RecallBody:
    delivery: str
    content: str
    duplicate_of: str | None = None

    def receipt(self, source: str, digest: Callable[[str], str]) -> dict[str, str]:
        record = {"kind": self.delivery, "content_sha256": digest(source)}
        if self.delivery in (DELIVERY_FULL, DELIVERY_SNIPPET):
            record["delivered_sha256"] = (
                record["content_sha256"] if self.content is source else digest(self.content)
            )
        return record


def select_recall_bodies(
    results: Sequence[RecallResult], *, delivery_history: DeliveryHistory, session_dedup: bool,
    snippet_ladder: Sequence[int] | None, snippet_max_chars: int, query: str | None,
    read_passages: Callable[[Sequence[str]], Mapping[str, SourcePassage]] | None = None,
    resolve_nodes: Callable[[Sequence[Any]], Sequence[Node]] | None = None,
    twins: Mapping[str, str] | None = None,
) -> tuple[list[RecallBody], dict[str, SourcePassage]]:
    """Choose ordered bodies and retain the resolved passages for legacy maintenance."""
    if twins is None:
        eligible = [result for result in results if not result.withheld]
        bearers = duplicate_bearers((r.node for r in eligible), resolve=resolve_nodes)
        twins = {r.node_id: bearer for r, bearer in zip(eligible, bearers, strict=True) if bearer is not None}
    recipe_bearers = set()
    for result in results:
        if result.withheld:
            continue
        if result.current_schema or result.has_recipe_twin:
            recipe_bearers.add(twins.get(result.node_id, result.node_id))
        elif result.node.level == "schema" and result.node_id not in twins:
            recipe_bearers.add(result.node_id)
    bodies: list[RecallBody] = []
    pending: list[tuple[int, int, Collection[str]]] = []
    passages: dict[str, SourcePassage] = {}

    def excerpts(requests: Sequence[tuple[int, int, Collection[str]]]) -> None:
        if read_passages is not None:
            ids = [chunk_id for i, _, _ in requests if (chunk_id := results[i].scored_chunk_id)]
            if ids:
                passages.update(read_passages(ids))
        for i, budget, proofs in requests:
            result = results[i]
            passage = passages.get(result.scored_chunk_id, result.semantic_passage)
            offered = delivery_history.uncovered_excerpt(result.node, budget, query, passage, proofs)
            if offered is None:
                bodies[i] = duplicate(result.node.content)
            else:
                bodies[i] = RecallBody(DELIVERY_SNIPPET, offered)

    def duplicate(content: str, twin: str | None = None) -> RecallBody:
        return RecallBody(
            DELIVERY_TWIN_DUPLICATE if twin is not None else DELIVERY_SESSION_DUPLICATE,
            content if len(content) <= DUPLICATE_MAX_CHARS else "", twin,
        )

    bearer_position = 0
    for i, result in enumerate(results):
        node = result.node
        budget = _bearer_budget(bearer_position, snippet_ladder, snippet_max_chars)
        if result.withheld:
            bodies.append(RecallBody(DELIVERY_BELOW_THRESHOLD, ""))
        elif node.id in twins:
            bodies.append(duplicate(node.content, twins[node.id]))
        elif node.id not in recipe_bearers and LADDER_COMPLETE < budget < len(node.content):
            proofs = delivery_history._excerpt_digests(node) if session_dedup else ()
            if proofs is None:
                bodies.append(duplicate(node.content))
                continue
            bodies.append(RecallBody(DELIVERY_SNIPPET, ""))
            # Once the remaining budget is constant, even an excerpt duplicate
            # cannot change a later decision. Resolve those windows together.
            if proofs and snippet_ladder and bearer_position < len(snippet_ladder) - 1:
                excerpts([(i, budget, proofs)])
                if bodies[i].delivery == DELIVERY_SESSION_DUPLICATE:
                    continue
            else:
                pending.append((i, budget, proofs))
            bearer_position += 1
        elif session_dedup and delivery_history.covers(node, node.content):
            bodies.append(duplicate(node.content))
        else:
            bodies.append(RecallBody(DELIVERY_FULL, node.content))
            bearer_position += 1
    excerpts(pending)
    return bodies, passages


def shape_recall_results(
    results: Sequence[RecallResult],
    *,
    delivery_history: DeliveryHistory,
    snippet_max_chars: int,
    context_value_max_chars: int,
    session_dedup: bool,
    snippet_ladder: Sequence[int] | None = DEFAULT_SNIPPET_LADDER,
    full_node_diet: bool = True,
    provenance_value_max_chars: int = DEFAULT_PROVENANCE_VALUE_MAX_CHARS,
    stats_compaction: bool = True,
    sparse_entries: bool = True,
    correction_refs: Mapping[str, Sequence[str]] | None = None,
    query: str | None = None,
    view: str = "full",
    bodies: Sequence[RecallBody] | None = None,
) -> list[dict[str, Any]]:
    """Render ranked recall results, deduplicating, snippeting, and dieting.

    Metadata controls apply to ``view="full"``. Passing
    ``snippet_ladder=None, full_node_diet=False, provenance_value_max_chars=0,
    stats_compaction=False, sparse_entries=False`` retains diagnostic metadata
    and score precision without compaction.

    ``correction_refs`` contains direct correction ids already checked for
    visibility by the caller. Both views retain ``result.superseded`` even
    when no correction is readable or present in this answer.

    Leaves results, their nodes and delivery evidence intact. Output order
    matches input order. Only exact content with matching scope and source
    identity shares a bearer; semantic similarity is solely retrieval evidence.
    """

    if view not in ("knowledge", "full"):
        raise ValueError("view must be 'knowledge' or 'full'")

    if bodies is None:
        bodies, _ = select_recall_bodies(
            results, delivery_history=delivery_history, session_dedup=session_dedup,
            snippet_ladder=snippet_ladder, snippet_max_chars=snippet_max_chars, query=query,
        )
    shaped = []
    for result, body in zip(results, bodies, strict=True):
        node_dict = knowledge_node(result.node) if view == "knowledge" else node_to_dict(result.node)
        node_id = result.node_id
        full_chars = len(result.node.content)
        validity = validity_fields(result.superseded, (correction_refs or {}).get(node_id, ()))
        delivery, stub_bearer = body.delivery, body.duplicate_of
        node_dict["content"] = body.content

        if view == "knowledge":
            entry = node_dict
            entry.update(validity)
            entry["delivery"] = delivery
            entry["content_ref"] = {"node_id": node_id}
            if delivery != DELIVERY_FULL:
                entry["content_ref"]["full_content_chars"] = full_chars
            if stub_bearer is not None:
                entry["content_ref"]["duplicate_of"] = stub_bearer
            shaped.append(entry)
            continue

        dieted_full = False
        if delivery != DELIVERY_FULL:
            node_dict["provenance"] = _compact_provenance(
                node_dict["provenance"], provenance_value_max_chars
            )
            node_dict["context"] = _summarize_context(node_dict["context"], context_value_max_chars)
        elif full_node_diet:
            provenance = _compact_provenance(node_dict["provenance"], provenance_value_max_chars)
            context = _summarize_context(node_dict["context"], context_value_max_chars)
            dieted_full = (
                provenance != node_dict["provenance"] or context != node_dict["context"]
            )
            node_dict["provenance"] = provenance
            node_dict["context"] = context
        if stats_compaction:
            node_dict["stats"] = _trim_stats(node_dict["stats"])

        entry: dict[str, Any] = {
            **validity,
            "node": node_dict,
            "score": result.score,
            "bm25_score": result.bm25_score,
            "vector_score": result.vector_score,
            "graph_score": result.graph_score,
            "trigger_score": result.trigger_score,
            "scope_rank": result.scope_rank,
            "methods": list(result.methods),
            "path": list(result.path),
            "recall_event_id": result.recall_event_id,
            "delivery": delivery,
        }
        if delivery != DELIVERY_FULL:
            entry["content_ref"] = _content_ref(node_id, full_chars, duplicate_of=stub_bearer)
        elif dieted_full:
            # Content is complete; the hint marks that lookup returns strictly
            # more (unsummarized provenance/context) than was delivered.
            entry["content_ref"] = {"node_id": node_id, "fetch": _fetch_call(node_id)}
        if sparse_entries:
            _sparsify_entry(entry)
        shaped.append(entry)
    return shaped


def knowledge_node(node: Node | Mapping[str, Any], *, history: bool = True) -> dict[str, Any]:
    """Stored content, identity and provenance shared by recall and id lookup.

    Read a loaded recall Node or the narrow storage lookup mapping directly.
    Correction entries retain their keys and short values; long correction
    texts carry a bounded gist. Lookup's full view restores stored details.
    Callers add relation-derived supersession independently of this projection.
    """

    if isinstance(node, Node):
        def get(key: str, default: Any = None) -> Any:
            return getattr(node, key, default)
    else:
        get = node.get
    provenance = get("provenance")
    validity = {}
    if history:
        corrections = node.corrections if isinstance(node, Node) else provenance["corrections"]
        validity["corrections"] = _compact_corrections(corrections, DEFAULT_PROVENANCE_VALUE_MAX_CHARS)
        if "supersedes" in provenance:
            validity["supersedes"] = provenance["supersedes"]
    if "digest_version" in provenance and get("level") == "concept":
        validity["digest_version"] = provenance["digest_version"]
    return {
        "id": get("id"),
        "level": get("level"),
        "content": get("content"),
        "scope": get("scope"),
        "provenance": validity,
        "decayed": get("decayed", False),
        "decay_reason": get("decay_reason"),
    }


def _relevant_excerpt(
    content: str, budget: int, query: str | None,
    semantic_passage: SourcePassage | None = None,
    *, digest: Callable[[str], str] = _content_digest,
) -> str:
    """Select bounded source-labelled passages without changing the stored node.

    Case passages retain the carrier's source label and evidence-only heading.
    Passages use paragraph breaks and conservative sentence-end hints, including
    in long single-line records. Soft line wraps stay within the passage. Ties retain
    original order. All conservative passages overlapping a verified semantic
    address are mandatory; a lexical hit supplies the anchor otherwise. One
    selection accounts for their source labels, surrounding context and budget.
    Further optional context is included only as whole source paragraphs and
    never displaces the anchor. If the mandatory source itself
    cannot fit, only its explicitly incomplete prefix is offered, never an
    independent vector window or clause. Text boundaries do not prove semantic
    completeness; content_ref exposes the original, including omitted context.
    """

    if semantic_passage is not None and not (
        semantic_passage.content_fingerprint == digest(content)
        and 0 <= semantic_passage.char_start < semantic_passage.char_end <= len(content)
    ):
        semantic_passage = None
    heading, records = evidence_spans(content)
    if not heading and not query and semantic_passage is None:
        return _truncate_at_boundary(content, budget)
    units = []
    spans = []
    paragraphs = []

    for record, (prefix, start, end) in enumerate(records):
        for left, right, paragraph in passage_spans(content[start:end]):
            units.append((prefix, content[start + left:start + right], record))
            spans.append((start + left, start + right))
            paragraphs.append((record, paragraph))
    if not units:
        return _truncate_at_boundary(content, budget)

    def ranked_indices() -> list[int]:
        if len(units) == 1 or not query:
            return list(range(len(units)))

        matcher = _LexicalMatcher(_query_terms(query))
        identifiers = frozenset(matcher._identifier_terms)
        query_words = surface_words(query)
        words = set(query_words) - _EVIDENCE_STOP_WORDS
        pairs = set(pairwise(query_words))

        def score(text: str) -> tuple[int, int, int]:
            terms = surface_words(text)
            literal = len(words.intersection(terms))
            # For short passages, intersect once instead of scanning the
            # passage for every term of a potentially much longer query.
            if len(query) > len(text):
                matched = matcher.query_terms.intersection(_lexical_terms(text))
            else:
                matched = matcher.matched_terms(text)
            direct = literal + len(matched & identifiers)
            # Normalization can supply additional evidence (e.g. camel case)
            # but must not discount a case-folded match such as Straße/STRASSE.
            return (
                direct,
                len(pairs.intersection(pairwise(terms))) if pairs and literal else 0,
                max(direct, len(matched)),
            )

        record_scores = []
        if heading and units[0][2] != units[-1][2]:
            record_scores = [score(content[start:end]) for _, start, end in records]

        def relevance(index: int) -> tuple[int, ...]:
            # A source record may establish the topic in one passage and state its
            # applicable constraint in the next. Rank by the record's relationship
            # to the task before ranking fragments of that same record.
            record_score = record_scores[units[index][2]] if record_scores else ()
            return *record_score, *score(units[index][1]), -index

        return sorted(range(len(units)), key=relevance, reverse=True)

    required = {
        index for index, (start, end) in enumerate(spans)
        if semantic_passage is not None
        and start < semantic_passage.char_end and semantic_passage.char_start < end
    }
    scored = None
    if not required:
        scored = ranked_indices()
        required = {scored[0]}

    groups = {paragraphs[index] for index in required}
    paragraph_indices = {index for index in range(len(units)) if paragraphs[index] in groups}
    adjacent_groups = []
    if semantic_passage is not None:
        for direction in (1, -1):
            for index in sorted(paragraph_indices):
                adjacent = index + direction
                if (0 <= adjacent < len(units) and adjacent not in paragraph_indices
                        and units[adjacent][2] == units[index][2]
                        and paragraphs[adjacent] not in adjacent_groups):
                    adjacent_groups.append(paragraphs[adjacent])
    adjacent_indices = {index for index in range(len(units)) if paragraphs[index] in adjacent_groups}

    # Give each run a leading newline, replacing the first with the header.
    header = heading + "\n" if heading else ""
    picked: dict[int, tuple[str, str]] = {}
    size = len(header) - 1
    missing = len(adjacent_indices)
    notice = ""

    def include(indices: set[int]) -> bool:
        nonlocal size, missing, notice
        added = {i for i in indices if i not in picked}
        if not added:
            return True

        remaining = missing - len(added & adjacent_indices)
        marker = ""
        if len(picked) + len(added) < len(units):
            marker = "\n[Incomplete source context]" if remaining else "\n[Context omitted]"

        limit = budget - len(marker)

        # Joining runs can replace a successor's label with a shorter gap.
        # Remove every such contribution before testing the growing candidate.
        successors = {i + 1 for i in added if i + 1 in picked}
        candidate = size
        for i in successors:
            separator, text = picked[i]
            candidate -= len(separator) + len(text)
        replacements = {}
        for i in added | successors:
            prefix, passage, record = units[i]
            separator = "\n"
            if (i - 1 in picked or i - 1 in added) and units[i - 1][2] == record:
                separator = ""
                prefix = content[spans[i - 1][1]:spans[i][0]]
            if heading:
                # The first line carries the label or starts in the original gap.
                lines = (prefix + passage).splitlines(keepends=True)
                passage = "".join(
                    "> " + line if n and line.startswith("- ") else line
                    for n, line in enumerate(lines)
                )
            else:
                separator += prefix
            candidate += len(separator) + len(passage)
            if picked and candidate > limit:
                return False
            replacements[i] = separator, passage

        # Keep the mandatory source even when it needs truncation.
        picked.update(replacements)
        size, missing, notice = candidate, remaining, marker
        return size <= limit

    def excerpt_parts() -> list[str]:
        parts = [part for i in sorted(picked) for part in picked[i]]
        parts[0] = header
        return parts

    if not include(required):
        # Only the beginning of the mandatory source can enter the truncated result.
        notice = "\n[Incomplete passage]"
        label_chars = len(header) + len(units[min(picked)][0])
        if budget <= label_chars + len(notice) + len(ELLIPSIS):
            notice = ""
        remaining = max(0, budget - len(notice) - len(ELLIPSIS))
        prefix_parts = []
        for part in excerpt_parts():
            if not remaining:
                break
            prefix_parts.append(part[:remaining])
            remaining -= len(prefix_parts[-1])
        return _truncate_at_boundary("".join(prefix_parts), budget - len(notice)) + notice

    # Prefer complete enclosing paragraphs, then immediate source neighbours.
    # Every addition is tested together with the mandatory source and labels.
    if not include(paragraph_indices):
        neighbours = {
            adjacent for index in required for adjacent in (index - 1, index + 1)
            if 0 <= adjacent < len(units) and paragraphs[adjacent] == paragraphs[index]
        } - required
        if not include(neighbours):
            for index in sorted(neighbours):
                include({index})
    if semantic_passage is not None:
        # A search window is not an independent assertion. Adjacent paragraphs
        # in the same source may qualify it, so try them before distant lexical
        # matches. If both cannot fit, try the smaller complete paragraph first
        # so a large neighbour cannot monopolize the optional context budget.
        # Missing adjacent context stays explicit; size proves no applicability.
        if not include(adjacent_indices):
            adjacent_paragraphs = [
                {index for index in range(len(units)) if paragraphs[index] == group}
                for group in adjacent_groups
            ]
            for indices in sorted(adjacent_paragraphs, key=lambda indices: (
                spans[max(indices)][1] - spans[min(indices)][0], min(indices),
            )):
                include(indices)
    if len(picked) == len(units):
        return "".join(excerpt_parts()) + notice
    paragraph_members: dict[tuple[int, int], set[int]] = {}
    for index, paragraph in enumerate(paragraphs):
        paragraph_members.setdefault(paragraph, set()).add(index)
    rejected: set[tuple[int, int]] = set()
    for index in scored if scored is not None else ranked_indices():
        paragraph = paragraphs[index]
        if index in picked or paragraph in rejected:
            continue
        if include(paragraph_members[paragraph]):
            # Joining source runs can make a previously rejected paragraph fit.
            rejected.clear()
        else:
            rejected.add(paragraph)
    return "".join(excerpt_parts()) + notice


def _bearer_budget(
    position: int, snippet_ladder: Sequence[int] | None, snippet_max_chars: int
) -> int:
    if snippet_ladder is None or not snippet_ladder:
        return snippet_max_chars
    return snippet_ladder[min(position, len(snippet_ladder) - 1)]


def _fetch_call(node_id: str) -> str:
    return f'memory_lookup(node_id="{node_id}")'


def _content_ref(
    node_id: str, full_content_chars: int, *, duplicate_of: str | None
) -> dict[str, Any]:
    ref: dict[str, Any] = {
        "node_id": node_id,
        "fetch": _fetch_call(node_id),
        "full_content_chars": full_content_chars,
    }
    if duplicate_of is not None:
        ref["duplicate_of"] = duplicate_of
    return ref


def _compact_provenance(provenance: dict[str, Any], max_value_chars: int) -> dict[str, Any]:
    compacted: dict[str, Any] = {}
    for key, value in provenance.items():
        if key == "prior_recalls" and isinstance(value, list) and value:
            compacted[key] = {"count": len(value)}
        elif max_value_chars <= 0:  # rollback valve: legacy prior_recalls only
            compacted[key] = value
        elif key == "corrections" and isinstance(value, list):
            compacted[key] = _compact_corrections(value, max_value_chars)
        else:
            compacted[key] = _summarize_context_value(value, max_value_chars)
    return compacted


def _compact_corrections(corrections: list[Any], max_value_chars: int) -> list[Any]:
    """Bound correction texts while keeping the supersedes signal structured.

    One entry per correction survives with its full key set — short values
    (corrector, timestamps, ids) verbatim — and only oversized texts are
    truncated; nested lists/objects compact like context values.
    """

    compacted: list[Any] = []
    for entry in corrections:
        if isinstance(entry, dict):
            compacted.append(
                {key: _summarize_context_value(value, max_value_chars) for key, value in entry.items()}
            )
        else:
            compacted.append(_summarize_context_value(entry, max_value_chars))
    return compacted


def _trim_stats(stats: dict[str, Any]) -> dict[str, Any]:
    trimmed: dict[str, Any] = {}
    for key, value in stats.items():
        if key == "last_accessed":  # bookkeeping timestamp, never actionable
            continue
        if key == "temporal_hint" and value is None:
            continue
        if key == "confidence" and value == 0.5:  # storage default
            continue
        if key == "unique_agents" and (value or 0) <= 1:
            continue
        if key == "access_count" and not value:
            continue
        if key == "usefulness_score":
            if not value:
                continue
            trimmed[key] = _round_score(value)
            continue
        trimmed[key] = value
    return trimmed


def _sparsify_entry(entry: dict[str, Any]) -> None:
    """Drop null/duplicate fields; mutates only dicts built by shaping.

    Score fields stay present — zeros included — so wire consumers (ranking
    tests, agents parsing component scores) never need existence checks;
    only their float noise is trimmed.
    """

    for key in _SPARSE_SCORE_KEYS:
        entry[key] = _round_score(entry[key])
    if not entry["path"]:
        del entry["path"]
    del entry["recall_event_id"]  # the envelope carries it once
    node_dict = entry["node"]
    for key in _SPARSE_NULL_NODE_KEYS:
        if node_dict[key] is None:
            del node_dict[key]
    if node_dict["decayed"] is False:
        del node_dict["decayed"]
    created_at = node_dict["created_at"]
    if node_dict["timestamp"] == created_at:
        del node_dict["timestamp"]
    if node_dict["updated_at"] == created_at:
        del node_dict["updated_at"]
    ref = entry.get("content_ref")
    if ref is not None:
        ref.pop("fetch", None)


def _round_score(value: Any) -> Any:
    # 6 decimals: ±5e-7 fidelity, far inside the 1e-5 tolerances score
    # consumers use, while still cutting 17-digit float tails.
    if isinstance(value, float):
        return round(value, 6)
    return value


def _summarize_context(context: dict[str, Any], max_value_chars: int) -> dict[str, Any]:
    if max_value_chars <= 0:  # rollback valve: deliver context unshaped
        return context
    return {key: _summarize_context_value(value, max_value_chars) for key, value in context.items()}


def _summarize_context_value(value: Any, max_chars: int) -> Any:
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return _truncate_at_boundary(value, max_chars)
    if isinstance(value, (list, dict)):
        chars = _json_chars(value)
        if chars <= max_chars:
            return value
        return {"count": len(value), "chars": chars}
    return value


def _json_chars(value: Any) -> int:
    # ensure_ascii=False measures the UTF-8 wire text; \u-escapes would count
    # non-ASCII context (e.g. Cyrillic) ~6x its delivered size.
    return len(json.dumps(value, ensure_ascii=False, default=str))


def _truncate_at_boundary(text: str, max_chars: int) -> str:
    budget = max(0, max_chars - len(ELLIPSIS))
    end = min(budget, len(text))
    floor = budget // 2
    for boundary in _CLEAN_BOUNDARIES:
        cut = text.rfind(boundary, 0, end)
        if cut >= floor:
            end = cut
            break
    while end > 0 and text[end - 1].isspace():
        end -= 1
    return text[:end] + ELLIPSIS
