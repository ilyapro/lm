"""Knowledge-relation semantics shared by runtime and offline readers.

Inferred prose relations and duplicate bookkeeping are not corrections.
Historical rows remain for inspection without validity, graph or lifecycle
authority unless they also record an explicit correction contribution.
Recall delivery history is not a relation between the displayed knowledge and
a later trace. Shared work and chronology do not establish causality.
Unrecognized metadata retains its ordinary relation semantics.
"""

from collections.abc import Callable, Mapping
import json
import sqlite3
from typing import Any

from living_memory.file_evidence import FILE_EVIDENCE_CONTEXT_KEYS, file_citations


_NON_CORRECTION_KINDS = ("drain_near_duplicate", "duplicate_content", "content_correction")
_HEURISTIC_PRODUCER = "lm_collapse_near_dups.py"
_HEURISTIC_REASON = "near-duplicate collapse"

# Source contributions shared with their writers. A merged row's maximum
# weight can also contain access/recall history; it is not that contribution.
CONTENT_REFERENCE_WEIGHT = 0.9
DERIVED_FROM_WEIGHT = 0.6
CLUSTER_MEMBERSHIP_WEIGHT = 0.2

EDGE_KIND_OTHER = 0
EDGE_KIND_DERIVED_FROM = 1
EDGE_KIND_CONTENT_REFERENCE = 2
EDGE_KIND_REJECTED_ALTERNATIVE = 3

ConnectionMetaSummary = tuple[int, bool, bool, float | None]

_EMPTY_META_SUMMARY: ConnectionMetaSummary = (EDGE_KIND_OTHER, False, False, None)
_CLUSTER_META_SUMMARY: ConnectionMetaSummary = (EDGE_KIND_OTHER, False, False, CLUSTER_MEMBERSHIP_WEIGHT)
_CO_ACCESS_META_SUMMARY: ConnectionMetaSummary = (EDGE_KIND_OTHER, False, False, 0.0)
_CONN_META_SUMMARY_CACHE: dict[str, ConnectionMetaSummary] = {}
_CONN_META_SUMMARY_CACHE_MAX = 4096
_CONN_META_SUMMARY_CACHE_MAX_KEY_LEN = 256


def _is_canonical_uint(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit() and (len(text) == 1 or text[0] != "0")


def _cache_meta_summary(raw_metadata: str, summary: ConnectionMetaSummary) -> ConnectionMetaSummary:
    if len(_CONN_META_SUMMARY_CACHE) >= _CONN_META_SUMMARY_CACHE_MAX:
        _CONN_META_SUMMARY_CACHE.clear()
    _CONN_META_SUMMARY_CACHE[raw_metadata] = summary
    return summary


def edge_kind_code(kind: Any) -> int:
    if kind == "derived_from":
        return EDGE_KIND_DERIVED_FROM
    if kind == "content_reference":
        return EDGE_KIND_CONTENT_REFERENCE
    if kind == "rejected_alternative":
        return EDGE_KIND_REJECTED_ALTERNATIVE
    return EDGE_KIND_OTHER


def summarize_connection_metadata(raw_metadata: Any) -> ConnectionMetaSummary:
    """Extract the compact traversal/projection flags needed by recall graph walks.

    Returns ``(kind_code, has_file_evidence, file_projection_forced, source_cap)``
    without allocating full metadata dicts on the dominant ``co_access`` / ``cluster``
    fast paths. Only compact raw JSON strings are cached globally so arbitrarily
    large metadata payloads are never retained across calls. Strict JSON validation
    is preserved so malformed JSON still raises ``json.JSONDecodeError``.
    """
    if not raw_metadata or raw_metadata == "{}":
        return _EMPTY_META_SUMMARY
    cacheable = False
    if isinstance(raw_metadata, str):
        cacheable = (
            type(raw_metadata) is str
            and len(raw_metadata) <= _CONN_META_SUMMARY_CACHE_MAX_KEY_LEN
        )
        if cacheable:
            cached = _CONN_META_SUMMARY_CACHE.get(raw_metadata)
            if cached is not None:
                return cached
        if raw_metadata.startswith('{"basis":"cluster"'):
            if raw_metadata == '{"basis":"cluster"}':
                return _cache_meta_summary(raw_metadata, _CLUSTER_META_SUMMARY) if cacheable else _CLUSTER_META_SUMMARY
            if (
                raw_metadata.startswith('{"basis":"cluster","co_access":')
                and raw_metadata.endswith("}")
                and _is_canonical_uint(raw_metadata[31:-1])
            ):
                return _cache_meta_summary(raw_metadata, _CLUSTER_META_SUMMARY) if cacheable else _CLUSTER_META_SUMMARY
        elif raw_metadata.startswith('{"basis":"co_access"'):
            if raw_metadata == '{"basis":"co_access"}':
                return _cache_meta_summary(raw_metadata, _CO_ACCESS_META_SUMMARY) if cacheable else _CO_ACCESS_META_SUMMARY
            if (
                raw_metadata.startswith('{"basis":"co_access","left":')
                and raw_metadata.endswith("}")
            ):
                rest = raw_metadata[28:-1]
                sep = rest.find(',"right":')
                if sep > 0 and _is_canonical_uint(rest[:sep]) and _is_canonical_uint(rest[sep + 9:]):
                    return _cache_meta_summary(raw_metadata, _CO_ACCESS_META_SUMMARY) if cacheable else _CO_ACCESS_META_SUMMARY
        parsed = json.loads(raw_metadata)
    elif isinstance(raw_metadata, Mapping):
        parsed = raw_metadata
    else:
        parsed = json.loads(raw_metadata)

    if not isinstance(parsed, Mapping):
        return _EMPTY_META_SUMMARY

    basis = parsed.get("basis")
    kind = parsed.get("kind")
    rule = parsed.get("rule")
    kind_code = edge_kind_code(kind)

    files = parsed.get("files")
    files_is_list = isinstance(files, list)
    file_ev = (
        rule == "R4b"
        or basis == "shared_files"
        or parsed.get("rule_basis") == "shared_files"
        or (rule in ("R4a", "R5a", "R6") and files_is_list)
    )
    file_proj_forced = file_ev and (basis in ("co_access", "cluster") or rule != "R4b")

    historical = basis in ("implicit_recall_feedback", "co_access", "cluster")
    if basis == "implicit_recall_feedback" and kind not in ("content_reference", "derived_from"):
        source_cap: float | None = 0.0
    elif kind == "content_reference" and (historical or rule == "R6"):
        source_cap = CONTENT_REFERENCE_WEIGHT
    elif kind == "derived_from" and (historical or rule == "R5a"):
        source_cap = DERIVED_FROM_WEIGHT
    elif rule == "R4a":
        source_cap = CONTENT_REFERENCE_WEIGHT
    elif rule == "R4b" and files_is_list:
        source_cap = shared_files_weight(files)
    elif basis == "cluster":
        source_cap = CLUSTER_MEMBERSHIP_WEIGHT
    elif basis == "co_access":
        source_cap = 0.0
    else:
        source_cap = None

    summary: ConnectionMetaSummary = (kind_code, file_ev, file_proj_forced, source_cap)
    if cacheable:
        return _cache_meta_summary(raw_metadata, summary)
    return summary


def needs_source_projection_from_summary(
    relation_type: str,
    weight: float,
    file_proj_forced: bool,
    source_cap: float | None,
) -> bool:
    """Fast equivalent of ``needs_source_projection`` for SQL-validated semantic edges."""
    if relation_type != "related":
        return not (weight >= 0.0)
    if file_proj_forced or not (weight >= 0.0):
        return True
    if source_cap is None:
        return False
    if source_cap == 0.0:
        return weight != 0.0
    return weight > source_cap


def source_weight_from_summary(
    relation_type: str,
    weight: float,
    source_cap: float | None,
) -> float:
    """Fast equivalent of ``source_relation_weight`` for SQL-validated semantic edges."""
    w = max(0.0, weight)
    if relation_type != "related" or source_cap is None:
        return w
    return min(w, source_cap)


def shared_files_weight(files: Any) -> float:
    return min(0.95, 0.5 + 0.15 * len(files))


def source_relation_weight(
    relation_type: str, weight: float, metadata: Mapping[str, Any],
) -> float:
    """Current source contribution without known historical reinforcement.

    Preserve independent evidence even when a merged row retains an old
    history basis. Known writer annotations recover their own contribution,
    not the row's maximum. Unknown metadata keeps its ordinary semantics.
    """
    weight = max(0.0, weight)
    if not is_semantic_relation(relation_type, metadata):
        return 0.0
    if relation_type != "related":
        return weight
    basis = metadata.get("basis")
    kind = metadata.get("kind")
    rule = metadata.get("rule")
    historical = basis in ("implicit_recall_feedback", "co_access", "cluster")
    if kind == "content_reference" and (historical or rule == "R6"):
        return min(weight, CONTENT_REFERENCE_WEIGHT)
    if kind == "derived_from" and (historical or rule == "R5a"):
        return min(weight, DERIVED_FROM_WEIGHT)
    if rule == "R4a":
        return min(weight, CONTENT_REFERENCE_WEIGHT)
    if rule == "R4b" and isinstance(metadata.get("files"), list):
        return min(weight, shared_files_weight(metadata["files"]))
    if basis == "cluster":
        return min(weight, CLUSTER_MEMBERSHIP_WEIGHT)
    if basis == "co_access":
        return 0.0
    return weight


_NUL_ESCAPE_SQL = r"'\u0000'"


def exact_metadata_sql(
    meta: str, build_expr: Callable[[str], str], *, boolean: bool = True,
) -> str:
    """Evaluate a SQL metadata marker expression without NUL-key aliasing.

    SQLite JSON path lookup stops comparing object member names at an escaped
    NUL (``\\u0000``), allowing a NUL-suffixed key to alias or shadow an exact
    marker key. For exact ASCII markers, nonempty-text checks, and JSON type
    or array-length checks, substituting ``\\u0000`` -> ``\\u0001`` preserves
    every comparison and JSON validity on the rare NUL path while keeping the
    common path free of extra parsing.
    """
    normalized = rf"replace({meta}, {_NUL_ESCAPE_SQL}, '\u0001')"
    if boolean:
        return (
            f"(CASE WHEN instr({meta}, {_NUL_ESCAPE_SQL})"
            f" THEN CASE WHEN {build_expr(normalized)} THEN 1 ELSE 0 END"
            f" WHEN {build_expr(meta)} THEN 1 ELSE 0 END)"
        )
    return (
        f"(CASE WHEN instr({meta}, {_NUL_ESCAPE_SQL})"
        f" THEN {build_expr(normalized)}"
        f" ELSE {build_expr(meta)} END)"
    )


def source_relation_weight_sql(alias: str = "", *, assume_semantic: bool = False) -> str:
    """SQL equivalent of source_relation_weight, before adjacency limits."""
    prefix = f"{alias}." if alias else ""
    meta = f"{prefix}metadata"
    weight = f"MAX(0.0, {prefix}weight)"
    bs = "\\"
    sem_clause = "" if assume_semantic else f" WHEN NOT {semantic_relation_sql(alias)} THEN 0.0"

    def related_weight(m: str) -> str:
        kind = f"COALESCE(json_extract({m}, '$.kind'), '')"
        rule = f"COALESCE(json_extract({m}, '$.rule'), '')"
        basis = f"COALESCE(json_extract({m}, '$.basis'), '')"
        historical = f"{basis} IN ('implicit_recall_feedback', 'co_access', 'cluster')"
        return (
            f"CASE"
            f" WHEN (instr({m}, 'content_reference') OR instr({m}, '{bs}'))"
            f" AND {kind} = 'content_reference' AND ({historical} OR {rule} = 'R6')"
            f" THEN MIN({weight}, {CONTENT_REFERENCE_WEIGHT})"
            f" WHEN (instr({m}, 'derived_from') OR instr({m}, '{bs}'))"
            f" AND {kind} = 'derived_from' AND ({historical} OR {rule} = 'R5a')"
            f" THEN MIN({weight}, {DERIVED_FROM_WEIGHT})"
            f" WHEN (instr({m}, 'R4a') OR instr({m}, '{bs}'))"
            f" AND {rule} = 'R4a' THEN MIN({weight}, {CONTENT_REFERENCE_WEIGHT})"
            f" WHEN (instr({m}, 'R4b') OR instr({m}, '{bs}'))"
            f" AND {rule} = 'R4b' AND json_type({m}, '$.files') = 'array'"
            f" THEN MIN({weight}, 0.95, 0.5 + 0.15 * json_array_length({m}, '$.files'))"
            f" WHEN (instr({m}, 'cluster') OR instr({m}, '{bs}'))"
            f" AND {basis} = 'cluster' THEN MIN({weight}, {CLUSTER_MEMBERSHIP_WEIGHT})"
            f" WHEN (instr({m}, 'co_access') OR instr({m}, '{bs}'))"
            f" AND {basis} = 'co_access' THEN 0.0 ELSE {weight} END"
        )

    return (
        f"CASE{sem_clause}"
        f" WHEN {prefix}type <> 'related' THEN {weight}"
        f" WHEN NOT (instr({meta}, 'co_access') OR instr({meta}, 'cluster')"
        f" OR instr({meta}, 'implicit_recall_feedback') OR instr({meta}, 'R')"
        f" OR instr({meta}, '{bs}')) THEN {weight}"
        f" ELSE {exact_metadata_sql(meta, related_weight, boolean=False)} END"
    )


def source_only_nonzero_hint_sql(alias: str = "connections") -> str:
    """Strictly sound SQL pre-filter skipping rows proven to project to 0.0.

    Excludes pure ``co_access`` edges (no file/reference/derivation/escape markers)
    before endpoint admission probes. Every JSON escape (``\\``) bypasses the skip.
    """
    prefix = f"{alias}." if alias else ""
    meta = f"{prefix}metadata"
    bs = "\\"
    return (
        f"({prefix}weight > 0"
        f" AND NOT ({prefix}type = 'related' AND instr({meta}, 'co_access')"
        f" AND NOT instr({meta}, '{bs}')"
        f" AND NOT instr({meta}, 'files')"
        f" AND NOT instr({meta}, 'R4')"
        f" AND NOT instr({meta}, 'R5a')"
        f" AND NOT instr({meta}, 'R6')"
        f" AND NOT instr({meta}, 'content_reference')"
        f" AND NOT instr({meta}, 'derived_from')"
        f" AND json_extract({meta}, '$.basis') = 'co_access'))"
    )


_DECODE_PROJECTED_JSON_OBJECT: Any = None


def _decode_endpoint_context(raw: Any) -> dict[str, Any]:
    global _DECODE_PROJECTED_JSON_OBJECT
    decode = _DECODE_PROJECTED_JSON_OBJECT
    if decode is None:
        from living_memory.storage import _decode_projected_json_object

        _DECODE_PROJECTED_JSON_OBJECT = decode = _decode_projected_json_object
    return decode(raw, FILE_EVIDENCE_CONTEXT_KEYS, strict=True)


def _endpoint_citations(scope: str, fields: Any) -> set[tuple[str, str]]:
    return set(file_citations(scope, _decode_endpoint_context(fields)))


def _checked_file_weight(
    metadata_json: str, weight: float, left_scope: str, left_json: str,
    right_scope: str, right_json: str, source_only: int,
) -> float | None:
    """Project a stored maximum onto the contributions its endpoints support."""
    metadata = json.loads(metadata_json)
    files = metadata.get("files")
    names = {f for f in files if isinstance(f, str)} if isinstance(files, list) else set()
    left = _endpoint_citations(left_scope, left_json)
    right = _endpoint_citations(right_scope, right_json)
    recorded = {key for key, name in left | right if name in names}
    shared = recorded.intersection((k for k, _ in left), (k for k, _ in right))
    count = len(shared)
    if count and count == len(files) and not source_only:
        return weight
    contributions = []
    if count:
        contributions.append(shared_files_weight(shared))
    commit = metadata.get("commit")
    if (metadata.get("rule") == "R4a" or (isinstance(commit, str) and len(commit) == 7)
            or metadata.get("kind") == "content_reference"):
        contributions.append(CONTENT_REFERENCE_WEIGHT)
    if metadata.get("kind") == "derived_from":
        contributions.append(DERIVED_FROM_WEIGHT)
    basis = metadata.get("basis")
    if basis == "explicit":
        contributions.append(weight)
    if basis == "cluster" or (basis == "co_access" and not source_only):
        # A merged maximum above the recorded file contribution came from
        # another writer. Otherwise only the membership/co-access floor is known.
        floor = CLUSTER_MEMBERSHIP_WEIGHT if basis == "cluster" else 0.25
        independent = isinstance(files, list) and weight > shared_files_weight(files)
        contributions.append(weight if independent and not source_only else floor)
    return min(weight, max(contributions)) if contributions else None


def register_file_evidence(connection: sqlite3.Connection) -> None:
    connection.create_function("lm_checked_file_weight", 7, _checked_file_weight, deterministic=True)


def has_file_evidence(metadata: Mapping[str, Any]) -> bool:
    """Writer signatures, including rules shallow-merged over a file list."""
    return (
        metadata.get("rule") == "R4b"
        or metadata.get("basis") == "shared_files"
        or metadata.get("rule_basis") == "shared_files"
        or (metadata.get("rule") in ("R4a", "R5a", "R6") and isinstance(metadata.get("files"), list))
    )


def needs_source_projection(relation_type: str, weight: float, metadata: Mapping[str, Any]) -> bool:
    if relation_type != "related":
        return source_relation_weight(relation_type, weight, metadata) != weight
    basis = metadata.get("basis")
    kind = metadata.get("kind")
    rule = metadata.get("rule")
    if (
        rule == "R4b"
        or basis == "shared_files"
        or metadata.get("rule_basis") == "shared_files"
        or (rule in ("R4a", "R5a", "R6") and isinstance(metadata.get("files"), list))
    ):
        # Endpoint checks can leave a discovery-only contribution after a
        # shallow merge. Its source weight is read from the same endpoints.
        if basis in ("co_access", "cluster") or rule != "R4b":
            return True
    if not (weight >= 0.0):
        return True
    if basis == "implicit_recall_feedback" and kind not in ("content_reference", "derived_from"):
        return weight != 0.0
    historical = basis in ("implicit_recall_feedback", "co_access", "cluster")
    if kind == "content_reference" and (historical or rule == "R6"):
        return weight > CONTENT_REFERENCE_WEIGHT
    if kind == "derived_from" and (historical or rule == "R5a"):
        return weight > DERIVED_FROM_WEIGHT
    if rule == "R4a":
        return weight > CONTENT_REFERENCE_WEIGHT
    if rule == "R4b":
        files = metadata.get("files")
        if isinstance(files, list):
            return weight > shared_files_weight(files)
    if basis == "cluster":
        return weight > CLUSTER_MEMBERSHIP_WEIGHT
    if basis == "co_access":
        return weight != 0.0
    return False


def checked_weight_sql(
    alias: str = "connections", *, source_only: bool = False, assume_semantic: bool = False,
) -> str:
    """Only file-derived edges fetch endpoint contexts, by primary key."""
    from living_memory.storage import _json_object_projection_sql

    meta = f"{alias}.metadata"
    weight = f"{alias}.weight"
    bs = "\\"
    other = (
        source_relation_weight_sql(alias, assume_semantic=assume_semantic)
        if source_only
        else weight
    )

    def matches_file_evidence(m: str) -> str:
        return (
            f"(json_extract({m}, '$.rule') = 'R4b'"
            f" OR json_extract({m}, '$.basis') = 'shared_files'"
            f" OR json_extract({m}, '$.rule_basis') = 'shared_files'"
            f" OR (json_type({m}, '$.files') = 'array'"
            f" AND json_extract({m}, '$.rule') IN ('R4a', 'R5a', 'R6')))"
        )

    left_fields = _json_object_projection_sql("a.context", FILE_EVIDENCE_CONTEXT_KEYS)
    right_fields = _json_object_projection_sql("b.context", FILE_EVIDENCE_CONTEXT_KEYS)
    return (
        f"CASE WHEN {alias}.type = 'related'"
        f" AND (instr({meta}, 'files') OR instr({meta}, 'R4b') OR instr({meta}, '{bs}'))"
        f" AND {exact_metadata_sql(meta, matches_file_evidence)} THEN ("
        f"SELECT lm_checked_file_weight({meta}, {weight}, a.scope, {left_fields},"
        f" b.scope, {right_fields}, {int(source_only)}) FROM nodes a JOIN nodes b"
        f" ON b.id = {alias}.target_id WHERE a.id = {alias}.source_id)"
        f" ELSE {other} END"
    )


def current_relation_sql(alias: str = "connections") -> str:
    return f"({semantic_relation_sql(alias)} AND ({checked_weight_sql(alias)}) IS NOT NULL)"


def is_correction(relation_type: str, metadata: Mapping[str, Any]) -> bool:
    if relation_type != "supersedes":
        return False
    # Teach's explicit contribution survives merged inferred metadata.
    correction = metadata.get("correction")
    if isinstance(correction, str) and correction != "":
        return True
    return not (
        metadata.get("kind") in _NON_CORRECTION_KINDS
        or metadata.get("rule") == "R1c"
        or (metadata.get("by") == _HEURISTIC_PRODUCER
            and metadata.get("reason") == _HEURISTIC_REASON)
    )


def is_semantic_relation(relation_type: str, metadata: Mapping[str, Any]) -> bool:
    if relation_type == "supersedes":
        return is_correction(relation_type, metadata)
    if relation_type == "caused":
        # A caller's explicit basis survives shallow merges of inferred markers.
        return metadata.get("basis") == "explicit" or not (
            metadata.get("rule") == "R2a"
            or metadata.get("kind") == "failure_resolution"
        )
    # Content-reference and derivation writers can merge their evidence into
    # a row without replacing an earlier recall-history basis.
    return not (
        relation_type == "related"
        and metadata.get("basis") == "implicit_recall_feedback"
        and metadata.get("kind") not in ("content_reference", "derived_from")
    )


def correction_sql(alias: str = "") -> str:
    """SQL equivalent of is_correction; alias is a caller-owned identifier."""
    prefix = f"{alias}." if alias else ""
    metadata = f"{prefix}metadata"
    kinds = ", ".join(f"'{kind}'" for kind in _NON_CORRECTION_KINDS)

    def matches(meta: str) -> str:
        return (
            f"((COALESCE(json_type({meta}, '$.correction'), '') = 'text'"
            f" AND json_extract({meta}, '$.correction') <> '') OR ("
            f" COALESCE(json_extract({meta}, '$.kind'), '') NOT IN ({kinds})"
            f" AND COALESCE(json_extract({meta}, '$.rule'), '') <> 'R1c'"
            f" AND NOT (COALESCE(json_extract({meta}, '$.by'), '') = '{_HEURISTIC_PRODUCER}'"
            f" AND COALESCE(json_extract({meta}, '$.reason'), '') = '{_HEURISTIC_REASON}')))"
        )

    return f"({prefix}type = 'supersedes' AND {exact_metadata_sql(metadata, matches)})"


def semantic_relation_sql(alias: str = "") -> str:
    """SQL equivalent of is_semantic_relation; filter before graph limits."""
    prefix = f"{alias}." if alias else ""
    meta = f"{prefix}metadata"
    bs = "\\"

    def caused_semantic(m: str) -> str:
        return (
            f"(COALESCE(json_extract({m}, '$.basis'), '') = 'explicit'"
            f" OR (COALESCE(json_extract({m}, '$.rule'), '') <> 'R2a'"
            f" AND COALESCE(json_extract({m}, '$.kind'), '') <> 'failure_resolution'))"
        )

    def related_implicit_only(m: str) -> str:
        return (
            f"(COALESCE(json_extract({m}, '$.basis'), '') = 'implicit_recall_feedback'"
            f" AND COALESCE(json_extract({m}, '$.kind'), '')"
            f" NOT IN ('content_reference', 'derived_from'))"
        )

    return (
        f"(({prefix}type <> 'supersedes' OR {correction_sql(alias)})"
        f" AND ({prefix}type <> 'caused' OR {exact_metadata_sql(meta, caused_semantic)})"
        f" AND NOT ({prefix}type = 'related'"
        f" AND (instr({meta}, 'implicit_recall_feedback') OR instr({meta}, '{bs}'))"
        f" AND {exact_metadata_sql(meta, related_implicit_only)}))"
    )
