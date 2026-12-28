"""SQLite persistence for the Living Memory uniform node store."""

from __future__ import annotations

from array import array
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from heapq import heappush, heappushpop, heapreplace, nlargest
from itertools import batched, chain, groupby, pairwise
from pathlib import Path
from threading import RLock
from typing import Any, Literal, TypeVar
import hashlib
import json
import logging
import math
import re
import secrets
import sqlite3
import sys
import time
from datetime import UTC, datetime, timedelta

from living_memory.chunking import TextChunk, chunk_text
from living_memory.config import MemoryConfig, RetrievalWeightConfig
from living_memory.embeddings import (
    EncodedVector,
    LocalEmbeddingModel,
    copy_vector,
    distinct_evidence_tokens,
    fts_prefix_term_allowed,
)
from living_memory.models import (
    content_identity,
    node_derivation_identity,
    node_materializer,
    node_materializer_sources,
    CONNECTION_TYPES,
    NODE_LEVELS,
    REJECTED_ALTERNATIVE_KIND,
    Connection,
    ConnectionType,
    Node,
    NodeChunkEmbedding,
    NodeLevel,
    RecallEvent,
    RecallEventHeader,
    RecallQueryInputs,
    RetrievalPolicyFloors,
    RetrievalWeights,
    SourcePassage,
)
from living_memory.relations import (
    _CONN_META_SUMMARY_CACHE_MAX_KEY_LEN,
    _EMPTY_META_SUMMARY,
    ConnectionMetaSummary,
    checked_weight_sql, current_relation_sql, exact_metadata_sql, has_file_evidence,
    register_file_evidence, correction_sql, is_correction, is_semantic_relation,
    semantic_relation_sql, source_only_nonzero_hint_sql, summarize_connection_metadata,
)
from living_memory.scope import ALL_SCOPES, ScopePlan, normalize_scope, resolve_scope
from living_memory.temporal import parse_timestamp

SCHEMA_VERSION = 8
WAL_JOURNAL_SIZE_LIMIT_BYTES = 16 * 1024 * 1024
DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH = 500
DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH = 500
DEFAULT_DECAYED_CONNECTION_PURGE_BATCH = 500
DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH = 200
DEFAULT_INCREMENTAL_VACUUM_PAGES = 256
AUTO_VACUUM_MODE_NAMES: dict[int, str] = {
    0: "none",
    1: "full",
    2: "incremental",
}
RECALL_TELEMETRY_PRUNE_KEYS: tuple[str, ...] = (
    "recall_delivery_history",
    "recall_history_result_nodes",
    "recall_history_events",
    "recall_map_observations",
    "recall_feedback_marks",
    "recall_explicit_credit",
    "recall_credit_ledger",
    "recall_lookup_events",
    "query_irrelevance",
    "recall_events_compacted",
    "recall_events_deleted",
)
_RECALL_CONNECTION_COLUMNS = (
    "id, source_id, target_id, type, weight, metadata, created_at, updated_at"
)
_RECALL_CONNECTION_INDEX_EXCESS = 32
_IMMUTABLE_JSON_SCALARS = (str, int, float, bool, type(None))


def _dead_connection_sql(alias: str = "") -> str:
    """Non-correction, non-provenance edges eligible for cleanup once decayed."""
    prefix = f"{alias}." if alias else ""
    meta = f"{prefix}metadata"
    non_provenance = exact_metadata_sql(
        meta,
        lambda m: (
            f"COALESCE(json_extract({m}, '$.kind'), '') "
            "NOT IN ('duplicate_content', 'derived_from')"
        ),
    )
    return (
        f"{prefix}type != 'supersedes' "
        f"AND json_valid({meta}) "
        f"AND {non_provenance}"
    )


def _nonsemantic_implicit_feedback_connection_sql(alias: str = "") -> str:
    """Pure non-semantic ``implicit_recall_feedback`` edges from the retired producer.

    Strictly preserves ``supersedes``, ``content_reference``, ``derived_from``,
    ``duplicate_content``, any other ``kind``/``basis``/``rule``/``files``,
    and rows with malformed JSON metadata.
    """
    prefix = f"{alias}." if alias else ""
    meta = f"{prefix}metadata"
    bs = "\\"
    pure_implicit = exact_metadata_sql(
        meta,
        lambda m: (
            f"json_extract({m}, '$.basis') = 'implicit_recall_feedback' "
            f"AND COALESCE(json_extract({m}, '$.kind'), '') = '' "
            f"AND COALESCE(json_extract({m}, '$.rule'), '') = '' "
            f"AND json_type({m}, '$.files') IS NULL"
        ),
    )
    return (
        f"{prefix}type = 'related' "
        f"AND (instr({meta}, 'implicit_recall_feedback') OR instr({meta}, '{bs}')) "
        f"AND json_valid({meta}) "
        f"AND {pure_implicit}"
    )


_UNCOMPACTED_RECALL_EVENT_SQL = (
    "results != '[]' OR recall_map IS NOT NULL OR ambient_context != '{}' "
    "OR resolved_scopes != '[]' OR agent IS NOT NULL OR task IS NOT NULL "
    "OR session_id IS NOT NULL OR transport_session_id IS NOT NULL OR task_pattern IS NOT NULL"
)

_RETIRED_RECALL_EVENT_INDEXES: tuple[str, ...] = (
    "idx_recall_pending_agent",
    "idx_recall_events_fingerprint_created",
    "idx_recall_events_session_pending_created",
    "idx_recall_events_requested_scope_pending_created",
    "idx_recall_events_scope_pending_created",
    "idx_recall_pending_transport",
    "idx_recall_pending_session",
)

_RECALL_EVENT_CANONICAL_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_recall_events_created",
        "CREATE INDEX idx_recall_events_created ON recall_events(created_at)",
    ),
    (
        "idx_recall_events_id_created",
        "CREATE UNIQUE INDEX idx_recall_events_id_created ON recall_events(id, created_at)",
    ),
    (
        "idx_recall_events_transport_created",
        "CREATE INDEX idx_recall_events_transport_created "
        "ON recall_events(transport_session_id, created_at) WHERE transport_session_id IS NOT NULL",
    ),
    (
        "idx_recall_events_session_created",
        "CREATE INDEX idx_recall_events_session_created "
        "ON recall_events(session_id, created_at) WHERE session_id IS NOT NULL",
    ),
    # One entry per event: count open events by scope, read closed results by application time.
    (
        "idx_recall_pending_scope",
        "CREATE INDEX idx_recall_pending_scope ON recall_events(scope) WHERE feedback_applied IS NOT 1",
    ),
    (
        "idx_recall_feedback_time_scope",
        "CREATE INDEX idx_recall_feedback_time_scope "
        "ON recall_events(feedback_applied_at, scope) WHERE feedback_applied = 1",
    ),
    (
        "idx_recall_pending_task_session",
        "CREATE INDEX idx_recall_pending_task_session "
        "ON recall_events(COALESCE(task, ''), COALESCE(session_id, ''), created_at) "
        "WHERE feedback_applied = 0 AND (COALESCE(task, '') != '' OR COALESCE(session_id, '') != '')",
    ),
    (
        "idx_recall_pending_transport_session",
        "CREATE INDEX idx_recall_pending_transport_session "
        "ON recall_events(transport_session_id, created_at) "
        "WHERE feedback_applied = 0 "
        "AND transport_session_id IS NOT NULL AND transport_session_id != '' "
        "AND (session_id IS NULL OR session_id = '')",
    ),
    (
        "idx_recall_pending_transport_task_session",
        "CREATE INDEX idx_recall_pending_transport_task_session "
        "ON recall_events(transport_session_id, COALESCE(session_id, ''), created_at) "
        "WHERE feedback_applied = 0 "
        "AND transport_session_id IS NOT NULL AND transport_session_id != '' "
        "AND (task IS NULL OR task = '')",
    ),
)


class _ReverseOrder:
    """Invert ordering for tie-break keys inside a Python min-heap."""

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        self.value = value

    def __lt__(self, other: "_ReverseOrder") -> bool:
        return self.value > other.value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ReverseOrder) and self.value == other.value


_REVERSE_CONNECTION_TYPES: dict[str, _ReverseOrder] = {
    conn_type: _ReverseOrder(conn_type) for conn_type in CONNECTION_TYPES
}
#: Context fields consulted by recall-map stage 1, in precedence order.
RECALL_MAP_STRUCTURAL_FIELDS: tuple[str, ...] = (
    "procedure_id",
    "lesson_kind",
    "type",
    "topic",
    "task_pattern",
)
#: Context fields recall-map stage 2 reads paths out of.
RECALL_MAP_PATH_FIELDS: tuple[str, ...] = (
    "files",
    "file",
    "paths",
    "path",
    "files_seen",
    "files_owned",
    "files_read",
    "files_evidence",
)
#: Context and provenance keys consulted for machine-journal classification.
RECALL_MAP_JOURNAL_KEYS: tuple[str, ...] = (
    "kind",
    "type",
    "lesson_kind",
    "record_kind",
)
RECALL_MAP_CONTEXT_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys((
        *RECALL_MAP_STRUCTURAL_FIELDS,
        *RECALL_MAP_PATH_FIELDS,
        *RECALL_MAP_JOURNAL_KEYS,
    ))
)
RECALL_MAP_PROVENANCE_KEYS: tuple[str, ...] = RECALL_MAP_JOURNAL_KEYS
SCHEMA_DEDUP_PROVENANCE_KEYS: tuple[str, ...] = (
    "strategy",
    "procedure_key",
)
SCHEMA_DEDUP_CONTEXT_KEYS: tuple[str, ...] = (
    "procedure_key",
    "task_pattern",
    "procedure_id",
)
_SESSION_SCOPE_PREFIX = "session:"
_SESSION_SCOPE_UPPER = "session;"

# Keep malformed edge metadata in the candidate set. The reader's json_extract
# must still raise for a matching endpoint, while index creation and unrelated
# writes need to succeed on databases containing such rows.
_DUPLICATE_CANDIDATE_SQL = """CASE WHEN json_valid(metadata)
    THEN json_extract(metadata, '$.kind') = 'duplicate_content' ELSE 1 END"""

CHUNK_EMBEDDING_TABLE = "node_chunk_embeddings"
QUERY_ANCHOR_TABLE = "query_anchors"
QUERY_ANCHOR_EDGE_TABLE = "query_anchor_edges"
RECALL_ATTESTATION_TABLE = "recall_attestations"
RECALL_HISTORY_EVENT_TABLE = "recall_history_events"
RECALL_HISTORY_RESULT_TABLE = "recall_history_result_nodes"
RECALL_DELIVERY_HISTORY_TABLE = "recall_delivery_history"
RECALL_DELIVERY_HISTORY_STATE_TABLE = "recall_delivery_history_state"
RECALL_LOOKUP_EVENT_TABLE = "recall_lookup_events"
TRANSCRIPT_GROUNDING_TABLE = "transcript_grounding_verdicts"
RECALL_CREDIT_LEDGER_TABLE = "recall_credit_ledger"
RECALL_EXPLICIT_CREDIT_TABLE = "recall_explicit_credit"
RECALL_FEEDBACK_MARKS_TABLE = "recall_feedback_marks"
QUERY_IRRELEVANCE_TABLE = "query_irrelevance"
CONSOLIDATION_EMBEDDING_TABLE = "consolidation_embeddings"
#: Every basis a (recall event, node) credit can be claimed under. The first
#: two live in ``recall_credit_ledger``, whose CHECK cannot be widened without
#: a table rebuild; ``explicit`` lives in ``recall_explicit_credit`` and the
#: once-per-pair rule is enforced across both tables. See the note on
#: ``_RECALL_EXPLICIT_CREDIT_SCHEMA_SQL``.
RECALL_CREDIT_BASES: tuple[str, ...] = ("grounded", "lookup", "explicit")

# Frozen by artifacts/recall-map/prereg.json and
# artifacts/recall-map/relevance/policy.json.  Keep these literals local to
# storage: the history ledger is the production reconstruction of those
# delivery/outcome definitions, not a generic record of every result.
RECALL_DELIVERY_HISTORY_HORIZON_HOURS = 24
RECALL_DELIVERY_HISTORY_HEAD_CUT = 3
RECALL_DELIVERY_HISTORY_ITEMS_PER_EVENT = 6
MAX_RECALL_HISTORY_DELIVERIES_PER_NODE = 1024
#: Bumped to 2 when ``lookup_consumed`` joined the ledger: an existing file's
#: rows carry no lookup outcome at all, and silently reading a missing column as
#: "absent" is the one answer the tri-state exists to forbid. The bump makes
#: every pre-existing file re-derive through
#: :meth:`MemoryStore._backfill_recall_delivery_history`, which marks every
#: window that closed before the first recorded lookup NULL.
_RECALL_DELIVERY_HISTORY_FORMAT = 2
#: numpy dtype string for a stored chunk BLOB. Part of the read contract that
#: the vector channel consumes: ``np.frombuffer(blob, dtype=CHUNK_EMBEDDING_DTYPE)``.
CHUNK_EMBEDDING_DTYPE = "<f4"
CHUNK_EMBEDDING_ITEMSIZE = 4

#: SQL literal for the ASCII whitespace set, for TRIM(x, chars): SQLite's
#: one-argument TRIM strips spaces and nothing else.
_SQL_WHITESPACE = "' ' || CHAR(9) || CHAR(10) || CHAR(11) || CHAR(12) || CHAR(13)"

# Revisions share metadata's transaction with the chunk rows. Empty scopes keep
# their revision so deleting and repopulating a scope cannot reuse an identity.
_CHUNK_SCOPE_REVISION_PREFIX = "chunk_scope_revision:"
_PENDING_SCOPE_REVISION_PREFIX = "pending_scope_revision:"
_CHUNK_SCOPE_REVISION_FORMAT = "chunk_scope_revision_format"
_CHUNK_SCOPE_REVISION_VERSION = "6"
# Formats that kept a valid all-scope pending counter but no per-scope one.
_LEGACY_CHUNK_SCOPE_REVISION_VERSIONS = ("4", "5")


def _chunk_revision_write(scopes: str, *, chunked_ids: str | None = None) -> str:
    # Every source mutation affects repair discovery, including chunkless
    # sources, so both the all-scope counter and the mutated scopes' pending
    # revisions advance. Vector scope revisions advance only when the affected
    # source holds chunks; chunkless sources have no vectors to invalidate.
    has_chunks = (
        f"AND EXISTS (SELECT 1 FROM node_chunk_embeddings WHERE node_id IN ({chunked_ids}))"
        if chunked_ids else ""
    )
    # changes() counts the scope rows touched by the immediately preceding upsert.
    return f"""UPDATE metadata SET value = value + 1 WHERE key = 'pending_chunk_revision';
        INSERT INTO metadata (key, value)
        SELECT '{_PENDING_SCOPE_REVISION_PREFIX}' || scope, 1 FROM ({scopes})
        WHERE scope IS NOT NULL GROUP BY scope
        ON CONFLICT(key) DO UPDATE SET value = value + 1;
        INSERT INTO metadata (key, value)
        SELECT '{_CHUNK_SCOPE_REVISION_PREFIX}' || scope, 1 FROM ({scopes})
        WHERE scope IS NOT NULL {has_chunks} GROUP BY scope
        ON CONFLICT(key) DO UPDATE SET value = value + 1;
        UPDATE metadata SET value = value + 1
        WHERE changes() > 0 AND key = 'map_chunk_revision';"""


# BEFORE INSERT also observes a row displaced by REPLACE: SQLite need not run
# its DELETE triggers when recursive_triggers is off. Both scopes must advance.
_CHUNK_CORPUS_TRIGGERS = (
    f"""CREATE TRIGGER chunk_corpus_insert
    BEFORE INSERT ON node_chunk_embeddings BEGIN
        {_chunk_revision_write("SELECT scope FROM nodes WHERE id = NEW.node_id OR id IN (SELECT node_id FROM node_chunk_embeddings WHERE id = NEW.id OR rowid = NEW.rowid)")}
    END""",
    f"""CREATE TRIGGER chunk_corpus_delete
    AFTER DELETE ON node_chunk_embeddings
    WHEN EXISTS (SELECT 1 FROM nodes WHERE id = OLD.node_id AND decayed = 0)
    BEGIN
        {_chunk_revision_write("SELECT scope FROM nodes WHERE id = OLD.node_id AND decayed = 0")}
    END""",
    f"""CREATE TRIGGER chunk_corpus_update
    BEFORE UPDATE OF id, rowid, oid, _rowid_, node_id, chunk_index, embedding, encoder_id, content_fingerprint ON node_chunk_embeddings
    WHEN OLD.id IS NOT NEW.id OR OLD.rowid IS NOT NEW.rowid OR OLD.node_id IS NOT NEW.node_id
        OR OLD.content_fingerprint IS NOT NEW.content_fingerprint
        OR OLD.encoder_id IS NOT NEW.encoder_id
        OR OLD.chunk_index IS NOT NEW.chunk_index
        OR OLD.embedding IS NOT NEW.embedding
    BEGIN
        {_chunk_revision_write("SELECT scope FROM nodes WHERE id IN (OLD.node_id, NEW.node_id) OR id IN (SELECT node_id FROM node_chunk_embeddings WHERE id = NEW.id OR rowid = NEW.rowid)")}
    END""",
)

_CHUNK_MEMBERSHIP_TRIGGERS = (
    f"""CREATE TRIGGER chunk_corpus_membership
    BEFORE UPDATE OF id, rowid, oid, _rowid_, scope, decayed, content_fingerprint, content ON nodes
    WHEN OLD.id IS NOT NEW.id OR OLD.rowid IS NOT NEW.rowid OR OLD.scope IS NOT NEW.scope
        OR OLD.decayed IS NOT NEW.decayed OR OLD.content_fingerprint IS NOT NEW.content_fingerprint
        OR OLD.content IS NOT NEW.content
    BEGIN
        {_chunk_revision_write("SELECT OLD.scope AS scope UNION SELECT NEW.scope UNION SELECT scope FROM nodes WHERE id = NEW.id OR rowid = NEW.rowid", chunked_ids="SELECT OLD.id UNION SELECT NEW.id UNION SELECT id FROM nodes WHERE rowid = NEW.rowid")}
    END""",
    f"""CREATE TRIGGER chunk_corpus_node_delete
    BEFORE DELETE ON nodes
    BEGIN
        {_chunk_revision_write("SELECT OLD.scope AS scope", chunked_ids="SELECT OLD.id")}
    END""",
    f"""CREATE TRIGGER chunk_corpus_node_insert
    BEFORE INSERT ON nodes
    BEGIN
        {_chunk_revision_write("SELECT scope FROM nodes WHERE id = NEW.id OR rowid = NEW.rowid UNION SELECT NEW.scope", chunked_ids="SELECT NEW.id UNION SELECT id FROM nodes WHERE rowid = NEW.rowid")}
    END""",
)

# Independent of chunks: anchor membership and vectors have their own revision.
# INSERT/DELETE also cover SQL replacement, whose implicit deletion need not
# fire a DELETE trigger when SQLite recursive_triggers is disabled.
_QUERY_ANCHOR_CORPUS_TRIGGERS = (
    """CREATE TRIGGER query_anchor_corpus_insert
    AFTER INSERT ON query_anchors BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'query_anchor_revision';
    END
    """.strip(),
    """CREATE TRIGGER query_anchor_corpus_delete
    AFTER DELETE ON query_anchors BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'query_anchor_revision';
    END
    """.strip(),
    """CREATE TRIGGER query_anchor_corpus_update
    AFTER UPDATE OF id, rowid, oid, _rowid_, scope, fingerprint, query, dimensions, embedding,
                    encoder_id, decayed ON query_anchors
    WHEN OLD.id IS NOT NEW.id OR OLD.rowid IS NOT NEW.rowid OR OLD.scope IS NOT NEW.scope
        OR OLD.fingerprint IS NOT NEW.fingerprint OR ((OLD.decayed = 0 OR NEW.decayed = 0) AND (
            OLD.query IS NOT NEW.query OR OLD.encoder_id IS NOT NEW.encoder_id
            OR OLD.dimensions IS NOT NEW.dimensions OR OLD.embedding IS NOT NEW.embedding
            OR OLD.decayed IS NOT NEW.decayed
        ))
    BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'query_anchor_revision';
    END
    """.strip(),
)


# Text postings depend on scope and encoder. The bare prefix also versions
# the single unlabelled vector matrix. BEFORE sees rows displaced by REPLACE.
_ANCHOR_TEXT_PREFIX = "anchor_text_revision:"
_ANCHOR_TEXT_SCOPED = _ANCHOR_TEXT_PREFIX + "/"
_DISPLACED_ANCHOR_SPACES = """
    SELECT scope, encoder_id FROM query_anchors WHERE decayed = 0 AND
        (id = NEW.id OR rowid = NEW.rowid OR (scope = NEW.scope AND fingerprint = NEW.fingerprint))
"""


def _anchor_text_revision_write(spaces: str) -> str:
    return f"""INSERT INTO metadata (key, value)
        SELECT key, 1 FROM (
            WITH affected AS ({spaces})
            SELECT '{_ANCHOR_TEXT_SCOPED}' || hex(scope) || ':' || IFNULL(':' || encoder_id, '') AS key
            FROM affected
            UNION SELECT '{_ANCHOR_TEXT_PREFIX}' FROM affected WHERE encoder_id IS NULL
        ) WHERE true
        ON CONFLICT(key) DO UPDATE SET value = value + 1;"""


_LIVE_NEW_SPACE = "SELECT NEW.scope AS scope, NEW.encoder_id AS encoder_id WHERE NEW.decayed = 0"
_LIVE_OLD_SPACE = "SELECT OLD.scope AS scope, OLD.encoder_id AS encoder_id WHERE OLD.decayed = 0"
_ANCHOR_TEXT_TRIGGERS = (
    f"""CREATE TRIGGER anchor_text_insert BEFORE INSERT ON query_anchors BEGIN
        {_anchor_text_revision_write(f"{_LIVE_NEW_SPACE} UNION ALL {_DISPLACED_ANCHOR_SPACES}")}
    END""",
    f"""CREATE TRIGGER anchor_text_delete BEFORE DELETE ON query_anchors BEGIN
        {_anchor_text_revision_write(_LIVE_OLD_SPACE)}
    END""",
    f"""CREATE TRIGGER anchor_text_update
    BEFORE UPDATE OF id, rowid, oid, _rowid_, scope, fingerprint, query, encoder_id, decayed ON query_anchors
    WHEN OLD.id IS NOT NEW.id OR OLD.rowid IS NOT NEW.rowid OR OLD.scope IS NOT NEW.scope
        OR OLD.fingerprint IS NOT NEW.fingerprint OR OLD.query IS NOT NEW.query
        OR OLD.encoder_id IS NOT NEW.encoder_id OR OLD.decayed IS NOT NEW.decayed
    BEGIN
        {_anchor_text_revision_write(f"{_LIVE_NEW_SPACE} UNION ALL {_LIVE_OLD_SPACE} UNION ALL {_DISPLACED_ANCHOR_SPACES}")}
    END""",
)


# The unlabelled text counter covers membership, including displaced rows.
# Track in-place vector edits separately so text postings can still be reused.
_UNLABELLED_VECTOR_TRIGGER = """CREATE TRIGGER unlabelled_anchor_vector_update
    AFTER UPDATE OF embedding, dimensions ON query_anchors
    WHEN NEW.encoder_id IS NULL AND NEW.decayed = 0 AND
        (OLD.embedding IS NOT NEW.embedding OR OLD.dimensions IS NOT NEW.dimensions)
    BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'unlabelled_anchor_vector_revision';
    END"""


# Narrow domain revisions for in-memory read caches (_ActiveNodeMeta,
# _SchemaTriggersCache, _schema_dedup_cache, _SupersedesIndex,
# _RecallGraphEdgeCache). Unrelated writes (recall telemetry, feedback marks,
# query anchors, retrieval weights, node access_count/last_accessed/updated_at)
# leave these counters untouched so read caches survive hot-path writes without
# connection-global total_changes invalidation.
_ACTIVE_NODE_META_REVISION_KEY = "active_node_meta_revision"
_SCHEMA_NODE_META_REVISION_KEY = "schema_node_meta_revision"
_CONNECTIONS_REVISION_KEY = "connections_revision"
_READ_CACHE_REVISION_KEYS = (
    _ACTIVE_NODE_META_REVISION_KEY,
    _SCHEMA_NODE_META_REVISION_KEY,
    _CONNECTIONS_REVISION_KEY,
)

_READ_CACHE_REVISION_TRIGGERS = (
    """CREATE TRIGGER active_node_meta_insert
    AFTER INSERT ON nodes BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'active_node_meta_revision';
    END""",
    """CREATE TRIGGER active_node_meta_delete
    AFTER DELETE ON nodes BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'active_node_meta_revision';
    END""",
    """CREATE TRIGGER active_node_meta_update
    AFTER UPDATE OF id, rowid, oid, _rowid_, scope, decayed, confidence, usefulness_score ON nodes
    WHEN OLD.id IS NOT NEW.id OR OLD.rowid IS NOT NEW.rowid
        OR OLD.scope IS NOT NEW.scope OR OLD.decayed IS NOT NEW.decayed
        OR OLD.confidence IS NOT NEW.confidence OR OLD.usefulness_score IS NOT NEW.usefulness_score
    BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'active_node_meta_revision';
    END""",
    """CREATE TRIGGER schema_node_meta_insert
    BEFORE INSERT ON nodes
    WHEN NEW.level IN ('concept', 'schema')
        OR EXISTS (SELECT 1 FROM nodes WHERE (id = NEW.id OR rowid = NEW.rowid) AND level IN ('concept', 'schema'))
    BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'schema_node_meta_revision';
    END""",
    """CREATE TRIGGER schema_node_meta_delete
    AFTER DELETE ON nodes
    WHEN OLD.level IN ('concept', 'schema')
    BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'schema_node_meta_revision';
    END""",
    """CREATE TRIGGER schema_node_meta_update
    BEFORE UPDATE OF id, rowid, oid, _rowid_, level, scope, decayed, context, provenance, source_traces ON nodes
    WHEN (OLD.level IN ('concept', 'schema') OR NEW.level IN ('concept', 'schema')
          OR EXISTS (SELECT 1 FROM nodes WHERE (id = NEW.id OR rowid = NEW.rowid) AND level IN ('concept', 'schema')))
        AND (OLD.id IS NOT NEW.id OR OLD.rowid IS NOT NEW.rowid OR OLD.level IS NOT NEW.level
             OR OLD.scope IS NOT NEW.scope OR OLD.decayed IS NOT NEW.decayed
             OR OLD.context IS NOT NEW.context OR OLD.provenance IS NOT NEW.provenance
             OR OLD.source_traces IS NOT NEW.source_traces)
    BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'schema_node_meta_revision';
    END""",
    """CREATE TRIGGER connections_revision_insert
    AFTER INSERT ON connections BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'connections_revision';
    END""",
    """CREATE TRIGGER connections_revision_delete
    AFTER DELETE ON connections BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'connections_revision';
    END""",
    """CREATE TRIGGER connections_revision_update
    AFTER UPDATE ON connections BEGIN
        UPDATE metadata SET value = value + 1 WHERE key = 'connections_revision';
    END""",
)

_ACTIVE_SCOPE_SOURCE_INDEX_SQL = """CREATE INDEX idx_nodes_active_scope_source
                    ON nodes(scope, id, content_fingerprint, level)
                    WHERE decayed = 0"""

_QUERY_ANCHOR_SCOPE_ACTIVE_INDEX_SQL = """CREATE INDEX idx_query_anchors_scope_active
        ON query_anchors(scope, encoder_id, dimensions, id)
        WHERE decayed = 0"""


def install_derived_only_authorizer(
    conn: sqlite3.Connection, *, corpus: Literal["chunks", "anchors"]
) -> None:
    """Restrict maintenance to one derived corpus and its schema-owned revision.

    Install after MemoryStore migrations. Reads and transactions remain open;
    direct knowledge/metadata writes, foreign trigger writes and DDL are denied.
    The same trigger SQL creates the schema and establishes its permitted effects.
    Check it when SQLite prepares a write, including after a schema change forces
    re-preparation. A trigger name alone cannot authorize a metadata update.
    """

    if corpus == "chunks":
        tables = {CHUNK_EMBEDDING_TABLE}
        triggers = (*_CHUNK_CORPUS_TRIGGERS, *_CHUNK_MEMBERSHIP_TRIGGERS)
        revision_key = _CHUNK_SCOPE_REVISION_FORMAT
    elif corpus == "anchors":
        tables = {QUERY_ANCHOR_TABLE, QUERY_ANCHOR_EDGE_TABLE}
        triggers = (*_QUERY_ANCHOR_CORPUS_TRIGGERS, *_ANCHOR_TEXT_TRIGGERS, _UNLABELLED_VECTOR_TRIGGER)
        revision_key = "query_anchor_revision"
    else:
        raise ValueError(f"unknown derived corpus: {corpus!r}")

    expected = {sql.split()[2]: sql for sql in triggers}
    placeholders = ",".join("?" for _ in expected)
    writes = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}
    read_and_transaction_actions = {
        sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT, sqlite3.SQLITE_RECURSIVE,
    }

    def revision_schema_matches() -> bool:
        actual = dict(conn.execute(
            f"SELECT name, sql FROM main.sqlite_master "
            f"WHERE type = 'trigger' AND name IN ({placeholders})",
            tuple(expected),
        ))
        # SQLite's source argument does not distinguish main from TEMP triggers.
        shadow = conn.execute(
            f"SELECT 1 FROM temp.sqlite_master "
            f"WHERE type = 'trigger' AND name IN ({placeholders}) LIMIT 1",
            tuple(expected),
        ).fetchone()
        revision = conn.execute(
            "SELECT value FROM main.metadata WHERE key = ?", (revision_key,)
        ).fetchone()
        return (
            actual == expected and shadow is None and revision is not None
            and (corpus != "chunks" or revision[0] == _CHUNK_SCOPE_REVISION_VERSION)
        )

    def authorizer(
        action: int,
        table: str | None,
        column: str | None,
        database: str | None,
        source: str | None,
    ) -> int:
        if action in writes:
            if database == "main":
                fingerprint_update = (
                    corpus == "chunks" and table == "nodes"
                    and action == sqlite3.SQLITE_UPDATE and column == "content_fingerprint"
                )
                if (table in tables or fingerprint_update) and source is None and revision_schema_matches():
                    return sqlite3.SQLITE_OK
                if (
                    table == "metadata" and source in expected
                    and (
                        (action == sqlite3.SQLITE_UPDATE and column == "value")
                        or (action == sqlite3.SQLITE_INSERT and (corpus == "chunks" or source.startswith("anchor_text_")))
                    )
                ):
                    return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action in read_and_transaction_actions:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            # FTS5 checks data_version while reading its index.
            if table == "table_info" or (table == "data_version" and column is None):
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)


#: Query-anchor DDL (schema v7). Held as one constant because it has two
#: callers that must never drift apart: ``_initialize_schema`` runs it so a
#: fresh database gets the tables, and ``_migrate_pre_v7_schema`` runs it so a
#: pre-v7 file gets exactly the same objects. ``_migrate_pre_v6_schema``'s
#: docstring records why a second hand-written copy of a table's DDL inside the
#: migration is the wrong shape: two copies to keep in step. Purely additive —
#: it touches no existing table, so the ``nodes`` and ``connections`` DDL that a
#: 500 MB live database already carries (with its baked-in ``level`` and
#: ``type`` CHECK constraints) stays byte-identical.
_QUERY_ANCHOR_SCHEMA_SQL = """
    -- Query anchors (schema v7): the graph's entry from query space. One row
    -- is one remembered *question* — the operator's own words, embedded by the
    -- same model and packed the same way as node chunks — so a repeat of a
    -- situation is found by "query <-> past query" instead of
    -- "query <-> node content", which measurement puts at 0.10-0.27 across
    -- languages while the query-to-query match sits at ~0.92.
    --
    -- `scope` is the consuming recall event's scope and an anchor never
    -- crosses it. `fingerprint` is storage.recall_fingerprint(query, scope),
    -- the exact-match dedup key that recall_events already stamps; UNIQUE with
    -- the scope so the same question in two scopes stays two anchors.
    -- `dimensions` is recorded rather than inferred from the BLOB's byte
    -- length, for the reason unpack_chunk_embedding states: a length-derived
    -- width cannot tell a truncated write from a short vector.
    -- Decay is soft, like a node's, so a quiet anchor stops matching without
    -- taking its learned edges with it.
    CREATE TABLE IF NOT EXISTS query_anchors (
        id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        query TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        dimensions INTEGER NOT NULL CHECK (dimensions > 0),
        embedding BLOB NOT NULL,
        reinforcement_count INTEGER NOT NULL DEFAULT 0,
        usefulness_score REAL NOT NULL DEFAULT 0.0,
        decayed INTEGER NOT NULL DEFAULT 0 CHECK (decayed IN (0, 1)),
        decay_reason TEXT,
        first_seen TEXT NOT NULL,
        last_matched_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        encoder_id TEXT,
        UNIQUE(scope, fingerprint)
    );

    -- Weighted anchor -> node edges. Bipartite by construction: `anchor_id`
    -- only ever names a query_anchors row and `target_id` only ever a nodes
    -- row, so no anchor edge can be a self-loop or close a cycle. `hits`
    -- counts reinforcements separately from `weight` so accumulation stays
    -- visible after the weight saturates at 1.0.
    CREATE TABLE IF NOT EXISTS query_anchor_edges (
        anchor_id TEXT NOT NULL REFERENCES query_anchors(id),
        target_id TEXT NOT NULL REFERENCES nodes(id),
        weight REAL NOT NULL DEFAULT 0.0,
        hits INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (anchor_id, target_id)
    );

    -- Covering (id, decayed) lookup so query_irrelevance maintenance checks
    -- anchor liveness without touching query_anchors embedding blobs.
    CREATE UNIQUE INDEX IF NOT EXISTS idx_query_anchors_id_decayed
        ON query_anchors(id, decayed);

    -- Edge migration drives off the target: "every anchor edge pointing at the
    -- node being superseded". PRIMARY KEY(anchor_id, target_id) leads with
    -- anchor_id and cannot serve that, so without this index every supersedes
    -- write would scan the whole edge table.
    CREATE INDEX IF NOT EXISTS idx_query_anchor_edges_target
        ON query_anchor_edges(target_id);
"""

#: Columns of ``query_anchors`` in DDL order, for the pre-v7 ALTER TABLE guard.
_QUERY_ANCHOR_COLUMNS: tuple[tuple[str, str], ...] = (
    ("reinforcement_count", "INTEGER NOT NULL DEFAULT 0"),
    ("usefulness_score", "REAL NOT NULL DEFAULT 0.0"),
    ("decayed", "INTEGER NOT NULL DEFAULT 0"),
    ("decay_reason", "TEXT"),
    ("last_matched_at", "TEXT"),
)

#: Columns of ``query_anchor_edges`` that a partial earlier rollout could lack.
_QUERY_ANCHOR_EDGE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("weight", "REAL NOT NULL DEFAULT 0.0"),
    ("hits", "INTEGER NOT NULL DEFAULT 0"),
)

#: Grounded-usage attestation ledger DDL (schema v8). Held as one constant for
#: the same reason ``_QUERY_ANCHOR_SCHEMA_SQL`` is: whatever creates this table
#: must create exactly one shape. Right now that is a single caller,
#: ``_initialize_schema``, and there is deliberately **no**
#: ``_migrate_pre_v8_schema``:
#:
#: ``_initialize_schema`` runs its ``CREATE TABLE IF NOT EXISTS`` script on
#: *every* open, so a v7-era file gains ``recall_attestations`` the moment it is
#: reopened by this build — a migration method that only ran ``CREATE TABLE IF
#: NOT EXISTS`` would be dead code. The v6 and v7 migrations exist for the two
#: things that script genuinely cannot do: repair an index whose partial
#: predicate names a dropped column (v6), and ``ALTER TABLE ... ADD COLUMN`` a
#: table that a partial earlier rollout already created short (v7). Neither
#: applies here: ``recall_attestations`` is a brand-new table that has never
#: shipped in any other shape, so no deployed database can carry a short
#: version of it. If a future release adds a column, *that* release adds the
#: ``ALTER TABLE`` guard — the ``CREATE`` half stays here, never copied.
#: ``tests/test_usage_attestation.py`` pins the reopen behaviour by dropping the
#: table from a live file and reopening it.
#:
#: Strictly additive, like v7: one new table touching no existing one, so the
#: ``nodes``/``connections`` DDL a large live database already carries stays
#: byte-identical.
_RECALL_ATTESTATION_SCHEMA_SQL = """
    -- Grounded-usage attestations (schema v8): the idempotency ledger for the
    -- retroactive credit path (living_memory.attestation). One row is one
    -- graded submission of session-artifact evidence against one recall event.
    --
    -- UNIQUE(recall_event_id, evidence_sha256) is the whole point: the same
    -- (event, evidence) pair is graded and credited exactly once, however many
    -- times an offline extractor is re-run over the same transcript. The row is
    -- claimed *before* any credit is applied, so a crash mid-apply leaves the
    -- key taken and the retry replays instead of double-crediting.
    --
    -- `containments` is the full per-result verdict the server computed
    -- (node_id, rank, containment, grounded, evidence_index) — recorded rather
    -- than recomputed so a replay returns the same numbers the credited run
    -- did, even after the graded nodes decay or their content changes.
    -- `agent`/`task`/`session_id`/`transport_session_id`/`source_session_key`
    -- are audit only: they say who attested and which finished session the
    -- evidence came from. They are never a gate. The offline extractor connects
    -- with a new transport session id by construction, so a same-session check
    -- would break the feature outright; honesty comes from the server
    -- recomputing containment over its own copy of the event's results.
    CREATE TABLE IF NOT EXISTS recall_attestations (
        id TEXT PRIMARY KEY,
        recall_event_id TEXT NOT NULL REFERENCES recall_events(id),
        evidence_sha256 TEXT NOT NULL,
        evidence_items INTEGER NOT NULL,
        evidence_chars INTEGER NOT NULL,
        min_containment REAL NOT NULL,
        containments TEXT NOT NULL DEFAULT '[]',
        grounded_node_ids TEXT NOT NULL DEFAULT '[]',
        anchor_ids TEXT NOT NULL DEFAULT '[]',
        credited INTEGER NOT NULL DEFAULT 0 CHECK (credited IN (0, 1)),
        closed INTEGER NOT NULL DEFAULT 0 CHECK (closed IN (0, 1)),
        closed_by_attestation INTEGER NOT NULL DEFAULT 0
            CHECK (closed_by_attestation IN (0, 1)),
        feedback_trace_id TEXT REFERENCES nodes(id),
        agent TEXT,
        task TEXT,
        session_id TEXT,
        transport_session_id TEXT,
        source_session_key TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(recall_event_id, evidence_sha256)
    );

    -- Audit driver: "everything attested out of one finished session". The
    -- UNIQUE index above already serves the per-event probe the write path
    -- makes, and cannot serve this one.
    CREATE INDEX IF NOT EXISTS idx_recall_attestations_source_session
        ON recall_attestations(source_session_key, created_at DESC)
        WHERE source_session_key IS NOT NULL;
"""

# Frozen recall-map relevance history (additive to schema v8).  The three data tables are
# deliberately normalized instead of reparsing recall_events JSON in the map
# builder:
#
# * recall_history_events preserves every possible consumer, including an
#   event with no result ids (its mere presence suppresses scope/task fallback
#   when its transport matches);
# * recall_history_result_nodes preserves the node-id limb of consumption;
# * recall_delivery_history contains the union, per event, of the organic tail
#   and delivered map medoids.  The PRIMARY KEY implements the evaluator's
#   per-event de-duplication when a node appears in both sources.
#
# ``transport_matched`` must stay separate from the two consumed bits.  The
# frozen rule is transport first and scope/task only when no later transport
# event exists, so a later transport near-miss can invalidate an earlier
# fallback hit.  Storing only one eager ``consumed`` bit would make that case
# irrecoverable.
#
# ``recall_lookup_events`` and the ``lookup_consumed`` column are the fourth
# table's exogenous counterpart.  The three columns above all resolve to "a
# later *recall* returned this node again", which is the ranker's own echo: a
# schema that the trigger boost mixes into nearly every recall satisfies them
# forever without anybody reading it.  An id-fetch of a specific ULID through
# ``memory_lookup`` is the one act only a reader performs, so it is recorded
# separately and correlated separately.
_RECALL_DELIVERY_HISTORY_SCHEMA_SQL = f"""
    -- A map can be attached after other recalls or lookups have committed.
    -- SQLite assigns positions inside the transaction that records each action.
    CREATE TABLE IF NOT EXISTS recall_map_observations (
        position INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        event_id TEXT NOT NULL,
        work_key TEXT,
        offered_at TEXT,
        UNIQUE(action, event_id)
    );
    CREATE INDEX IF NOT EXISTS idx_recall_map_offers
        ON recall_map_observations(work_key, position) WHERE action = 'offer';
    CREATE INDEX IF NOT EXISTS idx_recall_map_offers_time
        ON recall_map_observations(offered_at)
        WHERE action = 'offer' AND offered_at IS NOT NULL;

    CREATE TABLE IF NOT EXISTS {RECALL_HISTORY_EVENT_TABLE} (
        recall_event_id TEXT PRIMARY KEY REFERENCES recall_events(id),
        occurred_at TEXT NOT NULL,
        transport_session_id TEXT,
        scope TEXT NOT NULL,
        task TEXT
    );

    CREATE TABLE IF NOT EXISTS {RECALL_HISTORY_RESULT_TABLE} (
        recall_event_id TEXT NOT NULL
            REFERENCES {RECALL_HISTORY_EVENT_TABLE}(recall_event_id),
        node_id TEXT NOT NULL,
        PRIMARY KEY (recall_event_id, node_id)
    ) WITHOUT ROWID;

    CREATE TABLE IF NOT EXISTS {RECALL_DELIVERY_HISTORY_TABLE} (
        delivery_event_id TEXT NOT NULL
            REFERENCES {RECALL_HISTORY_EVENT_TABLE}(recall_event_id),
        node_id TEXT NOT NULL,
        delivered_at TEXT NOT NULL,
        outcome_end TEXT NOT NULL,
        transport_session_id TEXT,
        scope TEXT NOT NULL,
        task TEXT,
        transport_matched INTEGER NOT NULL DEFAULT 0
            CHECK (transport_matched IN (0, 1)),
        transport_consumed INTEGER NOT NULL DEFAULT 0
            CHECK (transport_consumed IN (0, 1)),
        fallback_consumed INTEGER NOT NULL DEFAULT 0
            CHECK (fallback_consumed IN (0, 1)),
        -- Tri-state on purpose: 1 followed, 0 observed-and-not-followed,
        -- NULL unobservable.  NULL is not a third flavour of "no": it is the
        -- honest answer for a window that closed before this server recorded
        -- lookups at all, and a reader that cannot tell the two apart would
        -- read a cold start as the whole corpus being ignored.
        lookup_consumed INTEGER
            CHECK (lookup_consumed IS NULL OR lookup_consumed IN (0, 1)),
        PRIMARY KEY (delivery_event_id, node_id)
    ) WITHOUT ROWID;

    -- One row per (id-fetch call, requested node id).  Missing ids are kept:
    -- the event records what was *asked for*, and asking for a node that is
    -- gone is still a follow of the card that offered it.  No foreign key to
    -- nodes for exactly that reason.
    CREATE TABLE IF NOT EXISTS {RECALL_LOOKUP_EVENT_TABLE} (
        lookup_event_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        occurred_at TEXT NOT NULL,
        transport_session_id TEXT,
        PRIMARY KEY (lookup_event_id, node_id)
    ) WITHOUT ROWID;

    CREATE TABLE IF NOT EXISTS {RECALL_DELIVERY_HISTORY_STATE_TABLE} (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        format_version INTEGER NOT NULL,
        complete INTEGER NOT NULL CHECK (complete IN (0, 1)),
        unavailable_reason TEXT,
        updated_at TEXT NOT NULL,
        CHECK (
            (complete = 1 AND unavailable_reason IS NULL)
            OR (complete = 0 AND unavailable_reason IS NOT NULL)
        )
    );

    -- Online outcome maintenance touches only the preceding 24-hour ranges
    -- compatible with the new event.
    CREATE INDEX IF NOT EXISTS idx_recall_delivery_history_transport_time
        ON {RECALL_DELIVERY_HISTORY_TABLE}(
            transport_session_id, delivered_at, outcome_end
        )
        WHERE transport_session_id IS NOT NULL;

    CREATE INDEX IF NOT EXISTS idx_recall_delivery_history_scope_task_time
        ON {RECALL_DELIVERY_HISTORY_TABLE}(scope, task, delivered_at, outcome_end)
        WHERE task IS NOT NULL;

    -- Covering time-ordered retention seek (WITHOUT ROWID leaves include PK).
    CREATE INDEX IF NOT EXISTS idx_recall_delivery_history_outcome_end
        ON {RECALL_DELIVERY_HISTORY_TABLE}(outcome_end);

    -- Late attach_recall_map calls resolve already-recorded consumers from
    -- these normalized rows without touching legacy JSON.
    CREATE INDEX IF NOT EXISTS idx_recall_history_events_transport_time
        ON {RECALL_HISTORY_EVENT_TABLE}(transport_session_id, occurred_at)
        WHERE transport_session_id IS NOT NULL;

    CREATE INDEX IF NOT EXISTS idx_recall_history_events_scope_task_time
        ON {RECALL_HISTORY_EVENT_TABLE}(scope, task, occurred_at)
        WHERE task IS NOT NULL;

    CREATE INDEX IF NOT EXISTS idx_recall_history_events_occurred
        ON {RECALL_HISTORY_EVENT_TABLE}(occurred_at);

    -- Both directions of the lookup correlation are range probes on this
    -- index: a new delivery asks "was this node fetched in (delivered_at,
    -- outcome_end]" and a new lookup asks the ledger the mirror question.
    CREATE INDEX IF NOT EXISTS idx_recall_lookup_events_node_time
        ON {RECALL_LOOKUP_EVENT_TABLE}(node_id, occurred_at);

    -- Serves the MIN(occurred_at) observability epoch alone.  The composite
    -- index above cannot: its leading column is node_id, so the earliest
    -- lookup overall is not at either of its ends.
    CREATE INDEX IF NOT EXISTS idx_recall_lookup_events_time
        ON {RECALL_LOOKUP_EVENT_TABLE}(occurred_at);
"""

#: Transcript-grounding verdict ledger (additive to schema v8; goal
#: transcript-grounding, phase 3). Public, unlike its v7/v8 siblings, because
#: it genuinely has a second caller outside this module:
#: ``living_memory.transcript_ledger.ensure_ledger_table`` runs the same
#: script so the offline importer can create the table on a database file the
#: redeployed server has not opened yet. One constant, two callers, exactly
#: one shape — the ``_QUERY_ANCHOR_SCHEMA_SQL`` rule.
#:
#: There is deliberately no ``_migrate_pre_v9_schema`` and no
#: ``SCHEMA_VERSION`` bump, for the reason recorded on
#: ``_RECALL_ATTESTATION_SCHEMA_SQL``: ``_initialize_schema`` runs ``CREATE
#: TABLE IF NOT EXISTS`` on every open, so that *is* the whole migration for
#: a brand-new table that has never shipped in any other shape, and there is
#: no version-keyed branch a bump could guard. Strictly additive: one table
#: and one index touching nothing that exists, so the ``nodes`` /
#: ``connections`` / ``recall_events`` DDL a live database already carries
#: stays byte-identical (``tests/test_transcript_ledger.py`` pins this
#: against master's fresh-database schema).
TRANSCRIPT_GROUNDING_SCHEMA_SQL = f"""
    -- Offline transcript-grounding verdicts (goal transcript-grounding,
    -- phase 3): one row is one graded delivery of one node by one recall
    -- event — the IDF-containment of the delivered content against the
    -- session transcript remainder AFTER the delivery instant, at the
    -- calibrated threshold behind `method_version`. Rows arrive only through
    -- scripts/transcript_ledger_import.py (living_memory.transcript_ledger);
    -- nothing on the live recall/remember path reads or writes this table.
    -- The phase-5 valve is the intended consumer, env-gated and shipped
    -- separately.
    --
    -- UNIQUE(recall_event_id, node_id, method_version) is the idempotency
    -- key: re-running the importer over the same verdict file replays
    -- instead of duplicating, and a re-grade under a *new* method_version
    -- lands beside the old rows instead of silently rewriting history. The
    -- importer never updates an existing row — a same-key row with different
    -- numbers is a method_version discipline violation, reported and not
    -- applied.
    --
    -- No foreign keys, deliberately (the recall_lookup_events rationale):
    -- verdicts are graded offline against a read-only snapshot, so by import
    -- time the event may be pruned or the node hard-deleted, and a
    -- `field = 'alt'` row names ids from the *other* host's store, which
    -- this file never carried. A row referencing nothing is still a valid
    -- measurement; this ledger is a record, never a gate.
    CREATE TABLE IF NOT EXISTS {TRANSCRIPT_GROUNDING_TABLE} (
        id TEXT PRIMARY KEY,
        recall_event_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        containment REAL NOT NULL CHECK (containment >= 0.0),
        grounded INTEGER NOT NULL CHECK (grounded IN (0, 1)),
        method_version TEXT NOT NULL,
        field TEXT NOT NULL CHECK (field IN ('local', 'alt')),
        delivered_at TEXT NOT NULL,
        graded_at TEXT NOT NULL,
        transcript_session_key TEXT NOT NULL,
        imported_at TEXT NOT NULL,
        UNIQUE(recall_event_id, node_id, method_version)
    );

    -- The phase-5 valve's read: "the graded verdicts for one node, newest
    -- first". The UNIQUE index leads with recall_event_id and cannot serve
    -- a per-node probe.
    CREATE INDEX IF NOT EXISTS idx_transcript_grounding_node_graded
        ON {TRANSCRIPT_GROUNDING_TABLE}(node_id, graded_at DESC);
"""

#: Recall credit ledger (additive to schema v8; goal feedback-usage-signal,
#: lookup-credit). One row per (recall event, node) pair that has been
#: *credited* — its usefulness and its scope's retrieval weights updated —
#: by whichever usage signal arrived first: the
#: consuming trace grounding the node's content (``basis = 'grounded'``,
#: ``source_id`` is the trace id) or a same-session ``memory_lookup`` of the
#: delivered id (``basis = 'lookup'``, ``source_id`` is the lookup event id).
#: ``UNIQUE(recall_event_id, node_id)`` is the whole dedup rule: the second
#: signal for a pair finds the row taken and applies nothing, so credit is at
#: most once per pair no matter which signal comes first, and the row says
#: which one did. Consumers compose the claim and numeric updates in one
#: store transaction, so a failed effect leaves the pair available to a later
#: eligible call. Optional query-anchor work is independent of numeric credit.
#:
#: Private like ``_RECALL_ATTESTATION_SCHEMA_SQL``: only ``_initialize_schema``
#: runs it. No ``_migrate_pre_v9_schema`` and no ``SCHEMA_VERSION`` bump, for
#: the reason recorded there and on ``TRANSCRIPT_GROUNDING_SCHEMA_SQL``:
#: ``CREATE TABLE IF NOT EXISTS`` on every open *is* the migration for a
#: brand-new table, and there is no version-keyed branch a bump could guard.
#: Strictly additive — one table, no index beyond the UNIQUE constraint's own
#: (which leads with ``recall_event_id`` and so serves the per-event read),
#: touching nothing that exists — so every DDL string a live database already
#: carries stays byte-identical.
_RECALL_CREDIT_LEDGER_SCHEMA_SQL = f"""
    -- No foreign keys, deliberately (the recall_lookup_events rationale): a
    -- lookup names ids the caller was handed, and by the time a closure or a
    -- late lookup claims a pair the event may be pruned or the node hard
    -- deleted. A row referencing nothing still records that the pair's
    -- credit was spent; this ledger is a guard against double credit, never
    -- a gate on the write that earned it.
    CREATE TABLE IF NOT EXISTS {RECALL_CREDIT_LEDGER_TABLE} (
        recall_event_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        basis TEXT NOT NULL CHECK (basis IN ('grounded', 'lookup')),
        source_id TEXT NOT NULL,
        credited_at TEXT NOT NULL,
        UNIQUE(recall_event_id, node_id)
    );
    CREATE INDEX IF NOT EXISTS idx_recall_credit_ledger_node_time
        ON {RECALL_CREDIT_LEDGER_TABLE}(node_id, credited_at DESC)
        WHERE basis = 'grounded';
"""

#: Explicit credit: a ``used`` mark an agent passed on memory_recall,
#: memory_remember or memory_teach (goal explicit-recall-feedback). A third
#: basis for the same once-per-(event, node) credit the ledger above guards.
#:
#: A side table rather than a rebuild of ``recall_credit_ledger``: that
#: table's ``CHECK (basis IN ('grounded', 'lookup'))`` cannot be altered in
#: place, and a copy/drop/rename rebuild would rewrite the live ledger on the
#: first open after deploy — not additive, and not reversible by rolling the
#: code back. The side table keeps every existing DDL string byte-identical
#: and is created like the ledger, ``CREATE TABLE IF NOT EXISTS`` on every
#: open. The price is that the dedup spans two tables:
#: :meth:`MemoryStore.claim_recall_credit` inserts into either one with a
#: single ``INSERT ... SELECT ... WHERE NOT EXISTS`` against the other, so
#: the check and the claim are one statement, one transaction, and at most
#: one of the two tables ever holds a given pair whichever basis arrives
#: first. Readers that only know the ledger (grounded|lookup) see explicit
#: credit as absent, which is what they measured before it existed.
_RECALL_EXPLICIT_CREDIT_SCHEMA_SQL = f"""
    -- No foreign keys, for the recall_credit_ledger reason: the row records
    -- that a pair's credit was spent, never gates the write that earned it.
    CREATE TABLE IF NOT EXISTS {RECALL_EXPLICIT_CREDIT_TABLE} (
        recall_event_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        credited_at TEXT NOT NULL,
        UNIQUE(recall_event_id, node_id)
    );
    CREATE INDEX IF NOT EXISTS idx_recall_explicit_credit_node_time
        ON {RECALL_EXPLICIT_CREDIT_TABLE}(node_id, credited_at DESC);
"""

#: Whole-content vectors the consolidation pass clusters traces by. Multi-window
#: nodes store per-window vectors in ``node_chunk_embeddings`` whose whole-text
#: vector is not any single chunk, so this table caches whole-content vectors
#: keyed by content fingerprint and encoder. Values are little-endian float32
#: (``pack_chunk_embedding``); readers also accept legacy float64 blobs so
#: existing stores stay compatible until compacted. Additive, created on every
#: open, no foreign keys, no SCHEMA_VERSION bump.
_CONSOLIDATION_EMBEDDING_SCHEMA_SQL = f"""
    CREATE TABLE IF NOT EXISTS {CONSOLIDATION_EMBEDDING_TABLE} (
        node_id TEXT PRIMARY KEY,
        content_fingerprint TEXT NOT NULL,
        encoder TEXT NOT NULL,
        dimensions INTEGER NOT NULL CHECK (dimensions > 0),
        embedding BLOB NOT NULL,
        created_at TEXT NOT NULL
    );
"""

_NODES_FTS_EXTERNAL_CREATE_STATEMENTS: tuple[str, ...] = (
    """
    CREATE VIRTUAL TABLE nodes_fts USING fts5(
        content,
        task,
        content = 'nodes',
        content_rowid = 'rowid',
        tokenize = 'unicode61'
    )
    """,
    """
    CREATE TRIGGER nodes_fts_insert
    AFTER INSERT ON nodes
    BEGIN
        INSERT INTO nodes_fts(rowid, content, task)
        VALUES (new.rowid, new.content, new.task);
    END
    """,
    """
    CREATE TRIGGER nodes_fts_delete
    AFTER DELETE ON nodes
    BEGIN
        INSERT INTO nodes_fts(nodes_fts, rowid, content, task)
        VALUES ('delete', old.rowid, old.content, old.task);
    END
    """,
    """
    CREATE TRIGGER nodes_fts_update
    AFTER UPDATE OF content, task ON nodes
    BEGIN
        INSERT INTO nodes_fts(nodes_fts, rowid, content, task)
        VALUES ('delete', old.rowid, old.content, old.task);
        INSERT INTO nodes_fts(rowid, content, task)
        VALUES (new.rowid, new.content, new.task);
    END
    """,
    """
    CREATE VIRTUAL TABLE nodes_fts_vocab
    USING fts5vocab('nodes_fts', 'col')
    """,
)

_CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE = 8


def _redundant_consolidation_chunk_exists_sql(alias: str = "ce") -> str:
    """SQL predicate matching a consolidation row duplicated by a single full-content chunk."""

    return f"""
        EXISTS (
            SELECT 1
            FROM nodes n
            JOIN {CHUNK_EMBEDDING_TABLE} c
              ON c.node_id = {alias}.node_id
             AND c.chunk_index = 0
            WHERE n.id = {alias}.node_id
              AND c.content_fingerprint = {alias}.content_fingerprint
              AND c.encoder_id = {alias}.encoder
              AND c.char_start = 0
              AND c.char_end = length(n.content)
              AND c.dimensions > 0
              AND length(c.embedding) = c.dimensions * {CHUNK_EMBEDDING_ITEMSIZE}
              AND NOT EXISTS (
                  SELECT 1
                  FROM {CHUNK_EMBEDDING_TABLE} c2
                  WHERE c2.node_id = {alias}.node_id
                    AND c2.chunk_index != 0
              )
        )
    """

#: Explicit feedback audit. A resolved delivery retains its event and
#: rank even when the version check rejects the mark. Only accepted marks
#: can affect learning.
_RECALL_FEEDBACK_MARKS_SCHEMA_SQL = f"""
    CREATE TABLE IF NOT EXISTS {RECALL_FEEDBACK_MARKS_TABLE} (
        id INTEGER PRIMARY KEY,
        recall_event_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        mark TEXT NOT NULL CHECK (mark IN ('used', 'irrelevant')),
        accepted INTEGER NOT NULL,
        reject_reason TEXT,
        via_tool TEXT NOT NULL,
        source_id TEXT NOT NULL,
        transport_session_id TEXT,
        agent TEXT,
        rank INTEGER,
        marked_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_recall_feedback_marks_event
        ON {RECALL_FEEDBACK_MARKS_TABLE}(recall_event_id, mark, accepted);
    CREATE INDEX IF NOT EXISTS idx_recall_feedback_marks_rejected_time
        ON {RECALL_FEEDBACK_MARKS_TABLE}(marked_at, id)
        WHERE accepted = 0;
    CREATE INDEX IF NOT EXISTS idx_recall_feedback_marks_used_node_time
        ON {RECALL_FEEDBACK_MARKS_TABLE}(node_id, marked_at, id, recall_event_id)
        WHERE accepted = 1 AND mark = 'used';
    CREATE INDEX IF NOT EXISTS idx_recall_feedback_marks_irrelevant_node_event
        ON {RECALL_FEEDBACK_MARKS_TABLE}(node_id, recall_event_id, marked_at)
        WHERE accepted = 1 AND mark = 'irrelevant';
"""

#: Scratch tokenizer behind :meth:`MemoryStore.term_document_frequencies`. It
#: folds caller-supplied terms with the *same* tokenizer that indexes
#: ``nodes_fts``, so a DF lookup matches the index by construction instead of
#: through a hand-written Python approximation of unicode61 — whose folding is
#: easy to get subtly wrong (case folding everywhere, but diacritic removal on
#: Latin characters only: "Café" folds to "cafe" while Cyrillic "й" survives).
#: The ``tokenize`` option must stay identical to the ``nodes_fts`` DDL in
#: ``_initialize_schema``. Both objects live in ``temp``: per-connection,
#: never written to the database file, gone with the connection — so no
#: migration concern attaches to them. The ``instance`` vocab type yields one
#: row per (token, source rowid), which both attributes tokens back to the
#: input term that produced them and exposes inputs that fold to more or
#: fewer than one token.
_FTS_TERM_TOKENIZER_SQL = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts_term_tokenizer
        USING fts5(term, tokenize = 'unicode61')
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts_term_tokenizer_instances
        USING fts5vocab(temp, 'fts_term_tokenizer', 'instance')
    """,
)

#: Batch encoder for chunk texts: takes the chunk texts of one node in order and
#: returns one vector per text. Injected via :meth:`MemoryStore.set_chunk_embedder`
#: so a caller that already holds a loaded model does not pay for a second one.
ChunkEmbedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]
_ULID_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_DUPLICATE_CONTENT_DECAY_REASON = "duplicate_content"
_DUPLICATE_CONTENT_KIND = "duplicate_content"
_WEIGHT_EPSILON = 1e-12
_CONTEXT_LOOKUP_FIELDS = frozenset(
    {
        "task_pattern",
        "procedure_id",
        "lesson_kind",
        "scope",
        "task",
    }
)

#: ``ambient_context`` as JSON a ``json_*`` function may safely be pointed at.
#: The column is declared TEXT with no constraint, so a legacy row can hold
#: anything; ``json_type``/``json_extract`` raise on a malformed document, and
#: an exception inside ``_initialize_schema`` is a database that cannot be
#: opened at all. An empty object locates no path, which is the same answer as
#: "the key is not there".
_AMBIENT_JSON_OR_EMPTY = (
    "CASE WHEN json_valid(ambient_context) THEN ambient_context ELSE '{}' END"
)

#: Rows :meth:`MemoryStore._backfill_recall_events_task_pattern` still owes a
#: column to. Written once and used for both the probe and the update so the
#: pass is provably terminal: whatever the probe finds, the update fills.
_TASK_PATTERN_BACKFILL_PREDICATE = f"""
    task_pattern IS NULL
    AND ambient_context LIKE '%"task_pattern"%'
    AND json_type({_AMBIENT_JSON_OR_EMPTY}, '$.task_pattern') = 'text'
"""


def _recall_node_predicate(plan: ScopePlan) -> tuple[str, tuple[str, ...]]:
    """SQL admission for a row of nodes, before reading bodies or ranking edges."""
    if not plan.restricted:
        return "decayed = 0", ()
    scopes = plan.named_scopes
    if not scopes:
        return "0", ()
    placeholders = ",".join("?" for _ in scopes)
    return f"decayed = 0 AND scope IN ({placeholders})", scopes


# Incident pairs bind each id twice. Both validity readers can serve this many ids directly.
_VALIDITY_BATCH_SIZE = 400


def _node_read_batches(
    node_ids: Iterable[str], *, batch_size: int = 999,
) -> Iterator[list[str]]:
    """Keep each caller's bounded ID batches in deterministic SQLite primary-key order."""
    ids = sorted(set(node_ids))
    for i in range(0, len(ids), batch_size):
        yield ids[i : i + batch_size]


def _record_embedding_space(provenance: dict[str, Any], vector: Iterable[float] | None) -> None:
    # The legacy column can also be replaced by writers that store coordinates
    # alone. Trust its producer only while the serialized vector still matches.
    provenance.pop("embedding_space", None)
    if isinstance(vector, EncodedVector):
        provenance["embedding_space"] = [vector.encoder_id, _content_fingerprint(_json_dumps(vector))]


def _content_fingerprint(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def pack_chunk_embedding(values: Iterable[float]) -> bytes:
    """Encode a vector as a little-endian float32 BLOB.

    ``array('f')`` is C ``float`` — 4 bytes per item on every platform CPython
    supports — written in native byte order, so it is byte-swapped on a
    big-endian host to keep the on-disk layout little-endian everywhere.

    The float64 -> float32 narrowing is the only lossy step: values that are
    exactly representable in float32 (which every value read back out of a BLOB
    is) round-trip bit-for-bit, and the encoding is idempotent for the rest.
    """

    buffer = array("f", values)
    if sys.byteorder != "little":  # pragma: no cover - little-endian CI
        buffer.byteswap()
    return buffer.tobytes()


def _check_embedding_size(size: int, dimensions: int) -> None:
    if dimensions < 0:
        raise ValueError("dimensions must not be negative")
    expected = dimensions * CHUNK_EMBEDDING_ITEMSIZE
    if size != expected:
        raise ValueError(
            f"chunk embedding blob is {size} bytes, expected {expected} "
            f"for {dimensions} float32 values"
        )


def unpack_chunk_embedding(blob: bytes | memoryview, dimensions: int) -> list[float]:
    """Decode a float32 little-endian BLOB of exactly ``dimensions`` values.

    ``dimensions`` comes from the row that stored the BLOB, never from the byte
    length: a length-derived dimension cannot tell a truncated write from a
    short vector, so a mismatch has to be an error rather than a guess.
    """

    raw = bytes(blob)
    _check_embedding_size(len(raw), dimensions)
    buffer = array("f")
    buffer.frombytes(raw)
    if sys.byteorder != "little":  # pragma: no cover - little-endian CI
        buffer.byteswap()
    return list(buffer)


def recall_fingerprint(query: str, requested_scope: str | None) -> str:
    """Stable identity for one exact recall request: (query, requested scope).

    SHA-256 over the whitespace-collapsed query plus the requested scope.
    Query anchors and hubs share this identity. Exact-match only: no
    semantic clustering and no content inspection beyond whitespace
    normalization, so stored fingerprints stay stable across releases.
    """

    collapsed_query = " ".join(str(query).split())
    scope_part = "" if requested_scope is None else str(requested_scope)
    return hashlib.sha256(f"{collapsed_query}\n{scope_part}".encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class NodeEndpoint:
    """Stored identity and decay flag for reference-edge candidates."""

    id: str
    decayed: bool


@dataclass(frozen=True, slots=True)
class NodeProvenance:
    """Validated source identity and level, without retaining its body."""

    id: str
    level: NodeLevel


_SourceFact = TypeVar("_SourceFact")


@dataclass(frozen=True, slots=True)
class NodeFeedbackStats:
    """Stored gain inputs and columns reconciled by a usefulness write."""

    id: str
    scope: str
    agent: str | None
    task: str | None
    confidence: float
    unique_agents: int
    usefulness_score: float
    access_count: int


@dataclass(frozen=True, slots=True)
class NodeContent:
    """Source facts for grounding and trace provenance."""

    id: str
    content: str
    level: NodeLevel
    scope: str


@dataclass(frozen=True, slots=True)
class SourceVersion:
    """Compare only known parts of a delivered or looked-up node."""

    scope: str | None
    fingerprint: str | None

    def mismatch(self, scope: str, fingerprint: str | None) -> str | None:
        if self.fingerprint and fingerprint and self.fingerprint != fingerprint:
            return "content_changed"
        if self.scope and self.scope != scope:
            return "scope_changed"
        return None


@dataclass(frozen=True, slots=True)
class ConceptBrowseFields:
    """Scalar source fields used to rank an empty-task concept browse."""

    id: str
    scope: str
    confidence: float
    usefulness_score: float
    access_count: int
    timestamp: str


@dataclass(frozen=True)
class QueryAnchor:
    """One remembered query: its text, its vector, and its reinforcement state.

    ``embedding`` is decoded eagerly via :func:`unpack_chunk_embedding` using
    the row's own ``dimensions``. The scan path
    (:meth:`MemoryStore.iter_query_anchor_vectors`) deliberately does not build
    these — it yields raw BLOB views so a matcher pays for decoding only the
    vectors it keeps.
    """

    id: str
    scope: str
    query: str
    fingerprint: str
    dimensions: int
    embedding: tuple[float, ...]
    reinforcement_count: int
    usefulness_score: float
    decayed: bool
    decay_reason: str | None
    first_seen: str
    last_matched_at: str | None
    created_at: str
    updated_at: str
    encoder_id: str | None = None


@dataclass(frozen=True, slots=True)
class QueryAnchorState:
    """Match validation and annotation fields. Only historical scores need text."""

    id: str
    scope: str
    decayed: bool
    encoder_id: str | None
    query: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class QueryAnchorEdge:
    """One weighted anchor -> node edge."""

    anchor_id: str
    target_id: str
    weight: float
    hits: int
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class QueryAnchorLink:
    """An edge and its anchor's label state; a missing anchor has no query."""

    target_id: str
    anchor_id: str
    weight: float
    query: str | None
    decayed: bool


_ANCHOR_DELTA_RING_LIMIT = 64


@dataclass(frozen=True, slots=True)
class AnchorMutationRow:
    """One committed live-corpus transition on ``query_anchors``."""

    anchor_id: str
    rowid: int
    scope: str
    query: str
    old_encoder_id: str | None
    old_dimensions: int | None
    new_encoder_id: str | None
    new_dimensions: int | None
    blob: bytes | None


@dataclass(frozen=True, slots=True)
class AnchorCorpusDelta:
    """One committed transaction's contiguous ``query_anchors`` corpus delta."""

    pre_query_revision: int
    post_query_revision: int
    rows: tuple[AnchorMutationRow, ...]


@dataclass(slots=True)
class _TransactionDeltas:
    anchors: list[AnchorCorpusDelta] = field(default_factory=list)
    active_meta: list[tuple[Any, ...]] = field(default_factory=list)


@dataclass(frozen=True)
class RecallAttestation:
    """One graded submission of session evidence against one recall event.

    The durable record of a server-side verdict: what was submitted
    (``evidence_sha256`` over the canonical items, plus their count and size),
    what the server decided about each of the event's own results
    (``containments``), and what that decision was allowed to change
    (``grounded_node_ids``, ``anchor_ids``, ``credited``, ``closed``). A repeat
    of the same ``(recall_event_id, evidence_sha256)`` replays this record and
    applies nothing.
    """

    id: str
    recall_event_id: str
    evidence_sha256: str
    evidence_items: int
    evidence_chars: int
    min_containment: float
    containments: list[dict[str, Any]]
    grounded_node_ids: list[str]
    anchor_ids: list[str]
    credited: bool
    closed: bool
    closed_by_attestation: bool
    feedback_trace_id: str | None
    agent: str | None
    task: str | None
    session_id: str | None
    transport_session_id: str | None
    source_session_key: str | None
    created_at: str


@dataclass(slots=True)
class RecallSelection:
    """One response's selection, shared by its event, map and delivery receipt."""

    summaries: list[dict[str, Any]] = field(default_factory=list)
    encoded: str = "[]"
    node_ids: list[str] = field(default_factory=list)
    receipts: list[dict[str, str]] = field(default_factory=list)

    def clear(self) -> None:
        self.receipts.clear()
        self.summaries.clear()
        self.encoded = "[]"
        self.node_ids.clear()


@dataclass(frozen=True)
class RecallWork:
    """Current map consumer, derived from existing recall-event fields.

    An explicit pattern or task names work across connections. Otherwise only
    the transport identifies a consumer. Labels are opaque, case-sensitive
    strings; no knowledge-search normalization merges independent work.
    """

    scope: str
    kind: str
    value: str

    @classmethod
    def resolve(
        cls, scope: str, *, task: Any = None, task_pattern: Any = None,
        transport_session_id: Any = None,
    ) -> RecallWork | None:
        label = _optional_str(task_pattern) or _optional_str(task)
        if label:
            return cls(normalize_scope(scope), "work", label)
        transport = _optional_str(transport_session_id)
        return cls(normalize_scope(scope), "transport", transport) if transport else None

    @property
    def key(self) -> str:
        return json.dumps((self.scope, self.kind, self.value), separators=(",", ":"))

    def match_branches(self, alias: str = "") -> tuple[str, ...]:
        """Disjoint predicates, each using the same (scope, value) bindings."""

        prefix = f"{alias}." if alias else ""
        pattern = f"{prefix}task_pattern"
        task = f"{prefix}task"
        scope = f"{prefix}scope = ?"
        if self.kind == "work":
            branches = (
                f"{scope} AND {pattern} = ?",
                f"{scope} AND {pattern} IS NULL AND {task} = ?",
            )
            if self.value:
                branches += (f"{scope} AND {pattern} = '' AND {task} = ?",)
            return branches
        return (
            f"{scope} AND ({pattern} IS NULL OR {pattern} = '') "
            f"AND ({task} IS NULL OR {task} = '') AND {prefix}transport_session_id = ?",
        )

    def predicate(self, alias: str = "") -> tuple[str, tuple[str, ...]]:
        """SQL over recall_events, with the same precedence as resolution."""

        branches = self.match_branches(alias)
        condition = " OR ".join(f"({sql})" for sql in branches)
        return f"({condition})", (self.scope, self.value) * len(branches)


@dataclass(slots=True)
class RecallCandidateNode:
    """Lightweight node projection for recall discovery, graph walk, and scoring."""

    id: str
    level: NodeLevel
    content: str
    scope: str
    task: str | None
    decayed: bool
    access_count: int
    usefulness_score: float
    confidence: float
    is_rejected_alternative: bool = False
    context: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    source_traces: list[str] = field(default_factory=list)

    @property
    def materializer(self) -> str | None:
        return node_materializer(self.level, self.provenance)

    @property
    def materializer_sources(self) -> list[str]:
        return node_materializer_sources(self.level, self.provenance, self.source_traces)

    @property
    def derivation_identity(self) -> tuple[str, str, frozenset[str]] | None:
        return node_derivation_identity(
            self.level, self.provenance, self.context, self.source_traces,
        )


RecallGraphEdge = tuple[str, str, str, float, str, int, bool, bool, float | None]

_ContentHit = tuple[float, float, float, str, int]
# Per scope, the largest unambiguous limit and its ordered (id, score) rows.
_ContentPrefixes = dict[str | None, tuple[int, list[tuple[str, float]]]]

_ACTIVE_NODE_META_MIN_NODES = 1000
_ACTIVE_SCOPE_SET_CACHE_LIMIT = 4
_GRAPH_EDGE_CACHE_MAX_EDGES = 32768

_RECALL_CANDIDATE_SELECT_SQL = (
    "SELECT id, level, content, scope, task, decayed,"
    " access_count, usefulness_score, confidence,"
    r" CASE WHEN instr(context, 'is_rejected_alternative') OR instr(context, '\u')"
    " THEN context ELSE NULL END"
)


def _needs_python_json(text: str) -> bool:
    """Receiving SQLite TEXT checks UTF-8 even in unselected members.

    SQLite can stop at a raw NUL and accepts integers beyond Python's
    digit limit. Let json.loads decide on any possible oversized number.
    """
    limit = sys.get_int_max_str_digits()
    return "\x00" in text or (
        0 < limit < len(text)
        and "0" * (limit + 1) in text.translate(str.maketrans("0123456789", "0000000000"))
    )


def _json_member_path(key: str) -> str:
    # Keep dots and brackets literal even when the name contains a quote.
    encoded = json.dumps(key, ensure_ascii=True)[1:-1].replace(r'\"', r'\u0022')
    return f'$."{encoded}"'


def _json_path_sql_literal(key: str) -> str:
    return "'" + _json_member_path(key).replace("'", "''") + "'"


def _json_object_projection_sql(
    column: str, keys: tuple[str, ...], *, has_nul: bool | None = None,
) -> str:
    if not keys:
        raise ValueError("JSON object projection requires at least one key")
    if any("\x00" in key for key in keys):
        raise ValueError("JSON object projection keys must not contain NUL")
    if len(keys) == 1:
        path = _json_path_sql_literal(keys[0])
        projected = f"NULLIF('[' || ({column} -> {path}) || ']', '[null]')"
    else:
        paths = ", ".join(_json_path_sql_literal(key) for key in keys)
        empty_array = "[" + ",".join(["null"] * len(keys)) + "]"
        projected = f"NULLIF(json_extract({column}, {paths}), '{empty_array}')"
    # SQLite JSON path matching truncates keys at NUL (\u0000), aliasing a
    # NUL-containing key to its prefix; fall back to full Python decoding only
    # when a row contains \u0000, non-strict/invalid JSON, or raw BLOB bytes.
    # A query split on this same test can supply the result for each branch.
    nul = rf"instr({column}, '\u0000')" if has_nul is None else int(has_nul)
    return (
        f"CASE WHEN {column} IS NULL OR {column} = '' OR {column} = '{{}}' THEN NULL"
        f" WHEN typeof({column}) = 'text' THEN CASE"
        f" WHEN {nul} OR NOT json_valid({column}) THEN 'R' || {column}"
        f" ELSE {projected} END"
        f" WHEN typeof({column}) = 'blob' THEN {column}"
        " ELSE NULL END"
    )


def _json_exact_value_sql(column: str, key: str) -> str:
    """SQLite expression extracting one exact top-level JSON object member value.

    Reads decoded member names via ``json_each`` so NUL-suffixed keys cannot
    alias ``key``, while preserving SQLite value types, truthiness, first-key
    precedence, and malformed-JSON errors across text, JSON5, BLOB, and JSONB.
    """
    if "\x00" in key:
        raise ValueError("JSON exact value key must not contain NUL")
    key_literal = "'" + key.replace("'", "''") + "'"
    return f"(SELECT value FROM json_each({column}) WHERE key = {key_literal} LIMIT 1)"


_SCHEMA_TRIGGER_SQL = _json_exact_value_sql("nodes.context", "trigger")


def _schema_triggers_query(
    scope: str | None = None,
    *,
    node_ids: list[str] | None = None,
    include_scope: bool = False,
    include_provenance: bool = False,
) -> tuple[str, list[Any]]:
    """Build the single exact-trigger SQL query shared by cache and direct reads."""
    inner_columns = ["nodes.id AS id", f"{_SCHEMA_TRIGGER_SQL} AS trigger"]
    outer_columns = ["matched.id", "matched.trigger"]
    if include_scope:
        inner_columns.append("nodes.scope AS scope")
        outer_columns.append("matched.scope")
    if include_provenance:
        inner_columns.append("nodes.rowid AS _rid")
        outer_columns.append(
            "(SELECT p.provenance FROM nodes AS p WHERE p.rowid = matched._rid)"
        )
    source = "nodes"
    filters = ["nodes.level IN ('schema', 'concept')", "nodes.decayed = 0"]
    params: list[Any] = []
    if node_ids is not None:
        if scope is None:
            source = "json_each(?) AS ranked CROSS JOIN nodes ON nodes.id = ranked.value"
        else:
            # Scan the scope/level index once. Unary + keeps SQLite from
            # seeking into it once per ranked ID for each eligible level.
            filters.append("+nodes.id IN (SELECT value FROM json_each(?))")
        params.append(_json_dumps(node_ids))
    if scope is not None:
        filters.append("nodes.scope = ?")
        params.append(scope)
    # LIMIT -1 turns the inner projection into a streaming co-routine so SQLite
    # evaluates json_each once per row while keeping IS NOT NULL filtering and
    # deferred provenance reads in SQL without materializing a temp B-tree.
    sql = (
        f"SELECT {', '.join(outer_columns)} FROM ("
        f"SELECT {', '.join(inner_columns)} FROM {source}"
        f" WHERE {' AND '.join(filters)} LIMIT -1"
        ") AS matched WHERE matched.trigger IS NOT NULL"
    )
    return sql, params


_RECALL_MAP_META_SELECT_SQL = (
    "SELECT id, "
    f"{_json_object_projection_sql('context', RECALL_MAP_CONTEXT_KEYS)}, "
    f"{_json_object_projection_sql('provenance', RECALL_MAP_PROVENANCE_KEYS)}"
)
_SCHEMA_DEDUP_SELECT_SQL = (
    "SELECT id, "
    f"{_json_object_projection_sql('provenance', SCHEMA_DEDUP_PROVENANCE_KEYS)}, "
    f"{_json_object_projection_sql('context', SCHEMA_DEDUP_CONTEXT_KEYS)}, "
    "source_traces"
)


def _collect_recall_candidate_rows(
    cursor: sqlite3.Cursor,
    out: dict[str, RecallCandidateNode],
    prev_nid: str,
    is_sorted: bool,
) -> tuple[str, bool]:
    for (
        node_id, level, content, scope, task, decayed,
        access_count, usefulness_score, confidence, raw_context,
    ) in cursor:
        if raw_context is None:
            rejected = False
        else:
            parsed_context = _json_loads(raw_context, {})
            rejected = bool(parsed_context.get("is_rejected_alternative"))
        nid = node_id if type(node_id) is str else str(node_id)
        if is_sorted and nid < prev_nid:
            is_sorted = False
        prev_nid = nid
        out[nid] = RecallCandidateNode(
            id=nid,
            level=level,
            content=content if type(content) is str else str(content),
            scope=scope if type(scope) is str else str(scope),
            task=task,
            decayed=bool(decayed),
            access_count=access_count if type(access_count) is int else int(access_count),
            usefulness_score=usefulness_score if type(usefulness_score) is float else float(usefulness_score),
            confidence=confidence if type(confidence) is float else float(confidence),
            is_rejected_alternative=rejected,
        )
    return prev_nid, is_sorted


def _decode_projected_json_object(
    raw: Any, keys: tuple[str, ...], *, strict: bool = False,
) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str) and raw.startswith("["):
        return {
            key: value
            for key, value in zip(keys, json.loads(raw))
            if value is not None
        }
    payload = raw[1:] if isinstance(raw, str) and raw.startswith("R") else raw
    if strict:
        parsed = _json_loads(payload, {})
    else:
        try:
            parsed = _json_loads(payload, {})
        except (TypeError, ValueError):
            return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        key: value
        for key in keys
        if (value := parsed.get(key)) is not None
    }


def _collect_recall_map_meta_rows(
    cursor: sqlite3.Cursor,
    out: dict[str, tuple[dict[str, Any], dict[str, Any]]],
) -> None:
    for node_id, raw_context, raw_prov in cursor:
        ctx = (
            {} if raw_context is None
            else _decode_projected_json_object(raw_context, RECALL_MAP_CONTEXT_KEYS)
        )
        prov = (
            {} if raw_prov is None
            else _decode_projected_json_object(raw_prov, RECALL_MAP_PROVENANCE_KEYS)
        )
        out[node_id if type(node_id) is str else str(node_id)] = (ctx, prov)


def _collect_schema_dedup_rows(
    cursor: sqlite3.Cursor,
    out: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]],
) -> None:
    for node_id, raw_prov, raw_ctx, raw_sources in cursor:
        if raw_prov is None:
            continue
        prov = _decode_projected_json_object(raw_prov, SCHEMA_DEDUP_PROVENANCE_KEYS)
        if prov.get("strategy") != "procedural":
            continue
        ctx = (
            {} if raw_ctx is None
            else _decode_projected_json_object(raw_ctx, SCHEMA_DEDUP_CONTEXT_KEYS)
        )
        sources = _json_loads(raw_sources, []) if raw_sources and raw_sources != "[]" else []
        if not isinstance(sources, list):
            sources = []
        out[node_id if type(node_id) is str else str(node_id)] = (ctx, prov, sources)


def _tied_incoming_frontier(
    node_id: str,
    edges: Sequence[tuple[str, str, object, float, str, *tuple[object, ...]]],
    frontier: set[str] | frozenset[str],
) -> tuple[tuple[str, bool], ...]:
    """Return ``(src, src in frontier)`` for incoming edges in any ``(weight, created_at)`` tie."""
    n = len(edges)
    if n < 2:
        return ()
    tied: dict[str, bool] = {}
    for index, edge in enumerate(edges):
        w = edge[3]
        ca = edge[4]
        prev_tie = index > 0 and edges[index - 1][3] == w and edges[index - 1][4] == ca
        next_tie = index + 1 < n and edges[index + 1][3] == w and edges[index + 1][4] == ca
        if (prev_tie or next_tie) and edge[1] == node_id and edge[0] != node_id:
            src = edge[0]
            tied[src] = src in frontier
    return tuple(tied.items())


def _same_tie_order(
    ties: tuple[tuple[str, bool], ...], frontier: set[str] | frozenset[str],
) -> bool:
    return not ties or all((src in frontier) == present for src, present in ties)


def _resort_tied_graph_edges(
    edges: tuple[RecallGraphEdge, ...],
    rowids: tuple[int, ...],
    chunk_set: set[str],
) -> list[RecallGraphEdge]:
    """Re-apply exact ``hi`` tie order for a cached edge list against a new frontier."""
    n = len(edges)
    out = list(edges)
    i = 0
    while i < n:
        w = out[i][3]
        ca = out[i][4]
        j = i + 1
        while j < n and out[j][3] == w and out[j][4] == ca:
            j += 1
        if j - i > 1:
            tied_slice = list(range(i, j))
            tied_slice.sort(
                key=lambda idx: (
                    0 if out[idx][0] in chunk_set else 1,
                    out[idx][0] if out[idx][0] in chunk_set else out[idx][1],
                    out[idx][2],
                    rowids[idx],
                )
            )
            out[i:j] = [out[idx] for idx in tied_slice]
        i = j
    return out


class _SupersedesIndex:
    """Compact revision-keyed adjacency index over ``supersedes`` correction pairs."""

    __slots__ = ("targets_by_source", "sources_by_target")

    def __init__(
        self,
        targets_by_source: dict[str, tuple[str, ...]],
        sources_by_target: dict[str, tuple[str, ...]],
    ) -> None:
        self.targets_by_source = targets_by_source
        self.sources_by_target = sources_by_target


# (edges, tied_incoming_in_frontier, is_lo, rowids_if_hi_tied)
_GraphEdgeCacheEntry = tuple[
    tuple[RecallGraphEdge, ...],
    tuple[tuple[str, bool], ...],
    bool,
    tuple[int, ...] | None,
]


class _RecallGraphEdgeCache:
    """Bounded LRU cache of per-node ``RecallGraphEdge`` lists with exact tie handling."""

    __slots__ = ("_entries", "_total_edges", "_max_edges")

    def __init__(self, max_edges: int = _GRAPH_EDGE_CACHE_MAX_EDGES) -> None:
        self._entries: OrderedDict[
            tuple[tuple[str, ...] | None, bool, int, str], _GraphEdgeCacheEntry
        ] = OrderedDict()
        self._total_edges = 0
        self._max_edges = max_edges

    def get(
        self, key: tuple[tuple[str, ...] | None, bool, int, str],
    ) -> _GraphEdgeCacheEntry | None:
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def put(
        self,
        key: tuple[tuple[str, ...] | None, bool, int, str],
        entry: _GraphEdgeCacheEntry,
    ) -> None:
        edge_count = len(entry[0])
        if edge_count > self._max_edges:
            return
        existing = self._entries.get(key)
        if existing is not None:
            self._total_edges -= len(existing[0])
            self._entries[key] = entry
            self._entries.move_to_end(key)
            self._total_edges += edge_count
        else:
            while self._entries and self._total_edges + edge_count > self._max_edges:
                _, evicted = self._entries.popitem(last=False)
                self._total_edges -= len(evicted[0])
            self._entries[key] = entry
            self._total_edges += edge_count


class _SchemaTriggersCache:
    """Compact revision-keyed cache of live ``(node_id, trigger)`` pairs."""

    __slots__ = ("all_triggers", "by_scope", "_tokens_policy", "_tokens_by_scope")

    def __init__(
        self,
        all_triggers: tuple[tuple[str, str], ...],
        by_scope: dict[str, tuple[tuple[str, str], ...]],
    ) -> None:
        self.all_triggers = all_triggers
        self.by_scope = by_scope
        self._tokens_policy: bool | None = None
        self._tokens_by_scope: dict[str | None, tuple[tuple[str, frozenset[str]], ...]] = {}

    def tokenized(
        self,
        scope: str | None,
        *,
        cyrillic: bool,
    ) -> tuple[tuple[str, frozenset[str]], ...]:
        if self._tokens_policy != cyrillic:
            self._tokens_by_scope.clear()
            self._tokens_policy = cyrillic
        cached = self._tokens_by_scope.get(scope)
        if cached is not None:
            return cached
        pairs = self.all_triggers if scope is None else self.by_scope.get(scope, ())
        if not pairs:
            return ()
        seen: dict[str, frozenset[str]] = {}
        entries: list[tuple[str, frozenset[str]]] = []
        for node_id, trigger in pairs:
            tokens = seen.get(trigger)
            if tokens is None:
                tokens = frozenset(distinct_evidence_tokens(trigger, cyrillic=cyrillic))
                seen[trigger] = tokens
            if tokens:
                entries.append((node_id, tokens))
        result = tuple(entries)
        self._tokens_by_scope[scope] = result
        return result


class _ActiveNodeMeta:
    """Compact active-node projection for FTS filtering and graph endpoint admission.

    Holds only active (``decayed = 0``) scalar columns needed during recall so
    FTS5 scans and graph edge queries do not traverse ``nodes`` overflow pages.
    Keyed on the narrow ``active_node_meta_revision`` domain counter (with legacy
    ``(data_version, total_changes)`` fallback on unmigrated snapshots) and never
    used inside uncommitted caller transactions. Restricted scope filters are cached
    in a small LRU (reusing existing ``int``/``str`` keys) so SQLite UDFs call C
    ``frozenset.__contains__``.
    """

    __slots__ = (
        "by_rowid",
        "rowid_by_id",
        "scope_by_id",
        "scope_counts",
        "_rowid_sets",
        "_id_sets",
    )

    def __init__(
        self,
        by_rowid: dict[int, tuple[str, str, float, float]],
        rowid_by_id: dict[str, int],
        scope_by_id: dict[str, str],
        scope_counts: dict[str, int],
    ) -> None:
        self.by_rowid = by_rowid
        self.rowid_by_id = rowid_by_id
        self.scope_by_id = scope_by_id
        self.scope_counts = scope_counts
        self._rowid_sets: OrderedDict[tuple[str, ...], frozenset[int]] = OrderedDict()
        self._id_sets: OrderedDict[tuple[str, ...], frozenset[str]] = OrderedDict()

    def has_scope(self, scope: str) -> bool:
        return bool(self.scope_counts.get(scope))

    def _scope_rowid_set(self, scopes: tuple[str, ...]) -> frozenset[int]:
        key = tuple(sorted(set(scopes)))
        cached = self._rowid_sets.get(key)
        if cached is not None:
            self._rowid_sets.move_to_end(key)
            return cached
        if len(key) == 1:
            target = key[0]
            result = frozenset(
                rowid for rowid, entry in self.by_rowid.items() if entry[1] == target
            )
        else:
            allowed = frozenset(key)
            result = frozenset(
                rowid for rowid, entry in self.by_rowid.items() if entry[1] in allowed
            )
        self._rowid_sets[key] = result
        if len(self._rowid_sets) > _ACTIVE_SCOPE_SET_CACHE_LIMIT:
            self._rowid_sets.popitem(last=False)
        return result

    def _scope_id_set(self, scopes: tuple[str, ...]) -> frozenset[str]:
        key = tuple(sorted(set(scopes)))
        cached = self._id_sets.get(key)
        if cached is not None:
            self._id_sets.move_to_end(key)
            return cached
        if len(key) == 1:
            target = key[0]
            result = frozenset(
                node_id for node_id, scope in self.scope_by_id.items() if scope == target
            )
        else:
            allowed = frozenset(key)
            result = frozenset(
                node_id for node_id, scope in self.scope_by_id.items() if scope in allowed
            )
        self._id_sets[key] = result
        if len(self._id_sets) > _ACTIVE_SCOPE_SET_CACHE_LIMIT:
            self._id_sets.popitem(last=False)
        return result

    def rowid_predicate(self, scopes: tuple[str, ...] | None) -> Callable[[int], bool]:
        if scopes is None:
            return self.by_rowid.__contains__
        if not scopes:
            return _FALSE_ROWID_PREDICATE
        return self._scope_rowid_set(scopes).__contains__

    def allowed_ids(self, plan: ScopePlan) -> Mapping[str, str] | frozenset[str]:
        if not plan.restricted:
            return self.scope_by_id
        scopes = plan.scopes
        if not scopes:
            return _EMPTY_FROZENSET
        return self._scope_id_set(scopes)


_EMPTY_FROZENSET: frozenset[str] = frozenset()


def _FALSE_ROWID_PREDICATE(_rowid: int) -> bool:
    return False


class MemoryStore:
    """Stable CRUD API over one SQLite file.

    Raw traces are append-only: callers can add stats, provenance, or decay markers,
    but trace content is never updated in place.
    """

    _owns_read_snapshot = False
    _snapshot_cache_state: tuple[int, int, tuple[Any, ...]] | None = None
    _savepoint_serial = 0
    _pending_deltas: _TransactionDeltas | None = None
    _anchor_delta_ring: deque[AnchorCorpusDelta] | None = None
    _connection_weight_indexes_cache: tuple[int, bool] | None = None
    _covering_anchor_layout_index_cache: bool | None = None
    _active_node_meta: _ActiveNodeMeta | None = None
    _active_node_meta_state: tuple[Any, ...] | None = None
    _supersedes_index: _SupersedesIndex | None = None
    _supersedes_index_state: tuple[Any, ...] | None = None
    _graph_edge_cache: _RecallGraphEdgeCache | None = None
    _graph_edge_cache_state: tuple[Any, ...] | None = None
    _schema_triggers_cache: _SchemaTriggersCache | None = None
    _schema_triggers_cache_state: tuple[Any, ...] | None = None
    _schema_dedup_cache: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] | None = None
    _schema_dedup_cache_state: tuple[Any, ...] | None = None

    def __init__(
        self,
        config: MemoryConfig | str | Path | None = None,
        base_config: MemoryConfig | None = None,
        *,
        chunk_embedder: ChunkEmbedder | None = None,
    ) -> None:
        if base_config is not None and not isinstance(base_config, MemoryConfig):
            raise TypeError("base_config must be a MemoryConfig")
        if base_config is not None:
            if config is None:
                self.config = base_config
            elif isinstance(config, MemoryConfig):
                self.config = config
            else:
                self.config = replace(base_config, db_path=Path(config))
        elif config is None:
            self.config = MemoryConfig()
        elif isinstance(config, MemoryConfig):
            self.config = config
        else:
            self.config = MemoryConfig(db_path=Path(config))

        self.db_path = Path(self.config.db_path)
        self._chunk_embedder_lock = RLock()
        self.set_chunk_embedder(chunk_embedder)
        self._node_embedding_column_cache: bool | None = None
        self._chunk_table_cache: bool | None = None
        self._anchor_tables_cache: bool | None = None
        # Snapshot-scoped projection shared by the read-only chunk consumers.
        self._chunk_columns_snapshot: frozenset[str] | None = None
        self._anchor_delta_ring = deque(maxlen=_ANCHOR_DELTA_RING_LIMIT)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        register_file_evidence(self._conn)
        self._conn.create_function("_lm_needs_python_json", 1, _needs_python_json)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        # Must precede journal_mode = WAL on a brand-new database: WAL setup
        # allocates page 1 and would silently leave auto_vacuum = NONE.
        if int(self._conn.execute("PRAGMA page_count").fetchone()[0]) == 0:
            self._conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute(f"PRAGMA journal_size_limit = {WAL_JOURNAL_SIZE_LIMIT_BYTES}")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        # Wait for the write lock instead of erroring when another process holds
        # it — the server can run as two processes (HTTP on loopback + HTTPS on
        # all interfaces) against this one WAL database; without this a
        # concurrent writer would get SQLITE_BUSY.
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._initialize_schema()
        self._seed_retrieval_weights()

    def close(self) -> None:
        self._clear_read_caches()
        self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def _variable_batch_size(self) -> int:
        return max(1, min(999, self._conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)))

    @property
    def cacheable_read(self) -> bool:
        """Revision-keyed reads may be retained unless a caller owns the transaction."""
        return self._owns_read_snapshot or not self._conn.in_transaction

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        """Share a deferred snapshot for read-only work, including nested readers."""
        if self._conn.in_transaction:
            yield
            return
        with self.transaction():
            self._owns_read_snapshot = True
            try:
                yield
            finally:
                self._chunk_columns_snapshot = None
                self._owns_read_snapshot = False

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[None]:
        """Compose reads/writes; optionally reserve an outer writer."""
        conn = self._conn
        outer = not conn.in_transaction
        parent = self._pending_deltas
        if outer and parent is not None:
            raise sqlite3.OperationalError("enclosing transaction was rolled back")

        if immediate and outer:
            conn.execute("BEGIN IMMEDIATE")
            finish = "COMMIT"
        else:
            self._savepoint_serial += 1
            name = f"memory_write_{self._savepoint_serial}"
            conn.execute(f"SAVEPOINT {name}")
            finish = f"RELEASE {name}"

        # A caller-owned transaction has no observable commit here.
        pending = _TransactionDeltas() if outer or parent is not None else None
        self._pending_deltas = pending
        body_complete = False
        try:
            yield
            body_complete = True
            conn.execute(finish)
        except BaseException as error:
            try:
                if outer:
                    conn.rollback()
                elif conn.in_transaction:
                    conn.execute(f"ROLLBACK TO {name}")
                    if not body_complete:
                        conn.execute(finish)
            except sqlite3.Error as cleanup_error:
                raise error from cleanup_error
            raise
        finally:
            self._pending_deltas = parent

        if pending is None:
            return
        if parent is not None:
            parent.anchors.extend(pending.anchors)
            parent.active_meta.extend(pending.active_meta)
        elif not conn.in_transaction:
            self._commit_anchor_deltas(pending.anchors)
            self._commit_active_meta_deltas(pending.active_meta)

    def _stage_active_meta_delta(self, delta: tuple[Any, ...]) -> None:
        if self._pending_deltas is not None:
            self._pending_deltas.active_meta.append(delta)

    def _read_active_node_meta_revision(self) -> int | None:
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = ?",
            (_ACTIVE_NODE_META_REVISION_KEY,),
        ).fetchone()
        return int(row[0]) if row is not None else None

    def _commit_active_meta_deltas(self, staged: list[tuple[Any, ...]]) -> None:
        if not staged:
            return
        meta = self._active_node_meta
        if (
            meta is None
            or self._active_node_meta_state is None
            or self._active_node_meta_state[0] != "rev"
        ):
            return
        expected = int(self._active_node_meta_state[1])
        for step in staged:
            if step[1] != expected or step[2] != expected + 1:
                return
            expected = step[2]
        final_rev = self._read_active_node_meta_revision()
        if final_rev != expected:
            return
        all_usefulness_only = True
        for step in staged:
            kind = step[0]
            if kind == "update":
                _, _, _, node_id, new_conf, new_usef = step
                rowid = meta.rowid_by_id.get(node_id)
                if rowid is not None:
                    nid, scope, conf, usef = meta.by_rowid[rowid]
                    meta.by_rowid[rowid] = (
                        nid,
                        scope,
                        conf if new_conf is None else float(new_conf),
                        usef if new_usef is None else float(new_usef),
                    )
            elif kind == "insert":
                all_usefulness_only = False
                _, _, _, rowid, node_id, scope, conf, usef = step
                if node_id in meta.rowid_by_id or rowid in meta.by_rowid:
                    self._active_node_meta = None
                    self._active_node_meta_state = None
                    return
                meta.by_rowid[rowid] = (node_id, scope, float(conf), float(usef))
                meta.rowid_by_id[node_id] = rowid
                meta.scope_by_id[node_id] = scope
                meta.scope_counts[scope] = meta.scope_counts.get(scope, 0) + 1
                meta._rowid_sets.clear()
                meta._id_sets.clear()
        self._active_node_meta_state = ("rev", final_rev)
        if (
            all_usefulness_only
            and self._graph_edge_cache is not None
            and self._graph_edge_cache_state is not None
            and self._graph_edge_cache_state[0] == "rev"
            and self._graph_edge_cache_state[2] == staged[0][1]
        ):
            self._graph_edge_cache_state = ("rev", self._graph_edge_cache_state[1], final_rev)

    def _stage_anchor_delta(self, delta: AnchorCorpusDelta) -> None:
        if self._pending_deltas is not None:
            self._pending_deltas.anchors.append(delta)

    def _commit_anchor_deltas(self, staged: list[AnchorCorpusDelta]) -> None:
        ring = self._anchor_delta_ring
        if not staged or ring is None:
            return
        group_pre = staged[0].pre_query_revision
        group_post = staged[0].post_query_revision
        group_rows: list[AnchorMutationRow] = list(staged[0].rows)
        for step in staged[1:]:
            if step.pre_query_revision == group_post:
                group_post = step.post_query_revision
                group_rows.extend(step.rows)
            else:
                ring.append(AnchorCorpusDelta(group_pre, group_post, tuple(group_rows)))
                group_pre = step.pre_query_revision
                group_post = step.post_query_revision
                group_rows = list(step.rows)
        ring.append(AnchorCorpusDelta(group_pre, group_post, tuple(group_rows)))

    def anchor_deltas_since(
        self, since_revision: int, target_revision: int,
    ) -> tuple[AnchorCorpusDelta, ...] | None:
        """Return contiguous committed anchor deltas covering ``since_revision -> target_revision``."""
        if target_revision <= since_revision:
            return () if target_revision == since_revision else None
        ring = self._anchor_delta_ring
        if not ring:
            return None
        matched: list[AnchorCorpusDelta] = []
        expected = since_revision
        for delta in ring:
            if delta.post_query_revision <= expected:
                continue
            if delta.pre_query_revision != expected:
                return None
            matched.append(delta)
            expected = delta.post_query_revision
            if expected == target_revision:
                return tuple(matched)
            if expected > target_revision:
                return None
        return None

    def nodes_referencing_source(self, source_id: str) -> list[Node]:
        return self.nodes_referencing_sources([source_id])[source_id]

    def nodes_referencing_sources(self, source_ids: Iterable[str]) -> dict[str, list[Node]]:
        """Load active recorded dependents after admitting their source identity.

        Project only the fields used by Node's materializer policy. Ordinary
        recall citations must not load a body, context or full provenance.
        Known writers own their inputs; explicit derived_from edges are the
        fallback for other nodes. Dependencies can cross scope boundaries.
        Each bounded group shares one corpus scan and selected body read.
        Preserve each source's discovery order independently of body order.
        """

        result: dict[str, list[Node]] = {}
        for batch in _node_read_batches(source_ids, batch_size=64):
            result.update(self._nodes_referencing_source_batch(batch))
        return result

    def _nodes_referencing_source_batch(self, source_ids: list[str]) -> dict[str, list[Node]]:
        placeholders = ",".join("?" for _ in source_ids)
        derived_from = exact_metadata_sql(
            "metadata", lambda m: f"json_extract({m}, '$.kind') = 'derived_from'",
        )
        rows = self._conn.execute(
            f"""
            WITH explicit AS MATERIALIZED (
                SELECT source_id, target_id FROM connections
                WHERE target_id IN ({placeholders}) AND type = 'related'
                  AND {derived_from}
            )
            SELECT n.id, n.level, n.source_traces,
                   n.provenance -> '$.strategy' AS strategy,
                   json_type(n.provenance, '$.cluster_key') IS NOT NULL AS has_cluster_key,
                   n.provenance -> '$.source_concepts' AS source_concepts,
                   (SELECT json_group_array(target_id) FROM explicit
                    WHERE source_id = n.id) AS explicit_dependencies
            FROM nodes n
            WHERE n.decayed = 0 AND (
                EXISTS (SELECT 1 FROM json_each(n.source_traces)
                        WHERE value IN ({placeholders}))
                OR EXISTS (
                    SELECT 1 FROM json_each(n.provenance, '$.source_concepts')
                    WHERE value IN ({placeholders})
                )
                OR n.id IN (SELECT source_id FROM explicit)
            )
            ORDER BY n.level, n.scope, n.id
            """,
            source_ids * 3,
        )
        admitted: dict[str, list[str]] = {source: [] for source in source_ids}
        for row in rows:
            provenance = {
                "strategy": _json_loads(row["strategy"], None),
                "source_concepts": _json_loads(row["source_concepts"], []),
            }
            if row["has_cluster_key"]:
                provenance["cluster_key"] = None
            reference = Node(
                id=str(row["id"]), level=row["level"], content="",
                source_traces=_json_loads(row["source_traces"], []), provenance=provenance,
            )
            sources = (
                reference.materializer_sources if reference.materializer
                else _json_loads(row["explicit_dependencies"], [])
            )
            for source in source_ids:
                if source in sources:
                    admitted[source].append(reference.id)
        nodes = self.get_nodes(node_id for ids in admitted.values() for node_id in ids)
        return {source: [nodes[node_id] for node_id in ids if node_id in nodes]
                for source, ids in admitted.items()}

    # ------------------------------------------------------------------
    # Schema-shape probes
    #
    # Three shapes are live at once during the v6 rollout: pre-v6 (no chunk
    # table), post-v6 (chunks plus nodes.embedding, what the production server
    # reads while the backfill runs), and post-drop (chunks only, after an
    # operator calls drop_node_embedding_column). Read-only stores that never
    # run migrations — health_audit.ReadOnlyAuditStore, and anything opening a
    # snapshot — meet whichever shape the file happens to have, so every read
    # path that names `nodes.embedding` or the chunk table asks first instead of
    # assuming. Cached because they answer from DDL that only an explicit
    # migration step changes, and both such steps invalidate the cache.
    # ------------------------------------------------------------------

    def _node_embedding_column_present(self, *, refresh: bool = False) -> bool:
        """Whether the legacy ``nodes.embedding`` JSON column still exists."""

        cached = getattr(self, "_node_embedding_column_cache", None)
        if cached is not None and not refresh:
            return bool(cached)
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(nodes)").fetchall()
        }
        present = "embedding" in columns
        self._node_embedding_column_cache = present
        return present

    def _chunk_table_present(self, *, refresh: bool = False) -> bool:
        """Whether ``node_chunk_embeddings`` exists (false on a pre-v6 file)."""

        cached = getattr(self, "_chunk_table_cache", None)
        if cached is not None and not refresh:
            return bool(cached)
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (CHUNK_EMBEDDING_TABLE,),
        ).fetchone()
        present = row is not None
        self._chunk_table_cache = present
        return present

    def _consolidation_embedding_table_present(self, *, refresh: bool = False) -> bool:
        """Whether ``consolidation_embeddings`` exists (false on an unmigrated snapshot)."""

        cached = getattr(self, "_consolidation_embedding_table_cache", None)
        if cached is not None and not refresh:
            return bool(cached)
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (CONSOLIDATION_EMBEDDING_TABLE,),
        ).fetchone()
        present = row is not None
        self._consolidation_embedding_table_cache = present
        return present

    def _delete_derived_embeddings(self, node_id: str) -> None:
        """Remove derived vectors for ``node_id`` inside the caller's transaction.

        Call after setting ``nodes.decayed = 1`` so ``chunk_corpus_membership``
        advances live revisions once while chunks still exist and
        ``chunk_corpus_delete`` leaves live caches untouched.
        """

        target_id = str(node_id)
        if self._chunk_table_present():
            self._conn.execute(
                f"DELETE FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id = ?",
                (target_id,),
            )
        if self._consolidation_embedding_table_present():
            self._conn.execute(
                f"DELETE FROM {CONSOLIDATION_EMBEDDING_TABLE} WHERE node_id = ?",
                (target_id,),
            )

    def _chunk_columns(self) -> frozenset[str]:
        """Columns of ``node_chunk_embeddings`` for this read.

        One immutable projection serves every read-only chunk consumer inside
        the outermost owned read snapshot, so scoped recall asks SQLite once
        for all scanned scopes and its passage reads. A caller-owned
        transaction or an unowned read probes each time, as before. The
        snapshot drops the projection on exit so a later snapshot sees columns
        added meanwhile.
        """

        cached = getattr(self, "_chunk_columns_snapshot", None)
        if cached is not None and self._owns_read_snapshot:
            return cached
        columns = frozenset(
            str(row[1])
            for row in self._conn.execute(f"PRAGMA table_info({CHUNK_EMBEDDING_TABLE})")
        )
        if self._owns_read_snapshot:
            self._chunk_columns_snapshot = columns
        return columns

    def _anchor_tables_present(self, *, refresh: bool = False) -> bool:
        """Whether the v7 query-anchor tables exist (false on a pre-v7 file).

        Every anchor read degrades to "no anchors" on a database that lacks
        them, so a snapshot opened read-only — by ``health_audit`` or by an
        offline script that never runs migrations — reports an empty anchor
        graph instead of raising ``no such table``.
        """

        cached = getattr(self, "_anchor_tables_cache", None)
        if cached is not None and not refresh:
            return bool(cached)
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
            (QUERY_ANCHOR_TABLE, QUERY_ANCHOR_EDGE_TABLE),
        ).fetchall()
        present = len(rows) == 2
        self._anchor_tables_cache = present
        return present

    def _invalidate_schema_shape_cache(self) -> None:
        self._node_embedding_column_cache = None
        self._chunk_table_cache = None
        self._anchor_tables_cache = None

    def get_last_decay_sweep_at(self) -> str | None:
        return self.get_kv("last_decay_sweep_at")

    def set_last_decay_sweep_at(self, timestamp: str) -> None:
        self.set_kv("last_decay_sweep_at", timestamp)

    def create_node(
        self,
        *,
        level: NodeLevel,
        content: str,
        context: Mapping[str, Any] | None = None,
        embedding: Iterable[float] | None = None,
        representative_embedding: Iterable[float] | None = None,
        prepared_chunks: Sequence[tuple[TextChunk, Sequence[float]]] | None = None,
        stats: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        node_id: str | None = None,
        timestamp: str | None = None,
    ) -> Node:
        """Store content and its search chunks.

        ``embedding`` describes this content and can supply its single chunk.
        ``representative_embedding`` is for consolidation similarity only;
        it is stored in the legacy node column and never reused as a chunk.
        ``prepared_chunks`` applies content vectors prepared by the caller
        without entering the encoder from the write transaction.
        """

        with self.transaction():
            return self._insert_node(
                level=level,
                content=content,
                context=context,
                embedding=embedding,
                representative_embedding=representative_embedding,
                prepared_chunks=prepared_chunks,
                stats=stats,
                provenance=provenance,
                node_id=node_id,
                timestamp=timestamp,
            )

    def _retire_exact_copy_peers(self, node: Node) -> list[str]:
        """Retire active exact copies of ``node`` inside the caller's transaction.

        Selection preserves the insertion contract: the first same-fingerprint
        peer triggers one identity for ``node``, and every decoded peer gets its
        own comparison. ``node`` is the bearer; each older copy decays with
        ``duplicate_content`` and one technical ``related`` edge points to it.
        Insertion and finalized recall feedback both call this, so identity
        completed by feedback retires the copies it now matches. A decode, edge
        or update failure rolls back the enclosing required write.
        """

        fingerprint = _content_fingerprint(node.content)
        duplicate_ids = []
        identity_ready = False
        identity = None
        for row in self._conn.execute(
            """
            SELECT * FROM nodes
            WHERE level = ?
              AND scope = ?
              AND content_fingerprint = ?
              AND decayed = 0
              AND id <> ?
            """,
            (node.level, node.scope, fingerprint, node.id),
        ).fetchall():
            peer = _node_from_row(row)
            if not identity_ready:
                identity = content_identity(node)
                identity_ready = True
            if identity is not None and identity == content_identity(peer):
                duplicate_ids.append(str(row["id"]))

        now = _utc_now()
        for old_id in duplicate_ids:
            self._insert_connection(
                node.id,
                old_id,
                "related",
                weight=1.0,
                metadata={
                    "kind": _DUPLICATE_CONTENT_KIND,
                    "fingerprint": fingerprint,
                },
            )
            self._conn.execute(
                """
                UPDATE nodes
                SET decayed = 1, decay_reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (_DUPLICATE_CONTENT_DECAY_REASON, now, old_id),
            )
            self._delete_derived_embeddings(old_id)
        return duplicate_ids

    def _insert_node(
        self,
        *,
        level: NodeLevel,
        content: str,
        context: Mapping[str, Any] | None = None,
        embedding: Iterable[float] | None = None,
        representative_embedding: Iterable[float] | None = None,
        prepared_chunks: Sequence[tuple[TextChunk, Sequence[float]]] | None = None,
        stats: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        node_id: str | None = None,
        timestamp: str | None = None,
    ) -> Node:
        self._validate_level(level)
        if not content:
            raise ValueError("content must be non-empty")

        context_data = dict(context or {})
        stats_data = dict(stats or {})
        provenance_data = dict(provenance or {})
        now = _utc_now()
        node_timestamp = str(timestamp or context_data.get("timestamp") or now)
        scope = normalize_scope(str(context_data.get("scope") or self.config.default_scope))
        agent = _optional_str(context_data.get("agent"))
        task = _optional_str(context_data.get("task"))
        context_data["scope"] = scope
        context_data["timestamp"] = node_timestamp
        if agent is not None:
            context_data.setdefault("agent", agent)
        if task is not None:
            context_data.setdefault("task", task)

        unique_agents = int(stats_data.get("unique_agents", 1 if agent else 0))
        confidence = float(stats_data.get("confidence", 0.5 if unique_agents <= 1 else 0.75))
        if unique_agents <= 1:
            confidence = min(confidence, 0.5)

        source_traces = _as_list(provenance_data.pop("source_traces", []))
        corrections = _as_list(provenance_data.pop("corrections", []))
        new_id = node_id or new_ulid()
        fingerprint = _content_fingerprint(content)

        # Identity is compared before embedding provenance joins the stored row,
        # so keep that pre-write snapshot for the shared peer reconciliation.
        candidate = Node(
            id=new_id, level=level, content=content, context=context_data,
            provenance=dict(provenance_data), source_traces=source_traces,
            corrections=corrections, scope=scope,
        )
        content_vector = None if embedding is None else copy_vector(embedding)
        vector = (
            copy_vector(representative_embedding)
            if representative_embedding is not None else content_vector
        )
        _record_embedding_space(provenance_data, vector)
        legacy_embedding = self._node_embedding_column_present()
        embedding_column = "embedding, " if legacy_embedding else ""
        embedding_placeholder = "?, " if legacy_embedding else ""
        embedding_value = (
            (_json_dumps(vector) if vector is not None else None,) if legacy_embedding else ()
        )
        capture_meta_delta = (
            self._pending_deltas is not None
            and self._active_node_meta is not None
            and self._active_node_meta_state is not None
            and self._active_node_meta_state[0] == "rev"
        )
        pre_meta_rev = self._read_active_node_meta_revision() if capture_meta_delta else None
        usefulness_score = float(stats_data.get("usefulness_score", 0.0))
        row = self._conn.execute(
            f"""
            INSERT INTO nodes (
                id, level, content, content_fingerprint, {embedding_column}scope, agent, task, context,
                timestamp, decayed, decay_reason, access_count, last_accessed,
                usefulness_score, confidence, unique_agents, temporal_hint,
                source_traces, corrections, provenance, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, {embedding_placeholder}?, ?, ?, ?, ?, 0, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING rowid, *
            """,
            (
                new_id,
                level,
                content,
                fingerprint,
                *embedding_value,
                scope,
                agent,
                task,
                _json_dumps(context_data),
                node_timestamp,
                int(stats_data.get("access_count", 0)),
                _optional_str(stats_data.get("last_accessed")),
                usefulness_score,
                confidence,
                unique_agents,
                _optional_str(stats_data.get("temporal_hint")),
                _json_dumps(source_traces),
                _json_dumps(corrections),
                _json_dumps(provenance_data),
                now,
                now,
            ),
        ).fetchone()
        if row is None:
            raise RuntimeError("node insert returned no row")
        new_id = str(row["id"])
        if pre_meta_rev is not None:
            post_meta_rev = self._read_active_node_meta_revision()
            if post_meta_rev == pre_meta_rev + 1:
                self._stage_active_meta_delta(
                    ("insert", pre_meta_rev, post_meta_rev, int(row["rowid"]), new_id, scope, confidence, usefulness_score)
                )

        # A supplied vector makes content searchable now. Only content_vector
        # can supply a single chunk; representatives require content encoding.
        # Callers without a vector own eager indexing or leave bounded repair.
        if prepared_chunks is not None:
            self._replace_node_chunks(new_id, prepared_chunks, fingerprint)
        elif vector:
            self._write_node_chunks(new_id, content, fingerprint, content_vector)

        self._retire_exact_copy_peers(candidate)
        return _node_from_row(row)

    def append_trace(
        self,
        content: str,
        context: Mapping[str, Any] | None = None,
        *,
        feedback: Mapping[str, Any] | None = None,
        node_id: str | None = None,
    ) -> Node:
        stats = dict(feedback or {})
        return self.create_node(
            level="trace", content=content, context=context, stats=stats, node_id=node_id,
        )

    def append_trace_with_rejected_alternatives(
        self,
        content: str,
        context: Mapping[str, Any] | None = None,
        *,
        feedback: Mapping[str, Any] | None = None,
        alternatives_considered: Iterable[Mapping[str, Any]] | None = None,
    ) -> tuple[Node, list[Node]]:
        """Append one primary trace and rejected-alternative traces atomically."""

        alternatives = _normalize_rejected_alternatives(alternatives_considered)
        if not alternatives:
            return self.append_trace(content, context, feedback=feedback), []

        rejected_nodes: list[Node] = []
        with self.transaction():
            primary = self._insert_node(
                level="trace",
                content=content,
                context=context,
                stats=dict(feedback or {}),
            )
            base_context = dict(primary.context)
            for alternative in alternatives:
                approach = alternative["approach"]
                reason = alternative["rejected_because"]
                rejected_context = dict(base_context)
                rejected_context["is_rejected_alternative"] = True
                rejected_context["rejected_for"] = primary.id
                rejected_context["approach"] = approach
                rejected_stats = {
                    "confidence": max(0.0, min(1.0, primary.confidence * 0.5)),
                    "unique_agents": primary.unique_agents,
                    "usefulness_score": min(0.0, primary.usefulness_score),
                }
                rejected = self._insert_node(
                    level="trace",
                    content=_rejected_alternative_content(approach, reason),
                    context=rejected_context,
                    stats=rejected_stats,
                )
                self._insert_connection(
                    rejected.id,
                    primary.id,
                    "contradicts",
                    weight=1.0,
                    metadata={
                        "kind": REJECTED_ALTERNATIVE_KIND,
                        "reason": reason,
                        "approach": approach,
                    },
                )
                rejected_nodes.append(rejected)

        # Only a later same-content insert can retire an earlier row in this
        # batch. Re-read just those rows so each returned Node keeps the
        # persisted decay state; an ordinary batch has no readback at all.
        batch = [primary, *rejected_nodes]
        following = Counter(node.content for node in batch)
        returned: list[Node] = []
        for node in batch:
            following[node.content] -= 1
            refreshed = self.get_node(node.id) if following[node.content] else node
            if refreshed is None:
                raise RuntimeError("trace insert disappeared before return")
            returned.append(refreshed)
        return returned[0], returned[1:]

    def create_trace(
        self,
        content: str,
        context: Mapping[str, Any] | None = None,
        *,
        feedback: Mapping[str, Any] | None = None,
    ) -> Node:
        return self.append_trace(content, context, feedback=feedback)

    def get_node(self, node_id: str) -> Node | None:
        row = self._conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        return _node_from_row(row) if row else None

    def get_nodes(
        self, node_ids: Iterable[str], *, include_embedding: bool = True,
    ) -> dict[str, Node]:
        decode = _node_from_row if include_embedding else _node_for_output
        nodes: dict[str, Node] = {}
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            with closing(self._conn.execute(
                f"SELECT * FROM nodes WHERE id IN ({placeholders}) ORDER BY id", chunk
            )) as rows:
                for row in rows:
                    node = decode(row)
                    nodes[node.id] = node
        return nodes

    def get_recall_nodes(
        self, node_ids: Iterable[str], plan: ScopePlan, *, include_embedding: bool = True,
    ) -> dict[str, Node]:
        """Materialize live candidates admitted by the current recall plan.

        Admission and body selection share one SQL statement per batch, so an
        excluded node's body is neither returned nor decoded. Exact readers
        retain their independent full-node and decayed-history contracts.
        """
        decode = _node_from_row if include_embedding else _node_for_output
        nodes: dict[str, Node] = {}
        # A decoder failure must close the suspended batch even if its caller
        # retains the exception traceback (and therefore this generator).
        with closing(self._recall_node_rows(node_ids, plan, columns="*")) as rows:
            for row in rows:
                node = decode(row)
                nodes[node.id] = node
                del row
        return nodes

    def _read_cache_state(self) -> tuple[Any, ...] | None:
        """Return narrow domain revisions when available, else legacy ``(data_version, total_changes)``."""
        if not self.cacheable_read:
            return None
        tc = self._conn.total_changes
        snap_serial = getattr(self, "_savepoint_serial", 0)
        if self._owns_read_snapshot and self._snapshot_cache_state is not None:
            if self._snapshot_cache_state[0] == snap_serial and self._snapshot_cache_state[1] == tc:
                return self._snapshot_cache_state[2]
        cursor = self._conn.cursor()
        cursor.row_factory = None
        try:
            try:
                rev_rows = dict(
                    cursor.execute(
                        "SELECT key, value FROM metadata WHERE key IN (?, ?, ?)",
                        _READ_CACHE_REVISION_KEYS,
                    ).fetchall()
                )
            except sqlite3.DatabaseError:
                return None
            if len(rev_rows) == 3:
                state: tuple[Any, ...] = (
                    "rev",
                    int(rev_rows[_ACTIVE_NODE_META_REVISION_KEY]),
                    int(rev_rows[_SCHEMA_NODE_META_REVISION_KEY]),
                    int(rev_rows[_CONNECTIONS_REVISION_KEY]),
                )
                if self._owns_read_snapshot:
                    self._snapshot_cache_state = (snap_serial, tc, state)
                return state
            try:
                data_version = int(cursor.execute("PRAGMA data_version").fetchone()[0])
            except sqlite3.DatabaseError:
                return None
            state = ("legacy", data_version, tc)
            if (
                self._active_node_meta_state == state
                or self._supersedes_index_state == state
                or self._graph_edge_cache_state == state
                or self._schema_triggers_cache_state == state
                or self._schema_dedup_cache_state == state
            ):
                if self._owns_read_snapshot:
                    self._snapshot_cache_state = (snap_serial, tc, state)
                return state
            # Read-only WAL snapshots without a shared -shm file advance data_version on
            # every statement; skip caching there rather than rebuilding on every query.
            if int(cursor.execute("PRAGMA data_version").fetchone()[0]) != data_version:
                self._clear_read_caches()
                return None
            if self._owns_read_snapshot:
                self._snapshot_cache_state = (snap_serial, tc, state)
            return state
        finally:
            cursor.close()

    @staticmethod
    def _active_meta_domain_state(state: tuple[Any, ...]) -> tuple[Any, ...]:
        return ("rev", state[1]) if state[0] == "rev" else state

    @staticmethod
    def _schema_meta_domain_state(state: tuple[Any, ...]) -> tuple[Any, ...]:
        return ("rev", state[2]) if state[0] == "rev" else state

    @staticmethod
    def _connections_domain_state(state: tuple[Any, ...]) -> tuple[Any, ...]:
        return ("rev", state[3]) if state[0] == "rev" else state

    @staticmethod
    def _graph_edge_domain_state(state: tuple[Any, ...]) -> tuple[Any, ...]:
        return ("rev", state[3], state[1]) if state[0] == "rev" else state

    def _clear_read_caches(self) -> None:
        self._active_node_meta = None
        self._active_node_meta_state = None
        self._supersedes_index = None
        self._supersedes_index_state = None
        self._graph_edge_cache = None
        self._graph_edge_cache_state = None
        self._schema_triggers_cache = None
        self._schema_triggers_cache_state = None
        self._schema_dedup_cache = None
        self._schema_dedup_cache_state = None

    def _get_active_node_meta(self, *, build: bool = True) -> _ActiveNodeMeta | None:
        if not hasattr(self._conn, "create_function"):
            return None
        if not build and self._active_node_meta is None:
            return None
        raw_state = self._read_cache_state()
        if raw_state is None:
            return None
        state = self._active_meta_domain_state(raw_state)
        if self._active_node_meta is not None and self._active_node_meta_state == state:
            return self._active_node_meta
        if not build:
            return None
        cursor = self._conn.cursor()
        cursor.row_factory = None
        try:
            if _ACTIVE_NODE_META_MIN_NODES > 0:
                try:
                    row = cursor.execute("SELECT MAX(rowid) FROM nodes").fetchone()
                except sqlite3.DatabaseError as exc:
                    msg = str(exc)
                    if "is prohibited" in msg or "not authorized" in msg:
                        return None
                    raise
                max_rowid = row[0] if row is not None else None
                if max_rowid is None or int(max_rowid) < _ACTIVE_NODE_META_MIN_NODES:
                    self._active_node_meta = None
                    self._active_node_meta_state = None
                    return None
            by_rowid: dict[int, tuple[str, str, float, float]] = {}
            rowid_by_id: dict[str, int] = {}
            scope_by_id: dict[str, str] = {}
            scope_counts: dict[str, int] = {}
            scope_intern: dict[str, str] = {}
            try:
                cursor.execute(
                    "SELECT rowid, id, scope, confidence, usefulness_score"
                    " FROM nodes WHERE decayed = 0"
                )
                for rowid, node_id, scope, confidence, usefulness in cursor:
                    interned_scope = scope_intern.setdefault(scope, scope)
                    by_rowid[rowid] = (node_id, interned_scope, confidence, usefulness)
                    rowid_by_id[node_id] = rowid
                    scope_by_id[node_id] = interned_scope
                    scope_counts[interned_scope] = scope_counts.get(interned_scope, 0) + 1
            except sqlite3.OperationalError as exc:
                if not str(exc).startswith("Could not decode to UTF-8 column "):
                    raise
                self._active_node_meta = None
                self._active_node_meta_state = None
                return None
            except sqlite3.DatabaseError as exc:
                msg = str(exc)
                if "is prohibited" in msg or "not authorized" in msg:
                    return None
                raise
        finally:
            cursor.close()
        meta = _ActiveNodeMeta(
            by_rowid, rowid_by_id, scope_by_id, scope_counts,
        )
        self._active_node_meta = meta
        self._active_node_meta_state = state
        return meta

    def _get_supersedes_index(self, *, build: bool = True) -> _SupersedesIndex | None:
        if not build and self._supersedes_index is None:
            return None
        raw_state = self._read_cache_state()
        if raw_state is None:
            return None
        state = self._connections_domain_state(raw_state)
        if self._supersedes_index is not None and self._supersedes_index_state == state:
            return self._supersedes_index
        if not build:
            return None
        cursor = self._conn.cursor()
        cursor.row_factory = None
        by_src_lists: dict[str, list[str]] = {}
        by_tgt_lists: dict[str, list[str]] = {}
        try:
            try:
                # Include `type != 'related'` so SQLite selects partial idx_connections_type.
                cursor.execute(
                    f"SELECT source_id, target_id FROM connections"
                    f" WHERE type != 'related' AND {correction_sql()}"
                )
                for raw_src, raw_tgt in cursor:
                    src = raw_src if type(raw_src) is str else str(raw_src)
                    tgt = raw_tgt if type(raw_tgt) is str else str(raw_tgt)
                    by_src_lists.setdefault(src, []).append(tgt)
                    by_tgt_lists.setdefault(tgt, []).append(src)
            except sqlite3.DatabaseError as exc:
                msg = str(exc)
                if "is prohibited" in msg or "not authorized" in msg:
                    return None
                raise
        finally:
            cursor.close()
        idx = _SupersedesIndex(
            targets_by_source={k: tuple(v) for k, v in by_src_lists.items()},
            sources_by_target={k: tuple(v) for k, v in by_tgt_lists.items()},
        )
        self._supersedes_index = idx
        self._supersedes_index_state = state
        return idx

    def _get_graph_edge_cache(self) -> _RecallGraphEdgeCache | None:
        raw_state = self._read_cache_state()
        if raw_state is None:
            return None
        state = self._graph_edge_domain_state(raw_state)
        if self._graph_edge_cache is not None and self._graph_edge_cache_state == state:
            return self._graph_edge_cache
        cache = _RecallGraphEdgeCache()
        self._graph_edge_cache = cache
        self._graph_edge_cache_state = state
        return cache

    def _get_schema_triggers_cache(self) -> _SchemaTriggersCache | None:
        raw_state = self._read_cache_state()
        if raw_state is None:
            return None
        state = self._schema_meta_domain_state(raw_state)
        if self._schema_triggers_cache is not None and self._schema_triggers_cache_state == state:
            return self._schema_triggers_cache
        sql, params = _schema_triggers_query(include_scope=True)
        cursor = self._conn.cursor()
        cursor.row_factory = None
        all_rows: list[tuple[str, str]] = []
        by_scope_lists: dict[str, list[tuple[str, str]]] = {}
        try:
            try:
                cursor.execute(sql, params)
                for raw_id, raw_trigger, raw_scope in cursor:
                    if not raw_trigger:
                        continue
                    pair = (
                        raw_id if type(raw_id) is str else str(raw_id),
                        raw_trigger if type(raw_trigger) is str else str(raw_trigger),
                    )
                    scope_str = raw_scope if type(raw_scope) is str else str(raw_scope)
                    all_rows.append(pair)
                    by_scope_lists.setdefault(scope_str, []).append(pair)
            except sqlite3.DatabaseError as exc:
                msg = str(exc)
                if "is prohibited" in msg or "not authorized" in msg:
                    return None
                raise
        finally:
            cursor.close()
        cache = _SchemaTriggersCache(
            all_triggers=tuple(all_rows),
            by_scope={k: tuple(v) for k, v in by_scope_lists.items()},
        )
        self._schema_triggers_cache = cache
        self._schema_triggers_cache_state = state
        return cache

    def _get_schema_dedup_cache(
        self,
    ) -> dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] | None:
        raw_state = self._read_cache_state()
        if raw_state is None:
            return None
        state = self._schema_meta_domain_state(raw_state)
        if self._schema_dedup_cache is not None and self._schema_dedup_cache_state == state:
            return self._schema_dedup_cache
        cursor = self._conn.cursor()
        cursor.row_factory = None
        cache: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] = {}
        try:
            try:
                cursor.execute(
                    f"{_SCHEMA_DEDUP_SELECT_SQL}"
                    " FROM nodes WHERE level != 'trace' AND level IN ('concept', 'schema')"
                    r" AND (instr(provenance, 'procedural') OR instr(provenance, '\u'))"
                )
                _collect_schema_dedup_rows(cursor, cache)
            except sqlite3.OperationalError as exc:
                if not str(exc).startswith("Could not decode to UTF-8 column "):
                    raise
                return None
            except sqlite3.DatabaseError as exc:
                msg = str(exc)
                if "is prohibited" in msg or "not authorized" in msg:
                    return None
                raise
        finally:
            cursor.close()
        self._schema_dedup_cache = cache
        self._schema_dedup_cache_state = state
        return cache

    def get_recall_node_ids(self, node_ids: Iterable[str], plan: ScopePlan) -> set[str]:
        """Read admitted identities for source paths without selecting bodies."""
        with closing(self._recall_node_rows(node_ids, plan, columns="id")) as rows:
            return {str(row["id"]) for row in rows}

    def get_recall_candidates(
        self, node_ids: Iterable[str], plan: ScopePlan,
    ) -> dict[str, RecallCandidateNode]:
        """Read lightweight live candidates admitted by ``plan`` without full JSON bodies.

        Avoids loading and decoding ``provenance``, ``source_traces``,
        ``corrections``, ``embedding``, and ordinary ``context`` until final
        selection hydrates chosen winners.
        """
        predicate, scopes = _recall_node_predicate(plan)
        if plan.restricted and not scopes:
            return {}
        meta = self._get_active_node_meta()
        if meta is not None:
            allowed = meta.allowed_ids(plan)
            rowid_by_id = meta.rowid_by_id
            admitted_rowids = sorted(
                rowid_by_id[nid] for nid in set(node_ids) if nid in allowed
            )
            if not admitted_rowids:
                return {}
            by_id: dict[str, RecallCandidateNode] = {}
            prev_nid = ""
            is_sorted = True
            for offset in range(0, len(admitted_rowids), 999):
                chunk = admitted_rowids[offset : offset + 999]
                placeholders = ",".join("?" for _ in chunk)
                cursor = self._conn.cursor()
                cursor.row_factory = None
                with closing(cursor):
                    cursor.execute(
                        f"{_RECALL_CANDIDATE_SELECT_SQL} FROM nodes WHERE rowid IN ({placeholders})",
                        chunk,
                    )
                    prev_nid, is_sorted = _collect_recall_candidate_rows(
                        cursor, by_id, prev_nid, is_sorted,
                    )
            return by_id if is_sorted else {nid: by_id[nid] for nid in sorted(by_id)}

        candidates: dict[str, RecallCandidateNode] = {}
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            cursor = self._conn.cursor()
            cursor.row_factory = None
            with closing(cursor):
                cursor.execute(
                    f"{_RECALL_CANDIDATE_SELECT_SQL} FROM nodes"
                    f" WHERE id IN ({placeholders}) AND {predicate} ORDER BY id",
                    (*chunk, *scopes),
                )
                _collect_recall_candidate_rows(cursor, candidates, "", True)
        return candidates

    def get_recall_map_metadata(
        self, node_ids: Iterable[str],
    ) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
        """Read only the structural, path, and journal-classification keys needed by RecallMapBuilder."""
        metadata: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        meta = self._get_active_node_meta()
        missing_ids: Iterable[str] = node_ids
        if meta is not None:
            rowid_by_id = meta.rowid_by_id
            active_rowids: list[int] = []
            fallback_ids: list[str] = []
            for nid in set(node_ids):
                rid = rowid_by_id.get(nid)
                if rid is not None:
                    active_rowids.append(rid)
                else:
                    fallback_ids.append(nid)
            if active_rowids:
                active_rowids.sort()
                for offset in range(0, len(active_rowids), 999):
                    chunk = active_rowids[offset : offset + 999]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor = self._conn.cursor()
                    cursor.row_factory = None
                    with closing(cursor):
                        cursor.execute(
                            f"{_RECALL_MAP_META_SELECT_SQL} FROM nodes WHERE rowid IN ({placeholders})",
                            chunk,
                        )
                        _collect_recall_map_meta_rows(cursor, metadata)
            missing_ids = fallback_ids
        for chunk in _node_read_batches(missing_ids):
            placeholders = ",".join("?" for _ in chunk)
            cursor = self._conn.cursor()
            cursor.row_factory = None
            with closing(cursor):
                cursor.execute(
                    f"{_RECALL_MAP_META_SELECT_SQL} FROM nodes WHERE id IN ({placeholders}) ORDER BY id",
                    chunk,
                )
                _collect_recall_map_meta_rows(cursor, metadata)
        return metadata

    def get_recall_schema_dedup_metadata(
        self, node_ids: Iterable[str],
    ) -> dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]]:
        """Read only procedural derivation metadata needed by ``collapse_schema_duplicates``."""
        cached_dedup = self._get_schema_dedup_cache()
        if cached_dedup is not None:
            result: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] = {}
            for nid in node_ids:
                entry = cached_dedup.get(nid)
                if entry is not None:
                    result[nid] = entry
            return result
        metadata: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] = {}
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            cursor = self._conn.cursor()
            cursor.row_factory = None
            with closing(cursor):
                cursor.execute(
                    f"{_SCHEMA_DEDUP_SELECT_SQL} FROM nodes WHERE id IN ({placeholders})"
                    " AND level IN ('concept', 'schema')"
                    r" AND (instr(provenance, 'procedural') OR instr(provenance, '\u'))",
                    chunk,
                )
                _collect_schema_dedup_rows(cursor, metadata)
        return metadata

    def _recall_node_rows(
        self, node_ids: Iterable[str], plan: ScopePlan, *, columns: str,
    ) -> Iterator[sqlite3.Row]:
        """Stream admitted rows; consumers must close this iterator on exit."""
        predicate, scopes = _recall_node_predicate(plan)
        if plan.restricted and not scopes:
            return
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            with closing(self._conn.execute(
                f"SELECT {columns} FROM nodes WHERE id IN ({placeholders}) AND {predicate} ORDER BY id", (*chunk, *scopes),
            )) as rows:
                yield from rows

    def get_node_scopes(self, node_ids: Iterable[str]) -> dict[str, str]:
        """Read existing identities and authoritative scopes, including decayed nodes."""
        ids = set(node_ids)
        if not ids:
            return {}
        # A single indexed batch can use a current cache without rebuilding it.
        meta = self._get_active_node_meta(build=len(ids) > _VALIDITY_BATCH_SIZE)
        scopes: dict[str, str] = {}
        if meta is not None:
            active = meta.scope_by_id
            scopes = {nid: active[nid] for nid in ids if nid in active}
            ids.difference_update(scopes)
        for chunk in _node_read_batches(ids):
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT id, scope FROM nodes WHERE id IN ({placeholders}) ORDER BY id", chunk
            )
            scopes.update((str(row["id"]), str(row["scope"])) for row in rows)
        return scopes if meta is None else {nid: scopes[nid] for nid in sorted(scopes)}

    def get_node_endpoints(self, node_ids: Iterable[str]) -> dict[str, NodeEndpoint]:
        """Read current reference endpoints without materializing node bodies."""
        endpoints: dict[str, NodeEndpoint] = {}
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT id, decayed FROM nodes WHERE id IN ({placeholders}) ORDER BY id", chunk
            ).fetchall()
            for row in rows:
                endpoint = NodeEndpoint(id=str(row["id"]), decayed=bool(row["decayed"]))
                endpoints[endpoint.id] = endpoint
        return endpoints

    def get_node_contents(self, node_ids: Iterable[str]) -> dict[str, NodeContent]:
        """Read source facts without context or statistics, including decayed nodes."""
        return self._read_node_sources(
            node_ids, "level, scope", lambda key, text, row: NodeContent(key, text, row["level"], row["scope"]),
        )

    def get_node_provenance(self, node_ids: Iterable[str]) -> dict[str, NodeProvenance]:
        """Validate the same sources, retaining only facts used by provenance.

        Content is still selected, decoded and converted: an unreadable source
        must fail required feedback even when its text is not being graded.
        """
        return self._read_node_sources(
            node_ids, "level", lambda key, text, row: NodeProvenance(key, row["level"]),
        )

    def _read_node_sources(
        self, node_ids: Iterable[str], columns: str, project: Callable[[str, str, sqlite3.Row], _SourceFact],
    ) -> dict[str, _SourceFact]:
        """Finish validation and close every batch before returning source facts."""
        sources: dict[str, _SourceFact] = {}
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            with closing(self._conn.execute(
                f"SELECT id, content, {columns} FROM nodes WHERE id IN ({placeholders}) ORDER BY id", chunk
            )) as rows:
                for row in rows:
                    node_id = str(row["id"])
                    sources[node_id] = project(node_id, str(row["content"]), row)
                    del row
        return sources

    def get_node_knowledge(
        self, node_ids: Iterable[str], *, context_key: str | None = None,
        for_recall: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Read exact content and stored validity without materializing Nodes.

        Ordinary object fields are projected in SQLite. Raw JSON preserves
        null, booleans and large integers. Relation validity and correction-text
        shaping remain the readers' shared work. Recall already has content
        and identity from the same snapshot. Its selected records must still
        reject malformed sources and vectors before recording consumption.
        """
        fields = {"provenance": "supersedes"}
        if for_recall:
            vector = "embedding" if self._node_embedding_column_present() else "NULL"
            columns = (
                " CASE WHEN NOT json_valid(source_traces) THEN source_traces END AS invalid_sources,"
                f" CASE WHEN NOT json_valid({vector}) THEN {vector} END AS invalid_vector"
            )
        else:
            columns = "level, content, scope, decayed"
        if context_key is not None:
            fields["context"] = context_key

        params = []
        for column, key in fields.items():
            source = column
            fallback = ""
            if for_recall and column == "provenance":
                # Recall requires a Python-readable object before recording access.
                # Keep JSON5, malformed text and legacy bytes out of SQLite paths.
                valid = "typeof(provenance) = 'text' AND json_valid(provenance)"
                source = f"CASE WHEN {valid} THEN provenance END"
                fallback = (
                    f" WHEN NOT ({valid}) THEN provenance"
                    " WHEN json_type(provenance) != 'object' OR _lm_needs_python_json(provenance) THEN provenance"
                )
            # SQLite paths take the first match and can alias a key at NUL.
            # Check decoded names together and let json.loads resolve ambiguity.
            params.extend((None if "\x00" in key else _json_member_path(key), key))
            columns += (
                f", ({source}) -> ? AS {column}_value"
                f", CASE WHEN {column} = '{{}}' THEN NULL{fallback}"
                " WHEN (SELECT count(*) FILTER (WHERE key = ?) > 1"
                f" OR max(instr(key, char(0))) FROM json_each({column}))"
                f" THEN {column} END AS raw_{column}"
            )
        nodes: dict[str, dict[str, Any]] = {}
        for chunk in _node_read_batches(node_ids):
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT id, decay_reason, corrections, {columns}"
                f" FROM nodes WHERE id IN ({placeholders}) ORDER BY id",
                (*params, *chunk),
            ).fetchall()
            for row in rows:
                node: dict[str, Any] = {"id": str(row["id"]), "decay_reason": row["decay_reason"]}
                if for_recall:
                    if row["invalid_sources"] is not None:
                        _json_loads(row["invalid_sources"], [])
                    if row["invalid_vector"] is not None:
                        _json_loads(row["invalid_vector"], None)
                else:
                    node.update(level=row["level"], content=str(row["content"]),
                                scope=str(row["scope"]), decayed=bool(row["decayed"]))
                for column, key in fields.items():
                    raw = row[f"raw_{column}"]
                    if raw is not None:
                        obj = _json_loads(raw, {})
                        if isinstance(obj, dict):
                            obj = {key: obj[key]} if key in obj else {}
                        node[column] = obj
                    else:
                        value = row[f"{column}_value"]
                        node[column] = {key: _json_loads(value, None)} if value is not None else {}
                corrections = row["corrections"]
                node["provenance"]["corrections"] = [] if corrections == "[]" else _json_loads(corrections, [])
                nodes[node["id"]] = node
        return nodes

    def list_nodes(
        self,
        *,
        level: NodeLevel | None = None,
        scope: str | None = None,
        source_ids: Iterable[str] | None = None,
        include_decayed: bool = False,
        limit: int = 100,
        offset: int = 0,
        include_embedding: bool = True,
    ) -> list[Node]:
        """List nodes, optionally citing any of the given source identities.

        Source traces and source concepts are citations; callers still verify
        materializer ownership. Related edges alone are not recorded inputs.
        """
        decode = _node_from_row if include_embedding else _node_for_output
        clauses: list[str] = []
        params: list[Any] = []
        if level is not None:
            self._validate_level(level)
            # Across scopes, favor timestamp order over sorting every trace by treating
            # the level as nonselective. SQLite still orders timestamp ties by id.
            recent_traces = level == "trace" and scope is None and not include_decayed and source_ids is None
            clauses.append("likely(level = ?)" if recent_traces else "level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if not include_decayed:
            clauses.append("decayed = 0")
        if source_ids is not None:
            sources = _json_dumps(list(source_ids))
            clauses.append("""(
                EXISTS (
                    SELECT 1 FROM json_each(source_traces)
                    WHERE value IN (SELECT value FROM json_each(?))
                ) OR EXISTS (
                    SELECT 1 FROM json_each(provenance, '$.source_concepts')
                    WHERE value IN (SELECT value FROM json_each(?))
                )
            )""")
            params.extend([sources, sources])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([int(limit), int(offset)])
        with closing(self._conn.execute(
            f"SELECT * FROM nodes {where} ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?",
            params,
        )) as rows:
            return [decode(row) for row in rows]

    def active_concepts_exceed(self, scope: str, limit: int) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM nodes WHERE level = 'concept' AND scope = ? AND decayed = 0 LIMIT 1 OFFSET ?",
            (scope, limit),
        ).fetchone() is not None

    def list_concept_browse_fields(self, *, scope: str, limit: int) -> list[ConceptBrowseFields]:
        """Read the newest active concept prefix before consumer filtering."""
        rows = self._conn.execute(
            """
            SELECT id, scope, confidence, usefulness_score, access_count, timestamp
            FROM nodes WHERE level = 'concept' AND scope = ? AND decayed = 0
            ORDER BY timestamp DESC, id DESC LIMIT ?
            """,
            (scope, int(limit)),
        ).fetchall()
        return [ConceptBrowseFields(
            id=str(row["id"]), scope=str(row["scope"]),
            confidence=float(row["confidence"]),
            usefulness_score=float(row["usefulness_score"]),
            access_count=int(row["access_count"]), timestamp=str(row["timestamp"]),
        ) for row in rows]

    @contextmanager
    def stream_global_concept_provenance(
        self, *, limit: int,
    ) -> Iterator[Iterator[tuple[str, dict[str, Any]]]]:
        """Traverse identity/provenance for the active global concept prefix.

        The limit precedes consumer admission. Consume inside the context and
        exhaust the selected prefix to validate even unrelated metadata before
        any writes. Context exit releases the row and cursor on every path.
        """
        with closing(self._conn.execute(
            """
            SELECT id, provenance FROM nodes
            WHERE level = 'concept' AND scope = 'global' AND decayed = 0
            ORDER BY timestamp DESC, id DESC LIMIT ?
            """,
            (int(limit),),
        )) as cursor:
            def records() -> Iterator[tuple[str, dict[str, Any]]]:
                for row in cursor:
                    provenance = _json_loads(row["provenance"], {})
                    if not isinstance(provenance, dict):
                        raise TypeError("node provenance must be a JSON object")
                    yield str(row["id"]), provenance

            with closing(records()) as rows:
                yield rows

    def schema_triggers(
        self, scope: str | None, *, strategy: str | None = None,
        node_ids: list[str] | None = None,
    ) -> list[tuple[str, str]]:
        """``(id, trigger)`` of live triggered schemas and group carriers in ``scope`` (``None``: all).

        Name matching can restrict the read to ranked identities. A strategy
        selector also reads provenance to discover materializer owners.
        """

        if strategy is None and node_ids is None:
            cached_triggers = self._get_schema_triggers_cache()
            if cached_triggers is not None:
                if scope is None:
                    return list(cached_triggers.all_triggers)
                return list(cached_triggers.by_scope.get(scope, ()))

        sql, params = _schema_triggers_query(
            scope,
            node_ids=node_ids,
            include_provenance=strategy is not None,
        )
        rows = self._conn.execute(sql, params).fetchall()
        result: list[tuple[str, str]] = []
        for row in rows:
            raw_trigger = row[1]
            if not raw_trigger:
                continue
            if strategy is not None:
                provenance = _json_loads(row[2], {})
                if not isinstance(provenance, dict):
                    raise TypeError("node provenance must be a JSON object")
                if provenance.get("strategy") != strategy:
                    continue
            raw_id = row[0]
            result.append((
                raw_id if type(raw_id) is str else str(raw_id),
                raw_trigger if type(raw_trigger) is str else str(raw_trigger),
            ))
        return result

    def list_nodes_by_context(
        self,
        *,
        scope: str,
        context_filters: dict[str, str],
        level: NodeLevel | None = "trace",
        include_decayed: bool = False,
        limit: int = 1000,
        include_embedding: bool = True,
    ) -> list[Node]:
        decode = _node_from_row if include_embedding else _node_for_output
        clauses: list[str] = ["scope = ?"]
        params: list[Any] = [normalize_scope(scope)]
        if level is not None:
            self._validate_level(level)
            clauses.append("level = ?")
            params.append(level)
        if not include_decayed:
            clauses.append("decayed = 0")

        for field, value in context_filters.items():
            if field not in _CONTEXT_LOOKUP_FIELDS:
                raise ValueError(f"unsupported context lookup field: {field}")
            # Compare decoded member names directly: a JSON path can alias a
            # NUL-suffixed key. Only JSON strings can satisfy a string filter.
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(nodes.context) "
                "WHERE key = ? AND type = 'text' AND atom = ?)"
            )
            params.extend((field, value))

        params.append(int(limit))
        with closing(self._conn.execute(
            f"""
            SELECT *
            FROM nodes
            WHERE {' AND '.join(clauses)}
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            """,
            params,
        )) as rows:
            return [decode(row) for row in rows]

    def get_node_feedback_stats(self, node_id: str) -> NodeFeedbackStats | None:
        row = self._conn.execute(
            """SELECT id, scope, agent, task, confidence, unique_agents, usefulness_score, access_count
               FROM nodes WHERE id = ?""", (node_id,),
        ).fetchone()
        return NodeFeedbackStats(**row) if row is not None else None

    def update_usefulness(self, node: NodeFeedbackStats, usefulness: float) -> str:
        """Apply feedback to the observed stats and return the reconciled scope."""
        # Project raw JSON so booleans, containers and large numbers retain
        # Python's exact conversions. Timestamp needs only a presence check.
        fields = self._conn.execute(
            r"""SELECT key, CASE WHEN key = 'timestamp' THEN 'null'
                                 WHEN instr(context, '\u0000') = 0 THEN context -> field.fullkey
                            END AS encoded
                FROM nodes, json_each(CASE WHEN json_valid(context) THEN context END) AS field
                WHERE nodes.id = ? AND key IN ('scope', 'timestamp', 'agent', 'task')""", (node.id,),
        ).fetchall()
        projected = {field["key"]: field["encoded"] for field in fields}
        values = {}
        if ("scope" in projected and "timestamp" in projected and len(projected) == len(fields)
                and None not in projected.values()):
            context = {key: _json_loads(raw, None) for key, raw in projected.items()}
        else:
            # Read the object for missing defaults or ambiguous JSON paths
            # (duplicate or NUL-aliased keys), preserving json.loads semantics.
            row = self._conn.execute("SELECT context, timestamp FROM nodes WHERE id = ?", (node.id,)).fetchone()
            if row is None:
                raise KeyError(node.id)
            context = dict(_json_loads(row["context"], {}))
            if "scope" not in context or "timestamp" not in context:
                context.setdefault("scope", node.scope)
                context.setdefault("timestamp", row["timestamp"])
                values["context"] = _json_dumps(context)
        columns = _context_columns(context, node.scope, node.agent, node.task)
        values.update({key: value for key, value in columns.items() if value != getattr(node, key)})
        if node.unique_agents <= 1 and node.confidence > 0.5:
            values["confidence"] = 0.5
        if usefulness != node.usefulness_score:
            values["usefulness_score"] = usefulness
        values["updated_at"] = _utc_now()
        with self.transaction():
            capture_meta_delta = (
                "scope" not in values
                and self._pending_deltas is not None
                and self._active_node_meta is not None
                and self._active_node_meta_state is not None
                and self._active_node_meta_state[0] == "rev"
            )
            pre_meta_rev = self._read_active_node_meta_revision() if capture_meta_delta else None
            self._conn.execute(
                f"UPDATE nodes SET {', '.join(f'{key} = ?' for key in values)} WHERE id = ?",
                (*values.values(), node.id),
            )
            if pre_meta_rev is not None:
                post_meta_rev = self._read_active_node_meta_revision()
                if post_meta_rev == pre_meta_rev + 1:
                    self._stage_active_meta_delta(
                        (
                            "update",
                            pre_meta_rev,
                            post_meta_rev,
                            node.id,
                            values.get("confidence"),
                            values.get("usefulness_score"),
                        )
                    )
        return columns["scope"]

    def update_node(
        self,
        node_id: str,
        *,
        content: str | None = None,
        context: Mapping[str, Any] | None = None,
        embedding: Iterable[float] | None = None,
        representative_embedding: Iterable[float] | None = None,
        prepared_chunks: Sequence[tuple[TextChunk, Sequence[float]]] | None = None,
        stats: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        level: NodeLevel | None = None,  # moves the node, same id and history, to a level
        _existing: Node | None = None,
        _correction: dict[str, str] | None = None,
    ) -> Node:
        """Update changed facts atomically, using the vector roles of create_node.

        Stats and a correction append can use the caller's current transaction
        snapshot. Replacing content or JSON needs the raw row for byte comparison.
        """

        if _existing is not None and (
            (stats is None and _correction is None)
            or content is not None
            or context is not None
            or embedding is not None
            or representative_embedding is not None
            or prepared_chunks is not None
            or provenance is not None
            or level is not None
        ):
            raise ValueError("_existing requires a stats-only update or a correction append")
        row = None
        if _existing is not None and self._conn.in_transaction:
            if _existing.id != node_id:
                raise ValueError("_existing must describe the requested node")
            existing = _existing
        else:
            row = self._conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
            if row is None:
                raise KeyError(node_id)
            existing = _node_from_row(row)
        if existing.level == "trace" and content is not None and content != existing.content:
            raise ValueError("trace content is append-only and cannot be updated")

        context_data = dict(existing.context if context is None else context)
        context_data.setdefault("scope", existing.scope)
        context_data.setdefault("timestamp", existing.timestamp)
        stats_data = existing.stats
        if stats:
            stats_data.update(stats)
        new_content = existing.content if content is None else content
        content_changed = new_content != existing.content
        content_vector = None if embedding is None else copy_vector(embedding)
        vector = (
            copy_vector(representative_embedding)
            if representative_embedding is not None else content_vector
        )
        unique_agents = int(stats_data.get("unique_agents", existing.unique_agents))
        confidence = float(stats_data.get("confidence", existing.confidence))
        if unique_agents <= 1:
            confidence = min(confidence, 0.5)

        values = {
            "level": level or existing.level,
            **_context_columns(context_data, existing.scope, existing.agent, existing.task),
            "access_count": int(stats_data.get("access_count", existing.access_count)),
            "last_accessed": _optional_str(stats_data.get("last_accessed")),
            "usefulness_score": float(stats_data.get("usefulness_score", existing.usefulness_score)),
            "confidence": confidence,
            "unique_agents": unique_agents,
            "temporal_hint": _optional_str(stats_data.get("temporal_hint")),
        }
        values = {key: value for key, value in values.items() if value != getattr(existing, key)}
        if content_changed:
            values["content"] = new_content
            values["content_fingerprint"] = _content_fingerprint(new_content)
        # Omitted JSON families retain their stored bytes. Compare supplied
        # JSON as JSON: Python equality conflates values such as 1 and True.
        json_values = {}
        if context is not None or context_data != existing.context:
            json_values["context"] = context_data
        if provenance is not None or vector is not None or (content_changed and "embedding_space" in existing.provenance):
            provenance_data = dict(existing.provenance if provenance is None else provenance)
            source_traces = _as_list(provenance_data.pop("source_traces", existing.source_traces))
            corrections = _as_list(provenance_data.pop("corrections", existing.corrections))
            if vector is not None:
                _record_embedding_space(provenance_data, vector)
            elif not content_changed and "embedding_space" in existing.provenance:
                provenance_data["embedding_space"] = existing.provenance["embedding_space"]
            else:
                provenance_data.pop("embedding_space", None)
            json_values["provenance"] = provenance_data
            if provenance is not None and "source_traces" in provenance:
                json_values["source_traces"] = source_traces
            if provenance is not None and "corrections" in provenance:
                json_values["corrections"] = corrections
        if _correction is not None:
            json_values["corrections"] = [*existing.corrections, {"timestamp": _utc_now(), **_correction}]
        if vector is not None and self._node_embedding_column_present():
            json_values["embedding"] = vector
        for key, value in json_values.items():
            encoded = _json_dumps(value)
            if row is None or encoded != row[key]:
                values[key] = encoded
        values["updated_at"] = _utc_now()

        with self.transaction():
            capture_meta_delta = (
                "scope" not in values
                and "decayed" not in values
                and self._pending_deltas is not None
                and self._active_node_meta is not None
                and self._active_node_meta_state is not None
                and self._active_node_meta_state[0] == "rev"
            )
            pre_meta_rev = self._read_active_node_meta_revision() if capture_meta_delta else None
            updated_row = self._conn.execute(
                f"UPDATE nodes SET {', '.join(f'{key} = ?' for key in values)} "
                "WHERE id = ? RETURNING *",
                (*values.values(), node_id),
            ).fetchone()
            if pre_meta_rev is not None and updated_row is not None:
                post_meta_rev = self._read_active_node_meta_revision()
                if post_meta_rev == pre_meta_rev + 1:
                    self._stage_active_meta_delta(
                        (
                            "update",
                            pre_meta_rev,
                            post_meta_rev,
                            node_id,
                            values.get("confidence"),
                            values.get("usefulness_score"),
                        )
                    )
            # Representatives affect clustering, not content search. An unchanged
            # digest with current chunks needs no encoding or chunk replacement.
            if prepared_chunks is not None:
                self._replace_node_chunks(node_id, prepared_chunks, _content_fingerprint(new_content))
            elif content_vector or (vector and representative_embedding is not None and (
                content_changed or not self.node_chunks_are_current(node_id)
            )):
                fingerprint = values.get("content_fingerprint") or _content_fingerprint(new_content)
                self._write_node_chunks(node_id, new_content, fingerprint, content_vector)
            elif content_changed and self._chunk_table_present():
                self._conn.execute(
                    f"DELETE FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id = ?",
                    (node_id,),
                )
        return None if updated_row is None else _node_from_row(updated_row)  # type: ignore[return-value]

    def add_correction(
        self,
        node_id: str,
        *,
        old: str,
        new: str,
        by: str,
        stats: Mapping[str, Any] | None = None,
        _existing: Node | None = None,
    ) -> Node:
        """Append to current history, optionally using the teaching transaction's read."""

        nested = self._conn.in_transaction
        with self.transaction():
            return self.update_node(
                node_id, stats=stats, _existing=_existing if nested else None,
                _correction={"old": old, "new": new, "by": by},
            )

    def soft_delete_node(self, node_id: str, reason: str | None = None) -> Node:
        with self.transaction():
            row = self._conn.execute(
                """
                UPDATE nodes
                SET decayed = 1, decay_reason = ?, updated_at = ?
                WHERE id = ?
                RETURNING *
                """,
                (reason, _utc_now(), node_id),
            ).fetchone()
            if row is None:
                raise KeyError(node_id)
            self._delete_derived_embeddings(node_id)
            return _node_from_row(row)

    def delete_node(self, node_id: str, reason: str | None = None) -> Node:
        return self.soft_delete_node(node_id, reason)

    def create_connection(
        self,
        source_id: str,
        target_id: str,
        relation_type: ConnectionType,
        *,
        weight: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        merge: bool = False,
    ) -> Connection:
        """Replace an edge, or merge a contribution with ``merge=True``.

        Contributions take the maximum weight, clamped to [0, 1] and rounded
        to six decimals, and shallow-merge metadata with incoming keys winning.
        An unchanged contribution retains the row and its updated_at; every
        correction or verified exact-copy call still moves attached anchors.
        A semantic contribution replaces prior technical provenance on the
        same pair instead of inheriting its bookkeeping marker or weight.
        """

        with self.transaction(immediate=True):
            return self._insert_connection(
                source_id,
                target_id,
                relation_type,
                weight=weight,
                metadata=metadata,
                merge=merge,
                validate_endpoints=True,
            )

    def _insert_connection(
        self,
        source_id: str,
        target_id: str,
        relation_type: ConnectionType,
        *,
        weight: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        merge: bool = False,
        validate_endpoints: bool = False,
    ) -> Connection:
        """Apply one edge write inside the caller's transaction."""

        self._validate_connection_type(relation_type)
        metadata_data = dict(metadata or {})
        existing = None
        if merge:
            existing = self._conn.execute(
                """
                SELECT * FROM connections
                WHERE source_id = ? AND target_id = ? AND type = ?
                """,
                (source_id, target_id, relation_type),
            ).fetchone()
        row = self._write_connection(
            source_id, target_id, relation_type, weight, metadata_data,
            (existing["weight"], existing["metadata"]) if existing is not None else None,
            merge=merge, validate_endpoints=validate_endpoints,
        )
        return _connection_from_row(existing if row is None else row)

    def merge_related_edges(
        self, edges: Sequence[tuple[str, str, float, dict[str, Any]]],
    ) -> None:
        """Read exact pairs and apply contributions in order.

        Only the enclosing transaction keeps a batch read current. Without
        one, reserve a writer separately for each contribution.
        """
        if not self._conn.in_transaction:
            for source, target, weight, metadata in edges:
                self.create_connection(
                    source, target, "related", weight=weight, metadata=metadata, merge=True,
                )
            return

        # Short, repeatable VALUES statements bound preparation cost on large clusters.
        for batch in batched(edges, 64):
            current: dict[tuple[str, str], tuple[float, str] | None] = {
                (source, target): None for source, target, _, _ in batch
            }
            values = ",".join(["(?,?)"] * len(current))
            rows = self._conn.cursor()
            rows.row_factory = None
            rows.execute(
                f"""
                WITH wanted(s, t) AS (VALUES {values})
                SELECT s, t, c.weight, c.metadata
                FROM wanted CROSS JOIN connections c
                ON c.source_id = s AND c.target_id = t AND c.type = 'related'
                """,
                tuple(chain.from_iterable(current)),
            )
            for source, target, weight, raw in rows:
                current[source, target] = weight, raw
            for source, target, weight, metadata in batch:
                row = self._write_connection(
                    source, target, "related", weight, metadata, current[source, target],
                    merge=True, validate_endpoints=True, batch=True,
                )
                if row is not None:
                    current[source, target] = row["weight"], row["metadata"]

    def _write_connection(
        self, source_id: str, target_id: str, relation_type: ConnectionType,
        weight: float, metadata_data: dict[str, Any], existing: tuple[float, str] | None,
        *, merge: bool, validate_endpoints: bool, batch: bool = False,
    ) -> sqlite3.Row | None:
        """Return the written row, or None when the existing row is retained."""
        previous_json = metadata_json = None
        if existing is not None:
            stored_weight, raw = existing
            previous_weight = float(stored_weight)
            if batch and raw == _json_dumps(metadata_data) and not has_file_evidence(metadata_data):
                # Identical canonical metadata needs neither decoding nor merging.
                previous_json = metadata_json = raw
            else:
                previous = _connection_metadata(raw)
                if relation_type == "related" and has_file_evidence(previous):
                    previous_weight = self._conn.execute(
                        f"SELECT {checked_weight_sql()} FROM connections"
                        " WHERE source_id = ? AND target_id = ? AND type = 'related'",
                        (source_id, target_id),
                    ).fetchone()[0]
                if (is_semantic_relation(relation_type, metadata_data)
                        and (previous_weight is None or not is_semantic_relation(relation_type, previous))):
                    # Technical history supplies neither weight nor provenance.
                    existing = None
                else:
                    previous_json = _json_dumps(previous)
                    metadata_data = {**previous, **metadata_data}
            if existing is not None:
                weight = max(float(weight), previous_weight or 0.0)
        if merge:
            weight = round(min(1.0, max(0.0, float(weight))), 6)

        if validate_endpoints and existing is None:
            for node_id in (source_id, target_id):
                if self._conn.execute("SELECT 1 FROM nodes WHERE id = ?", (node_id,)).fetchone() is None:
                    raise KeyError(node_id)

        metadata_json = metadata_json or _json_dumps(metadata_data)
        unchanged = existing is not None and weight == existing[0] and metadata_json == previous_json
        copy_marker = (
            relation_type in ("related", "supersedes")
            and metadata_data.get("kind") == _DUPLICATE_CONTENT_KIND
        )
        correction = is_correction(relation_type, metadata_data)
        if unchanged and not (copy_marker or correction):
            return None

        # A batch keeps the same per-write savepoint as create_connection.
        with self.transaction() if batch else nullcontext():
            now = _utc_now()
            row = None
            if not unchanged:
                row = self._conn.execute(
                    """
                    INSERT INTO connections (
                        id, source_id, target_id, type, weight, metadata, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id, target_id, type) DO UPDATE SET
                        weight = excluded.weight,
                        metadata = excluded.metadata,
                        updated_at = excluded.updated_at
                    RETURNING *
                    """,
                    (
                        new_ulid(),
                        source_id,
                        target_id,
                        relation_type,
                        float(weight),
                        metadata_json,
                        now,
                        now,
                    ),
                ).fetchone()
            duplicate = copy_marker and any(
                node.id == source_id for node in self.list_duplicate_replacements(target_id)
            )
            if correction or duplicate:
                self._follow_replacement_with_anchor_edges(source_id, target_id, now=now)
            return row

    def _follow_replacement_with_anchor_edges(
        self, source_id: str, target_id: str, *, now: str
    ) -> int:
        """Move anchors to an explicitly corrected or verified exact-copy target.

        The shared writer calls this only after checking correction semantics
        or exact duplicate identity. It runs inside that writer's transaction;
        a repeated contribution can therefore move newly attached anchors too.
        Each write moves one edge step, so cycles cannot recurse here. Era
        displacement has no relation and migrates anchors explicitly.
        """

        if source_id == target_id:
            return 0
        if not self._anchor_tables_present():
            return 0
        return self.repoint_query_anchor_edges(target_id, source_id, now=now)

    def connect_nodes(
        self,
        source_id: str,
        target_id: str,
        relation_type: ConnectionType,
        *,
        weight: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> Connection:
        return self.create_connection(
            source_id,
            target_id,
            relation_type,
            weight=weight,
            metadata=metadata,
        )

    def get_connection(self, connection_id: str) -> Connection | None:
        row = self._conn.execute(
            "SELECT * FROM connections WHERE id = ?",
            (connection_id,),
        ).fetchone()
        return _connection_from_row(row) if row else None

    def update_connection(
        self,
        connection_id: str,
        *,
        weight: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Connection:
        existing = self.get_connection(connection_id)
        if existing is None:
            raise KeyError(connection_id)

        now = _utc_now()
        with self.transaction():
            self._conn.execute(
                """
                UPDATE connections
                SET weight = ?, metadata = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    existing.weight if weight is None else float(weight),
                    _json_dumps(existing.metadata if metadata is None else dict(metadata)),
                    now,
                    connection_id,
                ),
            )
        return self.get_connection(connection_id)  # type: ignore[return-value]

    def delete_connection(self, connection_id: str) -> None:
        with self.transaction():
            cursor = self._conn.execute(
                "DELETE FROM connections WHERE id = ?",
                (connection_id,),
            )
        if cursor.rowcount == 0:
            raise KeyError(connection_id)

    def list_connections(
        self,
        *,
        node_id: str | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
        relation_type: ConnectionType | None = None,
    ) -> list[Connection]:
        clauses: list[str] = [semantic_relation_sql()]
        params: list[Any] = []
        if node_id is not None:
            clauses.append("(source_id = ? OR target_id = ?)")
            params.extend([node_id, node_id])
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(source_id)
        if target_id is not None:
            clauses.append("target_id = ?")
            params.append(target_id)
        if relation_type is not None:
            self._validate_connection_type(relation_type)
            clauses.append("type = ?")
            params.append(relation_type)
            if relation_type != "related":
                clauses.append("type != 'related'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT *, {checked_weight_sql()} AS checked_weight FROM connections {where} ORDER BY checked_weight DESC, created_at DESC",
            params,
        ).fetchall()
        return [_connection_from_row(row) for row in rows if row["checked_weight"] is not None]

    def rejected_alternative_reasons(
        self, primary_ids: Iterable[str], plan: ScopePlan,
    ) -> dict[str, list[str]]:
        """Read reasons in incoming contradiction order, then qualify their sources."""
        candidates: list[tuple[str, str, str]] = []
        for batch in _node_read_batches(primary_ids):
            placeholders = ",".join("?" for _ in batch)
            with closing(self._conn.execute(
                f"""SELECT target_id, source_id, metadata, weight, created_at FROM connections
                    WHERE target_id IN ({placeholders}) AND type = 'contradicts'
                    ORDER BY target_id, weight DESC, created_at DESC, rowid""",
                batch,
            )) as rows:
                for row in rows:
                    # SQLite can sort a nonnumeric stored weight. Preserve the
                    # connection reader's failure for an unreadable ordering key.
                    float(row["weight"])
                    metadata = _json_loads(row["metadata"], {})
                    if metadata.get("kind") == REJECTED_ALTERNATIVE_KIND:
                        reason = str(metadata.get("reason") or "").strip()
                        if reason:
                            candidates.append((row["target_id"], row["source_id"], reason))

        # The writer stores a boolean. Read its last occurrence (as json.loads
        # does for duplicate keys), keeping Python decoding for other shapes.
        columns = """id, CASE (
            SELECT field.type FROM json_each(CASE WHEN json_valid(context) THEN context END) AS field
            WHERE field.key = 'is_rejected_alternative' ORDER BY field.id DESC LIMIT 1
        ) WHEN 'true' THEN 1 WHEN 'false' THEN 0 ELSE context END AS marker"""
        sources = (source for _, source, _ in candidates)
        with closing(self._recall_node_rows(sources, plan, columns=columns)) as rows:
            visible = set()
            for row in rows:
                marker = row["marker"]
                if not isinstance(marker, int):
                    marker = _json_loads(marker, {}).get("is_rejected_alternative")
                if marker:
                    visible.add(row["id"])

        reasons: dict[str, list[str]] = {}
        for primary, source, reason in candidates:
            if source in visible:
                reasons.setdefault(primary, []).append(reason)
        return reasons

    def list_supersedes_pairs(
        self, node_ids: Iterable[str], *, for_recall: bool = False, incoming_only: bool = False,
    ) -> list[tuple[str, str]]:
        """Return sorted unique (correction, original) pairs, excluding duplicates.

        Validity selects originals only. Ranking needs both directions even
        when the counterpart is decayed or outside the caller's scope.
        """
        id_set = set(node_ids)
        if not id_set:
            return []
        # Selected originals can reuse a current index but never build the whole graph.
        build = not incoming_only and (
            len(id_set) > _VALIDITY_BATCH_SIZE
            or (for_recall and (len(id_set) >= 16 or self._active_node_meta is not None))
        )
        idx = self._get_supersedes_index(build=build)
        pairs: set[tuple[str, str]] = set()
        if idx is not None:
            for nid in id_set:
                for src in idx.sources_by_target.get(nid, ()):
                    pairs.add((src, nid))
                if not incoming_only:
                    for tgt in idx.targets_by_source.get(nid, ()):
                        pairs.add((nid, tgt))
            return sorted(pairs)

        predicate = correction_sql()
        for batch in _node_read_batches(id_set, batch_size=_VALIDITY_BATCH_SIZE):
            placeholders = ",".join("?" for _ in batch)
            sql = f"""
                SELECT source_id, target_id
                FROM connections INDEXED BY idx_connections_target_type
                WHERE target_id IN ({placeholders}) AND {predicate}
            """
            if not incoming_only:
                sql += f"""
                    UNION ALL
                    SELECT source_id, target_id
                    FROM connections INDEXED BY idx_connections_source_type
                    WHERE source_id IN ({placeholders}) AND {predicate}
                """
            rows = self._conn.execute(sql, batch if incoming_only else batch + batch)
            pairs.update((str(row["source_id"]), str(row["target_id"])) for row in rows)
        return sorted(pairs)

    def list_connections_for_endpoints(
        self,
        node_ids: Iterable[str],
        *,
        by: Literal["source", "target"],
        relation_type: ConnectionType | None = None,
    ) -> dict[str, list[Connection]]:
        """Read semantic connections grouped by source or target endpoint."""
        ids = list(dict.fromkeys(node_ids))
        result: dict[str, list[Connection]] = {node_id: [] for node_id in ids}
        if not ids:
            return result
        if by == "source":
            column, index = "source_id", "idx_connections_source_type"
        elif by == "target":
            column, index = "target_id", "idx_connections_target_type"
        else:
            raise ValueError(f"Unsupported endpoint direction: {by!r}")
        if relation_type is not None:
            self._validate_connection_type(relation_type)
        if relation_type == "supersedes":
            predicate = correction_sql()
            weight_expr = "weight"
            filter_checked = False
        else:
            predicate = semantic_relation_sql()
            weight_expr = checked_weight_sql()
            filter_checked = True
        for batch in _node_read_batches(ids, batch_size=900):
            placeholders = ",".join("?" for _ in batch)
            clauses = [predicate, f"{column} IN ({placeholders})"]
            params: list[Any] = list(batch)
            if relation_type is not None:
                clauses.append("type = ?")
                params.append(relation_type)
            where = " AND ".join(clauses)
            rows = self._conn.execute(
                f"SELECT *, {weight_expr} AS checked_weight FROM connections INDEXED BY {index}"
                f" WHERE {where} ORDER BY checked_weight DESC, created_at DESC",
                params,
            ).fetchall()
            for row in rows:
                if filter_checked and row["checked_weight"] is None:
                    continue
                conn = _connection_from_row(row)
                endpoint = conn.source_id if by == "source" else conn.target_id
                result[endpoint].append(conn)
        return result

    def list_duplicate_replacements(self, node_id: str) -> list[Node]:
        """Live exact copies, separately from semantic corrections."""
        return duplicate_replacements(self._conn, node_id)

    def list_duplicate_replacements_batch(self, node_ids: Iterable[str]) -> dict[str, list[Node]]:
        """Live exact copies grouped by original id."""
        return _duplicate_nodes_batch(self._conn, node_ids, successors=True)

    def list_duplicate_predecessors(self, node_id: str) -> list[Node]:
        """Exact prior copies for source lineage, including retained history."""
        return _duplicate_nodes(self._conn, node_id, successors=False)

    def list_duplicate_predecessors_batch(self, node_ids: Iterable[str]) -> dict[str, list[Node]]:
        """Exact prior copies for source lineage grouped by successor id."""
        return _duplicate_nodes_batch(self._conn, node_ids, successors=False)

    def list_connections_for_nodes(self, node_ids: Iterable[str]) -> dict[str, list[Connection]]:
        ids = sorted(set(node_ids))
        if not ids:
            return {}

        connections = []
        tie_order = {}
        seen = set()
        for i in range(0, len(ids), 400):
            chunk = ids[i : i + 400]
            chunk_set = set(chunk)
            chunk_connections = []
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT rowid AS recall_rowid, *, {checked_weight_sql()} AS checked_weight FROM connections WHERE (source_id IN ({placeholders}) OR target_id IN ({placeholders})) AND {semantic_relation_sql()} ORDER BY checked_weight DESC, created_at DESC",
                chunk + chunk
            ).fetchall()
            for row in rows:
                if row["checked_weight"] is None:
                    continue
                conn = _connection_from_row(row)
                if conn.id in seen:
                    continue
                seen.add(conn.id)
                chunk_connections.append(conn)
                in_source_pass = conn.source_id in chunk_set
                tie_order[conn.id] = (
                    0 if in_source_pass else 1,
                    conn.source_id if in_source_pass else conn.target_id,
                    conn.type,
                    int(row["recall_rowid"]),
                )
            chunk_connections.sort(key=lambda conn: tie_order[conn.id])
            chunk_connections.sort(key=lambda conn: (conn.weight, conn.created_at), reverse=True)
            connections.extend(chunk_connections)

        conns_by_node: dict[str, list[Connection]] = {node_id: [] for node_id in ids}
        for conn in connections:
            if conn.source_id in conns_by_node:
                conns_by_node[conn.source_id].append(conn)
            if conn.target_id in conns_by_node and conn.target_id != conn.source_id:
                conns_by_node[conn.target_id].append(conn)
        return conns_by_node

    def _has_connection_weight_indexes(self) -> bool:
        try:
            schema_version = int(self._conn.execute("PRAGMA schema_version").fetchone()[0])
            cached = getattr(self, "_connection_weight_indexes_cache", None)
            if cached is not None and cached[0] == schema_version:
                return cached[1]
            expected = (
                ("idx_connections_source_weight", (("source_id", 0), ("weight", 1), ("created_at", 1))),
                ("idx_connections_target_weight", (("target_id", 0), ("weight", 1), ("created_at", 1))),
            )
            present = True
            for index_name, required_keys in expected:
                rows = self._conn.execute(f"PRAGMA index_xinfo({index_name})").fetchall()
                keys = tuple(
                    (str(row["name"]), int(row["desc"]))
                    for row in rows
                    if int(row["key"]) == 1
                )
                if keys != required_keys:
                    present = False
                    break
            if present:
                partial_row = self._conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'index'"
                    " AND name IN ('idx_connections_source_weight', 'idx_connections_target_weight')"
                    " AND sql LIKE '%WHERE%' LIMIT 1"
                ).fetchone()
                if partial_row is not None:
                    present = False
        except sqlite3.DatabaseError as exc:
            if "not authorized" not in str(exc):
                raise
            return False
        self._connection_weight_indexes_cache = (schema_version, present)
        return present

    def _decode_recall_connection(
        self,
        conn_id: Any,
        source_id: Any,
        target_id: Any,
        conn_type: Any,
        raw_metadata: Any,
        created_at: Any,
        updated_at: Any,
        checked_weight: Any,
        meta_cache: dict[str, dict[str, Any]],
        conn_cache: dict[str, Connection] | None = None,
    ) -> Connection:
        cid = conn_id if type(conn_id) is str else str(conn_id)
        if conn_cache is not None:
            cached_conn = conn_cache.get(cid)
            if cached_conn is not None:
                return cached_conn
        if not raw_metadata or raw_metadata == "{}":
            metadata: dict[str, Any] = {}
        elif (
            type(raw_metadata) is str
            and len(raw_metadata) <= _CONN_META_SUMMARY_CACHE_MAX_KEY_LEN
        ):
            cached_meta = meta_cache.get(raw_metadata)
            if cached_meta is not None:
                metadata = cached_meta.copy()
            else:
                parsed = _json_loads(raw_metadata, {})
                if isinstance(parsed, dict) and all(
                    type(v) in _IMMUTABLE_JSON_SCALARS for v in parsed.values()
                ):
                    meta_cache[raw_metadata] = parsed
                    metadata = parsed.copy()
                else:
                    metadata = parsed
        else:
            metadata = _json_loads(raw_metadata, {})
        connection = Connection(
            id=cid,
            source_id=source_id if type(source_id) is str else str(source_id),
            target_id=target_id if type(target_id) is str else str(target_id),
            type=conn_type,
            weight=checked_weight if type(checked_weight) is float else float(checked_weight),
            metadata=metadata,
            created_at=created_at if type(created_at) is str else str(created_at),
            updated_at=updated_at if type(updated_at) is str else str(updated_at),
        )
        if conn_cache is not None:
            conn_cache[cid] = connection
        return connection

    def _decode_recall_graph_edge(
        self,
        conn_id: Any,
        source_id: Any,
        target_id: Any,
        conn_type: Any,
        raw_metadata: Any,
        created_at: Any,
        checked_weight: Any,
        edge_cache: dict[str, RecallGraphEdge] | None = None,
    ) -> RecallGraphEdge:
        cid = conn_id if type(conn_id) is str else str(conn_id)
        if edge_cache is not None:
            cached_edge = edge_cache.get(cid)
            if cached_edge is not None:
                return cached_edge
        if not raw_metadata or raw_metadata == "{}":
            kind_code, file_ev, file_proj_forced, source_cap = _EMPTY_META_SUMMARY
        else:
            kind_code, file_ev, file_proj_forced, source_cap = summarize_connection_metadata(raw_metadata)
        edge: RecallGraphEdge = (
            source_id if type(source_id) is str else str(source_id),
            target_id if type(target_id) is str else str(target_id),
            conn_type,
            checked_weight if type(checked_weight) is float else float(checked_weight),
            created_at if type(created_at) is str else str(created_at),
            kind_code,
            file_ev,
            file_proj_forced,
            source_cap,
        )
        if edge_cache is not None:
            edge_cache[cid] = edge
        return edge

    def has_any_connection_of_types(
        self, node_ids: Sequence[str], conn_types: tuple[str, ...],
    ) -> bool:
        """Return whether any node in ``node_ids`` touches an edge in ``conn_types``."""
        if not node_ids or not conn_types:
            return False
        tph = ",".join("?" for _ in conn_types)
        max_chunk = max(1, (self._variable_batch_size() - 2 * len(conn_types)) // 2)
        chunk_size = min(400, max_chunk)
        cursor = self._conn.cursor()
        cursor.row_factory = None
        try:
            for offset in range(0, len(node_ids), chunk_size):
                chunk = node_ids[offset : offset + chunk_size]
                ph = ",".join("?" for _ in chunk)
                sql = (
                    f"SELECT 1 FROM connections WHERE source_id IN ({ph}) AND type IN ({tph})"
                    f" UNION ALL"
                    f" SELECT 1 FROM connections WHERE target_id IN ({ph}) AND type IN ({tph})"
                    " LIMIT 1"
                )
                if cursor.execute(sql, (*chunk, *conn_types, *chunk, *conn_types)).fetchone() is not None:
                    return True
        finally:
            cursor.close()
        return False

    def _list_recall_connections_bulk(
        self,
        ids: list[str],
        *,
        limit: int,
        source_only: bool,
        plan: ScopePlan | None,
        use_fast_decode: bool,
        lightweight: bool = False,
    ) -> dict[str, list[Any]]:
        if self._has_connection_weight_indexes():
            return self._list_recall_connections_legacy_indexed(
                ids, limit=limit, source_only=source_only, plan=plan,
                use_fast_decode=use_fast_decode, lightweight=lightweight,
            )
        result: dict[str, list[Any]] = {node_id: [] for node_id in ids}
        remaining = len(ids)
        seen: set[str] = set()
        weight = checked_weight_sql(source_only=source_only, assume_semantic=True)
        extra_src = f" AND {source_only_nonzero_hint_sql()}" if source_only else ""
        admission = ""
        scopes: tuple[str, ...] = ()
        if plan is not None:
            meta = self._get_active_node_meta() if use_fast_decode else None
            if meta is not None:
                allowed = meta.allowed_ids(plan)
                self._conn.create_function("_lm_node_ok", 1, allowed.__contains__)
                admission = " AND _lm_node_ok(connections.source_id) AND _lm_node_ok(connections.target_id)"
            else:
                predicate, scopes = _recall_node_predicate(plan)
                admission = (
                    f" AND EXISTS (SELECT 1 FROM nodes WHERE id = connections.source_id AND {predicate})"
                    f" AND EXISTS (SELECT 1 FROM nodes WHERE id = connections.target_id AND {predicate})"
                )
        meta_cache: dict[str, dict[str, Any]] = {}
        semantic_sql = semantic_relation_sql()
        for i in range(0, len(ids), 400):
            chunk = ids[i : i + 400]
            placeholders = ",".join("?" for _ in chunk)
            sql = (
                f"SELECT {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight"
                f" FROM connections WHERE (source_id IN ({placeholders}) OR target_id IN ({placeholders}))"
                f"{extra_src} AND {semantic_sql}{admission} ORDER BY checked_weight DESC, created_at DESC"
            )
            params = (*chunk, *chunk, *scopes, *scopes)
            if use_fast_decode:
                cursor = self._conn.cursor()
                cursor.row_factory = None
                cursor.execute(sql, params)
                try:
                    for (
                        conn_id, source_id, target_id, conn_type, _raw_weight,
                        raw_metadata, created_at, updated_at, checked_weight,
                    ) in cursor:
                        if checked_weight is None or (source_only and checked_weight <= 0):
                            break  # Projected weights are descending, NULL last.
                        if conn_id in seen:
                            continue
                        src_list = result.get(source_id)
                        take_src = src_list is not None and len(src_list) < limit
                        if target_id == source_id:
                            take_tgt = False
                            tgt_list = None
                        else:
                            tgt_list = result.get(target_id)
                            take_tgt = tgt_list is not None and len(tgt_list) < limit
                        if not take_src and not take_tgt:
                            continue
                        if lightweight:
                            edge: Any = self._decode_recall_graph_edge(
                                conn_id, source_id, target_id, conn_type,
                                raw_metadata, created_at, checked_weight,
                            )
                            seen.add(conn_id if type(conn_id) is str else str(conn_id))
                        else:
                            edge = self._decode_recall_connection(
                                conn_id, source_id, target_id, conn_type,
                                raw_metadata, created_at, updated_at, checked_weight,
                                meta_cache,
                            )
                            seen.add(edge.id)
                        if take_src:
                            src_list.append(edge)
                            if len(src_list) == limit:
                                remaining -= 1
                        if take_tgt:
                            tgt_list.append(edge)
                            if len(tgt_list) == limit:
                                remaining -= 1
                        if remaining == 0:
                            return result
                finally:
                    cursor.close()
            else:
                cursor = self._conn.execute(sql, params)
                try:
                    for row in cursor:
                        checked_weight = row["checked_weight"]
                        if checked_weight is None or (source_only and checked_weight <= 0):
                            break  # Projected weights are descending, NULL last.
                        conn_id = row["id"]
                        if conn_id in seen:
                            continue
                        source_id = row["source_id"]
                        target_id = row["target_id"]
                        src_list = result.get(source_id)
                        take_src = src_list is not None and len(src_list) < limit
                        if target_id == source_id:
                            take_tgt = False
                            tgt_list = None
                        else:
                            tgt_list = result.get(target_id)
                            take_tgt = tgt_list is not None and len(tgt_list) < limit
                        if not take_src and not take_tgt:
                            continue
                        connection = _connection_from_row(row)
                        seen.add(connection.id)
                        if take_src:
                            src_list.append(connection)
                            if len(src_list) == limit:
                                remaining -= 1
                        if take_tgt:
                            tgt_list.append(connection)
                            if len(tgt_list) == limit:
                                remaining -= 1
                        if remaining == 0:
                            return result
                finally:
                    cursor.close()
        return result

    def _list_recall_connections_legacy_indexed(
        self,
        ids: list[str],
        *,
        limit: int,
        source_only: bool,
        plan: ScopePlan | None,
        use_fast_decode: bool,
        lightweight: bool = False,
    ) -> dict[str, list[Any]]:
        """Stream the legacy type-index plan independently of weight indexes."""
        result: dict[str, list[Any]] = {node_id: [] for node_id in ids}
        remaining = len(ids)
        seen: set[str] = set()
        weight = checked_weight_sql(source_only=source_only, assume_semantic=True)
        extra_src = f" AND {source_only_nonzero_hint_sql()}" if source_only else ""
        adm_src = ""
        adm_tgt = ""
        scopes: tuple[str, ...] = ()
        allowed_fast: Mapping[str, str] | frozenset[str] | None = None
        if plan is not None:
            meta = self._get_active_node_meta() if use_fast_decode else None
            if meta is not None:
                allowed_fast = meta.allowed_ids(plan)
                self._conn.create_function("_lm_node_ok", 1, allowed_fast.__contains__)
                adm_src = " AND _lm_node_ok(connections.target_id)"
                adm_tgt = " AND _lm_node_ok(connections.source_id)"
            else:
                predicate, scopes = _recall_node_predicate(plan)
                admission = (
                    f" AND EXISTS (SELECT 1 FROM nodes WHERE id = connections.source_id AND {predicate})"
                    f" AND EXISTS (SELECT 1 FROM nodes WHERE id = connections.target_id AND {predicate})"
                )
                adm_src = admission
                adm_tgt = admission
        meta_cache: dict[str, dict[str, Any]] = {}
        semantic_sql = semantic_relation_sql()
        for i in range(0, len(ids), 400):
            chunk = ids[i : i + 400]
            if allowed_fast is not None:
                chunk = [nid for nid in chunk if nid in allowed_fast]
                if not chunk:
                    continue
            values = ",".join("(?)" for _ in chunk)
            sql = f"""
                WITH requested(id) AS (VALUES {values}),
                source_rows AS (
                    SELECT {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight
                    FROM connections INDEXED BY idx_connections_source_type
                    WHERE source_id IN (SELECT id FROM requested)
                    {extra_src} AND {semantic_sql}{adm_src}
                ),
                target_rows AS (
                    SELECT {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight
                    FROM connections INDEXED BY idx_connections_target_type
                    WHERE target_id IN (SELECT id FROM requested)
                    AND source_id NOT IN (SELECT id FROM requested)
                    {extra_src} AND {semantic_sql}{adm_tgt}
                )
                SELECT * FROM source_rows UNION ALL SELECT * FROM target_rows
                ORDER BY checked_weight DESC, created_at DESC
            """
            params = (*chunk, *scopes, *scopes, *scopes, *scopes)
            cursor = self._conn.cursor()
            if use_fast_decode:
                cursor.row_factory = None
            cursor.execute(sql, params)
            try:
                for row in cursor:
                    if use_fast_decode:
                        (
                            conn_id, source_id, target_id, conn_type, _raw_weight,
                            raw_metadata, created_at, updated_at, checked_weight,
                        ) = row
                    else:
                        conn_id = row["id"]
                        source_id = row["source_id"]
                        target_id = row["target_id"]
                        conn_type = row["type"]
                        raw_metadata = row["metadata"]
                        created_at = row["created_at"]
                        updated_at = row["updated_at"]
                        checked_weight = row["checked_weight"]
                    if checked_weight is None or (source_only and checked_weight <= 0):
                        break
                    if conn_id in seen:
                        continue
                    src_list = result.get(source_id)
                    take_src = src_list is not None and len(src_list) < limit
                    if target_id == source_id:
                        take_tgt = False
                        tgt_list = None
                    else:
                        tgt_list = result.get(target_id)
                        take_tgt = tgt_list is not None and len(tgt_list) < limit
                    if not take_src and not take_tgt:
                        continue
                    if use_fast_decode and lightweight:
                        edge: Any = self._decode_recall_graph_edge(
                            conn_id, source_id, target_id, conn_type,
                            raw_metadata, created_at, checked_weight,
                        )
                        seen.add(conn_id if type(conn_id) is str else str(conn_id))
                    elif use_fast_decode:
                        edge = self._decode_recall_connection(
                            conn_id, source_id, target_id, conn_type,
                            raw_metadata, created_at, updated_at, checked_weight, meta_cache,
                        )
                        seen.add(edge.id)
                    else:
                        edge = _connection_from_row(row)
                        seen.add(edge.id)
                    if take_src:
                        src_list.append(edge)
                        if len(src_list) == limit:
                            remaining -= 1
                    if take_tgt:
                        tgt_list.append(edge)
                        if len(tgt_list) == limit:
                            remaining -= 1
                    if remaining == 0:
                        return result
            finally:
                cursor.close()
        return result

    def _list_recall_graph_edges(
        self, node_ids: Iterable[str], *, limit: int, source_only: bool = False,
        plan: ScopePlan | None = None,
    ) -> dict[str, list[RecallGraphEdge]]:
        """Read bounded recall adjacencies as compact tuples for ``_walk_graph``."""
        return self._read_recall_connections(
            node_ids, limit=limit, source_only=source_only, plan=plan,
            lightweight=True,
        )

    def list_recall_connections(
        self, node_ids: Iterable[str], *, limit: int, source_only: bool = False,
        plan: ScopePlan | None = None, readonly_metadata: bool = False,
    ) -> dict[str, list[Connection]]:
        """Bound each adjacency before decoding connections and their metadata.

        Keep the bulk reader's query, batch order and tie order. A connection
        shared by two requested nodes occupies a slot in each adjacency but
        needs only one object. Close the cursor as soon as every list is full.
        Source qualification projects and orders source contributions before
        this bound, so historical weights cannot spend its adjacency slots.
        ``readonly_metadata`` is accepted for interface compatibility; each
        call returns independent metadata dicts without global metadata caching.
        """
        _ = readonly_metadata
        return self._read_recall_connections(
            node_ids, limit=limit, source_only=source_only, plan=plan,
            lightweight=False,
        )

    def _read_recall_connections(
        self, node_ids: Iterable[str], *, limit: int, source_only: bool = False,
        plan: ScopePlan | None = None, lightweight: bool = False,
    ) -> dict[str, list[Any]]:
        ids = sorted(set(node_ids))
        result: dict[str, list[Any]] = {node_id: [] for node_id in ids}
        if limit <= 0 or not ids:
            return result
        use_fast_decode = _connection_from_row is _DEFAULT_CONNECTION_FROM_ROW
        if (
            not use_fast_decode or len(ids) > 400
            or not self._has_connection_weight_indexes()
        ):
            return self._list_recall_connections_bulk(
                ids, limit=limit, source_only=source_only, plan=plan,
                use_fast_decode=use_fast_decode, lightweight=lightweight,
            )

        edge_lru = self._get_graph_edge_cache() if lightweight else None
        scope_key: tuple[str, ...] | None = (
            None
            if plan is None
            else (() if not plan.restricted else tuple(sorted(set(plan.scopes))))
        )
        chunk_set = set(ids)
        lo_hits: dict[str, tuple[RecallGraphEdge, ...]] = {}
        if edge_lru is not None:
            cached_raw: dict[str, _GraphEdgeCacheEntry] = {}
            for nid in ids:
                cached = edge_lru.get((scope_key, source_only, limit, nid))
                if cached is not None:
                    cached_raw[nid] = cached
            lo_frontier_known: set[str] | None = None
            misses: list[str] = []
            for nid in ids:
                cached = cached_raw.get(nid)
                if cached is None:
                    misses.append(nid)
                    continue
                c_edges, c_tied, c_is_lo, c_rowids = cached
                frontier = chunk_set
                if c_is_lo and c_tied:
                    # Only low-degree sources participate in the bulk query.
                    # A missing source's degree is still unknown.
                    if any(src in chunk_set and src not in cached_raw for src, _ in c_tied):
                        misses.append(nid)
                        continue
                    if lo_frontier_known is None:
                        lo_frontier_known = {s for s, entry in cached_raw.items() if entry[2]}
                    frontier = lo_frontier_known
                if _same_tie_order(c_tied, frontier):
                    result[nid] = list(c_edges)
                elif c_rowids is not None:
                    result[nid] = _resort_tied_graph_edges(c_edges, c_rowids, frontier)
                else:
                    misses.append(nid)
                    continue
                if c_is_lo:
                    lo_hits[nid] = c_edges
            if not misses:
                return result
        else:
            misses = ids

        weight = checked_weight_sql(source_only=source_only, assume_semantic=True)
        extra_src = f" AND {source_only_nonzero_hint_sql()}" if source_only else ""
        semantic_sql = semantic_relation_sql()
        predicate = ""
        scopes: tuple[str, ...] = ()
        adm_left = adm_right = ""
        allowed_active_ids: Mapping[str, str] | frozenset[str] | None = None
        if plan is not None:
            meta = self._get_active_node_meta()
            if meta is not None:
                allowed_active_ids = meta.allowed_ids(plan)
                self._conn.create_function("_lm_node_ok", 1, allowed_active_ids.__contains__)
                adm_left = " AND _lm_node_ok(connections.target_id)"
                adm_right = " AND _lm_node_ok(connections.source_id)"
            else:
                predicate, scopes = _recall_node_predicate(plan)
                # Either endpoint may be a frontier node, including in another batch.
                # Only edges between two live, visible nodes can serve a recall walk.
                adm_left = f" AND EXISTS (SELECT 1 FROM nodes WHERE id = connections.target_id AND {predicate})"
                adm_right = f" AND EXISTS (SELECT 1 FROM nodes WHERE id = connections.source_id AND {predicate})"

        sql_union = (
            f"SELECT rowid, {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight"
            f" FROM connections INDEXED BY idx_connections_source_weight"
            f" WHERE source_id = ?{extra_src} AND {semantic_sql}{adm_left}"
            f" UNION ALL"
            f" SELECT rowid, {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight"
            f" FROM connections INDEXED BY idx_connections_target_weight"
            f" WHERE target_id = ? AND source_id <> ?{extra_src} AND {semantic_sql}{adm_right}"
            f" ORDER BY weight DESC, created_at DESC"
        )

        seen: set[str] = set()
        remaining = len(misses)
        meta_cache: dict[str, dict[str, Any]] = {}
        conn_cache: dict[str, Connection] = {}
        edge_cache: dict[str, RecallGraphEdge] = {}
        empty_cache_entry: _GraphEdgeCacheEntry = ((), (), True, None)
        cursor = self._conn.cursor()
        cursor.row_factory = None
        try:
            # Count a loop at both endpoints, before any admission or weight filters.
            incidences = (
                "SELECT 1 FROM connections WHERE source_id = requested.id"
                " UNION ALL SELECT 1 FROM connections WHERE target_id = requested.id"
            )
            # Keep one bind per miss, even at SQLite's variable limit. OFFSET is signed 64-bit.
            offset = min(int(limit) + _RECALL_CONNECTION_INDEX_EXCESS - 1, (1 << 63) - 1)
            values = ",".join("(?)" for _ in misses)
            is_hub = dict(cursor.execute(
                f"WITH requested(id) AS (VALUES {values})"
                f" SELECT id, EXISTS({incidences} LIMIT 1 OFFSET {offset})"
                f" FROM requested WHERE EXISTS({incidences})",
                misses,
            ))

            hi: list[str] = []
            lo: list[str] = []
            for u in misses:
                if u not in is_hub:
                    if edge_lru is not None:
                        edge_lru.put((scope_key, source_only, limit, u), empty_cache_entry)
                elif is_hub[u]:
                    hi.append(u)
                else:
                    lo.append(u)

            if not hi and not lo:
                return result

            active_nodes = hi + lo
            if plan is not None:
                if allowed_active_ids is not None:
                    admitted_hi = allowed_active_ids
                    admitted_lo = []
                    for u in lo:
                        if u in allowed_active_ids:
                            admitted_lo.append(u)
                        elif edge_lru is not None:
                            edge_lru.put((scope_key, source_only, limit, u), empty_cache_entry)
                else:
                    aph = ",".join("?" for _ in active_nodes)
                    admitted_nodes = {
                        row[0] for row in cursor.execute(
                            f"SELECT id FROM nodes WHERE id IN ({aph}) AND {predicate}",
                            (*active_nodes, *scopes),
                        )
                    }
                    admitted_hi = admitted_nodes
                    admitted_lo = []
                    for u in lo:
                        if u in admitted_nodes:
                            admitted_lo.append(u)
                        elif edge_lru is not None:
                            edge_lru.put((scope_key, source_only, limit, u), empty_cache_entry)
            else:
                admitted_hi = set(hi)
                admitted_lo = lo

            # Branch-and-bound top-K over weight-ordered indexes:
            # checked_weight <= weight for all numeric weights, so once raw
            # (weight, created_at) drops below the K-th checked_weight/created_at,
            # no subsequent row in either index arm can enter top-K.
            rev_nodes: dict[str, _ReverseOrder] = {}
            rev_types = _REVERSE_CONNECTION_TYPES
            for u in hi:
                if u not in admitted_hi:
                    if edge_lru is not None:
                        edge_lru.put((scope_key, source_only, limit, u), empty_cache_entry)
                    continue
                need = limit - len(result[u])
                if need <= 0:
                    continue
                heap: list[tuple[Any, ...]] = []
                max_evicted: tuple[float, str] | None = None
                node_cursor = self._conn.cursor()
                node_cursor.row_factory = None
                try:
                    node_cursor.execute(sql_union, (u, *scopes, u, u, *scopes))
                    for row in node_cursor:
                        rowid, conn_id, src, tgt, _ctype, raw_w, _rmeta, ca, _ua, cw = row
                        if not isinstance(raw_w, (int, float)) or not isinstance(ca, str):
                            node_cursor.close()
                            cursor.close()
                            return self._list_recall_connections_bulk(
                                ids, limit=limit, source_only=source_only, plan=plan,
                                use_fast_decode=use_fast_decode, lightweight=lightweight,
                            )
                        if source_only and raw_w <= 0.0:
                            break
                        if len(heap) == need:
                            min_cw, min_ca = heap[0][0], heap[0][1]
                            if raw_w < min_cw or (raw_w == min_cw and ca < min_ca):
                                break
                            if cw is None or (source_only and cw <= 0.0):
                                continue
                            if cw < min_cw or (cw == min_cw and ca < min_ca):
                                continue
                        elif cw is None or (source_only and cw <= 0.0):
                            continue
                        if conn_id in seen:
                            continue
                        rev_ctype = rev_types.get(_ctype)
                        if rev_ctype is None:
                            rev_ctype = _ReverseOrder(_ctype)
                        if src in chunk_set:
                            rev_node = rev_nodes.get(src)
                            if rev_node is None:
                                rev_node = rev_nodes[src] = _ReverseOrder(src)
                            item = (cw, ca, 0, rev_node, rev_ctype, -rowid, row)
                        else:
                            rev_node = rev_nodes.get(tgt)
                            if rev_node is None:
                                rev_node = rev_nodes[tgt] = _ReverseOrder(tgt)
                            item = (cw, ca, -1, rev_node, rev_ctype, -rowid, row)
                        if len(heap) < need:
                            heappush(heap, item)
                        elif item > heap[0]:
                            popped = heapreplace(heap, item)
                            ev_key = (popped[0], popped[1])
                            if max_evicted is None or ev_key > max_evicted:
                                max_evicted = ev_key
                        else:
                            ev_key = (cw, ca)
                            if max_evicted is None or ev_key > max_evicted:
                                max_evicted = ev_key
                finally:
                    node_cursor.close()

                boundary_tie = (
                    len(heap) == need
                    and max_evicted is not None
                    and max_evicted == (heap[0][0], heap[0][1])
                )
                heap.sort(reverse=True)
                u_list = result[u]
                if lightweight:
                    u_rowids: list[int] | None = [] if (edge_lru is not None and not boundary_tie) else None
                    for item in heap:
                        rid, cid, src, tgt, ctype, _rw, rmeta, ca, _ua, cw = item[6]
                        edge = self._decode_recall_graph_edge(
                            cid, src, tgt, ctype, rmeta, ca, cw, edge_cache,
                        )
                        u_list.append(edge)
                        if u_rowids is not None:
                            u_rowids.append(int(rid))
                    if edge_lru is not None and not boundary_tie:
                        tied_inc = _tied_incoming_frontier(u, u_list, chunk_set)
                        edge_lru.put(
                            (scope_key, source_only, limit, u),
                            (
                                tuple(u_list),
                                tied_inc,
                                False,
                                tuple(u_rowids) if (tied_inc and u_rowids is not None) else None,
                            ),
                        )
                else:
                    for item in heap:
                        _rid, cid, src, tgt, ctype, _rw, rmeta, ca, ua, cw = item[6]
                        connection = self._decode_recall_connection(
                            cid, src, tgt, ctype, rmeta, ca, ua, cw,
                            meta_cache, conn_cache,
                        )
                        u_list.append(connection)
                if len(u_list) == limit:
                    remaining -= 1

            lo_rowids: dict[str, list[int]] | None = (
                {u: [] for u in admitted_lo} if (edge_lru is not None and lightweight) else None
            )

            def _run_lo_sql(lo_nodes: list[str], target_nodes: set[str]) -> None:
                nonlocal remaining
                values = ",".join("(?)" for _ in lo_nodes)
                sql_lo = f"""
                    WITH requested(id) AS (VALUES {values}),
                    source_rows AS (
                        SELECT rowid, {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight
                        FROM connections INDEXED BY idx_connections_source_type
                        WHERE source_id IN (SELECT id FROM requested)
                        {extra_src} AND {semantic_sql}{adm_left}
                    ),
                    target_rows AS (
                        SELECT rowid, {_RECALL_CONNECTION_COLUMNS}, {weight} AS checked_weight
                        FROM connections INDEXED BY idx_connections_target_type
                        WHERE target_id IN (SELECT id FROM requested)
                        AND source_id NOT IN (SELECT id FROM requested)
                        {extra_src} AND {semantic_sql}{adm_right}
                    )
                    SELECT * FROM source_rows UNION ALL SELECT * FROM target_rows
                    ORDER BY checked_weight DESC, created_at DESC
                """
                cursor.execute(sql_lo, (*lo_nodes, *scopes, *scopes))
                for (
                    rid, cid, src, tgt, ctype, _rw, rmeta, ca, ua, cw,
                ) in cursor:
                    if cw is None or (source_only and cw <= 0):
                        break
                    if cid in seen:
                        continue
                    src_list = result.get(src) if src in target_nodes else None
                    take_src = src_list is not None and len(src_list) < limit
                    if tgt == src:
                        take_tgt = False
                        tgt_list = None
                    else:
                        tgt_list = result.get(tgt) if tgt in target_nodes else None
                        take_tgt = tgt_list is not None and len(tgt_list) < limit
                    if not take_src and not take_tgt:
                        continue
                    if lightweight:
                        edge_item: Any = self._decode_recall_graph_edge(
                            cid, src, tgt, ctype, rmeta, ca, cw, edge_cache,
                        )
                    else:
                        edge_item = self._decode_recall_connection(
                            cid, src, tgt, ctype, rmeta, ca, ua, cw,
                            meta_cache, conn_cache,
                        )
                    if take_src:
                        src_list.append(edge_item)
                        if lo_rowids is not None:
                            lo_rowids[src].append(int(rid))
                        if len(src_list) == limit:
                            remaining -= 1
                    if take_tgt:
                        tgt_list.append(edge_item)
                        if lo_rowids is not None:
                            lo_rowids[tgt].append(int(rid))
                        if len(tgt_list) == limit:
                            remaining -= 1

            if admitted_lo:
                lo_set = set(admitted_lo)
                _run_lo_sql(admitted_lo, lo_set)
                lo_tied_map: dict[str, tuple[tuple[str, bool], ...]] = {}
                if lightweight:
                    for v in admitted_lo:
                        lo_tied_map[v] = _tied_incoming_frontier(v, result[v], lo_set)
                if lo_hits:
                    recheck_targets: set[str] = set()
                    recheck_hits: set[str] = set()
                    for v in admitted_lo:
                        v_capped = len(result[v]) == limit
                        v_tied = lo_tied_map[v]
                        if not v_capped and not v_tied:
                            continue
                        v_tied_srcs = {src for src, _ in v_tied}
                        for h, h_edges in lo_hits.items():
                            if v_capped:
                                if any(e[0] == h and e[1] == v for e in h_edges):
                                    recheck_targets.add(v)
                                    recheck_hits.add(h)
                            elif h in v_tied_srcs:
                                recheck_targets.add(v)
                                recheck_hits.add(h)
                    if recheck_targets:
                        full_lo = admitted_lo + list(recheck_hits)
                        full_lo_set = set(full_lo)
                        for v in recheck_targets:
                            result[v] = []
                            if lo_rowids is not None:
                                lo_rowids[v] = []
                        _run_lo_sql(full_lo, recheck_targets)
                        for v in recheck_targets:
                            lo_tied_map[v] = _tied_incoming_frontier(v, result[v], full_lo_set)
                if edge_lru is not None:
                    for u in admitted_lo:
                        u_list = result[u]
                        if len(u_list) < limit:
                            u_tied = lo_tied_map[u]
                            edge_lru.put(
                                (scope_key, source_only, limit, u),
                                (
                                    tuple(u_list),
                                    u_tied,
                                    True,
                                    tuple(lo_rowids[u]) if (u_tied and lo_rowids is not None) else None,
                                ),
                            )
        finally:
            cursor.close()
        return result

    def record_access(self, node_id: str) -> Node:
        if self.get_node(node_id) is None:
            raise KeyError(node_id)
        now = _utc_now()
        with self.transaction():
            self._conn.execute(
                """
                UPDATE nodes
                SET access_count = access_count + 1, last_accessed = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, node_id),
            )
        return self.get_node(node_id)  # type: ignore[return-value]

    def record_recall_event(
        self,
        *,
        query: str,
        scope: str,
        requested_scope: str | None = None,
        resolved_scopes: Iterable[str] | None = None,
        ambient_context: Mapping[str, Any] | None = None,
        depth: str | int | None = None,
        max_results: int = 10,
        results: Iterable[Mapping[str, Any]] | None = None,
        recall_map: Mapping[str, Any] | None = None,
    ) -> RecallEvent:
        """Persist a recall event without recording node access."""

        _, event = self.record_recall(
            query=query,
            scope=scope,
            requested_scope=requested_scope,
            resolved_scopes=resolved_scopes,
            ambient_context=ambient_context,
            depth=depth,
            max_results=max_results,
            results=results,
            recall_map=recall_map,
            log_access=False,
        )
        assert isinstance(event, RecallEvent)
        return event

    def record_recall(
        self,
        *,
        query: str,
        nodes: Iterable[Node] = (),
        log_access: bool = True,
        log_event: bool = True,
        scope: str,
        requested_scope: str | None = None,
        resolved_scopes: Iterable[str] | None = None,
        ambient_context: Mapping[str, Any] | None = None,
        depth: str | int | None = None,
        max_results: int = 10,
        results: Iterable[Mapping[str, Any]] | None = None,
        recall_map: Mapping[str, Any] | None = None,
        event_id_only: bool = False,
        selection: RecallSelection | None = None,
    ) -> tuple[list[Node], RecallEvent | str | None]:
        """Persist selected-node access and its recall event in one savepoint.

        Return the selected nodes in order with access metadata from SQLite's
        increments, preserving their selected content and validity. Missing
        nodes or event/history failures roll back the entire write.
        Access and event logging can be disabled independently. Recall composes
        this savepoint with its required response formation transaction; a
        failed projection rolls back consumption too. Network delivery remains
        outside that transaction.

        Ordered body receipts from the selection are optional. If their
        insertion fails, roll back that insert and save the bare selection.
        Map attribution uses the exact results encoded by the successful insert.

        By default return the full SQLite-derived event. ``event_id_only``
        returns the writer's identity without reading and decoding the event
        again; serialization and history recording are unchanged. Both modes
        return None when event logging is disabled. The identity mode assumes
        the supported schema, whose triggers do not transform recall events.

        ``recall_map`` is the map served with this delivery, stored verbatim as
        compact JSON. The live recall path leaves it unset and calls
        :meth:`attach_recall_map` instead: the map is built from the residual
        pool *this* call produced, so it does not exist until the event has been
        recorded and the ranked results have been shaped. Callers that already
        hold a map when they record the event pass it here and pay one write
        instead of two.
        """

        selected = list(nodes)
        if not log_access and not log_event:
            return selected, None
        if not selected and not log_event:
            return selected, None
        normalized_results = [dict(item) for item in results or []]
        event_id = new_ulid()
        now = _utc_now()
        ambient = dict(ambient_context or {})
        agent = _optional_str(ambient.get("agent"))
        task = _optional_str(ambient.get("task"))
        # Lifted out of the ambient JSON exactly as `task` is, and for the same
        # consumer: it is the label the recall map keys on, so the delivery
        # history has to be filterable by it.
        task_pattern = _optional_str(ambient.get("task_pattern"))
        session_id = _optional_str(ambient.get("session_id") or ambient.get("session"))
        transport_session_id = _optional_str(ambient.get("transport_session_id"))
        encoded_recall_map = _encode_recall_map(recall_map)
        with self.transaction():
            if log_access and selected:
                # JSON keeps this one bounded-parameter batch even for large
                # result sets. Counts preserve repeated ids in caller order.
                rows = self._conn.execute(
                    """
                    WITH accesses AS (
                        SELECT value AS id, COUNT(*) AS increments
                        FROM json_each(?) GROUP BY value
                    )
                    UPDATE nodes
                    SET access_count = access_count + (
                            SELECT increments FROM accesses WHERE accesses.id = nodes.id
                        ),
                        last_accessed = ?, updated_at = ?
                    WHERE id IN (SELECT id FROM accesses)
                    RETURNING id, access_count, last_accessed, updated_at
                    """,
                    (_json_dumps([node.id for node in selected]), now, now),
                ).fetchall()
                access = {row["id"]: dict(row) for row in rows}
                for node in selected:
                    if node.id not in access:
                        raise KeyError(node.id)
                # Reconstruct each occurrence's metadata without mutating the
                # selected snapshots, including when a caller repeats an id.
                updated = []
                for node in reversed(selected):
                    metadata = access[node.id]
                    updated.append(replace(node, **metadata))
                    metadata["access_count"] -= 1
                selected = list(reversed(updated))
            if not log_event:
                event: RecallEvent | str | None = None
            else:
                header = (
                    event_id, query, scope, requested_scope or scope,
                    _json_dumps(list(resolved_scopes or (scope,))), _json_dumps(ambient),
                    None if depth is None else str(depth), int(max_results),
                )

                def insert(summaries: list[dict[str, Any]]) -> str:
                    encoded = _json_dumps(summaries)
                    self._conn.execute(
                        """
                        INSERT INTO recall_events (
                            id, query, scope, requested_scope, resolved_scopes, ambient_context,
                            depth, max_results, results, agent, task, session_id,
                            transport_session_id, feedback_applied,
                            feedback_trace_id, feedback_applied_at, created_at, recall_map,
                            task_pattern
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, ?, ?, ?)
                        """,
                        (*header, encoded, agent, task, session_id, transport_session_id,
                         now, encoded_recall_map, task_pattern),
                    )
                    return encoded

                result_ids = _recall_result_node_ids(normalized_results)
                if selection is not None and selection.receipts:
                    try:
                        delivered = [
                            {**item, "delivery": receipt}
                            for item, receipt in zip(normalized_results, selection.receipts, strict=True)
                        ]
                        with self.transaction():
                            encoded_results = insert(delivered)
                    except Exception:
                        if not self._conn.in_transaction:
                            raise  # SQLite rolled back the required access write too.
                        logging.getLogger(__name__).warning(
                            "could not record recall delivery for event %s", event_id, exc_info=True,
                        )
                        encoded_results = insert(normalized_results)
                    else:
                        normalized_results = delivered
                    selection.receipts.clear()
                else:
                    encoded_results = insert(normalized_results)
                self._conn.execute(
                    "INSERT INTO recall_map_observations(action, event_id) VALUES ('recall', ?)",
                    (event_id,),
                )
                if recall_map is not None:
                    self._record_map_offer(event_id, now, scope, task, task_pattern, transport_session_id)
                self._record_recall_history_event(
                    event_id=event_id,
                    occurred_at=now,
                    transport_session_id=transport_session_id,
                    scope=scope,
                    task=task,
                    result_ids=result_ids,
                    recall_map=recall_map,
                )
                if selection is not None:
                    selection.summaries = normalized_results
                    selection.encoded = encoded_results
                    selection.node_ids = result_ids
                event = event_id if event_id_only else self.get_recall_event(event_id)
        return selected, event

    def _record_map_offer(
        self, event_id: str, at: str, scope: str, task: str | None,
        pattern: str | None, transport: str | None,
    ) -> None:
        work = RecallWork.resolve(scope, task=task, task_pattern=pattern,
                                  transport_session_id=transport)
        self._conn.execute(
            """INSERT OR REPLACE INTO recall_map_observations(action, event_id, work_key, offered_at)
               VALUES ('offer', ?, ?, ?)""",
            (event_id, work.key if work else None, at),
        )

    def attach_recall_map(
        self, event_id: str, recall_map: Mapping[str, Any] | None,
        *, selection: RecallSelection | None = None,
    ) -> None:
        """Record the map served with an already-recorded recall event.

        Persist the payload and its delivery attribution atomically. An
        unknown ``event_id`` raises ``KeyError``.
        """

        encoded = _encode_recall_map(recall_map)
        with self.transaction():
            row = self._conn.execute(
                """UPDATE recall_events SET recall_map = ? WHERE id = ? AND recall_map IS NOT ?
                   RETURNING NULLIF(results, ?) AS results, scope, task, task_pattern, transport_session_id""",
                (encoded, event_id, encoded, selection.encoded if selection else None),
            ).fetchone()
            if row is None:
                # Retrying the same attachment keeps its original offer boundary.
                row = self._conn.execute(
                    "SELECT results FROM recall_events WHERE id = ?", (event_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(event_id)
            elif recall_map is None:
                self._conn.execute(
                    "DELETE FROM recall_map_observations WHERE action = 'offer' AND event_id = ?",
                    (event_id,),
                )
            else:
                self._record_map_offer(event_id, _utc_now(), row["scope"], row["task"],
                                       row["task_pattern"], row["transport_session_id"])
            history = self._conn.execute(
                f"""SELECT h.occurred_at, h.transport_session_id, h.scope, h.task,
                           d.node_id, d.lookup_consumed
                    FROM {RECALL_HISTORY_EVENT_TABLE} h
                    LEFT JOIN {RECALL_DELIVERY_HISTORY_TABLE} d ON d.delivery_event_id = h.recall_event_id
                    WHERE h.recall_event_id = ?""",
                (event_id,),
            ).fetchall()
            if not history:
                self._mark_recall_history_unavailable("history_event_missing")
                return
            # Reuse only the exact selection still on disk under the writer lock.
            if selection is not None and row["results"] is None:
                result_ids = selection.node_ids
            else:
                parsed = _decode_recall_results(row["results"])
                if parsed is None:
                    self._mark_recall_history_unavailable("malformed_legacy_results")
                    return
                result_ids = _recall_result_node_ids(parsed)
            self._replace_recall_history_deliveries(
                event_id, recall_map, result_ids=result_ids, event=history[0][:4],
                existing={r["node_id"]: r["lookup_consumed"] for r in history if r["node_id"] is not None},
            )

    def record_lookup_event(
        self,
        node_ids: Iterable[str],
        *,
        transport_session_id: str | None = None,
        occurred_at: str | datetime | None = None,
    ) -> str | None:
        """Persist one ``memory_lookup`` id-fetch and correlate it forward.

        This is the only exogenous follow signal the server can observe: the
        three consumed bits on ``recall_delivery_history`` all mean "a later
        recall returned this node again", which the ranker produces on its own
        for any node it likes.  Fetching a specific ULID is something only a
        reader who was handed that ULID does.

        The write is about the *request*: every id the caller asked for is
        recorded, including ids that resolved to nothing, and nothing else is.
        Returns the new lookup event id, or ``None`` when no usable id was
        asked for.

        Deliberately not a node write.  ``access_count``, ``last_accessed``,
        ``recall_events`` and pending feedback are all untouched — a signal
        that fed the counters it is meant to audit would be the same echo it
        replaces.
        """

        # Blank-after-strip is dropped as garbage; anything else is stored
        # exactly as asked for, so the event stays a record of the request.
        requested = list(dict.fromkeys(
            text for candidate in node_ids
            if (text := _optional_str(candidate)) is not None and text.strip()
        ))
        if not requested:
            return None
        instant = _normalize_recall_history_instant(
            _utc_now() if occurred_at is None else occurred_at
        )
        if instant is None:
            raise ValueError(f"unparsable lookup instant: {occurred_at!r}")
        transport = _optional_str(transport_session_id)
        event_id = new_ulid()
        with self.transaction():
            self._conn.executemany(
                f"""
                INSERT INTO {RECALL_LOOKUP_EVENT_TABLE} (
                    lookup_event_id, node_id, occurred_at, transport_session_id
                ) VALUES (?, ?, ?, ?)
                """,
                ((event_id, node_id, instant, transport) for node_id in requested),
            )
            # Freeze the default work for ids without a confirmed map read.
            # A later recall on this connection cannot change it.
            consumer = self._conn.execute(
                f"""SELECT e.scope, e.task, e.task_pattern
                    FROM recall_events AS e JOIN {RECALL_HISTORY_EVENT_TABLE} AS h
                      ON h.recall_event_id = e.id
                    WHERE e.transport_session_id = ? AND h.occurred_at <= ?
                    ORDER BY e.created_at DESC, e.rowid DESC LIMIT 1""",
                (transport, instant),
            ).fetchone()
            if consumer is not None:
                work = RecallWork.resolve(
                    consumer["scope"], task=consumer["task"], task_pattern=consumer["task_pattern"],
                    transport_session_id=transport,
                )
                self._conn.execute(
                    """INSERT INTO recall_map_observations(action, event_id, work_key)
                       VALUES ('lookup', ?, ?)""",
                    (event_id, work.key),
                )
            self._apply_recall_lookup_consumer(
                occurred_at=instant, node_ids=requested
            )
        return event_id

    def _apply_recall_lookup_consumer(
        self, *, occurred_at: str, node_ids: Sequence[str]
    ) -> None:
        """Mark every open delivery window this lookup lands inside as followed.

        The mirror of :meth:`_apply_recall_history_consumer`, walking back over
        the same ``(delivered_at, outcome_end]`` half-open ranges, with one
        deliberate difference: no transport or scope/task predicate narrows the
        match.  The correlation is global because the two ends of it sit on
        different MCP connections by construction — the dashboard probe that
        offers a card and the agent that fetches it are separate transports —
        so a transport-scoped join would match nothing and report a permanent
        absence.  What makes the looser join honest is the rarity of the act:
        an id-fetch names one exact ULID, which a caller only has because
        something handed it over.

        A window still recorded as unobservable is promoted rather than
        skipped: evidence of a fetch outranks not knowing.
        """

        self._conn.executemany(
            f"""
            UPDATE {RECALL_DELIVERY_HISTORY_TABLE}
            SET lookup_consumed = 1
            WHERE node_id = ?
              AND delivered_at < ? AND outcome_end >= ?
            """,
            ((node_id, occurred_at, occurred_at) for node_id in node_ids),
        )

    def _first_recorded_lookup_at(self) -> str | None:
        """The instant this database first observed a lookup, or None.

        The observability epoch for the tri-state.  A delivery window that
        closed before it could not have produced a lookup event no matter what
        the reader did, so its outcome is unknown rather than absent.  Derived
        from the data instead of stored as a marker so a rebuild reaches the
        same verdict as the online path from the same rows.
        """

        row = self._conn.execute(
            f"SELECT MIN(occurred_at) AS first_at FROM {RECALL_LOOKUP_EVENT_TABLE}"
        ).fetchone()
        return None if row is None else _optional_str(row["first_at"])

    # ------------------------------------------------------------------
    # Recall credit ledger
    #
    # One claim per (event, node) pair, whichever usage signal comes first —
    # the consuming trace grounding the node or a same-session lookup of it.
    # See the note on _RECALL_CREDIT_LEDGER_SCHEMA_SQL.
    # ------------------------------------------------------------------

    def claim_recall_credit(
        self,
        recall_event_id: str,
        node_id: str,
        *,
        basis: str,
        source_id: str,
        credited_at: str | datetime | None = None,
    ) -> bool:
        """Take the (event, node) credit for ``basis``; True only when new.

        One ``INSERT OR IGNORE`` in a composable transaction. Consumers must
        include the claim and numeric updates in their enclosing transaction.
        A pair already credited — by an
        earlier grounding, lookup or explicit mark — leaves the rows as they
        were and returns False, and the caller must then apply nothing.
        ``basis`` is ``'grounded'`` (``source_id`` is the consuming trace id),
        ``'lookup'`` (the lookup event id) or ``'explicit'`` (the id of the
        audit row as ``mark:<id>``). The first two land in
        ``recall_credit_ledger``, ``explicit`` in ``recall_explicit_credit``;
        each insert carries a ``NOT EXISTS`` probe of the other table in the
        same statement, so the pair is claimed at most once across all three
        bases in either arrival order.
        """

        if basis not in RECALL_CREDIT_BASES:
            raise ValueError(f"unknown credit basis: {basis!r}")
        if credited_at is None:
            instant = _utc_now()
        else:
            instant = _normalize_recall_history_instant(credited_at)
            if instant is None:
                raise ValueError(f"unparsable credit instant: {credited_at!r}")
        event_id, target = str(recall_event_id), str(node_id)
        with self.transaction():
            if basis == "explicit":
                cursor = self._conn.execute(
                    f"""
                    INSERT OR IGNORE INTO {RECALL_EXPLICIT_CREDIT_TABLE} (
                        recall_event_id, node_id, source_id, credited_at
                    )
                    SELECT ?, ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1 FROM {RECALL_CREDIT_LEDGER_TABLE}
                        WHERE recall_event_id = ? AND node_id = ?
                    )
                    """,
                    (event_id, target, str(source_id), instant, event_id, target),
                )
            else:
                cursor = self._conn.execute(
                    f"""
                    INSERT OR IGNORE INTO {RECALL_CREDIT_LEDGER_TABLE} (
                        recall_event_id, node_id, basis, source_id, credited_at
                    )
                    SELECT ?, ?, ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1 FROM {RECALL_EXPLICIT_CREDIT_TABLE}
                        WHERE recall_event_id = ? AND node_id = ?
                    )
                    """,
                    (event_id, target, basis, str(source_id), instant, event_id, target),
                )
        return cursor.rowcount == 1

    def credited_node_ids(self, recall_event_id: str) -> set[str]:
        """Node ids whose credit for one recall event has already been spent,
        under any basis (ledger and explicit side table)."""

        rows = self._conn.execute(
            f"""
            SELECT node_id FROM {RECALL_CREDIT_LEDGER_TABLE}
            WHERE recall_event_id = ?
            UNION
            SELECT node_id FROM {RECALL_EXPLICIT_CREDIT_TABLE}
            WHERE recall_event_id = ?
            """,
            (str(recall_event_id), str(recall_event_id)),
        ).fetchall()
        return {str(row["node_id"]) for row in rows}

    # ------------------------------------------------------------------
    # Explicit feedback marks (audit). See _RECALL_FEEDBACK_MARKS_SCHEMA_SQL.
    # ------------------------------------------------------------------

    def record_feedback_marks(self, marks: Sequence[Mapping[str, Any]]) -> list[int]:
        """Append audit rows, one per mark, in one transaction; returns row ids.

        Each mapping carries the table's columns except ``id``; ``marked_at``
        defaults to the storage clock and ``recall_event_id``/``source_id`` to
        ``''``.
        """

        ids: list[int] = []
        if not marks:
            return ids
        now = _utc_now()
        with self.transaction():
            for mark in marks:
                rank = mark.get("rank")
                cursor = self._conn.execute(
                    f"""
                    INSERT INTO {RECALL_FEEDBACK_MARKS_TABLE} (
                        recall_event_id, node_id, mark, accepted, reject_reason,
                        via_tool, source_id, transport_session_id, agent, rank,
                        marked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(mark.get("recall_event_id") or ""),
                        str(mark.get("node_id") or ""),
                        str(mark["mark"]),
                        1 if mark.get("accepted") else 0,
                        _optional_str(mark.get("reject_reason")),
                        str(mark.get("via_tool") or ""),
                        str(mark.get("source_id") or ""),
                        _optional_str(mark.get("transport_session_id")),
                        _optional_str(mark.get("agent")),
                        None if rank is None else int(rank),
                        str(mark.get("marked_at") or now),
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("feedback audit row was not inserted")
                ids.append(int(cursor.lastrowid))
        return ids

    def irrelevant_marked_node_ids(self, recall_event_id: str) -> set[str]:
        """Nodes whose latest accepted mark for this event is ``irrelevant``."""

        rows = self._conn.execute(
            f"""
            SELECT DISTINCT negative.node_id FROM {RECALL_FEEDBACK_MARKS_TABLE} AS negative
            WHERE negative.recall_event_id = ? AND negative.mark = 'irrelevant'
              AND negative.accepted = 1 AND NOT EXISTS (
                  SELECT 1 FROM {RECALL_FEEDBACK_MARKS_TABLE} AS positive
                  WHERE positive.recall_event_id = negative.recall_event_id
                    AND positive.node_id = negative.node_id
                    AND positive.mark = 'used' AND positive.accepted = 1
                    AND positive.id > negative.id
              )
            """,
            (str(recall_event_id),),
        ).fetchall()
        return {str(row["node_id"]) for row in rows}

    def _recent_delivery_events(
        self, transport_session_id: str, context: Mapping[str, Any] | None, limit: int,
    ) -> AbstractContextManager[sqlite3.Cursor]:
        params = {
            **_recall_identity(context),
            "transport_session_id": str(transport_session_id),
            "limit": int(limit),
        }
        select = "SELECT rowid AS event_rowid, id, created_at FROM recall_events"
        order = "ORDER BY created_at DESC, event_rowid DESC LIMIT :limit"
        query = f"{select} WHERE transport_session_id = :transport_session_id"
        if params["session_id"] and params["session_id"].strip():
            params["scope"] = resolve_scope(ambient_context=context, store=self).requested_scope
            params["all_scopes"] = ALL_SCOPES
            # Breadth relaxes only scope equality, never caller identity or
            # delivered-id membership. Named resolved scopes are preferences
            # or read fallbacks, not permission to join a different scope.
            scope_match = f"""({_recall_scope_match_sql(params, allow_transport=False)}
                OR EXISTS (SELECT 1 FROM json_each(resolved_scopes)
                           WHERE value = :all_scopes))"""
            caller_match = " AND ".join([
                "session_id = :session_id",
                "COALESCE(transport_session_id, '') != :transport_session_id",
                scope_match,
                *(_compatible_recall_identity_sql(field) for field in ("task", "agent")
                  if params[field]),
            ])
            # Bound the caller probe before merging it with the ordered transport scan.
            query += f" UNION ALL SELECT * FROM ({select} WHERE {caller_match} {order})"
        return closing(self._conn.execute(f"{query} {order}", params))

    def record_map_reads(
        self, event_id: str, lookup_id: str, entries: Sequence[Mapping[str, Any]],
        transport: str, earliest: datetime, latest: datetime, limit: int,
    ) -> dict[str, str]:
        """Bind formed exact reads to the map explicitly named on this transport."""
        with self.transaction():
            with self._recent_delivery_events(transport, None, limit) as events:
                if not any(row["id"] == event_id and _in_delivery_window(row, earliest, latest)
                           for row in events):
                    return {}
            event = self._conn.execute(
                "SELECT recall_map, resolved_scopes FROM recall_events WHERE id = ?", (event_id,)
            ).fetchone()
            medoids = set(_recall_map_medoid_ids(_json_loads(event["recall_map"], None)))
            scopes = _json_loads(event["resolved_scopes"], [])
            refs = {}
            for entry in entries:
                node_id, scope = entry["id"], entry["scope"]
                if node_id not in medoids or (scope not in scopes and ALL_SCOPES not in scopes):
                    continue
                self._conn.execute(
                    """INSERT INTO recall_map_reads
                       (lookup_id, node_id, event_id, scope, content_fingerprint)
                       VALUES (?, ?, ?, ?, ?)""",
                    (lookup_id, node_id, event_id, scope, _content_fingerprint(entry["content"])),
                )
                refs[node_id] = f"map-read:{lookup_id}:{node_id}"
        return refs

    def map_read_deliveries(
        self, reads: Mapping[str, str], transport: str, context: Mapping[str, Any] | None,
        earliest: datetime, latest: datetime, limit: int,
    ) -> dict[str, dict[str, Any]]:
        """Resolve returned references against eligible events and the exact read version."""
        with self.transaction():
            with self._recent_delivery_events(transport, context, limit) as events:
                eligible = {row["id"] for row in events if _in_delivery_window(row, earliest, latest)}
            return {
                row["node_id"]: {**dict(row), "rank": None, "result": {}}
                for row in self.current_map_reads(reads)
                if row["event_id"] in eligible and _in_delivery_window(row, earliest, latest)
            }

    def changed_node_sources(self, versions: Mapping[str, SourceVersion]) -> dict[str, str]:
        """Check a batch against current source metadata without reading bodies."""
        if not versions:
            return {}
        rows = self._conn.execute(
            """SELECT n.id, n.scope, n.content_fingerprint FROM json_each(?) AS request
               JOIN nodes AS n ON n.id = request.value""",
            (_json_dumps(list(versions)),),
        )
        return {key: reason for key, scope, digest in rows
                if (reason := versions[key].mismatch(scope, digest))}

    def current_map_reads(self, reads: Mapping[str, str]) -> list[sqlite3.Row]:
        """Read only receipts whose scope and content version still match."""
        return self._conn.execute(
            f"""SELECT r.node_id, r.event_id, e.query, e.scope, l.occurred_at AS created_at
                FROM json_each(?) AS request
                JOIN recall_map_reads AS r ON r.node_id = request.key AND r.lookup_id = request.value
                JOIN {RECALL_LOOKUP_EVENT_TABLE} AS l
                  ON l.lookup_event_id = r.lookup_id AND l.node_id = r.node_id
                JOIN recall_events AS e ON e.id = r.event_id AND e.transport_session_id = l.transport_session_id
                JOIN nodes AS n ON n.id = r.node_id AND n.scope = r.scope
                               AND n.content_fingerprint = r.content_fingerprint""",
            (_json_dumps(reads),),
        ).fetchall()

    def recall_deliveries(
        self,
        transport_session_id: str | None,
        node_ids: Iterable[str],
        *,
        earliest: datetime,
        latest: datetime,
        limit: int = 200,
        context: Mapping[str, Any] | None = None,
        query_inputs_only: bool = False,
        include_credit: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Newest delivery facts for requested ids in a bounded session window.

        The event cap precedes all id/time filtering, including closed events.
        Candidates are selected before their membership is read, in stored
        created_at/rowid order. Time eligibility uses the same parsed UTC
        seconds as feedback. SQL projects matching objects from each eligible
        result array, in result position order, until every requested id has
        a delivery. Unneeded bodies are never parsed; malformed necessary JSON
        and storage errors propagate. Non-array bodies and non-object results
        cannot prove delivery. No unrelated bodies or ambient context are
        transferred. The first eligible occurrence of each id wins.
        No delivery-history projection or its availability state is consulted.
        Transport always identifies its own deliveries. Explicit callers may
        also supply a durable session: reconnects require equal session, no
        both-present task/agent conflicts, and either the same recall scope
        or a saved broad read. A broad read's preferred scope does not restrict
        the destination of new knowledge. Lookup omits context and retains
        its transport-only selection.

        Preparation may request query_inputs_only to avoid decoding unused
        matching result bodies. The default retains complete result objects
        for authoritative feedback, including scores and ExplicitMark.result.
        With include_credit=False the hit omits credited and reads neither ledger.
        """
        return self._select_deliveries(
            transport_session_id, node_ids, earliest=earliest, latest=latest, limit=limit,
            context=context, query_inputs_only=query_inputs_only, include_credit=include_credit,
            public=True,
        )

    def _select_deliveries(
        self, transport_session_id: str | None, node_ids: Iterable[str], *,
        earliest: datetime, latest: datetime, limit: int, context: Mapping[str, Any] | None,
        query_inputs_only: bool, include_credit: bool, public: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Select ranked results for application or query inputs for preparation.

        Public store calls retain both event metadata and ranked results.
        """
        remaining = set(node_ids)
        if not transport_session_id or not remaining or limit <= 0:
            return {}
        # Membership uses SQLite's first node_id key; hit insertion below uses
        # Python's last key. As in pending_recall_query_inputs, keep raw ID JSON
        # and fall back to the full object for duplicate keys. Do not import the
        # pending reader's broader dict(item) shapes into delivery eligibility.
        result_projection = """CASE WHEN (
            SELECT count(*) FROM json_each(result.value) WHERE key = 'node_id'
        ) <= 1 THEN json_object('node_id', result.value -> '$.node_id')
        ELSE result.value END""" if query_inputs_only else "result.value"
        ranked = public or not query_inputs_only
        columns = [f"{result_projection} AS result"]
        if public:
            columns.append("json_extract(result.value, '$.node_id') AS node_id")
        if ranked:
            columns.append("result.key AS rank")
        if include_credit:
            columns.append(f"""
                EXISTS(SELECT 1 FROM {RECALL_CREDIT_LEDGER_TABLE} AS credit
                       WHERE credit.recall_event_id = event.id
                         AND credit.node_id = json_extract(result.value, '$.node_id'))
                OR EXISTS(SELECT 1 FROM {RECALL_EXPLICIT_CREDIT_TABLE} AS credit
                          WHERE credit.recall_event_id = event.id
                            AND credit.node_id = json_extract(result.value, '$.node_id'))
                AS credited""")
        # Candidate identity and membership must come from the same read snapshot.
        with (
            self.transaction(),
            self._recent_delivery_events(transport_session_id, context, limit) as events,
        ):
            hits: dict[str, dict[str, Any]] = {}
            by_event: dict[int, list[dict[str, Any]]] = {}
            for event in events:
                if not _in_delivery_window(event, earliest, latest):
                    continue
                # Keep the ordered event choice outside the JSON query: sorting a
                # session-wide join can evaluate older bodies before its first hit.
                rows = self._conn.execute(
                    f"""
                    SELECT {", ".join(columns)}
                    FROM recall_events AS event
                    JOIN json_each(CASE json_type(event.results)
                        WHEN 'array' THEN event.results ELSE '[]' END) AS result
                    WHERE event.rowid = :event_rowid
                      AND CASE WHEN result.type = 'object'
                          THEN json_type(result.value, '$.node_id') END = 'text'
                      AND CASE WHEN result.type = 'object'
                          THEN json_extract(result.value, '$.node_id') END
                          IN (SELECT value FROM json_each(:requested))
                    ORDER BY result.key
                    """,
                    {"event_rowid": event["event_rowid"],
                     "requested": _json_dumps(sorted(remaining))},
                )
                try:
                    for row in rows:
                        result = _json_loads(row["result"], {})
                        node_id = str(result.get("node_id") or "")
                        if node_id not in remaining:
                            continue
                        remaining.remove(node_id)
                        hit = {}
                        if ranked:
                            hit.update(event_id=event["id"], rank=row["rank"], result=result)
                        if public:
                            hit.update(created_at=event["created_at"], node_id=row["node_id"])
                        if include_credit:
                            hit["credited"] = row["credited"]
                        hits[node_id] = hit
                        if public or (query_inputs_only and not hit.get("credited")):
                            by_event.setdefault(event["event_rowid"], []).append(hit)
                finally:
                    rows.close()
                if not remaining:
                    break
            # One query per selection, one text per winning event in this snapshot.
            if by_event:
                for row in self._conn.execute(
                    """SELECT rowid, query, scope FROM recall_events
                       WHERE rowid IN (SELECT value FROM json_each(?))""",
                    (_json_dumps(list(by_event)),),
                ):
                    for hit in by_event[row["rowid"]]:
                        hit.update(query=row["query"], scope=row["scope"])
        return hits

    def _record_recall_history_event(
        self,
        *,
        event_id: str,
        occurred_at: str,
        transport_session_id: str | None,
        scope: str,
        task: str | None,
        result_ids: Sequence[str],
        recall_map: Mapping[str, Any] | None,
    ) -> None:
        """Normalize one new event, its result ids, and its deliveries."""

        normalized_at = _normalize_recall_history_instant(occurred_at)
        if normalized_at is None:  # pragma: no cover - _utc_now is canonical
            self._mark_recall_history_unavailable("malformed_event_timestamp")
            return
        inserted = self._conn.execute(
            f"""
            INSERT INTO {RECALL_HISTORY_EVENT_TABLE} (
                recall_event_id, occurred_at, transport_session_id, scope, task
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(recall_event_id) DO NOTHING
            """,
            (event_id, normalized_at, transport_session_id, scope, task),
        ).rowcount == 1
        if not inserted:
            self._conn.execute(
                f"""
                UPDATE {RECALL_HISTORY_EVENT_TABLE}
                SET occurred_at = ?, transport_session_id = ?, scope = ?, task = ?
                WHERE recall_event_id = ?
                """,
                (normalized_at, transport_session_id, scope, task, event_id),
            )
            self._conn.execute(
                f"DELETE FROM {RECALL_HISTORY_RESULT_TABLE} WHERE recall_event_id = ?",
                (event_id,),
            )
        self._conn.executemany(
            f"""
            INSERT INTO {RECALL_HISTORY_RESULT_TABLE} (recall_event_id, node_id)
            VALUES (?, ?)
            """,
            ((event_id, node_id) for node_id in dict.fromkeys(result_ids)),
        )
        self._replace_recall_history_deliveries(
            event_id,
            recall_map,
            result_ids=result_ids,
            event=(normalized_at, transport_session_id, scope, task),
            existing={} if inserted else None,
        )
        self._apply_recall_history_consumer(
            occurred_at=normalized_at,
            transport_session_id=transport_session_id,
            scope=scope,
            task=task,
            result_ids=result_ids,
        )

    def _replace_recall_history_deliveries(
        self,
        event_id: str,
        recall_map: Mapping[str, Any] | None,
        *,
        result_ids: Sequence[str],
        event: tuple[str, str | None, str, str | None],
        existing: dict[str, int | None] | None,
    ) -> None:
        """Reconcile the organic/map union. An overwritten event requires a full rebuild."""

        delivered_at, transport_session_id, scope, task = event
        delivered_ids = _organic_tail_node_ids(result_ids)
        delivered_ids.extend(_recall_map_medoid_ids(recall_map))
        delivered_ids = list(dict.fromkeys(delivered_ids))
        outcome_end = _shift_recall_history_hours(
            delivered_at, RECALL_DELIVERY_HISTORY_HORIZON_HOURS
        )
        if outcome_end is None:  # pragma: no cover - normalized table invariant
            self._mark_recall_history_unavailable("malformed_event_timestamp")
            return
        if existing is not None and existing.keys() == set(delivered_ids):
            # Lookups eagerly mark hits. An unrelated first lookup can also
            # make a previously unknown absence observable at late attach.
            if None in existing.values():
                first_lookup = self._first_recorded_lookup_at()
                if first_lookup is not None and first_lookup <= outcome_end:
                    self._conn.execute(
                        f"""UPDATE {RECALL_DELIVERY_HISTORY_TABLE}
                            SET lookup_consumed = 0
                            WHERE delivery_event_id = ? AND lookup_consumed IS NULL""",
                        (event_id,),
                    )
            return
        if existing is None or existing:
            self._conn.execute(
                f"DELETE FROM {RECALL_DELIVERY_HISTORY_TABLE} WHERE delivery_event_id = ?",
                (event_id,),
            )
        if not delivered_ids:
            return
        (
            transport_matched,
            transport_consumed,
            fallback_consumed,
            lookup_consumed,
        ) = self._compute_recall_history_delivery_outcomes(
            delivered_ids,
            delivered_at,
            outcome_end,
            transport_session_id=transport_session_id,
            scope=scope,
            task=task,
        )
        self._conn.executemany(
            f"""
            INSERT INTO {RECALL_DELIVERY_HISTORY_TABLE} (
                delivery_event_id, node_id, delivered_at, outcome_end,
                transport_session_id, scope, task,
                transport_matched, transport_consumed,
                fallback_consumed, lookup_consumed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    event_id,
                    node_id,
                    delivered_at,
                    outcome_end,
                    transport_session_id,
                    scope,
                    task,
                    int(transport_matched),
                    int(node_id in transport_consumed),
                    int(node_id in fallback_consumed),
                    None if lookup_consumed is None
                    else int(node_id in lookup_consumed),
                )
                for node_id in delivered_ids
            ),
        )

    def _compute_recall_history_delivery_outcomes(
        self,
        node_ids: Sequence[str],
        delivered_at: str,
        outcome_end: str,
        *,
        transport_session_id: str | None,
        scope: str,
        task: str | None,
    ) -> tuple[bool, set[str], set[str], set[str] | None]:
        """Resolve consumers already present for a set of delivered nodes."""

        marks = ",".join("?" for _ in node_ids)
        transport_matched = False
        transport_consumed: set[str] = set()
        transport = _optional_str(transport_session_id)
        if transport:
            transport_matched = self._conn.execute(
                f"""
                SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE}
                WHERE transport_session_id = ?
                  AND occurred_at > ? AND occurred_at <= ?
                LIMIT 1
                """,
                (transport, delivered_at, outcome_end),
            ).fetchone() is not None
            if transport_matched:
                transport_consumed = {
                    str(row["node_id"])
                    for row in self._conn.execute(
                        f"""
                        SELECT DISTINCT result.node_id
                        FROM {RECALL_HISTORY_EVENT_TABLE} AS consumer
                        JOIN {RECALL_HISTORY_RESULT_TABLE} AS result
                          ON result.recall_event_id = consumer.recall_event_id
                        WHERE consumer.transport_session_id = ?
                          AND consumer.occurred_at > ?
                          AND consumer.occurred_at <= ?
                          AND result.node_id IN ({marks})
                        """,
                        (transport, delivered_at, outcome_end, *node_ids),
                    )
                }

        fallback_consumed: set[str] = set()
        normalized_task = _optional_str(task)
        if scope and normalized_task:
            fallback_consumed = {
                str(row["node_id"])
                for row in self._conn.execute(
                    f"""
                    SELECT DISTINCT result.node_id
                    FROM {RECALL_HISTORY_EVENT_TABLE} AS consumer
                    JOIN {RECALL_HISTORY_RESULT_TABLE} AS result
                      ON result.recall_event_id = consumer.recall_event_id
                    WHERE consumer.scope = ? AND consumer.task = ?
                      AND consumer.occurred_at > ?
                      AND consumer.occurred_at <= ?
                      AND result.node_id IN ({marks})
                    """,
                    (scope, normalized_task, delivered_at, outcome_end, *node_ids),
                )
            }
        # ``None`` means this window is outside what the lookup recorder ever
        # saw, and stays NULL.  On a rebuild that is every window older than
        # the first recorded lookup; on a fresh install with no lookups yet it
        # is all of them, which is the point — day one must not read as a
        # corpus nobody follows.  Windows still open when the first lookup
        # lands are promoted by _apply_recall_lookup_consumer instead.
        #
        # One asymmetry is deliberate and worth naming: a window opened before
        # any lookup existed and never followed stays NULL online, while a
        # later rebuild resolves it to 0 once the epoch predates its
        # outcome_end.  Both readings are safe (the rebuild is the better
        # informed of the two) and both err away from inventing an absence.
        lookup_consumed: set[str] | None = None
        first_lookup_at = self._first_recorded_lookup_at()
        if first_lookup_at is not None and outcome_end >= first_lookup_at:
            lookup_consumed = {
                str(row["node_id"])
                for row in self._conn.execute(
                    f"""
                    SELECT DISTINCT node_id
                    FROM {RECALL_LOOKUP_EVENT_TABLE}
                    WHERE node_id IN ({marks})
                      AND occurred_at > ? AND occurred_at <= ?
                    """,
                    (*node_ids, delivered_at, outcome_end),
                )
            }
        return (
            transport_matched,
            transport_consumed,
            fallback_consumed,
            lookup_consumed,
        )

    def _apply_recall_history_consumer(
        self,
        *,
        occurred_at: str,
        transport_session_id: str | None,
        scope: str,
        task: str | None,
        result_ids: Sequence[str],
    ) -> None:
        """Apply one new event to compatible deliveries in its prior 24h."""

        # Every delivery ends one fixed horizon after its start. Keep the
        # stored end authoritative even when the inverse falls outside datetime
        # or strftime emits a short year that would break lexical ordering.
        try:
            earliest = _shift_recall_history_hours(
                occurred_at, -RECALL_DELIVERY_HISTORY_HORIZON_HOURS
            )
        except OverflowError:
            earliest = None
        if not earliest or len(earliest) != len(occurred_at):
            earliest = ""
        window = "delivered_at >= ? AND delivered_at < ? AND outcome_end >= ?"
        bounds = (earliest, occurred_at, occurred_at)
        unique_results = tuple(dict.fromkeys(result_ids))
        if transport_session_id:
            self._conn.execute(
                f"""
                UPDATE {RECALL_DELIVERY_HISTORY_TABLE}
                SET transport_matched = 1
                WHERE transport_session_id = ?
                  AND {window} AND transport_matched = 0
                """,
                (transport_session_id, *bounds),
            )
            self._conn.executemany(
                f"""
                UPDATE {RECALL_DELIVERY_HISTORY_TABLE}
                SET transport_consumed = 1
                WHERE transport_session_id = ?
                  AND {window}
                  AND node_id = ? AND transport_consumed = 0
                """,
                (
                    (transport_session_id, *bounds, node_id)
                    for node_id in unique_results
                ),
            )
        if scope and task:
            self._conn.executemany(
                f"""
                UPDATE {RECALL_DELIVERY_HISTORY_TABLE}
                SET fallback_consumed = 1
                WHERE scope = ? AND task = ?
                  AND {window}
                  AND node_id = ? AND fallback_consumed = 0
                """,
                (
                    (scope, task, *bounds, node_id)
                    for node_id in unique_results
                ),
            )

    def _mark_recall_history_unavailable(self, reason: str) -> None:
        self._conn.execute(
            f"""
            INSERT INTO {RECALL_DELIVERY_HISTORY_STATE_TABLE} (
                singleton, format_version, complete, unavailable_reason, updated_at
            ) VALUES (1, ?, 0, ?, ?)
            ON CONFLICT(singleton) DO UPDATE SET
                format_version = excluded.format_version,
                complete = 0,
                unavailable_reason = excluded.unavailable_reason,
                updated_at = excluded.updated_at
            """,
            (_RECALL_DELIVERY_HISTORY_FORMAT, reason, _utc_now()),
        )

    def _recent_recall_rows(
        self, columns: str, where: str, params: Sequence[Any],
        work: RecallWork | None, limit: int,
    ) -> list[sqlite3.Row]:
        # Merge ordered index ranges under one bound. This lets SQLite stop
        # reading payloads even when both explicit and legacy work labels match.
        select = f"SELECT {columns}, rowid AS event_rowid FROM recall_events WHERE {where}"
        if work is not None:
            branches = work.match_branches()
            select = " UNION ALL ".join(f"{select} AND {branch}" for branch in branches)
            params = (*params, work.scope, work.value) * len(branches)
        return self._conn.execute(
            select + " ORDER BY created_at DESC, event_rowid DESC LIMIT ?", (*params, limit),
        ).fetchall()

    def recent_recall_map_history(
        self,
        scope: str | None = None,
        task: str | None = None,
        transport_session_id: str | None = None,
        limit: int = 20,
        task_pattern: str | None = None,
        *,
        work: RecallWork | None = None,
    ) -> list[dict[str, Any]]:
        """Map-bearing recall events, newest first, in a bounded result window.

        ``work`` selects the exact consumer used by cache and curtailment:
        scope plus effective task_pattern/task, or transport when both are
        absent. The optional individual filters remain available to diagnostic
        readers; ``task_pattern`` there includes patternless rows matching the
        supplied task. Passing ``work`` replaces that diagnostic disjunction.

        Scope matches the persisted resolved scope. Transport and pattern have
        existing indexes; task is a residual filter. Rows carry id, timestamp,
        scope, task, query, transport and the decoded delivered map.
        """

        if limit <= 0:
            return []
        clauses = ["recall_map IS NOT NULL"]
        params: list[Any] = []
        if transport_session_id is not None:
            clauses.append("transport_session_id = ?")
            params.append(transport_session_id)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if work is None:
            if task_pattern is not None:
                clauses.append("(task_pattern = ? OR (task_pattern IS NULL AND task IS ?))")
                params.extend([task_pattern, task])
            elif task is not None:
                clauses.append("task = ?")
                params.append(task)
        rows = self._recent_recall_rows(
            "id, created_at, scope, task, query, transport_session_id, recall_map",
            " AND ".join(clauses), params, work, int(limit),
        )
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "scope": row["scope"],
                "task": row["task"],
                "query": row["query"],
                "transport_session_id": row["transport_session_id"],
                "recall_map": _json_loads(row["recall_map"], None),
            }
            for row in rows
        ]

    def recent_work_map_offers(self, work: RecallWork, limit: int) -> list[dict[str, Any]]:
        """Verified offers in publication order. Older stores lack an attachment boundary."""
        rows = self._conn.execute(
            """SELECT o.position, o.offered_at, e.id, e.recall_map
               FROM recall_map_observations AS o JOIN recall_events AS e ON e.id = o.event_id
               WHERE o.action = 'offer' AND o.work_key = ? AND e.recall_map IS NOT NULL
               ORDER BY o.position DESC LIMIT ?""",
            (work.key, limit),
        )
        offers = []
        for row in rows:
            start = _normalize_recall_history_instant(row["offered_at"])
            offers.append({
                "id": row["id"],
                "recall_map": _json_loads(row["recall_map"], None),
                "position": row["position"],
                "offered_at": row["offered_at"],
                "start": start,
                "end": _shift_recall_history_hours(start, RECALL_DELIVERY_HISTORY_HORIZON_HOURS)
                if start else None,
            })
        return offers

    def recall_work_followups(
        self, work: RecallWork, *, since: str, medoid_ids: Sequence[str],
        limit: int = 200,
    ) -> list[dict[str, Any]] | None:
        """Bounded recall and lookup evidence for one current-work consumer.

        Recall events include mapless results. A confirmed map read takes its
        work from the offer. Other ids keep the lookup's preceding recall work.
        Corpus-wide outcomes are independent.
        ``None`` means the observation exceeded its bound, not non-use.
        """

        with self.read_snapshot():
            recalls = self._recent_recall_rows(
                """id, created_at, query, (SELECT position FROM recall_map_observations
                   WHERE action = 'recall' AND event_id = recall_events.id) AS position""",
                "created_at >= ?", (since,), work, limit + 1,
            )
            if len(recalls) > limit:
                return None
            evidence: list[dict[str, Any]] = []
            if recalls:
                with closing(self._conn.cursor()) as cur:
                    cur.row_factory = None
                    for row in recalls:
                        res_row = cur.execute(
                            "SELECT results FROM recall_events WHERE rowid = ?",
                            (row["event_rowid"],),
                        ).fetchone()
                        raw_results = res_row[0] if res_row is not None else None
                        node_ids = _recall_result_node_ids(_json_loads(raw_results, []))
                        del raw_results, res_row
                        evidence.append(
                            {"at": _normalize_recall_history_instant(row["created_at"]),
                             "query": row["query"],
                             "node_ids": node_ids,
                             "event_id": row["id"], "position": row["position"]}
                        )
            if not medoid_ids:
                return evidence
            marks = ",".join("?" for _ in medoid_ids)
            lookups = self._conn.execute(
                f"""SELECT lookup.node_id, lookup.occurred_at, o.position
                    FROM {RECALL_LOOKUP_EVENT_TABLE} AS lookup
                    JOIN recall_map_observations AS o
                      ON o.action = 'lookup' AND o.event_id = lookup.lookup_event_id
                    LEFT JOIN recall_map_reads AS receipt
                      ON receipt.lookup_id = lookup.lookup_event_id AND receipt.node_id = lookup.node_id
                    LEFT JOIN recall_map_observations AS offer
                      ON offer.action = 'offer' AND offer.event_id = receipt.event_id
                     AND offer.position < o.position
                    WHERE lookup.node_id IN ({marks}) AND lookup.occurred_at >= ?
                      AND CASE WHEN receipt.lookup_id IS NULL THEN o.work_key ELSE offer.work_key END = ?
                    ORDER BY lookup.occurred_at DESC LIMIT ?""",
                (*medoid_ids, _normalize_recall_history_instant(since), work.key, limit + 1),
            ).fetchall()
            if len(lookups) > limit:
                return None
            evidence.extend(
                {"at": row["occurred_at"], "query": "", "node_ids": [row["node_id"]],
                 "event_id": None, "position": row["position"]}
                for row in lookups
            )
            return evidence

    def get_recall_event_header(self, event_id: str) -> RecallEventHeader | None:
        """Read current identity/query/scope without materializing provenance."""
        row = self._conn.execute(
            "SELECT id, query, scope FROM recall_events WHERE id = ?",
            (event_id,),
        ).fetchone()
        return RecallEventHeader(**row) if row else None

    def get_recall_event(self, event_id: str) -> RecallEvent | None:
        row = self._conn.execute(
            "SELECT * FROM recall_events WHERE id = ?",
            (event_id,),
        ).fetchone()
        return _recall_event_from_row(row) if row else None

    def list_recall_events(
        self,
        *,
        scope: str | None = None,
        pending_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[RecallEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("(scope = ? OR requested_scope = ?)")
            params.extend([scope, scope])
        if pending_only:
            clauses.append("feedback_applied = 0")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([int(limit), int(offset)])
        rows = self._conn.execute(
            f"SELECT * FROM recall_events {where} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            params,
        ).fetchall()
        return [_recall_event_from_row(row) for row in rows]

    def recall_delivery_history(
        self,
        transport_session_id: str | None = None,
        *,
        max_events: int = 200,
    ) -> list[dict[str, Any]]:
        """Read shaped-content evidence from a bounded session event window.

        Legacy results remain readable but carry no evidence of delivered
        content. The caller compares recorded bodies with the current candidate,
        not node ids.
        """
        with self.stream_recall_delivery_history(
            transport_session_id, max_events=max_events,
        ) as results:
            return list(results)

    @contextmanager
    def stream_recall_delivery_history(
        self,
        transport_session_id: str | None = None,
        *,
        max_events: int = 200,
    ) -> Iterator[Iterator[dict[str, Any]]]:
        """Yield delivery rows one event at a time within the cursor's lifetime.

        Consume inside the context so exhaustion, failure and early termination
        all close the cursor. Selected malformed events propagate to the caller.
        """
        if not transport_session_id or max_events <= 0:
            yield iter(())
            return
        cursor = self._conn.execute(
            """
            SELECT results FROM recall_events WHERE transport_session_id = ?
            ORDER BY created_at DESC, rowid DESC LIMIT ?
            """,
            (transport_session_id, int(max_events)),
        )
        try:
            yield (
                item for row in cursor for item in _json_loads(row["results"], [])
                if isinstance(item, dict) and isinstance(item.get("delivery"), dict)
            )
        finally:
            cursor.close()

    def pending_recall_events(
        self,
        *,
        scope: str,
        context: Mapping[str, Any] | None = None,
        limit: int = 1,
    ) -> list[RecallEvent]:
        """Return bounded pending recalls with compatible work or transport identity."""

        return [_recall_event_from_row(row) for row in self._pending_recall_rows(
            scope=scope, context=context, limit=limit, columns="event.*",
        )]

    def pending_recall_query_inputs(
        self,
        *,
        scope: str,
        context: Mapping[str, Any] | None = None,
        limit: int = 1,
    ) -> list[RecallQueryInputs]:
        """Project preparation inputs from the same current pending selection.

        Ordinary results project identity, withholding and source version. Keep raw JSON types
        until Python applies RecallEvent.result_ids truthiness and str(), so
        booleans, large integers and composite IDs retain their meaning.
        Noncanonical results use the existing dict(item) decoding contract:
        pair lists, duplicate node_id keys and Python's nonfinite JSON values
        must not silently acquire SQLite's different semantics. Invalid JSON
        and invalid result shapes still raise; no storage failure means empty.

        Unneeded event metadata is decoded by the full authoritative reader in
        apply_pending_recall_feedback, inside the required knowledge transaction.
        Its failures still roll back the trace/correction and feedback together.
        """
        rows = self._pending_recall_rows(
            scope=scope, context=context, limit=limit,
            columns="""event.id, event.query, event.scope,
                CASE WHEN json_valid(event.results) THEN
                    CASE WHEN json_type(event.results) = 'array' THEN (
                        SELECT json_group_array(json(CASE
                            WHEN result.type = 'object' AND (
                                SELECT count(*) = count(DISTINCT key) FROM json_each(result.value)
                                WHERE key IN ('node_id', 'scope', 'withheld', 'delivery')
                            ) AND (
                                SELECT count(*) <= 1 FROM json_each(result.value, '$.delivery')
                                WHERE key = 'content_sha256'
                            ) THEN json_object(
                                'node_id', result.value -> '$.node_id',
                                'scope', result.value -> '$.scope',
                                'withheld', result.value -> '$.withheld',
                                'delivery', json_object(
                                    'content_sha256', result.value -> '$.delivery.content_sha256'
                                )
                            )
                            ELSE event.results -> ('$[' || result.key || ']')
                        END)) FROM json_each(event.results) AS result
                    ) ELSE event.results END
                ELSE event.results END AS results""",
        )
        return [RecallQueryInputs(
            id=str(row["id"]), query=str(row["query"]), scope=str(row["scope"]),
            results=[
                item for raw in _json_loads(row["results"], [])
                if not (item := dict(raw)).get("withheld")
            ],
        ) for row in rows]

    def _pending_recall_rows(
        self, *, scope: str, context: Mapping[str, Any] | None, limit: int,
        columns: str,
    ) -> list[sqlite3.Row]:
        """Select identities once, then project within the same SQL statement."""
        params = {
            **_recall_identity(context),
            "scope": scope,
            "limit": max(1, int(limit)),
        }
        matches = _pending_recall_match_sql(params)
        if not matches:
            return []
        # Each positive identity has its own indexed, capped probe. Combining
        # them as an OR lets SQLite choose missing-identity ranges instead.
        probes = " UNION ALL ".join(
            f"""SELECT * FROM (
                SELECT rowid AS event_rowid, created_at FROM recall_events INDEXED BY {index}
                WHERE feedback_applied = 0 AND {predicate}
                ORDER BY created_at DESC, rowid DESC LIMIT :limit
            )"""
            for index, predicate in matches
        )
        return self._conn.execute(
            f"""
            WITH selected AS (
                SELECT * FROM ({probes})
                ORDER BY created_at DESC, event_rowid DESC LIMIT :limit
            )
            SELECT {columns} FROM selected
            JOIN recall_events AS event ON event.rowid = selected.event_rowid
            ORDER BY selected.created_at DESC, selected.event_rowid DESC
            """,
            params,
        ).fetchall()

    def mark_recall_event_feedback(
        self, event_id: str, trace_id: str, *, trace_id_only: bool = False,
    ) -> RecallEvent | str | None:
        """Close an event, returning the row its UPDATE persisted.

        Feedback consumers can request only the saved attribution; both modes
        reuse the UPDATE's ``RETURNING`` row instead of reading the event back
        or decoding the payload a second time. An AFTER trigger can replace the
        row after that row is formed, so a trigger that changes additional rows
        keeps the independent readback for the final saved state.
        """
        if not self.get_node_endpoints([trace_id]):
            raise KeyError(trace_id)
        with self.transaction():
            changes_before = self._conn.total_changes
            row = self._conn.execute(
                """
                UPDATE recall_events
                SET feedback_applied = 1,
                    feedback_trace_id = ?,
                    feedback_applied_at = ?
                WHERE id = ?
                RETURNING *
                """,
                (trace_id, _utc_now(), event_id),
            ).fetchone()
            if row is None:
                raise KeyError(event_id)
            triggered = self._conn.total_changes - changes_before > 1
        if triggered:
            if trace_id_only:
                row = self._conn.execute(
                    "SELECT feedback_trace_id FROM recall_events WHERE id = ?", (event_id,)
                ).fetchone()
                return row["feedback_trace_id"] if row is not None else None
            return self.get_recall_event(event_id)
        if trace_id_only:
            return row["feedback_trace_id"]
        return _recall_event_from_row(row)

    # ------------------------------------------------------------------
    # Grounded-usage attestation ledger (schema v8)
    #
    # Claim and completion compose with the attestation's required transaction.
    # The unique (event, evidence) key guards credit, while completion records
    # its durable verdict. Existing rows always replay conservatively: an
    # incomplete claim does not prove the absence of earlier effects.
    # ------------------------------------------------------------------

    def find_recall_attestation(
        self, recall_event_id: str, evidence_sha256: str
    ) -> RecallAttestation | None:
        """The recorded verdict for one (event, evidence) pair, if any."""

        row = self._conn.execute(
            """
            SELECT * FROM recall_attestations
            WHERE recall_event_id = ? AND evidence_sha256 = ?
            """,
            (recall_event_id, evidence_sha256),
        ).fetchone()
        return _recall_attestation_from_row(row) if row else None

    def get_recall_attestation(self, attestation_id: str) -> RecallAttestation | None:
        row = self._conn.execute(
            "SELECT * FROM recall_attestations WHERE id = ?",
            (attestation_id,),
        ).fetchone()
        return _recall_attestation_from_row(row) if row else None

    def list_recall_attestations(
        self,
        *,
        recall_event_id: str | None = None,
        source_session_key: str | None = None,
        limit: int = 100,
    ) -> list[RecallAttestation]:
        """Recorded attestations, newest first. Audit read, never a gate."""

        clauses: list[str] = []
        params: list[Any] = []
        if recall_event_id is not None:
            clauses.append("recall_event_id = ?")
            params.append(recall_event_id)
        if source_session_key is not None:
            clauses.append("source_session_key = ?")
            params.append(source_session_key)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        rows = self._conn.execute(
            f"""
            SELECT * FROM recall_attestations {where}
            ORDER BY created_at DESC, rowid DESC LIMIT ?
            """,
            params,
        ).fetchall()
        return [_recall_attestation_from_row(row) for row in rows]

    def claim_recall_attestation(
        self,
        *,
        recall_event_id: str,
        evidence_sha256: str,
        evidence_items: int,
        evidence_chars: int,
        min_containment: float,
        containments: Iterable[Mapping[str, Any]] | None = None,
        grounded_node_ids: Iterable[str] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> RecallAttestation | None:
        """Take the (event, evidence) key, recording the computed verdict.

        Returns ``None`` when the key is already held — the caller must then
        replay the recorded verdict rather than apply anything. Nothing about
        the attesting client is a gate: the context fields are stamped for
        audit exactly as ``record_recall_event`` stamps a recall's ambient
        context.

        The INSERT's ``RETURNING`` row is the saved state on an ordinary
        schema. An AFTER trigger that changes further rows runs after that row
        is formed, so only that case keeps the readback.
        """

        ambient = dict(context or {})
        attestation_id = new_ulid()
        now = _utc_now()
        try:
            with self.transaction():
                changes_before = self._conn.total_changes
                row = self._conn.execute(
                    """
                    INSERT INTO recall_attestations (
                        id, recall_event_id, evidence_sha256, evidence_items,
                        evidence_chars, min_containment, containments,
                        grounded_node_ids, anchor_ids, credited, closed,
                        closed_by_attestation, feedback_trace_id, agent, task,
                        session_id, transport_session_id, source_session_key,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', 0, 0, 0, NULL, ?, ?, ?, ?, ?, ?)
                    RETURNING *
                    """,
                    (
                        attestation_id,
                        recall_event_id,
                        evidence_sha256,
                        int(evidence_items),
                        int(evidence_chars),
                        float(min_containment),
                        _json_dumps([dict(item) for item in containments or []]),
                        _json_dumps([str(node_id) for node_id in grounded_node_ids or []]),
                        _optional_str(ambient.get("agent")),
                        _optional_str(ambient.get("task")),
                        _optional_str(ambient.get("session_id") or ambient.get("session")),
                        _optional_str(ambient.get("transport_session_id")),
                        _optional_str(ambient.get("source_session_key")),
                        now,
                    ),
                ).fetchone()
                triggered = self._conn.total_changes - changes_before > 1
        except sqlite3.IntegrityError:
            return None
        if triggered or row is None:
            return self.get_recall_attestation(attestation_id)
        return _recall_attestation_from_row(row)

    def complete_recall_attestation(
        self,
        attestation_id: str,
        *,
        credited: bool,
        closed: bool,
        closed_by_attestation: bool,
        anchor_ids: Iterable[str] | None = None,
        feedback_trace_id: str | None = None,
    ) -> RecallAttestation:
        """Record what a claimed attestation actually changed.

        The UPDATE's ``RETURNING`` row serves the ordinary case, and an empty
        match is the missing-row ``KeyError``. An AFTER trigger that changes
        further rows runs after that row is formed, so only that case keeps
        the readback for the final saved state.
        """

        with self.transaction():
            changes_before = self._conn.total_changes
            row = self._conn.execute(
                """
                UPDATE recall_attestations
                SET credited = ?, closed = ?, closed_by_attestation = ?,
                    anchor_ids = ?, feedback_trace_id = ?
                WHERE id = ?
                RETURNING *
                """,
                (
                    1 if credited else 0,
                    1 if closed else 0,
                    1 if closed_by_attestation else 0,
                    _json_dumps([str(anchor_id) for anchor_id in anchor_ids or []]),
                    feedback_trace_id,
                    attestation_id,
                ),
            ).fetchone()
            if row is None:
                raise KeyError(attestation_id)
            triggered = self._conn.total_changes - changes_before > 1
        if triggered:
            return self.get_recall_attestation(attestation_id)  # type: ignore[return-value]
        return _recall_attestation_from_row(row)

    def search_content(
        self,
        query: str,
        *,
        level: NodeLevel | None = None,
        scope: str | None = None,
        limit: int = 10,
    ) -> list[tuple[Node, float]]:
        """Search content and recorded task through the same lexical index."""

        if level is None and isinstance(limit, int) and 0 <= limit <= sys.maxsize:
            if limit == 0:
                return []
            fts_query = _fts_query(query)
            if not fts_query:
                return []
            with self.read_snapshot():
                winners = self._search_content_fast(fts_query, scope=scope, limit=limit)
                if winners is not None:
                    if not winners:
                        return []
                    by_rowid: dict[int, sqlite3.Row] = {}
                    for chunk in _node_read_batches(sorted(rowid for rowid, _, _ in winners)):
                        placeholders = ",".join("?" for _ in chunk)
                        for row in self._conn.execute(
                            f"SELECT rowid, * FROM nodes WHERE rowid IN ({placeholders})",
                            chunk,
                        ):
                            by_rowid[int(row["rowid"])] = row
                    return [
                        (_node_from_row(by_rowid[rowid]), score)
                        for rowid, _, score in winners
                        if rowid in by_rowid
                    ]
        rows = self._search_content_rows(query, projection="n.*", level=level, scope=scope, limit=limit)
        return [(_node_from_row(row), float(row["score"])) for row in rows]

    def search_content_ids(
        self,
        query: str,
        *,
        level: NodeLevel | None = None,
        scope: str | None = None,
        limit: int = 10,
        pending_encoder: str | None = None,
    ) -> list[tuple[str, float]]:
        """Discover lexical identities and ranks without materializing bodies."""

        if (
            level is not None
            or pending_encoder is not None
            or not isinstance(limit, int)
            or not 0 <= limit <= sys.maxsize
        ):
            return self._search_content_ids_sql(
                query, level=level, scope=scope, limit=limit, pending_encoder=pending_encoder,
            )
        if limit == 0:
            return []
        fts_query = _fts_query(query)
        if not fts_query:
            return []
        with self.read_snapshot():
            winners = self._search_content_fast(fts_query, scope=scope, limit=limit)
            if winners is None:
                return self._search_content_ids_sql(query, scope=scope, limit=limit)
        return [(node_id, score) for _, node_id, score in winners]

    def _search_content_ids_sql(
        self, query: str, *, scope: str | None, limit: int,
        level: NodeLevel | None = None, pending_encoder: str | None = None,
    ) -> list[tuple[str, float]]:
        rows = self._search_content_rows(
            query, projection="n.id", level=level, scope=scope, limit=limit,
            pending_encoder=pending_encoder,
        )
        return [(str(row["id"]), float(row["score"])) for row in rows]

    def iter_recall_content_ids(
        self, query: str, plan: ScopePlan, *, limit: int,
    ) -> Iterator[tuple[str, float]]:
        """Yield each lexical top-K in plan order from one snapshot."""

        if not self._conn.in_transaction:
            # Finish even deferred SQLite tie reads before yielding to the caller.
            yield from self.recall_content_ids_by_limit(query, plan, (limit,))[limit]
            return
        for _, rows in self._iter_recall_content_groups(query, plan, (limit,)):
            yield from rows

    def recall_content_ids_by_limit(
        self, query: str, plan: ScopePlan, limits: Sequence[int],
    ) -> dict[int, list[tuple[str, float]]]:
        """Read positive selector limits together in one snapshot."""
        by_limit: dict[int, list[tuple[str, float]]] = {limit: [] for limit in limits}
        with self.read_snapshot():
            for limit, rows in self._iter_recall_content_groups(query, plan, tuple(by_limit)):
                by_limit[limit].extend(rows)
        return by_limit

    def _iter_recall_content_groups(
        self, query: str, plan: ScopePlan, limits: tuple[int, ...],
    ) -> Iterator[tuple[int, list[tuple[str, float]]]]:
        limit = max(limits)
        named = plan.named_scopes
        scopes = plan.search_scopes if plan.restricted else (*named, None)
        winners: _ContentPrefixes = {}
        if isinstance(limit, int) and 0 < limit <= sys.maxsize:
            if not plan.restricted and named:
                match = _fts_query(query)
                if not match:
                    return
                meta = self._get_active_node_meta()
                has_named = (
                    any(meta.has_scope(scope) for scope in dict.fromkeys(named))
                    if meta is not None
                    else any(self._conn.execute(
                        "SELECT 1 FROM nodes WHERE scope = ? AND decayed = 0 LIMIT 1", (scope,),
                    ).fetchone() for scope in dict.fromkeys(named))
                )
                if has_named:
                    try:
                        winners = self._partitioned_content_winners(
                            match, named, limit, include_unnamed=True, active_meta=meta,
                        )
                    except TypeError:
                        # SQLite can order mixed storage classes in legacy rows.
                        pass
                    except sqlite3.OperationalError as exc:
                        # An unselected text column can fail Python UTF-8 decoding.
                        # Propagate errors from the SQLite engine itself.
                        if not str(exc).startswith("Could not decode to UTF-8 column "):
                            raise
                else:
                    scopes = (None,)
            elif plan.restricted:
                unique_scopes = tuple(dict.fromkeys(s for s in scopes if s is not None))
                if len(unique_scopes) >= 2:
                    match = _fts_query(query)
                    meta = self._get_active_node_meta() if match else None
                    active_scopes = tuple(
                        scope for scope in unique_scopes
                        if (
                            meta.has_scope(scope)
                            if meta is not None
                            else self._conn.execute(
                                "SELECT 1 FROM nodes WHERE scope = ? AND decayed = 0 LIMIT 1",
                                (scope,),
                            ).fetchone()
                        )
                    )
                    if (
                        match and len(active_scopes) >= 2
                        and len(active_scopes) + 1 <= self._variable_batch_size()
                    ):
                        try:
                            winners = self._partitioned_content_winners(
                                match, active_scopes, limit, include_unnamed=False, active_meta=meta,
                            )
                        except TypeError:
                            # SQLite can order mixed storage classes in legacy rows.
                            pass
                        except sqlite3.OperationalError as exc:
                            if not str(exc).startswith("Could not decode to UTF-8 column "):
                                raise
                        else:
                            for scope in unique_scopes:
                                if scope not in active_scopes:
                                    winners[scope] = limit, []
        for scope in scopes:
            if scope in winners:
                safe_limit, rows = winners[scope]
                for size in limits:
                    if size > safe_limit:
                        yield size, self._search_content_ids_sql(query, scope=scope, limit=size)
                    else:
                        yield size, rows if size == limit else rows[:size]
                continue

            rows = self.search_content_ids(query, scope=scope, limit=limit)
            for size in limits:
                if size == limit:
                    yield size, rows
                elif any(left[1] == right[1] for left, right in pairwise(rows[:size + 1])):
                    # Include the first excluded row. Without the heap's full
                    # ordering keys, let SQLite resolve every equal BM25 score.
                    yield size, self.search_content_ids(query, scope=scope, limit=size)
                else:
                    yield size, rows[:size]

    def _content_heaps(
        self,
        match: str,
        scopes: tuple[str, ...],
        limit: int,
        *,
        include_unnamed: bool,
        active_meta: _ActiveNodeMeta | None,
    ) -> dict[str | None, list[_ContentHit]]:
        # Keep one extra contender to detect ties across the cutoff.
        cap = limit + 1
        groups: dict[str | None, list[_ContentHit]] = {scope: [] for scope in scopes}
        if include_unnamed:
            groups[None] = []
        unnamed = groups.get(None)
        params: tuple[Any, ...] = (match,)
        if active_meta is not None:
            self._conn.create_function(
                "_lm_fts_ok", 1, active_meta.rowid_predicate(None if include_unnamed else scopes),
            )
            sql = (
                "SELECT rowid, bm25(nodes_fts) FROM nodes_fts"
                " WHERE nodes_fts MATCH ? AND _lm_fts_ok(rowid)"
            )
        else:
            sql = """
                SELECT n.rowid, bm25(nodes_fts), n.id, n.scope, n.confidence, n.usefulness_score
                FROM nodes_fts CROSS JOIN nodes n ON n.rowid = nodes_fts.rowid
                WHERE nodes_fts MATCH ? AND n.decayed = 0
            """
            if not include_unnamed:
                sql += " AND n.scope IN (" + ",".join("?" for _ in scopes) + ")"
                params = (match, *scopes)

        by_rowid = active_meta.by_rowid if active_meta is not None else None
        cutoff = float("inf")
        with closing(self._conn.cursor()) as cursor:
            cursor.row_factory = None
            cursor.arraysize = 64
            cursor.execute(sql, params)
            while batch := cursor.fetchmany():
                try:
                    for row in batch:
                        score = row[1]
                        if score > cutoff:
                            continue
                        rowid = row[0]
                        node_id, scope, confidence, usefulness = (
                            by_rowid[rowid] if by_rowid is not None else row[2:]
                        )
                        group = groups.get(scope, unnamed)
                        if group is None:
                            continue
                        if len(group) == cap:
                            if score > -group[0][0]:
                                continue
                            heappushpop(group, (-score, confidence, usefulness, node_id, rowid))
                        else:
                            heappush(group, (-score, confidence, usefulness, node_id, rowid))
                except TypeError:
                    # Mixed legacy keys need SQLite ordering. Finish the scan
                    # first so an engine failure still takes precedence.
                    for _ in cursor:
                        pass
                    raise
                if len(batch) < cursor.arraysize:
                    break
                # Heap cutoffs can only tighten, so a batch-old bound is safe.
                if all(len(group) == cap for group in groups.values()):
                    cutoff = max(-group[0][0] for group in groups.values())
        return groups

    def _partitioned_content_winners(
        self,
        match: str,
        scopes: tuple[str, ...],
        limit: int,
        *,
        include_unnamed: bool,
        active_meta: _ActiveNodeMeta | None = None,
    ) -> _ContentPrefixes:
        groups = self._content_heaps(
            match, scopes, limit, include_unnamed=include_unnamed, active_meta=active_meta,
        )
        if include_unnamed:
            # Every whole-store winner is also a winner in its partition.
            groups[None] = nlargest(limit + 1, chain.from_iterable(groups.values()))
        winners: _ContentPrefixes = {}
        for scope, group in groups.items():
            safe_limit = _sort_content_prefix(group, limit)
            winners[scope] = safe_limit, [
                (str(node_id), -score) for score, _, _, node_id, _ in group[:safe_limit]
            ]
        return winners

    def _search_content_fast(
        self,
        fts_query: str,
        *,
        scope: str | None,
        limit: int,
    ) -> list[tuple[int, str, float]] | None:
        meta = self._get_active_node_meta()
        if meta is None:
            return None
        if scope is not None and not meta.has_scope(scope):
            return []
        try:
            groups = self._content_heaps(
                fts_query, () if scope is None else (scope,), limit,
                include_unnamed=scope is None, active_meta=meta,
            )
            group = groups[scope]
            if _sort_content_prefix(group, limit) < limit:
                return None
        except TypeError:
            return None
        return [(rowid, str(node_id), -neg_score) for neg_score, _, _, node_id, rowid in group[:limit]]

    def _search_content_rows(
        self,
        query: str,
        *,
        projection: Literal["n.*", "n.id"],
        level: NodeLevel | None,
        scope: str | None,
        limit: int,
        pending_encoder: str | None = None,
    ) -> list[sqlite3.Row]:
        fts_query = _fts_query(query)
        if not fts_query:
            return []
        if level is not None:
            self._validate_level(level)

        clauses = ["nodes_fts MATCH ?", "n.decayed = 0"]
        params: list[Any] = [fts_query]
        if level is not None:
            clauses.append("n.level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("n.scope = ?")
            params.append(scope)
        if pending_encoder is not None:
            clauses.append(f"""EXISTS (
                SELECT 1 FROM {CHUNK_EMBEDDING_TABLE} c
                WHERE c.node_id = n.id AND c.content_fingerprint = n.content_fingerprint
                  AND c.encoder_id IS NOT ?
            )""")
            params.append(pending_encoder)
        limit_sql = "?"
        if scope is not None:
            # LIMIT 0 bypasses the FTS cursor. The active scope index answers
            # EXISTS in this same snapshot, including for nodes without chunks.
            limit_sql = "CASE WHEN EXISTS (SELECT 1 FROM nodes WHERE scope = ? AND decayed = 0) THEN ? ELSE 0 END"
            params.append(scope)
        params.append(int(limit))
        return self._conn.execute(
            f"""
            SELECT {projection}, bm25(nodes_fts) AS score
            FROM nodes_fts
            JOIN nodes n ON n.rowid = nodes_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY score ASC, n.confidence DESC, n.usefulness_score DESC
            LIMIT {limit_sql}
            """,
            params,
        ).fetchall()

    def term_document_frequencies(self, terms: Sequence[str]) -> dict[str, int]:
        """Document frequency per term, read from the ``nodes_fts_vocab`` index.

        Returns ``{term: number of indexed documents whose content contains
        the term}``, keyed by the terms exactly as given (duplicate inputs
        collapse into one key). A term the index has never seen maps to 0.

        Normalization contract: every input term is folded by the *same*
        ``unicode61`` tokenizer that indexes ``nodes_fts`` — Unicode case
        folding plus diacritic removal on Latin script characters — via the
        scratch TEMP tables in ``_FTS_TERM_TOKENIZER_SQL``, so any casing or
        accenting of a word matches the index by construction ("Café", "CAFE"
        and "cafe" all count the same documents) and callers extracting
        candidate terms from raw text get identical folding without
        reimplementing it. An input that folds to anything other than exactly
        one token — an empty or punctuation-only string, a multi-word phrase,
        a separator-joined compound like ``recall_map`` — maps to 0; split
        such inputs into single words before calling.

        Counts use only the content column, so recorded task terms cannot
        change content-derived labels. They include soft-deleted
        (``decayed = 1``) nodes: soft deletion touches no FTS-synced column,
        so the row stays indexed. Cost per call: one TEMP-table round trip for
        the fold plus one batched SELECT per parameter-bounded token slice over
        ``nodes_fts_vocab`` (the fts5vocab equality plan); no corpus scan.
        """

        result: dict[str, int] = {str(term): 0 for term in terms}
        if not result:
            return result
        folded = self._fold_fts_terms(list(result))
        tokens = list(dict.fromkeys(token for token in folded.values() if token is not None))
        if not tokens:
            return result
        token_frequency: dict[str, int] = {}
        batch_size = self._variable_batch_size()
        for offset in range(0, len(tokens), batch_size):
            batch = tokens[offset : offset + batch_size]
            placeholders = ",".join("?" for _ in batch)
            for row in self._conn.execute(
                f"SELECT term, doc FROM nodes_fts_vocab WHERE col = 'content' AND term IN ({placeholders})",
                batch,
            ):
                token_frequency[str(row["term"])] = int(row["doc"])
        for term, token in folded.items():
            if token is not None:
                result[term] = token_frequency.get(token, 0)
        return result

    def fts_document_count(self) -> int:
        """Total number of documents in the ``nodes_fts`` index (c-TF-IDF ``N``).

        Counted from the ``nodes_fts_docsize`` shadow table — one small row
        per indexed document, maintained by FTS5 because ``nodes_fts`` keeps
        the default ``columnsize=1`` — so this reads a handful of pages where
        ``COUNT(*)`` over ``nodes_fts`` itself would walk every content-bearing
        row. Includes soft-deleted (decayed) nodes, matching the corpus
        :meth:`term_document_frequencies` counts over.
        """

        row = self._conn.execute("SELECT COUNT(*) FROM nodes_fts_docsize").fetchone()
        return int(row[0])

    def _fold_fts_terms(self, terms: Sequence[str]) -> dict[str, str | None]:
        """Fold each unique term to its single ``unicode61`` token, else None.

        None marks a term the DF contract sends to 0: it folded to zero
        tokens or to several. ``terms`` must be unique (the callers pass dict
        keys); rowids attribute each token instance back to its input.
        """

        # A caller's rollback can undo TEMP creation on this same connection.
        for statement in _FTS_TERM_TOKENIZER_SQL:
            self._conn.execute(statement)
        with self.transaction():
            self._conn.execute("DELETE FROM temp.fts_term_tokenizer")
            self._conn.executemany(
                "INSERT INTO temp.fts_term_tokenizer(rowid, term) VALUES (?, ?)",
                list(enumerate(terms)),
            )
            instances: dict[int, list[str]] = {}
            for row in self._conn.execute(
                "SELECT doc, term FROM temp.fts_term_tokenizer_instances"
            ):
                instances.setdefault(int(row["doc"]), []).append(str(row["term"]))
        folded: dict[str, str | None] = {}
        for index, term in enumerate(terms):
            tokens = instances.get(index, [])
            folded[term] = tokens[0] if len(tokens) == 1 else None
        return folded

    def iter_embedding_rows(
        self,
        *,
        scope: str | None = None,
        level: NodeLevel | None = None,
        include_decayed: bool = False,
    ) -> Iterator[tuple[str, str]]:
        """Yield ``(node_id, embedding_json)`` for embedded nodes only.

        Reads just the two columns required for vector similarity scans, which
        skips parsing of the much larger ``context``/``provenance`` JSON columns
        and avoids constructing full Node dataclass instances. Use this for
        bulk cosine scans and fall back to ``get_node`` for the top matches.

        Superseded by :meth:`iter_chunk_embedding_rows`. Kept working for as
        long as ``nodes.embedding`` exists; once an operator drops the column
        this yields nothing rather than raising, so a reader still on the legacy
        path degrades to an empty vector channel instead of a crash.
        """

        if not self._node_embedding_column_present():
            return

        clauses: list[str] = ["embedding IS NOT NULL"]
        params: list[Any] = []
        if level is not None:
            self._validate_level(level)
            clauses.append("level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if not include_decayed:
            clauses.append("decayed = 0")
        sql = f"SELECT id, embedding FROM nodes WHERE {' AND '.join(clauses)}"
        cur = self._conn.execute(sql, params)
        for row in cur:
            yield str(row["id"]), str(row["embedding"])

    # ------------------------------------------------------------------
    # Chunk embeddings (schema v6)
    # ------------------------------------------------------------------

    def set_chunk_embedder(self, embedder: ChunkEmbedder | None) -> None:
        """Install the batch encoder used to embed chunk texts on the write path.

        A caller that already holds a loaded model should hand it over rather
        than let the store build a second one: the model is the expensive part,
        and two copies double both load time and resident memory. Passing
        ``None`` restores the lazy default.
        """

        with self._chunk_embedder_lock:
            self._chunk_embedder = (
                embedder if embedder is not None else LocalEmbeddingModel(
                    model_name=self.config.embedding_model,
                ).embed_batch
            )

    def _resolve_chunk_embedder(self) -> ChunkEmbedder:
        with self._chunk_embedder_lock:
            return self._chunk_embedder

    def iter_chunk_embedding_rows(
        self,
        *,
        scope: str | None = None,
        level: NodeLevel | None = None,
        include_decayed: bool = False,
        include_identity: bool = False,
        include_encoder: bool = False,
        known_only: bool = False,
        current_source_version: bool = False,
    ) -> Iterator[
        tuple[str, int, memoryview] | tuple[str, int, memoryview, str | None]
        | tuple[str, int, memoryview, str, str | None] | tuple[str, int, memoryview, str, str | None, str]
    ]:
        """Yield ``(node_id, chunk_index, embedding)`` for live chunks.

        The v6 analogue of :meth:`iter_embedding_rows` and the read contract the
        vector channel consumes. Each third element is a ``memoryview`` over a
        float32 little-endian BLOB, ready for
        ``np.frombuffer(view, dtype=CHUNK_EMBEDDING_DTYPE)``; its length in
        values is the row's recorded ``dimensions``, which
        :meth:`chunk_embedding_dimensions` reports for the same filters.

        Rows arrive grouped by node and ordered by ``(node_id ASC, chunk_index ASC)``,
        so a consumer can max-pool a node's chunks in one pass without sorting.
        Scoped live scans drive off ``idx_nodes_active_scope_source(scope, id, ...)``
        (or ``idx_nodes_active_level_source(level, scope, id, ...)``) in ``n.id ASC``
        order and probe ``UNIQUE(node_id, chunk_index)`` per node, streaming without
        a temp B-tree while guaranteeing per-node ``chunk_index`` order. Liveness
        still comes from the join to ``nodes``: soft deletion drops derived
        embeddings atomically, and filtering ``n.decayed = 0`` remains
        defense-in-depth for direct SQL updates or unpurged historical rows.

        ``include_identity`` appends the immutable chunk row id. A max-pool
        winner can then resolve its source address even if the node's chunks
        are replaced concurrently; an ordinal alone cannot identify a generation.

        ``include_encoder`` appends the producer's space. Historical rows and
        unmigrated snapshots return None for that field. With ``known_only``,
        SQLite excludes those payloads before they reach the caller.
        With ``current_source_version``, require a matching nonempty source
        fingerprint and append it for validation against the admitted body.

        Yields nothing on a pre-v6 database rather than raising, so a snapshot
        opened without migrations degrades instead of crashing.
        """

        if not self._chunk_table_present():
            return

        stream_by_node_id = (not include_decayed) and (scope is not None)
        clauses = ["n.decayed = 0"] if not include_decayed else []
        if current_source_version:
            # Unary + keeps SQLite probing UNIQUE(node_id, chunk_index) in chunk_index
            # order instead of idx_chunk_source_space, avoiding a temp B-tree sort over
            # float32 embedding blobs on scoped scans.
            fp_match = (
                "+c.content_fingerprint = n.content_fingerprint"
                if stream_by_node_id
                else "c.content_fingerprint = n.content_fingerprint"
            )
            clauses.extend(["n.content_fingerprint != ''", fp_match])
        params: list[Any] = []
        if level is not None:
            self._validate_level(level)
            clauses.append("n.level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("n.scope = ?")
            params.append(scope)
        # A bare tuple cursor: at 45k rows the per-row sqlite3.Row wrapper is a
        # measurable share of the scan, and nothing here needs lookup by name.
        cursor = self._conn.cursor()
        cursor.row_factory = None
        encoder_column = ""
        if include_encoder or known_only:
            has_encoder = "encoder_id" in self._chunk_columns()
            if known_only:
                if not has_encoder:
                    return
                clauses.append("c.encoder_id IS NOT NULL")
            if include_encoder:
                encoder_column = ", c.encoder_id" if has_encoder else ", NULL"
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_by = (
            "ORDER BY n.id ASC"
            if stream_by_node_id
            else "ORDER BY c.node_id ASC, c.chunk_index ASC"
        )
        cursor.execute(
            f"""
            SELECT c.node_id, c.chunk_index, c.embedding{', c.id' if include_identity else ''}{encoder_column}
                   {', c.content_fingerprint' if current_source_version else ''}
            FROM {CHUNK_EMBEDDING_TABLE} c
            JOIN nodes n ON n.id = c.node_id
            {where}
            {order_by}
            """,
            params,
        )
        if not stream_by_node_id:
            while True:
                batch = cursor.fetchmany(1024)
                if not batch:
                    return
                for row in batch:
                    item = (str(row[0]), int(row[1]), memoryview(row[2]))
                    yield (*item, *row[3:])
            return

        pending_node: str | None = None
        pending_rows: list[tuple[Any, ...]] = []
        prev_chunk_idx = -1
        sorted_within_node = True
        while True:
            batch = cursor.fetchmany(1024)
            if not batch:
                break
            for row in batch:
                node_id = str(row[0])
                chunk_index = int(row[1])
                item = (node_id, chunk_index, memoryview(row[2]), *row[3:])
                if node_id != pending_node:
                    if pending_rows:
                        if not sorted_within_node:
                            pending_rows.sort(key=lambda r: r[1])
                        yield from pending_rows
                        pending_rows.clear()
                    pending_node = node_id
                    prev_chunk_idx = chunk_index
                    sorted_within_node = True
                    pending_rows.append(item)
                else:
                    if chunk_index < prev_chunk_idx:
                        sorted_within_node = False
                    prev_chunk_idx = chunk_index
                    pending_rows.append(item)
        if pending_rows:
            if not sorted_within_node:
                pending_rows.sort(key=lambda r: r[1])
            yield from pending_rows

    def get_chunk_passages(self, chunk_ids: Sequence[str]) -> dict[str, SourcePassage]:
        """Resolve selected row identities without reading vectors or node text.

        Legacy chunks have no character coordinates. Never guess them from
        token offsets: the tokenizer used to write those rows is unknown.
        """
        if not chunk_ids or not self._chunk_table_present():
            return {}
        if not {"char_start", "char_end"} <= self._chunk_columns():
            return {}
        passages = {}
        for batch in _node_read_batches(chunk_ids):
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""SELECT c.id, c.content_fingerprint, c.char_start, c.char_end
                FROM {CHUNK_EMBEDDING_TABLE} c JOIN nodes n ON n.id = c.node_id
                WHERE c.id IN ({placeholders}) AND n.decayed = 0
                  AND c.content_fingerprint = n.content_fingerprint
                  AND c.char_start >= 0 AND c.char_end > c.char_start""",
                batch,
            )
            for row in rows:
                passages[str(row[0])] = SourcePassage(str(row[1]), int(row[2]), int(row[3]))
        return passages

    def pending_chunk_revision(self) -> int | None:
        """All-scope identity of repair inputs, if this format tracks them."""
        row = self._conn.execute(
            "SELECT pending.value FROM metadata pending JOIN metadata format "
            "ON format.key = ? AND format.value IN ('4', '5', ?) "
            "WHERE pending.key = 'pending_chunk_revision'",
            (_CHUNK_SCOPE_REVISION_FORMAT, _CHUNK_SCOPE_REVISION_VERSION),
        ).fetchone()
        return int(row[0]) if row is not None else None

    def pending_scope_revisions(self, scopes: Sequence[str]) -> tuple[int, ...] | None:
        """Pending identity of exactly these source scopes, from one snapshot.

        The current format keeps one monotonic counter per source scope. A scope
        with no stored counter has had no source mutation since the format was
        established (migration seeds every existing scope), so zero is a stable
        identity for it. Formats 4 and 5 kept only the all-scope counter, which
        is coarser but still certifies this scope set; unknown formats return
        ``None`` and force discovery.
        """
        names = tuple(dict.fromkeys(scopes))
        keys = [
            _CHUNK_SCOPE_REVISION_FORMAT, "pending_chunk_revision",
            *(_PENDING_SCOPE_REVISION_PREFIX + scope for scope in names),
        ]
        rows = self._conn.execute(
            f"SELECT key, value FROM metadata WHERE key IN ({','.join('?' for _ in keys)})",
            keys,
        ).fetchall()
        values = dict(rows)
        version = values.pop(_CHUNK_SCOPE_REVISION_FORMAT, None)
        if version == _CHUNK_SCOPE_REVISION_VERSION:
            return tuple(
                int(values.get(_PENDING_SCOPE_REVISION_PREFIX + scope, 0))
                for scope in names
            )
        all_scopes = values.get("pending_chunk_revision")
        if version in _LEGACY_CHUNK_SCOPE_REVISION_VERSIONS and all_scopes is not None:
            return (int(all_scopes),) * len(names)
        return None

    def recall_map_revision(self) -> int | None:
        """Committed identity for map templates and filtered-key FIFO ordering.

        Both clocks only advance. Read their sum from one snapshot. Format 4
        stores only the per-scope clocks, including retained empty scopes;
        formats 5 and 6 keep the explicit map clock.
        Open transactions cannot publish an identity that rollback might reuse.
        """
        if self._conn.in_transaction or not self._anchor_tables_present():
            return None
        row = self._conn.execute(
            "SELECT anchor.value, CASE "
            "WHEN format.value = '4' THEN (SELECT COALESCE(SUM(1 + value), 0) "
            "FROM metadata WHERE key >= ? AND key < ?) "
            "WHEN format.value IN ('5', ?) THEN (SELECT value FROM metadata "
            "WHERE key = 'map_chunk_revision') END "
            "FROM metadata anchor JOIN metadata format ON format.key = ? "
            "WHERE anchor.key = 'query_anchor_revision'",
            (_CHUNK_SCOPE_REVISION_PREFIX, "chunk_scope_revision;",
             _CHUNK_SCOPE_REVISION_VERSION, _CHUNK_SCOPE_REVISION_FORMAT),
        ).fetchone()
        if row is None or row[1] is None:
            return None
        return int(row[0]) + int(row[1])

    def chunk_corpus_revisions(
        self, scopes: Sequence[str] | None = None,
    ) -> dict[str, int] | None:
        """Transactional revisions for the requested scopes, or every scope.

        Only stored scope identities appear, including those at revision zero.
        Membership and vector changes advance only the affected scopes. Retained
        empty-scope revisions prevent delete/reinsert aliasing. Snapshots without this
        format return None, requiring uncached reads. This is one SQL snapshot,
        not a transaction around the caller's subsequent reads.
        """

        if scopes is None:
            rows = self._conn.execute(
                "SELECT key, value FROM metadata WHERE key = ? "
                "OR (key >= ? AND key < ?)",
                (_CHUNK_SCOPE_REVISION_FORMAT, _CHUNK_SCOPE_REVISION_PREFIX,
                 "chunk_scope_revision;"),
            ).fetchall()
        else:
            keys = [_CHUNK_SCOPE_REVISION_FORMAT,
                    *(_CHUNK_SCOPE_REVISION_PREFIX + scope for scope in scopes)]
            rows = self._conn.execute(
                f"SELECT key, value FROM metadata WHERE key IN ({','.join('?' for _ in keys)})",
                keys,
            ).fetchall()
        values = dict(rows)
        if values.pop(_CHUNK_SCOPE_REVISION_FORMAT, None) not in (
            "4", "5", _CHUNK_SCOPE_REVISION_VERSION,
        ):
            return None
        return {key[len(_CHUNK_SCOPE_REVISION_PREFIX):]: int(value)
                for key, value in values.items()}

    def chunk_embedding_dimensions(
        self,
        *,
        scope: str | None = None,
        level: NodeLevel | None = None,
        include_decayed: bool = False,
    ) -> tuple[int, ...]:
        """Distinct recorded dimensions over the same rows the scan would yield.

        The authority on vector width: a BLOB's byte length cannot distinguish a
        short vector from a truncated write, so consumers reshape by this and
        treat a result other than a single value as a corpus that must be
        grouped (or re-embedded) before it can become one matrix.
        """

        if not self._chunk_table_present():
            return ()

        clauses = ["n.decayed = 0"] if not include_decayed else []
        params: list[Any] = []
        if level is not None:
            self._validate_level(level)
            clauses.append("n.level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("n.scope = ?")
            params.append(scope)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT DISTINCT c.dimensions AS dimensions
            FROM {CHUNK_EMBEDDING_TABLE} c
            JOIN nodes n ON n.id = c.node_id
            {where}
            ORDER BY dimensions ASC
            """,
            params,
        ).fetchall()
        return tuple(int(row["dimensions"]) for row in rows)

    def list_node_chunks(self, node_id: str) -> list[NodeChunkEmbedding]:
        """Return one node's chunks decoded into vectors, in ordinal order."""

        if not self._chunk_table_present():
            return []
        rows = self._conn.execute(
            f"""
            SELECT * FROM {CHUNK_EMBEDDING_TABLE}
            WHERE node_id = ?
            ORDER BY chunk_index ASC
            """,
            (str(node_id),),
        ).fetchall()
        return [_chunk_embedding_from_row(row) for row in rows]

    def get_node_chunk_vectors(
        self, node_ids: Sequence[str],
    ) -> dict[str, list[list[float]]]:
        """Read only vectors for selected nodes, in each node's chunk order."""

        with self.iter_node_chunk_vectors(node_ids) as groups:
            return dict(groups)

    @contextmanager
    def iter_node_chunk_vectors(
        self, node_ids: Sequence[str], *, current_encoded_only: bool = False,
    ) -> Iterator[Iterator[tuple[str, list[list[float]]]]]:
        """Yield selected nodes' decoded chunks one node at a time.

        With current_encoded_only, yield EncodedVector rows from live, current
        sources with a recorded producer. Old snapshots can lack that column.
        Each node appears once, with all its chunks in ordinal order. Release
        each group before advancing to bound decoded storage by the largest
        selected node. Exiting the context closes any active batch cursor.
        """

        def groups() -> Iterator[tuple[str, list[list[float]]]]:
            if not node_ids or not self._chunk_table_present():
                return
            encoder_column = ""
            source_filter = ""
            if current_encoded_only:
                if "encoder_id" not in self._chunk_columns():
                    return
                encoder_column = ", encoder_id"
                source_filter = """AND c.encoder_id != '' AND EXISTS (
                    SELECT 1 FROM nodes n WHERE n.id = c.node_id AND n.decayed = 0
                      AND n.content_fingerprint = c.content_fingerprint)"""
            batch_size = self._variable_batch_size()
            for batch in _node_read_batches(map(str, node_ids), batch_size=batch_size):
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"""SELECT node_id, chunk_index, dimensions, embedding{encoder_column}
                    FROM {CHUNK_EMBEDDING_TABLE} c
                    WHERE node_id IN ({placeholders}) {source_filter}
                    ORDER BY node_id, chunk_index""",
                    batch,
                )
                try:
                    for node_id, node_rows in groupby(rows, key=lambda row: str(row["node_id"])):
                        chunks = []
                        for row in node_rows:
                            # Validate every selected row, including unused widths.
                            int(row["chunk_index"])
                            values = unpack_chunk_embedding(row["embedding"], int(row["dimensions"]))
                            chunks.append(EncodedVector(values, row["encoder_id"])
                                          if current_encoded_only else values)
                            del values
                        yield node_id, chunks
                        del chunks
                finally:
                    rows.close()

        with closing(groups()) as iterator:
            yield iterator

    def count_node_chunks(self, node_id: str | None = None) -> int:
        """Count chunk rows, for one node or for the whole database."""

        if not self._chunk_table_present():
            return 0
        if node_id is None:
            row = self._conn.execute(
                f"SELECT COUNT(*) AS count FROM {CHUNK_EMBEDDING_TABLE}"
            ).fetchone()
        else:
            row = self._conn.execute(
                f"SELECT COUNT(*) AS count FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id = ?",
                (str(node_id),),
            ).fetchone()
        return int(row["count"])

    def node_chunks_are_current(self, node_id: str, *, encoder_id: str | None = None) -> bool:
        """Whether all chunks match the source and the requested space, if given.

        False both for a node that was never chunked and for one whose content
        changed after chunking — the two cases a re-embed has to cover, which is
        why :meth:`list_unchunked_nodes` returns them together.
        """

        if not self._chunk_table_present():
            return False
        space = "AND c.encoder_id = ?" if encoder_id is not None else ""
        row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN n.content_fingerprint != ''
                            AND c.content_fingerprint = n.content_fingerprint {space}
                            THEN 1 ELSE 0 END) AS fresh
            FROM {CHUNK_EMBEDDING_TABLE} c
            JOIN nodes n ON n.id = c.node_id
            WHERE c.node_id = ?
            """,
            (encoder_id, str(node_id)) if space else (str(node_id),),
        ).fetchone()
        total = int(row["total"] or 0)
        return total > 0 and int(row["fresh"] or 0) == total

    def list_unchunked_nodes(
        self,
        *,
        scope: str | None = None,
        level: NodeLevel | None = None,
        limit: int = 200,
        after: tuple[str, str] | None = None,
    ) -> list[Node]:
        """Active nodes whose chunks are missing or stale, oldest work first.

        Full-node decoding is strict. Optional repair can select positions with
        :meth:`list_unchunked_node_positions` before hydrating individual sources.
        """

        return [_node_from_row(row) for row in self._unchunked_node_rows(
            scope=scope, level=level, limit=limit, after=after, positions_only=False,
        )]

    def unknown_chunk_batches(
        self, scope: str | None, dimension: int,
    ) -> Iterator[list[sqlite3.Row]]:
        """Stream same-width historical windows for repair selection in node order."""
        scope_clause = "AND n.scope = ?" if scope is not None else ""
        params = (dimension, dimension * CHUNK_EMBEDDING_ITEMSIZE)
        cursor = self._conn.execute(
            f"""
            SELECT n.id, c.embedding FROM nodes n
            JOIN {CHUNK_EMBEDDING_TABLE} c ON n.id = c.node_id
            WHERE c.encoder_id IS NULL AND c.dimensions = ? AND length(c.embedding) = ?
              AND n.decayed = 0 AND c.content_fingerprint = n.content_fingerprint
              {scope_clause}
            ORDER BY n.scope, n.id
            """,
            (*params, scope) if scope is not None else params,
        )
        try:
            while batch := cursor.fetchmany(512):
                yield batch
        finally:
            cursor.close()

    def list_unchunked_node_positions(
        self,
        *,
        scope: str | None = None,
        level: NodeLevel | None = None,
        limit: int = 200,
        encoder_id: str | None = None,
        after: tuple[str, str] | None = None,
    ) -> list[tuple[str, str]]:
        """Pending timestamp/id positions, without decoding source bodies."""

        return [(str(row["timestamp"]), str(row["id"]))
                for row in self._unchunked_node_rows(
                    scope=scope, level=level, limit=limit, after=after, positions_only=True,
                    encoder_id=encoder_id,
                )]

    def _unchunked_node_rows(
        self, *, scope: str | None, level: NodeLevel | None, limit: int,
        after: tuple[str, str] | None, positions_only: bool, encoder_id: str | None = None,
    ) -> list[sqlite3.Row]:
        """Select current pending sources with either full rows or positions.

        The v6 analogue of :meth:`list_unembedded_nodes`, and deliberately not
        the same question: a node whose content was edited still has a
        ``nodes.embedding`` and so is invisible to the legacy query, but its
        chunks were dropped as stale and it does need re-embedding.

        Whitespace-only content is excluded. The chunker yields no windows for
        text with no tokens, so such a node can never acquire a chunk row — and
        a backfill driven by "keep going until this list is empty" would spin on
        it forever. SQLite's one-argument ``TRIM`` strips spaces only, hence the
        explicit whitespace set.

        Materialize pending identities before reading content: completed nodes
        and their chunk vectors stay behind covering indexes. Whitespace and
        the limit are applied together only after that single-statement probe.
        With ``after``, start after that timestamp/id and wrap to the beginning;
        the position need not still identify a pending or existing node.
        """

        if not self._chunk_table_present():
            return []

        clauses = ["n.decayed = 0"]
        params: list[Any] = []
        if level is not None:
            self._validate_level(level)
            clauses.append("n.level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("n.scope = ?")
            params.append(scope)
        different_space = ""
        if encoder_id is not None:
            different_space = f"""OR EXISTS (
                SELECT 1 FROM {CHUNK_EMBEDDING_TABLE} c
                WHERE c.node_id = n.id AND c.content_fingerprint = n.content_fingerprint
                  AND c.encoder_id IS NOT ?
            )"""
            params.append(encoder_id)
        order = "n.timestamp ASC, n.id ASC"
        if after is not None:
            order = "(n.timestamp, n.id) <= (?, ?) ASC, " + order
            params.extend(after)
        params.append(int(limit))
        return self._conn.execute(
            f"""
            WITH pending AS MATERIALIZED (
                SELECT n.id FROM nodes n
                WHERE {' AND '.join(clauses)}
                  AND (n.content_fingerprint = '' OR NOT EXISTS (
                    SELECT 1 FROM {CHUNK_EMBEDDING_TABLE} c
                    WHERE c.node_id = n.id
                      AND c.content_fingerprint = n.content_fingerprint
                  ) {different_space})
            )
            SELECT {'n.timestamp, n.id' if positions_only else 'n.*'}
            FROM pending p JOIN nodes n ON n.id = p.id
            WHERE TRIM(n.content, {_SQL_WHITESPACE}) != ''
            ORDER BY {order}
            LIMIT ?
            """,
            params,
        ).fetchall()

    def delete_node_chunks(self, node_id: str) -> int:
        """Remove every chunk of one node. Returns the number of rows deleted."""

        if not self._chunk_table_present():
            return 0
        with self.transaction():
            cur = self._conn.execute(
                f"DELETE FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id = ?",
                (str(node_id),),
            )
        return int(cur.rowcount or 0)

    def purge_decayed_embeddings(self, *, limit: int = 500) -> dict[str, int]:
        """Delete bounded batches of derived embeddings for already-decayed nodes.

        Probes covering indexes before opening any write transaction so an
        empty corpus performs zero write I/O. Re-checks ``nodes.decayed = 1``
        inside the write transaction so a concurrent revival cannot lose its
        vectors, and relies on ``chunk_corpus_delete`` to leave live cache
        revisions unchanged.
        """

        batch_limit = int(limit)
        if batch_limit < 1:
            raise ValueError("limit must be positive")

        chunk_rowids: list[int] = []
        if self._chunk_table_present():
            chunk_rowids = [
                int(row[0])
                for row in self._conn.execute(
                    f"""
                    SELECT c.rowid
                    FROM {CHUNK_EMBEDDING_TABLE} c
                    JOIN nodes n ON n.id = c.node_id
                    WHERE n.decayed = 1
                    LIMIT ?
                    """,
                    (batch_limit,),
                ).fetchall()
            ]

        consolidation_ids: list[str] = []
        if self._consolidation_embedding_table_present():
            consolidation_ids = [
                str(row[0])
                for row in self._conn.execute(
                    f"""
                    SELECT e.node_id
                    FROM {CONSOLIDATION_EMBEDDING_TABLE} e
                    JOIN nodes n ON n.id = e.node_id
                    WHERE n.decayed = 1
                    LIMIT ?
                    """,
                    (batch_limit,),
                ).fetchall()
            ]

        if not chunk_rowids and not consolidation_ids:
            return {"chunks": 0, "consolidation": 0}

        deleted_chunks = 0
        deleted_consolidation = 0
        with self.transaction(immediate=True):
            for start in range(0, len(chunk_rowids), 500):
                batch = chunk_rowids[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"""
                    DELETE FROM {CHUNK_EMBEDDING_TABLE}
                    WHERE rowid IN ({placeholders})
                      AND EXISTS (
                          SELECT 1 FROM nodes n
                          WHERE n.id = {CHUNK_EMBEDDING_TABLE}.node_id
                            AND n.decayed = 1
                      )
                    """,
                    batch,
                )
                deleted_chunks += int(cur.rowcount or 0)
            for start in range(0, len(consolidation_ids), 500):
                batch = consolidation_ids[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"""
                    DELETE FROM {CONSOLIDATION_EMBEDDING_TABLE}
                    WHERE node_id IN ({placeholders})
                      AND EXISTS (
                          SELECT 1 FROM nodes n
                          WHERE n.id = {CONSOLIDATION_EMBEDDING_TABLE}.node_id
                            AND n.decayed = 1
                      )
                    """,
                    batch,
                )
                deleted_consolidation += int(cur.rowcount or 0)
        return {"chunks": deleted_chunks, "consolidation": deleted_consolidation}

    def has_decayed_connections(self) -> bool:
        """Fast read-only probe for dead connections (decayed endpoints or retired implicit feedback)."""

        pred = _dead_connection_sql("c")
        for col in ("source_id", "target_id"):
            row = self._conn.execute(
                f"""
                SELECT 1
                FROM nodes n
                CROSS JOIN connections c ON c.{col} = n.id
                WHERE n.decayed = 1 AND {pred}
                LIMIT 1
                """
            ).fetchone()
            if row is not None:
                return True
        nonsem = _nonsemantic_implicit_feedback_connection_sql("c")
        row = self._conn.execute(
            f"SELECT 1 FROM connections c WHERE {nonsem} LIMIT 1"
        ).fetchone()
        return row is not None

    def count_decayed_connections(self) -> int:
        """Count dead non-correction connections (decayed endpoints or retired implicit feedback)."""

        pred = _dead_connection_sql("c")
        nonsem = _nonsemantic_implicit_feedback_connection_sql("c")
        row = self._conn.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT c.id FROM nodes n
                CROSS JOIN connections c ON c.source_id = n.id
                WHERE n.decayed = 1 AND {pred}
                UNION
                SELECT c.id FROM nodes n
                CROSS JOIN connections c ON c.target_id = n.id
                WHERE n.decayed = 1 AND {pred}
                UNION
                SELECT c.id FROM connections c
                WHERE {nonsem}
            )
            """
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def purge_decayed_connections(
        self, *, limit: int = DEFAULT_DECAYED_CONNECTION_PURGE_BATCH,
    ) -> int:
        """Delete a bounded batch of dead connections (decayed endpoints or retired implicit feedback).

        Probes read-only before opening any write transaction so a clean store
        performs zero write I/O. Re-checks predicates inside ``BEGIN IMMEDIATE``
        so concurrent revivals, ``supersedes``, provenance edges, and malformed
        JSON rows are never lost.
        """

        batch_limit = int(limit)
        if batch_limit < 1:
            raise ValueError("limit must be positive")

        pred = _dead_connection_sql("c")
        nonsem = _nonsemantic_implicit_feedback_connection_sql("c")
        candidates: list[str] = []
        # Three disjoint scans: source-decayed edges, target-decayed edges whose
        # source is live, then pure non-semantic implicit_recall_feedback edges
        # between live endpoints, so a batch never shrinks from overlap.
        queries = (
            (
                f"""
                SELECT c.id
                FROM nodes n
                CROSS JOIN connections c ON c.source_id = n.id
                WHERE n.decayed = 1 AND {pred}
                LIMIT ?
                """,
                batch_limit,
            ),
            (
                f"""
                SELECT c.id
                FROM nodes n
                CROSS JOIN connections c ON c.target_id = n.id
                WHERE n.decayed = 1 AND {pred}
                  AND NOT EXISTS (
                      SELECT 1 FROM nodes s WHERE s.id = c.source_id AND s.decayed = 1
                  )
                LIMIT ?
                """,
                None,
            ),
            (
                f"""
                SELECT c.id
                FROM connections c
                WHERE {nonsem}
                  AND NOT EXISTS (
                      SELECT 1 FROM nodes s WHERE s.id = c.source_id AND s.decayed = 1
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM nodes t WHERE t.id = c.target_id AND t.decayed = 1
                  )
                LIMIT ?
                """,
                None,
            ),
        )
        for sql, fixed_limit in queries:
            remaining = batch_limit - len(candidates) if fixed_limit is None else fixed_limit
            if remaining <= 0:
                break
            rows = self._conn.execute(sql, (remaining,)).fetchall()
            candidates.extend(str(row[0]) for row in rows)

        if not candidates:
            return 0

        deleted = 0
        bare_pred = _dead_connection_sql()
        bare_nonsem = _nonsemantic_implicit_feedback_connection_sql()
        chunk_size = max(1, self._variable_batch_size())
        with self.transaction(immediate=True):
            for offset in range(0, len(candidates), chunk_size):
                batch = candidates[offset : offset + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"""
                    DELETE FROM connections
                    WHERE id IN ({placeholders})
                      AND (
                          (
                              {bare_pred}
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM nodes n
                                      WHERE n.id = connections.source_id AND n.decayed = 1
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM nodes n
                                      WHERE n.id = connections.target_id AND n.decayed = 1
                                  )
                              )
                          )
                          OR ({bare_nonsem})
                      )
                    """,
                    batch,
                )
                deleted += int(cur.rowcount or 0)
        return deleted

    def replace_node_chunks(
        self,
        node_id: str,
        chunks: Sequence[tuple[TextChunk, Sequence[float]]],
        *,
        content_fingerprint: str | None = None,
    ) -> int:
        """Make ``chunks`` the node's complete chunk set, atomically.

        Delete-then-insert inside one transaction rather than upsert-by-ordinal:
        a re-embed can produce fewer chunks than last time (an edit shortened the
        content, or a different tokenizer packs windows differently), and an
        upsert would leave the surplus tail behind. A node is never observable
        holding chunks from two different embeddings of its content.

        ``content_fingerprint`` defaults to the node's current
        ``nodes.content_fingerprint``, which is what makes a later edit
        detectable.
        """

        node_id = str(node_id)
        if not self._chunk_table_present():
            raise RuntimeError(
                f"{CHUNK_EMBEDDING_TABLE} is missing; open the database through "
                "MemoryStore so migrations run before writing chunks"
            )
        with self.transaction():
            return self._replace_node_chunks(node_id, chunks, content_fingerprint)

    def refresh_pending_chunks(
        self, selected: Node | str, embed: Callable[[str], Sequence[float]], *,
        plan: ScopePlan | None = None,
        encoder_id: str | None = None,
        embed_batch: ChunkEmbedder | None = None,
        guard: Callable[[], AbstractContextManager[Any]] = nullcontext,
        deferred_errors: list[str] | None = None,
    ) -> bool:
        """Prepare a pending index and apply it only to the same source and index.

        Recall supplies a discovered id and plan. A caller supplying a Node
        also requires that particular source and representative to be current.
        """
        node_id = selected.id if isinstance(selected, Node) else selected

        def identity(node: Node) -> tuple[Any, ...]:
            return (node.content, node.scope, node.level, node.decayed,
                    node.materializer, node.derivation_identity,
                    tuple(node.embedding or ()))

        def chunk_state() -> list[sqlite3.Row]:
            return self._conn.execute(
                f"""SELECT c.id, c.encoder_id,
                           n.content_fingerprint != '' AND
                           c.content_fingerprint = n.content_fingerprint AS fresh
                    FROM {CHUNK_EMBEDDING_TABLE} c JOIN nodes n ON n.id = c.node_id
                    WHERE c.node_id = ? ORDER BY c.id""",
                (node_id,),
            ).fetchall()

        current = None
        try:
            with guard(), self.read_snapshot():
                current = self.get_node(node_id)
                if current is None or current.decayed or (plan is not None and not plan.allows(current.scope)):
                    return False
                source = identity(current)
                if isinstance(selected, Node) and identity(selected) != source:
                    return False
                before = chunk_state()
                space_change = bool(before) and all(row["fresh"] for row in before)
                if space_change and (
                    encoder_id is None or all(row["encoder_id"] == encoder_id for row in before)
                ):
                    return False
                content = current.content
                representative = bool(
                    current.materializer in ("cluster", "cross-scope-promotion") and current.embedding
                )

            embedding = None if representative or space_change else copy_vector(embed(content))
            pairs = self._chunk_embeddings_for(
                content, embedding, require_complete=True,
                embed_batch=embed_batch if space_change else None,
            )
            if space_change and not all(
                isinstance(v, EncodedVector) and v.encoder_id == encoder_id for _, v in pairs
            ):
                return False
            if not pairs:
                raise ValueError("pending index requires a complete nonempty chunk set")
            with guard(), self.transaction(immediate=True):
                latest = self.get_node(node_id)
                if latest is None or identity(latest) != source or chunk_state() != before:
                    return False
                fingerprint = _content_fingerprint(content)
                self._conn.execute(
                    "UPDATE nodes SET content_fingerprint = ? WHERE id = ? AND content_fingerprint IS NOT ?",
                    (fingerprint, node_id, fingerprint),
                )
                self._replace_node_chunks(node_id, pairs, fingerprint)
                if embedding is not None and self._node_embedding_column_present():
                    self._conn.execute("UPDATE nodes SET embedding = ?, updated_at = ? WHERE id = ?",
                                       (_json_dumps(embedding), _utc_now(), node_id))
            return True
        except Exception as error:
            # Only malformed data is recoverable during the primary read.
            # Once hydrated, indexing failures are local to this source.
            if deferred_errors is None or (current is None and not isinstance(error, (TypeError, ValueError))):
                raise
            deferred_errors.append(type(error).__name__)
            return False

    def refresh_legacy_chunks(
        self, node_id: str, content: str, scored_chunk_id: str, *,
        max_chars: int, max_chunks: int,
        guard: Callable[[], AbstractContextManager[Any]] = nullcontext,
    ) -> bool:
        """Conditionally replace one selected legacy index, leaving its node alone.

        Bound both source tokenization and encoding before doing model work.
        Read and apply under the caller's store guard; tokenize and encode only
        immutable text outside it and the write transaction. Recheck the source,
        scope and immutable scored row under the writer lock, so a concurrent
        edit or replacement wins. Direct callers retain their own synchronization.
        """
        if len(content) > max_chars or max_chunks <= 0:
            return False
        fingerprint = _content_fingerprint(content)

        def legacy_scope() -> str | None:
            row = self._conn.execute(
                f"""SELECT n.scope FROM {CHUNK_EMBEDDING_TABLE} c
                JOIN nodes n ON n.id = c.node_id
                WHERE c.id = ? AND c.node_id = ? AND n.decayed = 0
                  AND n.content_fingerprint = ? AND c.content_fingerprint = ?
                  AND n.content = ? AND (c.char_start IS NULL OR c.char_end IS NULL)""",
                (scored_chunk_id, node_id, fingerprint, fingerprint, content),
            ).fetchone()
            return row["scope"] if row is not None else None

        with guard():
            if (not self._chunk_table_present()
                    or self._conn.execute("PRAGMA query_only").fetchone()[0]):
                return False
            scope = legacy_scope()
            if scope is None:
                return False
            # Inspect only enough row metadata to reject an oversized old index.
            rows = self._conn.execute(
                f"SELECT 1 FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id = ? LIMIT ?",
                (node_id, max_chunks + 1),
            ).fetchall()
            if len(rows) > max_chunks:
                return False
        pairs = self._chunk_embeddings_for(content, None, max_chunks=max_chunks)
        if not pairs:
            return False
        with guard(), self.transaction(immediate=True):
            if legacy_scope() != scope:
                return False
            self._replace_node_chunks(node_id, pairs, fingerprint)
        return True

    def _replace_node_chunks(
        self,
        node_id: str,
        chunks: Sequence[tuple[TextChunk, Sequence[float]]],
        fingerprint: str | None,
    ) -> int:
        """Transaction body of :meth:`replace_node_chunks` (caller holds the txn)."""

        self._conn.execute(
            f"DELETE FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id = ?",
            (node_id,),
        )
        # The delete holds the writer lock while we resolve the fingerprint
        # and validate character spans against the same source row.
        columns = "content, content_fingerprint" if chunks else "1"
        source = self._conn.execute(
            f"SELECT {columns} FROM nodes WHERE id = ?", (node_id,),
        ).fetchone()
        if source is None:
            raise KeyError(node_id)
        if not chunks:
            return 0
        fingerprint = str(fingerprint or source["content_fingerprint"] or "")
        now = _utc_now()
        payload = []
        for expected_index, (chunk, vector) in enumerate(chunks):
            values = list(vector)
            if not values:
                raise ValueError(f"chunk {expected_index} of {node_id} has an empty vector")
            if chunk.chunk_index != expected_index:
                raise ValueError(
                    f"chunk ordinals must be dense and ordered from 0; got "
                    f"{chunk.chunk_index} at position {expected_index} of {node_id}"
                )
            addressed = (
                source["content_fingerprint"] == fingerprint
                and 0 <= chunk.char_start < chunk.char_end <= len(source["content"])
                and source["content"][chunk.char_start:chunk.char_end] == chunk.text
            )
            payload.append(
                (
                    new_ulid(),
                    node_id,
                    expected_index,
                    len(values),
                    pack_chunk_embedding(values),
                    vector.encoder_id if isinstance(vector, EncodedVector) else None,
                    int(chunk.token_start),
                    int(chunk.token_end),
                    fingerprint,
                    now,
                    now,
                    chunk.char_start if addressed else None,
                    chunk.char_end if addressed else None,
                )
            )
        self._conn.executemany(
            f"""
            INSERT INTO {CHUNK_EMBEDDING_TABLE} (
                id, node_id, chunk_index, dimensions, embedding, encoder_id,
                token_start, token_end, content_fingerprint, created_at, updated_at,
                char_start, char_end
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        return len(payload)

    def _chunk_embeddings_for(
        self,
        content: str,
        node_embedding: Sequence[float] | None,
        *,
        max_chunks: int | None = None,
        require_complete: bool = False,
        embed_batch: ChunkEmbedder | None = None,
    ) -> list[tuple[TextChunk, Sequence[float]]]:
        """Split ``content`` into windows and pair each with its vector.

        The single-window case reuses ``node_embedding`` instead of encoding
        again: when the whole content fits one window the chunk text *is* the
        content, so the vector the caller already computed is the chunk's
        vector, and re-encoding would only spend the model's time to reproduce
        it. That case covers the short nodes, which are the majority of writes.

        Multi-window content is where the whole-node vector is wrong — it only
        ever saw the first window — so every chunk is encoded on its own.
        """

        chunks = chunk_text(content)
        if not chunks or (max_chunks is not None and len(chunks) > max_chunks):
            return []
        if len(chunks) == 1 and node_embedding:
            return [(chunks[0], copy_vector(node_embedding))]
        # Preparation uses only immutable text and encoder-owned state. Keep
        # injected encoders and their replacement serialized too; never consult
        # SQLite, session state or the current knowledge projection here.
        with self._chunk_embedder_lock:
            vectors = [
                copy_vector(vector) for vector in
                (embed_batch or self._resolve_chunk_embedder())([chunk.text for chunk in chunks])
            ]
        if len(vectors) != len(chunks):
            raise ValueError(
                f"chunk embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
            )
        if (max_chunks is not None or require_complete) and any(not vector for vector in vectors):
            raise ValueError("complete chunk indexing requires every chunk vector")
        return [
            (chunk, vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
            if vector
        ]

    def _write_node_chunks(
        self,
        node_id: str,
        content: str,
        fingerprint: str,
        node_embedding: Sequence[float] | None,
    ) -> int:
        """Re-chunk one node inside the caller's transaction."""

        pairs = self._chunk_embeddings_for(content, node_embedding)
        return self._replace_node_chunks(node_id, pairs, fingerprint)

    def drop_node_embedding_column(self) -> bool:
        """Drop the legacy ``nodes.embedding`` JSON column. Operator command only.

        Deliberately not part of schema init and not part of any backfill: the
        production MCP server runs code that still reads ``nodes.embedding``, and
        it must keep serving reads for the whole time chunks are being written.
        Additive first, drop later, and only when an operator says so — a drop
        wired into ``_initialize_schema`` would fire the moment a new build
        opened the database, under a server that cannot survive it.

        Returns True if the column was dropped, False if it was already gone
        (idempotent). Reclaiming the freed pages needs a separate ``VACUUM``,
        which is left to the operator because it rewrites the whole file.
        """

        if not self._node_embedding_column_present(refresh=True):
            return False
        with self.transaction():
            self._conn.execute("DROP INDEX IF EXISTS idx_nodes_embedded_active_scope")
            self._conn.execute("ALTER TABLE nodes DROP COLUMN embedding")
        self._invalidate_schema_shape_cache()
        return True

    def list_unembedded_nodes(
        self,
        *,
        scope: str | None = None,
        level: NodeLevel | None = None,
        limit: int = 200,
    ) -> list[Node]:
        """Return active nodes with no stored embedding (for lazy backfill).

        Empty once ``nodes.embedding`` is dropped: with no column there is no
        such thing as an unembedded node, and the lazy-backfill loop that drains
        this must terminate rather than raise. The chunk-era question is
        :meth:`list_unchunked_nodes`.
        """

        if not self._node_embedding_column_present():
            return []

        clauses: list[str] = ["embedding IS NULL", "decayed = 0"]
        params: list[Any] = []
        if level is not None:
            self._validate_level(level)
            clauses.append("level = ?")
            params.append(level)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        params.append(int(limit))
        rows = self._conn.execute(
            f"SELECT * FROM nodes WHERE {' AND '.join(clauses)}"
            " ORDER BY timestamp DESC, id DESC LIMIT ?",
            params,
        ).fetchall()
        return [_node_from_row(row) for row in rows]

    def promotion_candidate_page(
        self, *, limit: int, after: tuple[str, str] = ("", ""),
        through_rowid: int | None = None,
    ) -> tuple[list[Node], int]:
        """Page existing project representatives in a finite operation window.

        The first read pins the insertion boundary; subsequent pages advance by
        scope/id through the active level/source index. New rows belong to a
        later pass. No embeddings are prepared or repaired by this read.
        """
        if through_rowid is None:
            through_rowid = int(self._conn.execute(
                "SELECT COALESCE(MAX(rowid), 0) FROM nodes"
            ).fetchone()[0])
        if limit <= 0 or not self._node_embedding_column_present():
            return [], through_rowid
        rows = self._conn.execute(
            """
            SELECT * FROM nodes INDEXED BY idx_nodes_active_level_source
            WHERE level = 'concept' AND decayed = 0 AND embedding IS NOT NULL
              AND scope >= 'project:' AND scope < 'project;'
              AND (scope, id) > (?, ?) AND rowid <= ?
              AND NOT EXISTS (
                  SELECT 1 FROM connections WHERE target_id = nodes.id AND type = 'supersedes'
              )
            ORDER BY scope, id LIMIT ?
            """,
            (*after, through_rowid, int(limit)),
        ).fetchall()
        return [_node_from_row(row) for row in rows], through_rowid

    def trace_count(self, *, include_decayed: bool = True) -> int:
        if include_decayed:
            row = self._conn.execute("SELECT COUNT(*) AS count FROM nodes WHERE level = 'trace'").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS count FROM nodes WHERE level = 'trace' AND decayed = 0"
            ).fetchone()
        return int(row["count"])

    def count_traces(self, *, include_decayed: bool = True) -> int:
        return self.trace_count(include_decayed=include_decayed)

    def get_retrieval_weights(self, scope: str) -> RetrievalWeights:
        return self.get_retrieval_weights_map((scope,))[scope]

    def get_retrieval_weights_map(self, scopes: Iterable[str]) -> dict[str, RetrievalWeights]:
        requested = list(dict.fromkeys(scopes))
        if not requested:
            return {}
        candidates = list(dict.fromkeys(
            candidate
            for scope in requested
            for candidate in (scope, _scope_family(scope), "default")
        ))
        rows_by_scope: dict[str, RetrievalWeights] = {}
        batch_size = self._variable_batch_size()
        for offset in range(0, len(candidates), batch_size):
            batch = candidates[offset : offset + batch_size]
            placeholders = ",".join("?" for _ in batch)
            for row in self._conn.execute(
                f"SELECT * FROM retrieval_weights WHERE scope IN ({placeholders})",
                batch,
            ):
                weights = _weights_from_row(row)
                rows_by_scope[weights.scope] = weights
        resolved: dict[str, RetrievalWeights] = {}
        for scope in requested:
            for candidate in (scope, _scope_family(scope), "default"):
                weights = rows_by_scope.get(candidate)
                if weights is not None:
                    resolved[scope] = weights
                    break
            else:
                raise LookupError("default retrieval weights are missing")
        return resolved

    @property
    def session_weight_write_count(self) -> int:
        """Monotonic count of ``session:*`` retrieval-weight writes on this store."""

        return int(getattr(self, "_session_weight_writes", 0))

    def set_retrieval_weights(
        self,
        scope: str,
        *,
        bm25: float,
        vector: float,
        graph: float,
        learning_rate: float = 0.05,
    ) -> RetrievalWeights:
        now = _utc_now()
        with self.transaction():
            row = self._conn.execute(
                """
                INSERT INTO retrieval_weights (scope, bm25, vector, graph, learning_rate, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope) DO UPDATE SET
                    bm25 = excluded.bm25,
                    vector = excluded.vector,
                    graph = excluded.graph,
                    learning_rate = excluded.learning_rate,
                    updated_at = excluded.updated_at
                RETURNING scope, bm25, vector, graph, learning_rate, updated_at
                """,
                (scope, float(bm25), float(vector), float(graph), float(learning_rate), now),
            ).fetchone()
        if _is_session_instance_scope(scope):
            self._session_weight_writes = getattr(self, "_session_weight_writes", 0) + 1
        return _weights_from_row(row)

    def _resolve_session_weight_cutoff(
        self,
        max_age_days: float | None,
        now: datetime | None,
    ) -> tuple[float, datetime, datetime] | None:
        ttl = (
            self.config.session_retrieval_weight_ttl_days
            if max_age_days is None
            else float(max_age_days)
        )
        if not math.isfinite(ttl):
            raise ValueError("max_age_days must be finite")
        if ttl <= 0.0:
            return None
        current = now if now is not None else datetime.now(UTC)
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)
        else:
            current = current.astimezone(UTC)
        return ttl, current, current - timedelta(days=ttl)

    def _occupied_session_scopes(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT scope FROM nodes WHERE scope > ? AND scope < ?",
            (_SESSION_SCOPE_PREFIX, _SESSION_SCOPE_UPPER),
        ).fetchall()
        return {str(row[0]) for row in rows}

    def has_expired_session_retrieval_weights(
        self,
        *,
        max_age_days: float | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Fast PK-range check for any ``session:*`` weight row older than TTL.

        Does not scan ``nodes``; callers use this to decide whether a background
        prune step is worth waking.
        """

        resolved = self._resolve_session_weight_cutoff(max_age_days, now)
        if resolved is None:
            return False
        _, _, cutoff = resolved
        rows = self._conn.execute(
            """
            SELECT updated_at
            FROM retrieval_weights
            WHERE scope > ? AND scope < ?
            """,
            (_SESSION_SCOPE_PREFIX, _SESSION_SCOPE_UPPER),
        ).fetchall()
        for row in rows:
            parsed = parse_timestamp(row["updated_at"])
            if parsed is not None and parsed < cutoff:
                return True
        return False

    def next_session_retrieval_weight_prune_delay(
        self,
        *,
        max_age_days: float | None = None,
        now: datetime | None = None,
    ) -> float | None:
        """Seconds until the next prunable ``session:*`` weight row becomes due.

        Returns ``0.0`` when prunable stale rows exist now, a positive delay for
        the earliest active ``session:*`` row, or ``None`` when no active or
        prunable ``session:*`` rows exist (so idle servers perform zero I/O).
        """

        resolved = self._resolve_session_weight_cutoff(max_age_days, now)
        if resolved is None:
            return None
        ttl, current, cutoff = resolved
        rows = self._conn.execute(
            """
            SELECT scope, updated_at
            FROM retrieval_weights
            WHERE scope > ? AND scope < ?
            """,
            (_SESSION_SCOPE_PREFIX, _SESSION_SCOPE_UPPER),
        ).fetchall()
        if not rows:
            return None
        expired_scopes: list[str] = []
        earliest_active: datetime | None = None
        for row in rows:
            parsed = parse_timestamp(row["updated_at"])
            if parsed is None:
                continue
            if parsed < cutoff:
                expired_scopes.append(str(row["scope"]))
            elif earliest_active is None or parsed < earliest_active:
                earliest_active = parsed
        if expired_scopes:
            occupied = self._occupied_session_scopes()
            if any(scope not in occupied for scope in expired_scopes):
                return 0.0
        if earliest_active is not None:
            delay = (earliest_active + timedelta(days=ttl) - current).total_seconds()
            return max(0.0, delay)
        return None

    def list_stale_session_retrieval_weights(
        self,
        *,
        max_age_days: float | None = None,
        limit: int | None = None,
        now: datetime | None = None,
    ) -> list[RetrievalWeights]:
        """Return prunable ``session:*`` weight rows in deterministic order.

        A row is prunable only when its scope is a ``session:*`` instance, its
        ``updated_at`` is strictly older than ``now - max_age_days``, and no
        row in ``nodes`` (active or decayed) belongs to that scope.
        """

        batch_limit: int | None = None
        if limit is not None:
            batch_limit = int(limit)
            if batch_limit < 1:
                raise ValueError("limit must be positive")
        resolved = self._resolve_session_weight_cutoff(max_age_days, now)
        if resolved is None:
            return []
        _, _, cutoff = resolved
        rows = self._conn.execute(
            """
            SELECT scope, bm25, vector, graph, learning_rate, updated_at
            FROM retrieval_weights
            WHERE scope > ? AND scope < ?
            ORDER BY updated_at, scope
            """,
            (_SESSION_SCOPE_PREFIX, _SESSION_SCOPE_UPPER),
        ).fetchall()
        expired = [
            row
            for row in rows
            if (parsed := parse_timestamp(row["updated_at"])) is not None and parsed < cutoff
        ]
        if not expired:
            return []
        occupied = self._occupied_session_scopes()
        candidates = [
            _weights_from_row(row)
            for row in expired
            if str(row["scope"]) not in occupied
        ]
        if batch_limit is not None:
            return candidates[:batch_limit]
        return candidates

    def prune_stale_session_retrieval_weights(
        self,
        *,
        max_age_days: float | None = None,
        limit: int = DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH,
        now: datetime | None = None,
    ) -> int:
        """Delete a bounded batch of stale, node-less ``session:*`` weight rows.

        Probes read-only first so empty/clean stores perform zero write I/O.
        Re-verifies both ``updated_at < cutoff`` and absence of any ``nodes``
        row (active or decayed) inside ``BEGIN IMMEDIATE`` so concurrent
        session feedback or node creation is never lost.
        """

        batch_limit = int(limit)
        if batch_limit < 1:
            raise ValueError("limit must be positive")
        resolved = self._resolve_session_weight_cutoff(max_age_days, now)
        if resolved is None:
            return 0
        _, _, cutoff = resolved

        candidates = self.list_stale_session_retrieval_weights(
            max_age_days=resolved[0],
            limit=batch_limit,
            now=resolved[1],
        )
        if not candidates:
            return 0

        candidate_scopes = [item.scope for item in candidates]
        deleted = 0
        batch_size = max(1, self._variable_batch_size() - 2)
        with self.transaction(immediate=True):
            still_expired: list[str] = []
            for offset in range(0, len(candidate_scopes), batch_size):
                chunk = candidate_scopes[offset : offset + batch_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"""
                    SELECT scope, updated_at
                    FROM retrieval_weights
                    WHERE scope IN ({placeholders})
                      AND scope > ? AND scope < ?
                    """,
                    (*chunk, _SESSION_SCOPE_PREFIX, _SESSION_SCOPE_UPPER),
                ).fetchall()
                for row in rows:
                    parsed = parse_timestamp(row["updated_at"])
                    if parsed is not None and parsed < cutoff:
                        still_expired.append(str(row["scope"]))
            if not still_expired:
                return 0
            occupied = self._occupied_session_scopes()
            to_delete = [scope for scope in still_expired if scope not in occupied]
            if not to_delete:
                return 0
            for offset in range(0, len(to_delete), batch_size):
                chunk = to_delete[offset : offset + batch_size]
                placeholders = ",".join("?" for _ in chunk)
                cur = self._conn.execute(
                    f"""
                    DELETE FROM retrieval_weights
                    WHERE scope IN ({placeholders})
                      AND scope > ? AND scope < ?
                    """,
                    (*chunk, _SESSION_SCOPE_PREFIX, _SESSION_SCOPE_UPPER),
                )
                deleted += int(cur.rowcount or 0)
        return deleted

    # ------------------------------------------------------------------
    # Recall telemetry retention and compaction
    # ------------------------------------------------------------------

    def _present_tables(self, *names: str) -> set[str]:
        if not names:
            return set()
        placeholders = ",".join("?" for _ in names)
        rows = self._conn.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ({placeholders})",
            names,
        ).fetchall()
        return {str(row[0]) for row in rows}

    def _resolve_recall_telemetry_cutoff(
        self, max_age_days: float | None, now: datetime | None,
    ) -> tuple[float, datetime, str, str, str] | None:
        ttl = (
            self.config.recall_telemetry_retention_days
            if max_age_days is None
            else float(max_age_days)
        )
        if not math.isfinite(ttl):
            raise ValueError("max_age_days must be finite")
        if ttl <= 0.0:
            return None
        current = (
            now.astimezone(UTC)
            if now is not None
            else (parse_timestamp(_utc_now()) or datetime.now(UTC))
        )
        cutoff_dt = current - timedelta(days=ttl)
        cutoff_iso = cutoff_dt.isoformat(timespec="seconds").replace("+00:00", "Z")
        cutoff_hist = _normalize_recall_history_instant(cutoff_dt)
        cutoff_hist_event = _normalize_recall_history_instant(
            cutoff_dt - timedelta(hours=RECALL_DELIVERY_HISTORY_HORIZON_HOURS)
        )
        assert cutoff_hist is not None and cutoff_hist_event is not None
        return ttl, current, cutoff_iso, cutoff_hist, cutoff_hist_event

    def _protected_recall_event_clauses(self, present: set[str], alias: str = "e") -> list[str]:
        """Predicates excluding recall events that must stay intact."""
        clauses: list[str] = []
        if RECALL_ATTESTATION_TABLE in present:
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM {RECALL_ATTESTATION_TABLE} a "
                f"WHERE a.recall_event_id = {alias}.id)"
            )
        if "recall_map_reads" in present:
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM recall_map_reads r WHERE r.event_id = {alias}.id)"
            )
        return clauses

    def _hub_referenced_event_sql(self, present: set[str], alias: str = "e") -> str:
        """Predicate identifying recall events needed by hub suppression (query, scope)."""
        if RECALL_FEEDBACK_MARKS_TABLE not in present:
            return "0"
        return (
            f"EXISTS (SELECT 1 FROM {RECALL_FEEDBACK_MARKS_TABLE} m "
            f"WHERE m.recall_event_id = {alias}.id AND m.accepted = 1 AND m.mark = 'irrelevant')"
        )

    def _expired_map_observation_where(
        self,
        present: set[str],
        cutoff_iso: str,
        cutoff_hist: str,
        *,
        present_indexes: set[str] | None = None,
    ) -> tuple[str, list[Any]]:
        idx_hint = (
            " INDEXED BY idx_recall_events_id_created"
            if present_indexes and "idx_recall_events_id_created" in present_indexes
            else ""
        )
        parts = [
            "(o.action = 'offer' AND ("
            "(o.offered_at IS NOT NULL AND o.offered_at < ?) "
            "OR NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = o.event_id)"
            "))",
            "(o.action = 'recall' AND "
            f"NOT EXISTS (SELECT 1 FROM recall_events e{idx_hint} "
            "WHERE e.id = o.event_id AND e.created_at >= ?)"
            ")",
        ]
        params: list[Any] = [cutoff_iso, cutoff_iso]
        if RECALL_LOOKUP_EVENT_TABLE in present:
            parts.append(
                f"(o.action = 'lookup' AND ("
                f"EXISTS (SELECT 1 FROM {RECALL_LOOKUP_EVENT_TABLE} l "
                f"WHERE l.lookup_event_id = o.event_id AND l.occurred_at < ?) "
                f"OR NOT EXISTS (SELECT 1 FROM {RECALL_LOOKUP_EVENT_TABLE} l "
                f"WHERE l.lookup_event_id = o.event_id)"
                f"))"
            )
            params.append(cutoff_hist)
        return " OR ".join(parts), params

    def _expired_map_observation_probes(
        self,
        present: set[str],
        present_indexes: set[str],
        cutoff_iso: str,
        cutoff_hist: str,
    ) -> list[tuple[str, tuple[Any, ...]]]:
        """Decomposed covering-index predicates for expired/orphaned map observations."""
        idx_hint = (
            " INDEXED BY idx_recall_events_id_created"
            if "idx_recall_events_id_created" in present_indexes
            else ""
        )
        probes: list[tuple[str, tuple[Any, ...]]] = [
            (
                "o.action = 'offer' AND o.offered_at IS NOT NULL AND o.offered_at < ?",
                (cutoff_iso,),
            ),
            (
                "o.action = 'offer' "
                "AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = o.event_id)",
                (),
            ),
            (
                f"o.action = 'recall' AND NOT EXISTS ("
                f"SELECT 1 FROM recall_events e{idx_hint} "
                f"WHERE e.id = o.event_id AND e.created_at >= ?)",
                (cutoff_iso,),
            ),
        ]
        if RECALL_LOOKUP_EVENT_TABLE in present:
            probes.append((
                f"o.action = 'lookup' AND ("
                f"EXISTS (SELECT 1 FROM {RECALL_LOOKUP_EVENT_TABLE} l "
                f"WHERE l.lookup_event_id = o.event_id AND l.occurred_at < ?) "
                f"OR NOT EXISTS (SELECT 1 FROM {RECALL_LOOKUP_EVENT_TABLE} l "
                f"WHERE l.lookup_event_id = o.event_id))",
                (cutoff_hist,),
            ))
        return probes

    def _telemetry_present_tables(self) -> set[str]:
        return self._present_tables(
            "nodes",
            QUERY_ANCHOR_TABLE,
            QUERY_IRRELEVANCE_TABLE,
            "recall_events",
            RECALL_DELIVERY_HISTORY_TABLE,
            RECALL_HISTORY_RESULT_TABLE,
            RECALL_HISTORY_EVENT_TABLE,
            "recall_map_observations",
            RECALL_FEEDBACK_MARKS_TABLE,
            RECALL_EXPLICIT_CREDIT_TABLE,
            RECALL_CREDIT_LEDGER_TABLE,
            RECALL_LOOKUP_EVENT_TABLE,
            RECALL_ATTESTATION_TABLE,
            "recall_map_reads",
        )

    def _telemetry_present_indexes(self) -> set[str]:
        names = (
            "idx_recall_feedback_marks_used_node_time",
            "idx_recall_explicit_credit_node_time",
            "idx_recall_credit_ledger_node_time",
            "idx_recall_events_id_created",
        )
        placeholders = ",".join("?" for _ in names)
        rows = self._conn.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'index' AND name IN ({placeholders})",
            names,
        ).fetchall()
        return {str(row[0]) for row in rows}

    def _redundant_orphan_used_marks_query(
        self,
        select_expr: str,
        *,
        present_indexes: set[str] | None = None,
        extra_where: str = "",
        limit_clause: str = "",
    ) -> str:
        """Orphaned redundant accepted ``used`` marks; keeps earliest per node and MAX(id)."""
        if present_indexes and "idx_recall_feedback_marks_used_node_time" in present_indexes:
            id_lt = "m.id" if extra_where else "+m.id"
            return (
                f"SELECT {select_expr} FROM {RECALL_FEEDBACK_MARKS_TABLE} m "
                f"WHERE m.accepted = 1 AND m.mark = 'used' AND m.marked_at < ? "
                f"AND {id_lt} < COALESCE((SELECT MAX(id) FROM {RECALL_FEEDBACK_MARKS_TABLE}), 0) "
                f"AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = m.recall_event_id) "
                f"AND EXISTS ("
                f" SELECT 1 FROM {RECALL_FEEDBACK_MARKS_TABLE} m2"
                f" WHERE m2.accepted = 1 AND m2.mark = 'used' AND m2.node_id = m.node_id"
                f"   AND (m2.marked_at < m.marked_at OR (m2.marked_at = m.marked_at AND m2.id < m.id))"
                f")"
                f"{extra_where}{limit_clause}"
            )
        return (
            f"WITH ranked AS ("
            f" SELECT id, recall_event_id, marked_at,"
            f" ROW_NUMBER() OVER (PARTITION BY node_id ORDER BY marked_at ASC, id ASC) AS rn"
            f" FROM {RECALL_FEEDBACK_MARKS_TABLE}"
            f" WHERE accepted = 1 AND mark = 'used'"
            f") "
            f"SELECT {select_expr} FROM ranked "
            f"WHERE rn > 1 AND marked_at < ? "
            f"AND id < COALESCE((SELECT MAX(id) FROM {RECALL_FEEDBACK_MARKS_TABLE}), 0) "
            f"AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = ranked.recall_event_id)"
            f"{extra_where}{limit_clause}"
        )

    def _safe_orphan_explicit_credit_query(
        self,
        present: set[str],
        select_expr: str,
        *,
        present_indexes: set[str] | None = None,
        extra_where: str = "",
        limit_clause: str = "",
    ) -> str:
        """Orphaned ``recall_explicit_credit`` rows redundant for hubs and below MAX(rowid)."""
        has_marks = RECALL_FEEDBACK_MARKS_TABLE in present
        can_use_exists = bool(
            present_indexes
            and "idx_recall_explicit_credit_node_time" in present_indexes
            and (not has_marks or "idx_recall_feedback_marks_used_node_time" in present_indexes)
        )
        if can_use_exists:
            used_or = (
                f" OR EXISTS ("
                f" SELECT 1 FROM {RECALL_FEEDBACK_MARKS_TABLE} m"
                f" WHERE m.accepted = 1 AND m.mark = 'used' AND m.node_id = r.node_id"
                f"   AND m.marked_at <= r.credited_at)"
                if has_marks
                else ""
            )
            return (
                f"SELECT {select_expr} FROM ("
                f" SELECT rowid AS rid, recall_event_id, node_id, credited_at"
                f" FROM {RECALL_EXPLICIT_CREDIT_TABLE}"
                f") r "
                f"WHERE r.credited_at < ? "
                f"AND r.rid < COALESCE((SELECT MAX(rowid) FROM {RECALL_EXPLICIT_CREDIT_TABLE}), 0) "
                f"AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = r.recall_event_id) "
                f"AND ("
                f" EXISTS ("
                f"  SELECT 1 FROM {RECALL_EXPLICIT_CREDIT_TABLE} r2"
                f"  WHERE r2.node_id = r.node_id"
                f"    AND (r2.credited_at > r.credited_at OR (r2.credited_at = r.credited_at AND r2.rowid > r.rid))"
                f" ){used_or}"
                f")"
                f"{extra_where}{limit_clause}"
            )
        used_cte = (
            f"used_nodes AS ("
            f" SELECT node_id, MIN(marked_at) AS first_used_at"
            f" FROM {RECALL_FEEDBACK_MARKS_TABLE}"
            f" WHERE accepted = 1 AND mark = 'used'"
            f" GROUP BY node_id"
            f"), "
            if has_marks
            else ""
        )
        used_join = "LEFT JOIN used_nodes u ON u.node_id = r.node_id " if has_marks else ""
        used_or = (
            " OR (u.first_used_at IS NOT NULL AND u.first_used_at <= r.credited_at)"
            if has_marks
            else ""
        )
        return (
            f"WITH {used_cte}ranked AS ("
            f" SELECT rowid AS rid, recall_event_id, node_id, credited_at,"
            f" ROW_NUMBER() OVER (PARTITION BY node_id ORDER BY credited_at DESC, rowid DESC) AS rn"
            f" FROM {RECALL_EXPLICIT_CREDIT_TABLE}"
            f") "
            f"SELECT {select_expr} FROM ranked r {used_join}"
            f"WHERE r.credited_at < ? "
            f"AND r.rid < COALESCE((SELECT MAX(rowid) FROM {RECALL_EXPLICIT_CREDIT_TABLE}), 0) "
            f"AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = r.recall_event_id) "
            f"AND (r.rn > 1{used_or})"
            f"{extra_where}{limit_clause}"
        )

    def _safe_orphan_credit_ledger_query(
        self,
        present: set[str],
        select_expr: str,
        *,
        present_indexes: set[str] | None = None,
        extra_where: str = "",
        limit_clause: str = "",
    ) -> str:
        """Orphaned ``recall_credit_ledger`` rows (lookup or redundant grounded) below MAX(rowid)."""
        has_marks = RECALL_FEEDBACK_MARKS_TABLE in present
        can_use_exists = bool(
            present_indexes
            and "idx_recall_credit_ledger_node_time" in present_indexes
            and (not has_marks or "idx_recall_feedback_marks_used_node_time" in present_indexes)
        )
        if can_use_exists:
            used_or = (
                f" OR EXISTS ("
                f" SELECT 1 FROM {RECALL_FEEDBACK_MARKS_TABLE} m"
                f" WHERE m.accepted = 1 AND m.mark = 'used' AND m.node_id = r.node_id"
                f"   AND m.marked_at <= r.credited_at)"
                if has_marks
                else ""
            )
            return (
                f"SELECT {select_expr} FROM ("
                f" SELECT rowid AS rid, recall_event_id, node_id, basis, credited_at"
                f" FROM {RECALL_CREDIT_LEDGER_TABLE}"
                f") r "
                f"WHERE r.credited_at < ? "
                f"AND r.rid < COALESCE((SELECT MAX(rowid) FROM {RECALL_CREDIT_LEDGER_TABLE}), 0) "
                f"AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = r.recall_event_id) "
                f"AND ("
                f" r.basis = 'lookup'"
                f" OR EXISTS ("
                f"  SELECT 1 FROM {RECALL_CREDIT_LEDGER_TABLE} r2"
                f"  WHERE r2.node_id = r.node_id AND r2.basis = 'grounded'"
                f"    AND (r2.credited_at > r.credited_at OR (r2.credited_at = r.credited_at AND r2.rowid > r.rid))"
                f" ){used_or}"
                f")"
                f"{extra_where}{limit_clause}"
            )
        used_cte = (
            f"used_nodes AS ("
            f" SELECT node_id, MIN(marked_at) AS first_used_at"
            f" FROM {RECALL_FEEDBACK_MARKS_TABLE}"
            f" WHERE accepted = 1 AND mark = 'used'"
            f" GROUP BY node_id"
            f"), "
            if has_marks
            else ""
        )
        used_join = "LEFT JOIN used_nodes u ON u.node_id = r.node_id " if has_marks else ""
        used_or = (
            " OR (u.first_used_at IS NOT NULL AND u.first_used_at <= r.credited_at)"
            if has_marks
            else ""
        )
        return (
            f"WITH {used_cte}ranked AS ("
            f" SELECT rowid AS rid, recall_event_id, node_id, basis, credited_at,"
            f" CASE WHEN basis = 'grounded'"
            f" THEN ROW_NUMBER() OVER (PARTITION BY node_id, basis ORDER BY credited_at DESC, rowid DESC)"
            f" ELSE 2 END AS rn"
            f" FROM {RECALL_CREDIT_LEDGER_TABLE}"
            f") "
            f"SELECT {select_expr} FROM ranked r {used_join}"
            f"WHERE r.credited_at < ? "
            f"AND r.rid < COALESCE((SELECT MAX(rowid) FROM {RECALL_CREDIT_LEDGER_TABLE}), 0) "
            f"AND NOT EXISTS (SELECT 1 FROM recall_events e WHERE e.id = r.recall_event_id) "
            f"AND (r.basis = 'lookup' OR r.rn > 1{used_or})"
            f"{extra_where}{limit_clause}"
        )

    def _safe_expired_lookup_events_where(self, present: set[str], alias: str = "l") -> str:
        """Expired lookup rows outside retained delivery windows, preserving epoch & map reads."""
        prefix = f"{alias}." if alias else ""
        clauses = [
            f"{prefix}occurred_at < ?",
            f"{prefix}occurred_at > COALESCE((SELECT MIN(occurred_at) FROM {RECALL_LOOKUP_EVENT_TABLE}), '')",
        ]
        if "recall_map_reads" in present:
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM recall_map_reads r "
                f"WHERE r.lookup_id = {prefix}lookup_event_id AND r.node_id = {prefix}node_id)"
            )
        if "recall_map_observations" in present:
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM recall_map_observations o "
                f"WHERE o.action = 'lookup' AND o.event_id = {prefix}lookup_event_id)"
            )
        return " AND ".join(clauses)

    def _dead_query_irrelevance_endpoint_where(self, present: set[str], alias: str = "qi") -> str | None:
        """Covering-index predicate for ``query_irrelevance`` rows with decayed/missing endpoints."""
        prefix = f"{alias}." if alias else ""
        parts: list[str] = []
        if "nodes" in present:
            parts.append(
                f"NOT EXISTS (SELECT 1 FROM nodes n WHERE n.id = {prefix}node_id AND n.decayed = 0)"
            )
        if QUERY_ANCHOR_TABLE in present:
            parts.append(
                f"NOT EXISTS (SELECT 1 FROM {QUERY_ANCHOR_TABLE} a "
                f"WHERE a.id = {prefix}anchor_id AND a.decayed = 0)"
            )
        return " OR ".join(parts) if parts else None

    def _dead_query_irrelevance_where(self, present: set[str], alias: str = "qi") -> str:
        """Dead ``query_irrelevance`` rows: expired cancellations or decayed/missing endpoints."""
        prefix = f"{alias}." if alias else ""
        parts = [f"({prefix}weight <= 0.0 AND {prefix}updated_at < ?)"]
        endpoint_where = self._dead_query_irrelevance_endpoint_where(present, alias)
        if endpoint_where is not None:
            parts.append(endpoint_where)
        return "(" + " OR ".join(parts) + ")"

    def recall_telemetry_prune_summary(
        self,
        *,
        max_age_days: float | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Read-only audit of expired recall telemetry eligible for pruning or compaction."""

        resolved = self._resolve_recall_telemetry_cutoff(max_age_days, now)
        counts = {key: 0 for key in RECALL_TELEMETRY_PRUNE_KEYS}
        if resolved is None:
            return {
                "max_age_days": (
                    self.config.recall_telemetry_retention_days
                    if max_age_days is None
                    else float(max_age_days)
                ),
                "cutoff": None,
                "counts": counts,
                "total_affected": 0,
            }
        ttl, _, cutoff_iso, cutoff_hist, cutoff_hist_event = resolved
        present = self._telemetry_present_tables()
        present_indexes = self._telemetry_present_indexes()
        if RECALL_DELIVERY_HISTORY_TABLE in present:
            counts["recall_delivery_history"] = int(self._conn.execute(
                f"SELECT COUNT(*) FROM {RECALL_DELIVERY_HISTORY_TABLE} WHERE outcome_end < ?",
                (cutoff_hist,),
            ).fetchone()[0])
        if RECALL_HISTORY_EVENT_TABLE in present:
            counts["recall_history_events"] = int(self._conn.execute(
                f"SELECT COUNT(*) FROM {RECALL_HISTORY_EVENT_TABLE} WHERE occurred_at < ?",
                (cutoff_hist_event,),
            ).fetchone()[0])
            if RECALL_HISTORY_RESULT_TABLE in present:
                counts["recall_history_result_nodes"] = int(self._conn.execute(
                    f"""
                    SELECT COUNT(*) FROM {RECALL_HISTORY_RESULT_TABLE} r
                    JOIN {RECALL_HISTORY_EVENT_TABLE} h ON h.recall_event_id = r.recall_event_id
                    WHERE h.occurred_at < ?
                    """,
                    (cutoff_hist_event,),
                ).fetchone()[0])
        if "recall_map_observations" in present and "recall_events" in present:
            probes = self._expired_map_observation_probes(
                present, present_indexes, cutoff_iso, cutoff_hist,
            )
            union_sql = " UNION ".join(
                f"SELECT o.position FROM recall_map_observations o WHERE {pred}"
                for pred, _ in probes
            )
            union_params = [param for _, probe_params in probes for param in probe_params]
            counts["recall_map_observations"] = int(self._conn.execute(
                f"SELECT COUNT(*) FROM ({union_sql})",
                union_params,
            ).fetchone()[0])
        if RECALL_FEEDBACK_MARKS_TABLE in present:
            dropped = int(self._conn.execute(
                f"""
                SELECT COUNT(*) FROM {RECALL_FEEDBACK_MARKS_TABLE}
                WHERE accepted = 0 AND marked_at < ?
                  AND id < COALESCE((SELECT MAX(id) FROM {RECALL_FEEDBACK_MARKS_TABLE}), 0)
                """,
                (cutoff_iso,),
            ).fetchone()[0])
            orphan_used = (
                int(self._conn.execute(
                    self._redundant_orphan_used_marks_query(
                        "COUNT(*)", present_indexes=present_indexes,
                    ),
                    (cutoff_iso,),
                ).fetchone()[0])
                if "recall_events" in present
                else 0
            )
            counts["recall_feedback_marks"] = dropped + orphan_used
        if RECALL_EXPLICIT_CREDIT_TABLE in present and "recall_events" in present:
            counts["recall_explicit_credit"] = int(self._conn.execute(
                self._safe_orphan_explicit_credit_query(
                    present, "COUNT(*)", present_indexes=present_indexes,
                ),
                (cutoff_iso,),
            ).fetchone()[0])
        if RECALL_CREDIT_LEDGER_TABLE in present and "recall_events" in present:
            counts["recall_credit_ledger"] = int(self._conn.execute(
                self._safe_orphan_credit_ledger_query(
                    present, "COUNT(*)", present_indexes=present_indexes,
                ),
                (cutoff_iso,),
            ).fetchone()[0])
        if RECALL_LOOKUP_EVENT_TABLE in present:
            lookup_where = self._safe_expired_lookup_events_where(present, "l")
            counts["recall_lookup_events"] = int(self._conn.execute(
                f"SELECT COUNT(*) FROM {RECALL_LOOKUP_EVENT_TABLE} l WHERE {lookup_where}",
                (cutoff_hist_event,),
            ).fetchone()[0])
        if QUERY_IRRELEVANCE_TABLE in present:
            endpoint_where = self._dead_query_irrelevance_endpoint_where(present, "qi")
            if endpoint_where is not None:
                counts["query_irrelevance"] = int(self._conn.execute(
                    f"""
                    SELECT COUNT(*) FROM (
                        SELECT anchor_id, node_id FROM {QUERY_IRRELEVANCE_TABLE}
                        WHERE weight <= 0.0 AND updated_at < ?
                        UNION
                        SELECT qi.anchor_id, qi.node_id FROM {QUERY_IRRELEVANCE_TABLE} qi
                        WHERE {endpoint_where}
                    )
                    """,
                    (cutoff_iso,),
                ).fetchone()[0])
            else:
                counts["query_irrelevance"] = int(self._conn.execute(
                    f"SELECT COUNT(*) FROM {QUERY_IRRELEVANCE_TABLE} "
                    f"WHERE weight <= 0.0 AND updated_at < ?",
                    (cutoff_iso,),
                ).fetchone()[0])
        if "recall_events" in present:
            protected = self._protected_recall_event_clauses(present, "e")
            hub_ref = self._hub_referenced_event_sql(present, "e")
            base_clauses = [
                "e.created_at < ?",
                "(e.feedback_applied_at IS NULL OR e.feedback_applied_at < ?)",
                *protected,
            ]
            base_where = " AND ".join(base_clauses)
            no_pending_hist = (
                f"AND NOT EXISTS (SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE} h "
                f"WHERE h.recall_event_id = e.id AND h.occurred_at >= ?)"
                if RECALL_HISTORY_EVENT_TABLE in present
                else ""
            )
            del_params = (
                (cutoff_iso, cutoff_iso, cutoff_hist_event)
                if RECALL_HISTORY_EVENT_TABLE in present
                else (cutoff_iso, cutoff_iso)
            )
            counts["recall_events_deleted"] = int(self._conn.execute(
                f"SELECT COUNT(*) FROM recall_events e WHERE {base_where} AND NOT ({hub_ref}) {no_pending_hist}",
                del_params,
            ).fetchone()[0])
            counts["recall_events_compacted"] = int(self._conn.execute(
                f"""
                SELECT COUNT(*) FROM recall_events e
                WHERE {base_where} AND ({hub_ref}) AND ({_UNCOMPACTED_RECALL_EVENT_SQL})
                """,
                (cutoff_iso, cutoff_iso),
            ).fetchone()[0])

        return {
            "max_age_days": ttl,
            "cutoff": cutoff_iso,
            "counts": counts,
            "total_affected": sum(counts.values()),
        }

    def next_recall_telemetry_prune_delay(
        self,
        *,
        max_age_days: float | None = None,
        now: datetime | None = None,
        check_due: bool = True,
    ) -> float | None:
        """Seconds until recall telemetry next needs pruning/compaction, or None.

        Pass ``check_due=False`` immediately after :meth:`prune_recall_telemetry`
        already verified no rows are due, computing only the earliest future
        expiry timestamp via index-only ``MIN(...)`` seeks.
        """

        resolved = self._resolve_recall_telemetry_cutoff(max_age_days, now)
        if resolved is None:
            return None
        ttl, current, cutoff_iso, cutoff_hist, cutoff_hist_event = resolved
        present = self._telemetry_present_tables()
        if check_due:
            present_indexes = self._telemetry_present_indexes()
            if RECALL_HISTORY_EVENT_TABLE in present and self._conn.execute(
                f"SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE} WHERE occurred_at < ? LIMIT 1",
                (cutoff_hist_event,),
            ).fetchone() is not None:
                return 0.0
            if RECALL_DELIVERY_HISTORY_TABLE in present and self._conn.execute(
                f"SELECT 1 FROM {RECALL_DELIVERY_HISTORY_TABLE} WHERE outcome_end < ? LIMIT 1",
                (cutoff_hist,),
            ).fetchone() is not None:
                return 0.0
            if "recall_map_observations" in present and "recall_events" in present:
                for pred, probe_params in self._expired_map_observation_probes(
                    present, present_indexes, cutoff_iso, cutoff_hist,
                ):
                    if self._conn.execute(
                        f"SELECT 1 FROM recall_map_observations o WHERE {pred} LIMIT 1",
                        probe_params,
                    ).fetchone() is not None:
                        return 0.0
            if RECALL_FEEDBACK_MARKS_TABLE in present:
                if self._conn.execute(
                    f"""
                    SELECT 1 FROM {RECALL_FEEDBACK_MARKS_TABLE}
                    WHERE accepted = 0 AND marked_at < ?
                      AND id < COALESCE((SELECT MAX(id) FROM {RECALL_FEEDBACK_MARKS_TABLE}), 0)
                    LIMIT 1
                    """,
                    (cutoff_iso,),
                ).fetchone() is not None:
                    return 0.0
                if "recall_events" in present and self._conn.execute(
                    self._redundant_orphan_used_marks_query(
                        "1", present_indexes=present_indexes, limit_clause=" LIMIT 1",
                    ),
                    (cutoff_iso,),
                ).fetchone() is not None:
                    return 0.0
            if RECALL_EXPLICIT_CREDIT_TABLE in present and "recall_events" in present:
                if self._conn.execute(
                    self._safe_orphan_explicit_credit_query(
                        present, "1", present_indexes=present_indexes, limit_clause=" LIMIT 1",
                    ),
                    (cutoff_iso,),
                ).fetchone() is not None:
                    return 0.0
            if RECALL_CREDIT_LEDGER_TABLE in present and "recall_events" in present:
                if self._conn.execute(
                    self._safe_orphan_credit_ledger_query(
                        present, "1", present_indexes=present_indexes, limit_clause=" LIMIT 1",
                    ),
                    (cutoff_iso,),
                ).fetchone() is not None:
                    return 0.0
            if RECALL_LOOKUP_EVENT_TABLE in present:
                lookup_where = self._safe_expired_lookup_events_where(present, "l")
                if self._conn.execute(
                    f"SELECT 1 FROM {RECALL_LOOKUP_EVENT_TABLE} l WHERE {lookup_where} LIMIT 1",
                    (cutoff_hist_event,),
                ).fetchone() is not None:
                    return 0.0
            if QUERY_IRRELEVANCE_TABLE in present:
                if self._conn.execute(
                    f"SELECT 1 FROM {QUERY_IRRELEVANCE_TABLE} "
                    f"WHERE weight <= 0.0 AND updated_at < ? LIMIT 1",
                    (cutoff_iso,),
                ).fetchone() is not None:
                    return 0.0
                endpoint_where = self._dead_query_irrelevance_endpoint_where(present, "qi")
                if endpoint_where is not None and self._conn.execute(
                    f"SELECT 1 FROM {QUERY_IRRELEVANCE_TABLE} qi WHERE {endpoint_where} LIMIT 1",
                ).fetchone() is not None:
                    return 0.0
            if "recall_events" in present:
                protected = self._protected_recall_event_clauses(present, "e")
                hub_ref = self._hub_referenced_event_sql(present, "e")
                base_where = " AND ".join([
                    "e.created_at < ?",
                    "(e.feedback_applied_at IS NULL OR e.feedback_applied_at < ?)",
                    *protected,
                ])
                no_hist_expr = (
                    f"NOT EXISTS (SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE} h "
                    f"WHERE h.recall_event_id = e.id)"
                    if RECALL_HISTORY_EVENT_TABLE in present
                    else "1"
                )
                if self._conn.execute(
                    f"""
                    SELECT 1 FROM recall_events e
                    WHERE {base_where}
                      AND CASE WHEN ({hub_ref})
                               THEN ({_UNCOMPACTED_RECALL_EVENT_SQL})
                               ELSE {no_hist_expr}
                          END
                    LIMIT 1
                    """,
                    (cutoff_iso, cutoff_iso),
                ).fetchone() is not None:
                    return 0.0
        delays: list[float] = []
        if RECALL_HISTORY_EVENT_TABLE in present:
            hrow = self._conn.execute(
                f"SELECT MIN(occurred_at) FROM {RECALL_HISTORY_EVENT_TABLE} WHERE occurred_at >= ?",
                (cutoff_hist_event,),
            ).fetchone()
            earliest_h = parse_timestamp(hrow[0]) if hrow is not None and hrow[0] else None
            if earliest_h is not None:
                due_at = earliest_h + timedelta(
                    days=ttl, hours=RECALL_DELIVERY_HISTORY_HORIZON_HOURS,
                )
                delays.append(max(0.0, (due_at - current).total_seconds()))
        if RECALL_LOOKUP_EVENT_TABLE in present:
            not_map_read = (
                f"AND NOT EXISTS (SELECT 1 FROM recall_map_reads r "
                f"WHERE r.lookup_id = l.lookup_event_id AND r.node_id = l.node_id)"
                if "recall_map_reads" in present
                else ""
            )
            lrow = self._conn.execute(
                f"""
                SELECT MIN(l.occurred_at) FROM {RECALL_LOOKUP_EVENT_TABLE} l
                WHERE l.occurred_at >= ?
                  AND l.occurred_at > COALESCE((SELECT MIN(occurred_at) FROM {RECALL_LOOKUP_EVENT_TABLE}), '')
                  {not_map_read}
                """,
                (cutoff_hist_event,),
            ).fetchone()
            earliest_l = parse_timestamp(lrow[0]) if lrow is not None and lrow[0] else None
            if earliest_l is not None:
                due_at = earliest_l + timedelta(
                    days=ttl, hours=RECALL_DELIVERY_HISTORY_HORIZON_HOURS,
                )
                delays.append(max(0.0, (due_at - current).total_seconds()))
        if QUERY_IRRELEVANCE_TABLE in present:
            qrow = self._conn.execute(
                f"SELECT MIN(updated_at) FROM {QUERY_IRRELEVANCE_TABLE} "
                f"WHERE weight <= 0.0 AND updated_at >= ?",
                (cutoff_iso,),
            ).fetchone()
            earliest_q = parse_timestamp(qrow[0]) if qrow is not None and qrow[0] else None
            if earliest_q is not None:
                delays.append(max(0.0, (earliest_q + timedelta(days=ttl) - current).total_seconds()))
        if "recall_events" in present:
            row = self._conn.execute(
                "SELECT MIN(created_at) FROM recall_events WHERE created_at >= ?",
                (cutoff_iso,),
            ).fetchone()
            earliest = parse_timestamp(row[0]) if row is not None and row[0] else None
            if earliest is not None:
                delays.append(max(0.0, (earliest + timedelta(days=ttl) - current).total_seconds()))
        return min(delays) if delays else None

    def prune_recall_telemetry(
        self,
        *,
        max_age_days: float | None = None,
        limit: int = DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """Prune and compact one bounded batch of expired recall telemetry.

        Probes read-only before opening any write transaction so clean stores
        perform zero write I/O. Preserves active windows, hub suppression
        verdicts and cache keys, active query-irrelevance signals, lookup
        observability epoch, attestations, map-read receipts, and legacy
        ``recall_fingerprints``.
        """

        batch_limit = int(limit)
        if batch_limit < 1:
            raise ValueError("limit must be positive")
        counts = {key: 0 for key in RECALL_TELEMETRY_PRUNE_KEYS}
        resolved = self._resolve_recall_telemetry_cutoff(max_age_days, now)
        if resolved is None:
            return counts
        _, _, cutoff_iso, cutoff_hist, cutoff_hist_event = resolved
        present = self._telemetry_present_tables()
        present_indexes = self._telemetry_present_indexes()

        # Read-only candidate probes before any BEGIN IMMEDIATE.
        history_event_ids: list[str] = []
        if RECALL_HISTORY_EVENT_TABLE in present:
            history_event_ids = [
                str(row[0])
                for row in self._conn.execute(
                    f"SELECT recall_event_id FROM {RECALL_HISTORY_EVENT_TABLE} "
                    f"WHERE occurred_at < ? LIMIT ?",
                    (cutoff_hist_event, batch_limit),
                ).fetchall()
            ]
        delivery_only_event_ids: list[str] = []
        if not history_event_ids and RECALL_DELIVERY_HISTORY_TABLE in present:
            delivery_only_event_ids = list(dict.fromkeys(
                str(row[0])
                for row in self._conn.execute(
                    f"SELECT delivery_event_id FROM {RECALL_DELIVERY_HISTORY_TABLE} "
                    f"WHERE outcome_end < ? LIMIT ?",
                    (cutoff_hist, batch_limit),
                ).fetchall()
            ))

        map_obs_positions: list[int] = []
        if "recall_map_observations" in present and "recall_events" in present:
            seen_obs: dict[int, None] = {}
            for pred, probe_params in self._expired_map_observation_probes(
                present, present_indexes, cutoff_iso, cutoff_hist,
            ):
                remaining_obs = batch_limit - len(seen_obs)
                if remaining_obs <= 0:
                    break
                for row in self._conn.execute(
                    f"SELECT o.position FROM recall_map_observations o WHERE {pred} LIMIT ?",
                    (*probe_params, remaining_obs),
                ).fetchall():
                    seen_obs[int(row[0])] = None
            map_obs_positions = list(seen_obs)

        dropped_mark_ids: list[int] = []
        orphan_used_mark_ids: list[int] = []
        if RECALL_FEEDBACK_MARKS_TABLE in present:
            dropped_mark_ids = [
                int(row[0])
                for row in self._conn.execute(
                    f"""
                    SELECT id FROM {RECALL_FEEDBACK_MARKS_TABLE}
                    WHERE accepted = 0 AND marked_at < ?
                      AND id < COALESCE((SELECT MAX(id) FROM {RECALL_FEEDBACK_MARKS_TABLE}), 0)
                    LIMIT ?
                    """,
                    (cutoff_iso, batch_limit),
                ).fetchall()
            ]
            if "recall_events" in present:
                orphan_used_mark_ids = [
                    int(row[0])
                    for row in self._conn.execute(
                        self._redundant_orphan_used_marks_query(
                            "id", present_indexes=present_indexes, limit_clause=" LIMIT ?",
                        ),
                        (cutoff_iso, batch_limit),
                    ).fetchall()
                ]

        orphan_explicit_rowids: list[int] = []
        if RECALL_EXPLICIT_CREDIT_TABLE in present and "recall_events" in present:
            orphan_explicit_rowids = [
                int(row[0])
                for row in self._conn.execute(
                    self._safe_orphan_explicit_credit_query(
                        present, "r.rid", present_indexes=present_indexes, limit_clause=" LIMIT ?",
                    ),
                    (cutoff_iso, batch_limit),
                ).fetchall()
            ]

        orphan_ledger_rowids: list[int] = []
        if RECALL_CREDIT_LEDGER_TABLE in present and "recall_events" in present:
            orphan_ledger_rowids = [
                int(row[0])
                for row in self._conn.execute(
                    self._safe_orphan_credit_ledger_query(
                        present, "r.rid", present_indexes=present_indexes, limit_clause=" LIMIT ?",
                    ),
                    (cutoff_iso, batch_limit),
                ).fetchall()
            ]

        expired_lookup_keys: list[tuple[str, str]] = []
        if RECALL_LOOKUP_EVENT_TABLE in present:
            lookup_where = self._safe_expired_lookup_events_where(present, "l")
            expired_lookup_keys = [
                (str(row[0]), str(row[1]))
                for row in self._conn.execute(
                    f"SELECT l.lookup_event_id, l.node_id FROM {RECALL_LOOKUP_EVENT_TABLE} l "
                    f"WHERE {lookup_where} LIMIT ?",
                    (cutoff_hist_event, batch_limit),
                ).fetchall()
            ]

        dead_irrelevance_keys: list[tuple[str, str]] = []
        if QUERY_IRRELEVANCE_TABLE in present:
            seen_qi: dict[tuple[str, str], None] = {}
            for row in self._conn.execute(
                f"SELECT anchor_id, node_id FROM {QUERY_IRRELEVANCE_TABLE} "
                f"WHERE weight <= 0.0 AND updated_at < ? LIMIT ?",
                (cutoff_iso, batch_limit),
            ).fetchall():
                seen_qi[(str(row[0]), str(row[1]))] = None
            remaining_qi = batch_limit - len(seen_qi)
            endpoint_where = self._dead_query_irrelevance_endpoint_where(present, "qi")
            if remaining_qi > 0 and endpoint_where is not None:
                for row in self._conn.execute(
                    f"SELECT qi.anchor_id, qi.node_id FROM {QUERY_IRRELEVANCE_TABLE} qi "
                    f"WHERE {endpoint_where} LIMIT ?",
                    (remaining_qi,),
                ).fetchall():
                    seen_qi[(str(row[0]), str(row[1]))] = None
            dead_irrelevance_keys = list(seen_qi)

        compact_event_ids: list[str] = []
        delete_event_ids: list[str] = []
        if "recall_events" in present:
            protected = self._protected_recall_event_clauses(present, "e")
            hub_ref = self._hub_referenced_event_sql(present, "e")
            base_where = " AND ".join([
                "e.created_at < ?",
                "(e.feedback_applied_at IS NULL OR e.feedback_applied_at < ?)",
                *protected,
            ])
            no_hist_expr = (
                f"NOT EXISTS (SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE} h "
                f"WHERE h.recall_event_id = e.id)"
                if RECALL_HISTORY_EVENT_TABLE in present
                else "1"
            )
            for row in self._conn.execute(
                f"""
                SELECT e.id, CASE WHEN ({hub_ref}) THEN 1 ELSE 0 END AS is_hub
                FROM recall_events e
                WHERE {base_where}
                  AND CASE WHEN ({hub_ref})
                           THEN ({_UNCOMPACTED_RECALL_EVENT_SQL})
                           ELSE {no_hist_expr}
                      END
                LIMIT ?
                """,
                (cutoff_iso, cutoff_iso, batch_limit),
            ).fetchall():
                if int(row[1]):
                    compact_event_ids.append(str(row[0]))
                else:
                    delete_event_ids.append(str(row[0]))

        if not (
            history_event_ids
            or delivery_only_event_ids
            or map_obs_positions
            or dropped_mark_ids
            or orphan_used_mark_ids
            or orphan_explicit_rowids
            or orphan_ledger_rowids
            or expired_lookup_keys
            or dead_irrelevance_keys
            or compact_event_ids
            or delete_event_ids
        ):
            return counts

        chunk_size = max(1, self._variable_batch_size() - 4)
        with self.transaction(immediate=True):
            # 1. Normalized delivery-history projection (FK-safe order).
            deliv_ids = history_event_ids or delivery_only_event_ids
            if deliv_ids and RECALL_DELIVERY_HISTORY_TABLE in present:
                for offset in range(0, len(deliv_ids), chunk_size):
                    batch = deliv_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {RECALL_DELIVERY_HISTORY_TABLE}
                        WHERE delivery_event_id IN ({ph}) AND outcome_end < ?
                        """,
                        (*batch, cutoff_hist),
                    )
                    counts["recall_delivery_history"] += int(cur.rowcount or 0)
            if history_event_ids and RECALL_HISTORY_RESULT_TABLE in present:
                no_deliv = (
                    f"AND NOT EXISTS (SELECT 1 FROM {RECALL_DELIVERY_HISTORY_TABLE} d "
                    f"WHERE d.delivery_event_id = {RECALL_HISTORY_RESULT_TABLE}.recall_event_id)"
                    if RECALL_DELIVERY_HISTORY_TABLE in present
                    else ""
                )
                for offset in range(0, len(history_event_ids), chunk_size):
                    batch = history_event_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {RECALL_HISTORY_RESULT_TABLE}
                        WHERE recall_event_id IN ({ph})
                          AND EXISTS (
                              SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE} h
                              WHERE h.recall_event_id = {RECALL_HISTORY_RESULT_TABLE}.recall_event_id
                                AND h.occurred_at < ?
                          )
                          {no_deliv}
                        """,
                        (*batch, cutoff_hist_event),
                    )
                    counts["recall_history_result_nodes"] += int(cur.rowcount or 0)
            if history_event_ids and RECALL_HISTORY_EVENT_TABLE in present:
                no_deliv = (
                    f"AND NOT EXISTS (SELECT 1 FROM {RECALL_DELIVERY_HISTORY_TABLE} d "
                    f"WHERE d.delivery_event_id = {RECALL_HISTORY_EVENT_TABLE}.recall_event_id)"
                    if RECALL_DELIVERY_HISTORY_TABLE in present
                    else ""
                )
                no_res = (
                    f"AND NOT EXISTS (SELECT 1 FROM {RECALL_HISTORY_RESULT_TABLE} r "
                    f"WHERE r.recall_event_id = {RECALL_HISTORY_EVENT_TABLE}.recall_event_id)"
                    if RECALL_HISTORY_RESULT_TABLE in present
                    else ""
                )
                for offset in range(0, len(history_event_ids), chunk_size):
                    batch = history_event_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {RECALL_HISTORY_EVENT_TABLE}
                        WHERE recall_event_id IN ({ph}) AND occurred_at < ?
                          {no_deliv} {no_res}
                        """,
                        (*batch, cutoff_hist_event),
                    )
                    counts["recall_history_events"] += int(cur.rowcount or 0)

            # 2. Expired or orphaned recall_map_observations.
            if map_obs_positions and "recall_map_observations" in present:
                obs_where, obs_params = self._expired_map_observation_where(
                    present, cutoff_iso, cutoff_hist, present_indexes=present_indexes,
                )
                for offset in range(0, len(map_obs_positions), chunk_size):
                    batch = map_obs_positions[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM recall_map_observations
                        WHERE position IN ({ph})
                          AND position IN (
                              SELECT o.position FROM recall_map_observations o
                              WHERE o.position IN ({ph}) AND ({obs_where})
                          )
                        """,
                        (*batch, *batch, *obs_params),
                    )
                    counts["recall_map_observations"] += int(cur.rowcount or 0)

            # 3. Rejected marks and redundant orphaned accepted 'used' marks.
            if dropped_mark_ids and RECALL_FEEDBACK_MARKS_TABLE in present:
                for offset in range(0, len(dropped_mark_ids), chunk_size):
                    batch = dropped_mark_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {RECALL_FEEDBACK_MARKS_TABLE}
                        WHERE id IN ({ph})
                          AND accepted = 0 AND marked_at < ?
                          AND id < COALESCE((SELECT MAX(id) FROM {RECALL_FEEDBACK_MARKS_TABLE}), 0)
                        """,
                        (*batch, cutoff_iso),
                    )
                    counts["recall_feedback_marks"] += int(cur.rowcount or 0)
            if orphan_used_mark_ids and RECALL_FEEDBACK_MARKS_TABLE in present and "recall_events" in present:
                for offset in range(0, len(orphan_used_mark_ids), chunk_size):
                    batch = orphan_used_mark_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    verified = [
                        int(row[0])
                        for row in self._conn.execute(
                            self._redundant_orphan_used_marks_query(
                                "id",
                                present_indexes=present_indexes,
                                extra_where=f" AND id IN ({ph})",
                            ),
                            (cutoff_iso, *batch),
                        ).fetchall()
                    ]
                    if verified:
                        vph = ",".join("?" for _ in verified)
                        cur = self._conn.execute(
                            f"DELETE FROM {RECALL_FEEDBACK_MARKS_TABLE} WHERE id IN ({vph})",
                            verified,
                        )
                        counts["recall_feedback_marks"] += int(cur.rowcount or 0)

            # 4. Safe orphaned recall_explicit_credit and recall_credit_ledger rows.
            if orphan_explicit_rowids and RECALL_EXPLICIT_CREDIT_TABLE in present and "recall_events" in present:
                for offset in range(0, len(orphan_explicit_rowids), chunk_size):
                    batch = orphan_explicit_rowids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    verified = [
                        int(row[0])
                        for row in self._conn.execute(
                            self._safe_orphan_explicit_credit_query(
                                present,
                                "r.rid",
                                present_indexes=present_indexes,
                                extra_where=f" AND r.rid IN ({ph})",
                            ),
                            (cutoff_iso, *batch),
                        ).fetchall()
                    ]
                    if verified:
                        vph = ",".join("?" for _ in verified)
                        cur = self._conn.execute(
                            f"DELETE FROM {RECALL_EXPLICIT_CREDIT_TABLE} WHERE rowid IN ({vph})",
                            verified,
                        )
                        counts["recall_explicit_credit"] += int(cur.rowcount or 0)
            if orphan_ledger_rowids and RECALL_CREDIT_LEDGER_TABLE in present and "recall_events" in present:
                for offset in range(0, len(orphan_ledger_rowids), chunk_size):
                    batch = orphan_ledger_rowids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    verified = [
                        int(row[0])
                        for row in self._conn.execute(
                            self._safe_orphan_credit_ledger_query(
                                present,
                                "r.rid",
                                present_indexes=present_indexes,
                                extra_where=f" AND r.rid IN ({ph})",
                            ),
                            (cutoff_iso, *batch),
                        ).fetchall()
                    ]
                    if verified:
                        vph = ",".join("?" for _ in verified)
                        cur = self._conn.execute(
                            f"DELETE FROM {RECALL_CREDIT_LEDGER_TABLE} WHERE rowid IN ({vph})",
                            verified,
                        )
                        counts["recall_credit_ledger"] += int(cur.rowcount or 0)

            # 5. Safe expired recall_lookup_events (preserving MIN(occurred_at) & map reads).
            if expired_lookup_keys and RECALL_LOOKUP_EVENT_TABLE in present:
                bare_lookup_where = self._safe_expired_lookup_events_where(
                    present, RECALL_LOOKUP_EVENT_TABLE,
                )
                for lookup_id, node_id in expired_lookup_keys:
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {RECALL_LOOKUP_EVENT_TABLE}
                        WHERE lookup_event_id = ? AND node_id = ? AND {bare_lookup_where}
                        """,
                        (lookup_id, node_id, cutoff_hist_event),
                    )
                    counts["recall_lookup_events"] += int(cur.rowcount or 0)

            # 6. Dead query_irrelevance rows (decayed/missing endpoints or expired cancellations).
            if dead_irrelevance_keys and QUERY_IRRELEVANCE_TABLE in present:
                bare_qi_where = self._dead_query_irrelevance_where(
                    present, QUERY_IRRELEVANCE_TABLE,
                )
                for anchor_id, node_id in dead_irrelevance_keys:
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {QUERY_IRRELEVANCE_TABLE}
                        WHERE anchor_id = ? AND node_id = ? AND {bare_qi_where}
                        """,
                        (anchor_id, node_id, cutoff_iso),
                    )
                    counts["query_irrelevance"] += int(cur.rowcount or 0)

            # 7. Compact hub-referenced recall_events in place (preserve id, query, scope).
            if compact_event_ids and "recall_events" in present:
                protected = self._protected_recall_event_clauses(present, "recall_events")
                prot_sql = (" AND " + " AND ".join(protected)) if protected else ""
                for offset in range(0, len(compact_event_ids), chunk_size):
                    batch = compact_event_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        UPDATE recall_events
                        SET results = '[]',
                            recall_map = NULL,
                            ambient_context = '{{}}',
                            resolved_scopes = '[]',
                            agent = NULL,
                            task = NULL,
                            session_id = NULL,
                            transport_session_id = NULL,
                            task_pattern = NULL
                        WHERE id IN ({ph})
                          AND created_at < ?
                          AND (feedback_applied_at IS NULL OR feedback_applied_at < ?)
                          AND ({_UNCOMPACTED_RECALL_EVENT_SQL})
                          {prot_sql}
                        """,
                        (*batch, cutoff_iso, cutoff_iso),
                    )
                    counts["recall_events_compacted"] += int(cur.rowcount or 0)

            # 8. Delete unreferenced expired recall_events (including newly unlinked history events).
            combined_delete_ids = list(dict.fromkeys([*delete_event_ids, *history_event_ids]))[:batch_limit]
            if combined_delete_ids and "recall_events" in present:
                protected = self._protected_recall_event_clauses(present, "recall_events")
                hub_ref = self._hub_referenced_event_sql(present, "recall_events")
                no_hist = (
                    f"AND NOT EXISTS (SELECT 1 FROM {RECALL_HISTORY_EVENT_TABLE} h "
                    f"WHERE h.recall_event_id = recall_events.id)"
                    if RECALL_HISTORY_EVENT_TABLE in present
                    else ""
                )
                prot_sql = (" AND " + " AND ".join(protected)) if protected else ""
                for offset in range(0, len(combined_delete_ids), chunk_size):
                    batch = combined_delete_ids[offset : offset + chunk_size]
                    ph = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM recall_events
                        WHERE id IN ({ph})
                          AND created_at < ?
                          AND (feedback_applied_at IS NULL OR feedback_applied_at < ?)
                          AND NOT ({hub_ref})
                          {no_hist}
                          {prot_sql}
                        """,
                        (*batch, cutoff_iso, cutoff_iso),
                    )
                    counts["recall_events_deleted"] += int(cur.rowcount or 0)
        return counts

    def nodes_fts_status(self) -> dict[str, Any]:
        """Read-only inspection of ``nodes_fts`` schema, triggers, and counts."""

        rows = self._conn.execute(
            """
            SELECT name, type, sql
            FROM sqlite_master
            WHERE name IN (
                'nodes_fts',
                'nodes_fts_content',
                'nodes_fts_docsize',
                'nodes_fts_vocab',
                'nodes_fts_insert',
                'nodes_fts_delete',
                'nodes_fts_update'
            )
            """
        ).fetchall()
        objects = {str(r["name"]): (str(r["type"]), str(r["sql"] or "")) for r in rows}
        node_count = int(self._conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
        docsize_count: int | None = None
        if "nodes_fts_docsize" in objects:
            docsize_count = int(
                self._conn.execute("SELECT COUNT(*) FROM nodes_fts_docsize").fetchone()[0]
            )
        if "nodes_fts" not in objects:
            return {
                "mode": "missing",
                "needs_migration": True,
                "has_content_shadow_table": False,
                "columns": [],
                "node_count": node_count,
                "fts_docsize_count": docsize_count,
                "fts_sql": None,
                "vocab_sql": objects["nodes_fts_vocab"][1] if "nodes_fts_vocab" in objects else None,
            }

        columns = [
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(nodes_fts)").fetchall()
        ]
        fts_sql = objects["nodes_fts"][1]
        vocab_sql = objects["nodes_fts_vocab"][1] if "nodes_fts_vocab" in objects else ""
        insert_sql = objects["nodes_fts_insert"][1] if "nodes_fts_insert" in objects else ""
        delete_sql = objects["nodes_fts_delete"][1] if "nodes_fts_delete" in objects else ""
        update_sql = objects["nodes_fts_update"][1] if "nodes_fts_update" in objects else ""
        has_content_shadow = "nodes_fts_content" in objects

        def _compact_sql(text: str) -> str:
            return " ".join(text.lower().split()).replace(" = ", "=")

        fts_norm = _compact_sql(fts_sql)
        vocab_norm = _compact_sql(vocab_sql)
        delete_norm = _compact_sql(delete_sql)
        update_norm = _compact_sql(update_sql)
        is_external = (
            not has_content_shadow
            and columns == ["content", "task"]
            and "content='nodes'" in fts_norm
            and "content_rowid='rowid'" in fts_norm
            and "tokenize='unicode61'" in fts_norm
            and bool(insert_sql)
            and "values ('delete'" in delete_norm.replace("values(", "values (")
            and "values ('delete'" in update_norm.replace("values(", "values (")
            and "fts5vocab('nodes_fts', 'col')" in vocab_norm.replace(",", ", ").replace("  ", " ")
        )
        return {
            "mode": "external-content" if is_external else "legacy-content",
            "needs_migration": not is_external,
            "has_content_shadow_table": has_content_shadow,
            "columns": columns,
            "node_count": node_count,
            "fts_docsize_count": docsize_count,
            "fts_sql": fts_sql,
            "vocab_sql": vocab_sql or None,
        }

    def _rebuild_nodes_fts_external_content(self) -> None:
        """Drop and recreate ``nodes_fts`` as external-content FTS5 inside caller's txn."""

        for statement in (
            "DROP TRIGGER IF EXISTS nodes_fts_insert",
            "DROP TRIGGER IF EXISTS nodes_fts_delete",
            "DROP TRIGGER IF EXISTS nodes_fts_update",
            "DROP TABLE IF EXISTS nodes_fts_vocab",
            "DROP TABLE IF EXISTS nodes_fts",
            *_NODES_FTS_EXTERNAL_CREATE_STATEMENTS,
            "INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild')",
            "INSERT INTO nodes_fts(nodes_fts) VALUES('integrity-check')",
        ):
            self._conn.execute(statement)

    def migrate_nodes_fts_external_content(
        self,
        *,
        vacuum_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
        max_vacuum_pages: int | None = None,
    ) -> dict[str, Any]:
        """Convert ``nodes_fts`` to external-content FTS5 and verify integrity.

        Idempotent: when ``nodes_fts`` is already external-content, performs zero
        writes. Otherwise atomically recreates ``nodes_fts``, ``nodes_fts_vocab``,
        and triggers, runs ``rebuild`` and ``integrity-check``, and cooperatively
        reclaims freed pages via ``incremental_vacuum`` when ``auto_vacuum = 2``.
        """

        if self._conn.in_transaction:
            raise RuntimeError("cannot migrate nodes_fts inside an active transaction")
        step_pages = int(vacuum_pages)
        if step_pages < 1:
            raise ValueError("vacuum_pages must be positive")
        remaining = None if max_vacuum_pages is None else int(max_vacuum_pages)
        if remaining is not None and remaining < 1:
            raise ValueError("max_vacuum_pages must be positive")

        before = self.nodes_fts_status()
        if not before["needs_migration"]:
            return {
                "migrated": False,
                "integrity_checked": False,
                "before": before,
                "after": before,
                "vacuum": {
                    "freed_pages": 0,
                    "freed_bytes": 0,
                    "batches": 0,
                    "status": self.storage_vacuum_status(),
                },
            }

        with self.transaction(immediate=True):
            self._rebuild_nodes_fts_external_content()

        vacuum = self._reclaim_freelist_pages(
            vacuum_pages=step_pages,
            max_vacuum_pages=remaining,
        )
        after = self.nodes_fts_status()
        return {
            "migrated": True,
            "integrity_checked": True,
            "before": before,
            "after": after,
            "vacuum": vacuum,
        }

    def _reclaim_freelist_pages(
        self,
        *,
        vacuum_pages: int,
        max_vacuum_pages: int | None,
    ) -> dict[str, Any]:
        """Cooperatively reclaim freelist pages via incremental_vacuum when enabled."""

        freed_total = 0
        vacuum_batches = 0
        remaining = max_vacuum_pages
        vac_status = self.storage_vacuum_status()
        if vac_status["auto_vacuum"] == 2 and vac_status["freelist_count"] > 0:
            while True:
                chunk_pages = vacuum_pages if remaining is None else min(vacuum_pages, remaining)
                if chunk_pages < 1:
                    break
                step = self.incremental_vacuum(pages=chunk_pages)
                freed = int(step["freed_pages"])
                if freed == 0:
                    break
                vacuum_batches += 1
                freed_total += freed
                if remaining is not None:
                    remaining -= freed
                    if remaining <= 0:
                        break
                if step["freelist_after"] <= 0:
                    break
            vac_status = self.storage_vacuum_status()
        return {
            "freed_pages": freed_total,
            "freed_bytes": freed_total * vac_status["page_size"],
            "batches": vacuum_batches,
            "status": vac_status,
        }

    def connections_index_status(self) -> dict[str, Any]:
        """Read-only inspection of ``idx_connections_type`` schema and row distribution."""

        row = self._conn.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'index' AND tbl_name = 'connections' AND name = 'idx_connections_type'
            """
        ).fetchone()
        index_sql = str(row["sql"]) if row is not None and row["sql"] is not None else None
        counts_row = self._conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN type = 'related' THEN 1 ELSE 0 END) AS related_count
            FROM connections
            """
        ).fetchone()
        total = int(counts_row["total"] or 0) if counts_row is not None else 0
        related = int(counts_row["related_count"] or 0) if counts_row is not None else 0
        non_related = total - related

        if index_sql is None:
            mode = "missing"
        else:
            norm = " ".join(index_sql.lower().split())
            norm_compact = (
                norm.replace(" != ", "!=")
                .replace(" <> ", "<>")
                .replace(", ", ",")
            )
            has_expected_cols = "(type,source_id,target_id)" in norm_compact
            is_partial = (
                has_expected_cols
                and " where " in f" {norm} "
                and ("type!='related'" in norm_compact or "type<>'related'" in norm_compact)
            )
            mode = "partial" if is_partial else "legacy-full"

        return {
            "index_name": "idx_connections_type",
            "mode": mode,
            "needs_migration": mode != "partial",
            "index_sql": index_sql,
            "total_connections": total,
            "related_connections": related,
            "non_related_connections": non_related,
        }

    def migrate_connections_type_index(
        self,
        *,
        vacuum_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
        max_vacuum_pages: int | None = None,
    ) -> dict[str, Any]:
        """Convert ``idx_connections_type`` to a partial index excluding ``type = 'related'``.

        Idempotent: when ``idx_connections_type`` is already partial, performs zero
        writes. Otherwise atomically drops and recreates ``idx_connections_type``
        with ``WHERE type != 'related'`` and cooperatively reclaims freed pages via
        ``incremental_vacuum`` when ``auto_vacuum = 2``.
        """

        if self._conn.in_transaction:
            raise RuntimeError(
                "cannot migrate idx_connections_type inside an active transaction"
            )
        step_pages = int(vacuum_pages)
        if step_pages < 1:
            raise ValueError("vacuum_pages must be positive")
        remaining = None if max_vacuum_pages is None else int(max_vacuum_pages)
        if remaining is not None and remaining < 1:
            raise ValueError("max_vacuum_pages must be positive")

        before = self.connections_index_status()
        if not before["needs_migration"]:
            return {
                "migrated": False,
                "before": before,
                "after": before,
                "vacuum": {
                    "freed_pages": 0,
                    "freed_bytes": 0,
                    "batches": 0,
                    "status": self.storage_vacuum_status(),
                },
            }

        with self.transaction(immediate=True):
            self._conn.execute("DROP INDEX IF EXISTS idx_connections_type")
            self._conn.execute(
                """
                CREATE INDEX idx_connections_type
                    ON connections(type, source_id, target_id)
                    WHERE type != 'related'
                """
            )

        vacuum = self._reclaim_freelist_pages(
            vacuum_pages=step_pages,
            max_vacuum_pages=remaining,
        )
        after = self.connections_index_status()
        return {
            "migrated": True,
            "before": before,
            "after": after,
            "vacuum": vacuum,
        }

    # ------------------------------------------------------------------
    # SQLite freelist & incremental vacuum
    # ------------------------------------------------------------------

    def storage_vacuum_status(self) -> dict[str, Any]:
        """Read-only snapshot of SQLite page, freelist, and auto_vacuum state."""

        auto_vacuum = int(self._conn.execute("PRAGMA auto_vacuum").fetchone()[0])
        page_size = int(self._conn.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(self._conn.execute("PRAGMA page_count").fetchone()[0])
        freelist_count = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
        db_size_bytes: int | None = None
        if str(self.db_path) != ":memory:":
            try:
                db_size_bytes = int(self.db_path.stat().st_size)
            except OSError:
                db_size_bytes = None
        return {
            "auto_vacuum": auto_vacuum,
            "auto_vacuum_mode": AUTO_VACUUM_MODE_NAMES.get(auto_vacuum, str(auto_vacuum)),
            "page_size": page_size,
            "page_count": page_count,
            "freelist_count": freelist_count,
            "freelist_bytes": freelist_count * page_size,
            "page_bytes": page_count * page_size,
            "db_size_bytes": db_size_bytes,
        }

    def has_reclaimable_freelist_pages(self, *, min_pages: int = 1) -> bool:
        """Fast read-only probe: True iff auto_vacuum is INCREMENTAL and freelist >= min_pages."""

        threshold = max(1, int(min_pages))
        auto_vacuum = int(self._conn.execute("PRAGMA auto_vacuum").fetchone()[0])
        if auto_vacuum != 2:
            return False
        freelist_count = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
        return freelist_count >= threshold

    def incremental_vacuum(
        self, *, pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    ) -> dict[str, Any]:
        """Reclaim up to ``pages`` freelist pages cooperatively when ``auto_vacuum = 2``.

        Performs zero writes when ``auto_vacuum != 2`` or ``freelist_count == 0``.
        Always drains the PRAGMA cursor so SQLite reclaims up to ``pages`` pages
        per call rather than stopping after a single page.
        """

        step_pages = int(pages)
        if step_pages < 1:
            raise ValueError("pages must be positive")
        auto_vacuum = int(self._conn.execute("PRAGMA auto_vacuum").fetchone()[0])
        page_size = int(self._conn.execute("PRAGMA page_size").fetchone()[0])
        freelist_before = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
        if auto_vacuum != 2 or freelist_before <= 0:
            return {
                "auto_vacuum": auto_vacuum,
                "auto_vacuum_mode": AUTO_VACUUM_MODE_NAMES.get(auto_vacuum, str(auto_vacuum)),
                "page_size": page_size,
                "freelist_before": freelist_before,
                "freelist_after": freelist_before,
                "freed_pages": 0,
                "freed_bytes": 0,
            }
        self._conn.execute(f"PRAGMA incremental_vacuum({step_pages})").fetchall()
        freelist_after = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
        freed_pages = max(0, freelist_before - freelist_after)
        return {
            "auto_vacuum": auto_vacuum,
            "auto_vacuum_mode": AUTO_VACUUM_MODE_NAMES.get(auto_vacuum, str(auto_vacuum)),
            "page_size": page_size,
            "freelist_before": freelist_before,
            "freelist_after": freelist_after,
            "freed_pages": freed_pages,
            "freed_bytes": freed_pages * page_size,
        }

    def vacuum_store(self, *, enable_incremental: bool = True) -> dict[str, Any]:
        """Compact the store with ``VACUUM``, optionally switching to ``auto_vacuum = INCREMENTAL``.

        Must be called outside an open transaction. Truncates the WAL afterwards
        so reclaimed pages shrink the main SQLite file on disk immediately, and
        clears rowid-keyed caches that ``VACUUM`` can renumber.
        """

        if self._conn.in_transaction:
            raise RuntimeError("cannot run VACUUM inside an active transaction")
        before = self.storage_vacuum_status()
        if enable_incremental and before["auto_vacuum"] != 2:
            self._conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        self._conn.execute("VACUUM")
        journal_mode = str(self._conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        if journal_mode == "wal":
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        # VACUUM can reassign implicit rowids on tables without INTEGER PRIMARY KEY.
        if hasattr(self, "_hub_suppression_cache"):
            self._hub_suppression_cache = None
        self._connection_weight_indexes_cache = None
        after = self.storage_vacuum_status()
        return {
            "before": before,
            "after": after,
            "freed_pages": max(0, before["page_count"] - after["page_count"]),
            "freed_bytes": max(0, before["page_bytes"] - after["page_bytes"]),
        }

    def update_retrieval_weights(
        self,
        scope: str,
        *,
        bm25_signal: float = 0.0,
        vector_signal: float = 0.0,
        graph_signal: float = 0.0,
        scope_floors: Mapping[str, RetrievalPolicyFloors | None] | None = None,
    ) -> RetrievalWeights:
        current = self.get_retrieval_weights(scope)
        updated = RetrievalWeights(
            scope=scope,
            bm25=max(0.0, current.bm25 + current.learning_rate * bm25_signal),
            vector=max(0.0, current.vector + current.learning_rate * vector_signal),
            graph=max(0.0, current.graph + current.learning_rate * graph_signal),
            learning_rate=current.learning_rate,
            updated_at=current.updated_at,
        ).normalized()
        if scope_floors is None:
            updated = self.apply_retrieval_weight_floors(scope, updated)
        else:
            updated = self._apply_applicable_floors(scope, updated, scope_floors[scope])
        return self.set_retrieval_weights(
            scope,
            bm25=updated.bm25,
            vector=updated.vector,
            graph=updated.graph,
            learning_rate=updated.learning_rate,
        )

    def apply_retrieval_weight_floors(
        self,
        scope: str,
        weights: RetrievalWeights,
    ) -> RetrievalWeights:
        """Return normalized weights with active scope-family floors applied."""

        _, effective = self.evaluate_retrieval_weight_floors(scope, weights)
        return effective

    def evaluate_retrieval_weight_floors(
        self,
        scope: str,
        weights: RetrievalWeights,
    ) -> tuple[RetrievalPolicyFloors | None, RetrievalWeights]:
        """Read applicable floors and effective weights from the same evidence."""

        floors = self.applicable_retrieval_weight_floors(scope)
        return floors, self._apply_applicable_floors(scope, weights, floors)

    def applicable_retrieval_weight_floors(self, scope: str) -> RetrievalPolicyFloors | None:
        floors = self.config.retrieval_policy_floors.get(_scope_family(scope))
        if floors is None:
            return None

        vector_min = (
            floors.vector_min
            if floors.vector_min > 0.0 and self._has_vector_evidence(scope) else 0.0
        )
        graph_min = (
            floors.graph_min
            if floors.graph_min > 0.0 and self._has_graph_evidence(scope) else 0.0
        )
        # bm25 is a lexical channel that is always available, so its floor is
        # enforced unconditionally (no evidence gate). Without it, winner-take-all
        # feedback (feedback._method_signals) drives bm25 to 0 and exact-keyword /
        # identifier recall stops contributing to ranking.
        bm25_min = floors.bm25_min
        return RetrievalPolicyFloors(
            # A BM25 surplus can move only to a channel with an active minimum.
            bm25_max=floors.bm25_max if vector_min > 0.0 or graph_min > 0.0 else 1.0,
            vector_min=vector_min,
            graph_min=graph_min,
            bm25_min=bm25_min,
        )

    def _apply_applicable_floors(
        self, scope: str, weights: RetrievalWeights, floors: RetrievalPolicyFloors | None,
    ) -> RetrievalWeights:
        normalized = weights.normalized()
        if floors is None or not (floors.vector_min or floors.graph_min or floors.bm25_min):
            return normalized

        values = {
            "bm25": normalized.bm25,
            "vector": normalized.vector,
            "graph": normalized.graph,
        }
        minimum = {"bm25": floors.bm25_min, "vector": floors.vector_min, "graph": floors.graph_min}

        for target in ("vector", "graph", "bm25"):
            self._lift_retrieval_weight(values, minimum, target)

        bm25_surplus = max(0.0, values["bm25"] - floors.bm25_max)
        if bm25_surplus > _WEIGHT_EPSILON:
            for target in ("vector", "graph"):
                if minimum[target] <= 0.0:
                    continue
                values["bm25"] -= bm25_surplus
                values[target] += bm25_surplus
                break

        floored = RetrievalWeights(
            scope=scope,
            bm25=max(0.0, values["bm25"]),
            vector=max(0.0, values["vector"]),
            graph=max(0.0, values["graph"]),
            learning_rate=normalized.learning_rate,
            updated_at=normalized.updated_at,
        ).normalized()
        return floored

    @staticmethod
    def _lift_retrieval_weight(
        values: dict[str, float],
        minimum: dict[str, float],
        target: str,
    ) -> None:
        deficit = max(0.0, minimum[target] - values[target])
        if deficit <= _WEIGHT_EPSILON:
            return
        for donor in ("bm25", "graph", "vector"):
            if donor == target or deficit <= _WEIGHT_EPSILON:
                continue
            available = max(0.0, values[donor] - minimum[donor])
            taken = min(deficit, available)
            values[donor] -= taken
            values[target] += taken
            deficit -= taken

    def _has_vector_evidence(self, scope: str) -> bool:
        """Whether ``scope`` has anything for the vector channel to match on.

        True for either storage shape, so the weight floors keep answering the
        same question across the rollout: a scope whose nodes are chunked but
        whose legacy column was dropped still has vector evidence, and a scope
        on a pre-v6 file still has it through the JSON column.
        """

        if self._node_embedding_column_present():
            row = self._conn.execute(
                """
                SELECT 1
                FROM nodes
                WHERE scope = ? AND decayed = 0 AND embedding IS NOT NULL
                LIMIT 1
                """,
                (scope,),
            ).fetchone()
            if row is not None:
                return True
        if not self._chunk_table_present():
            return False
        row = self._conn.execute(
            f"""
            SELECT 1
            FROM {CHUNK_EMBEDDING_TABLE} c
            JOIN nodes n ON n.id = c.node_id
            WHERE n.scope = ? AND n.decayed = 0
            LIMIT 1
            """,
            (scope,),
        ).fetchone()
        return row is not None

    def _has_graph_evidence(self, scope: str) -> bool:
        """Whether an active scoped node has a semantic edge to an active node."""
        relation = current_relation_sql("c")
        row = self._conn.execute(
            f"""
            SELECT 1
            FROM nodes selected
            WHERE selected.scope = ? AND selected.decayed = 0
              AND (
                EXISTS (
                    SELECT 1 FROM connections c
                    JOIN nodes target ON target.id = c.target_id
                    WHERE c.source_id = selected.id AND target.decayed = 0
                      AND {relation}
                )
                OR EXISTS (
                    SELECT 1 FROM connections c
                    JOIN nodes source ON source.id = c.source_id
                    WHERE c.target_id = selected.id AND source.decayed = 0
                      AND {relation}
                )
              )
            LIMIT 1
            """,
            (scope,),
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Query anchors (schema v7)
    #
    # Thin table access only: rows in, dataclasses out, no policy. Which
    # anchor an incoming query reinforces, how much weight one grounded
    # consumption is worth, and when an anchor has gone stale all live in
    # living_memory.query_anchors. The one exception is deliberate and is
    # documented on _insert_connection: corrections and verified exact copies
    # re-point anchor edges in the same transaction.
    # ------------------------------------------------------------------

    def get_query_anchor(self, anchor_id: str) -> QueryAnchor | None:
        if not self._anchor_tables_present():
            return None
        row = self._conn.execute(
            f"SELECT * FROM {QUERY_ANCHOR_TABLE} WHERE id = ?",
            (str(anchor_id),),
        ).fetchone()
        return None if row is None else _query_anchor_from_row(row)

    def get_query_anchor_states(
        self, anchor_ids: Iterable[str], *, historical_ids: set[str],
    ) -> dict[str, QueryAnchorState]:
        """Validate selected rows without transferring or unpacking their vectors."""
        states = {}
        if not self._anchor_tables_present():
            return states
        # The covering layout includes encoder_id. Older snapshots may lack it.
        encoder = "encoder_id" if self.has_covering_anchor_layout_index() or self._anchor_has_encoder() else "NULL"
        for batch in _node_read_batches(anchor_ids, batch_size=self._variable_batch_size()):
            # Reuse ID bindings so even a mixed batch only reads historical text.
            params = {f"a{i}": key for i, key in enumerate(batch)}
            ids = ",".join(f":{name}" for name in params)
            historical = [f":{name}" for name, key in params.items() if key in historical_ids]
            text = f"CASE WHEN id IN ({','.join(historical)}) THEN query END" if historical else "NULL"
            rows = self._conn.execute(
                f"""SELECT id, scope, decayed, {encoder}, {text}, created_at, updated_at,
                           dimensions, CASE WHEN typeof(embedding) = 'blob' THEN length(embedding) END,
                           reinforcement_count, usefulness_score
                    FROM {QUERY_ANCHOR_TABLE} WHERE id IN ({ids})""",
                params,
            )
            for key, scope, decayed, space, query, created, updated, dims, size, count, score in rows:
                # Preserve full-row decoding errors, including for historical vectors.
                if size is None:
                    raise TypeError("expected an embedding blob")
                _check_embedding_size(size, int(dims))
                int(count)
                float(score)
                states[str(key)] = QueryAnchorState(
                    str(key), str(scope), bool(decayed), space, _optional_str(query),
                    str(created), str(updated),
                )
        return states

    def has_query_anchor(self, scope: str, fingerprint: str) -> bool:
        """Test exact identity, including decayed anchors, without reading the payload."""

        if not self._anchor_tables_present():
            return False
        return self._conn.execute(
            f"SELECT 1 FROM {QUERY_ANCHOR_TABLE} WHERE scope = ? AND fingerprint = ?",
            (normalize_scope(scope), str(fingerprint)),
        ).fetchone() is not None

    def find_query_anchor(self, scope: str, fingerprint: str) -> QueryAnchor | None:
        """Exact-identity lookup on the ``UNIQUE(scope, fingerprint)`` key."""

        if not self._anchor_tables_present():
            return None
        row = self._conn.execute(
            f"SELECT * FROM {QUERY_ANCHOR_TABLE} WHERE scope = ? AND fingerprint = ?",
            (normalize_scope(scope), str(fingerprint)),
        ).fetchone()
        return None if row is None else _query_anchor_from_row(row)

    def insert_query_anchor(
        self,
        *,
        scope: str,
        query: str,
        fingerprint: str,
        embedding: Sequence[float],
        now: str | None = None,
        usefulness_score: float = 0.0,
        anchor_id: str | None = None,
    ) -> QueryAnchor:
        """Insert one anchor. Raises ``sqlite3.IntegrityError`` on a repeat key.

        ``scope`` is normalized on the way in, exactly as :meth:`_insert_node`
        normalizes a node's. An anchor stored under a raw scope string that the
        scoped reads normalize differently would be invisible to every one of
        them — written, counted, and never matched.
        """

        vector = [float(value) for value in embedding]
        if not vector:
            raise ValueError("anchor embedding must not be empty")
        stamp = now or _utc_now()
        new_id = str(anchor_id) if anchor_id else new_ulid()
        normalized_scope = normalize_scope(scope)
        query_text = str(query)
        packed = pack_chunk_embedding(vector)
        encoder_id = embedding.encoder_id if isinstance(embedding, EncodedVector) else None
        with self.transaction():
            row = self._conn.execute(
                f"""
                INSERT INTO {QUERY_ANCHOR_TABLE} (
                    id, scope, query, fingerprint, dimensions, embedding, encoder_id,
                    reinforcement_count, usefulness_score, decayed, decay_reason,
                    first_seen, last_matched_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, 0, NULL, ?, ?, ?, ?)
                RETURNING *, rowid AS _delta_rowid,
                    (SELECT CAST(value AS INTEGER) FROM metadata WHERE key = 'query_anchor_revision') AS _delta_pre_rev
                """,
                (
                    new_id,
                    normalized_scope,
                    query_text,
                    str(fingerprint),
                    len(vector),
                    packed,
                    encoder_id,
                    float(usefulness_score),
                    stamp,
                    stamp,
                    stamp,
                    stamp,
                ),
            ).fetchone()
            if row is not None and row["_delta_pre_rev"] is not None:
                pre_rev = int(row["_delta_pre_rev"])
                self._stage_anchor_delta(
                    AnchorCorpusDelta(
                        pre_query_revision=pre_rev,
                        post_query_revision=pre_rev + 1,
                        rows=(
                            AnchorMutationRow(
                                anchor_id=new_id,
                                rowid=int(row["_delta_rowid"]),
                                scope=normalized_scope,
                                query=query_text,
                                old_encoder_id=None,
                                old_dimensions=None,
                                new_encoder_id=encoder_id,
                                new_dimensions=len(vector),
                                blob=packed,
                            ),
                        ),
                    )
                )
        if row is None:  # pragma: no cover - insert just succeeded
            raise RuntimeError("query anchor insert failed")
        return _query_anchor_from_row(row)

    def reinforce_query_anchor(
        self,
        anchor_id: str,
        *,
        now: str | None = None,
        usefulness_delta: float = 0.0,
    ) -> QueryAnchor | None:
        """Bump reinforcement, refresh freshness, and revive a decayed anchor.

        Reinforcement revives an explicitly decayed anchor with every edge it
        had learned intact.
        """

        if not self._anchor_tables_present():
            return None
        stamp = now or _utc_now()
        with self.transaction():
            changes_before = self._conn.total_changes
            row = self._conn.execute(
                f"""
                UPDATE {QUERY_ANCHOR_TABLE}
                SET reinforcement_count = reinforcement_count + 1,
                    usefulness_score = usefulness_score + ?,
                    decayed = 0,
                    decay_reason = NULL,
                    last_matched_at = ?,
                    updated_at = ?
                WHERE id = ?
                RETURNING *, rowid AS _delta_rowid,
                    (SELECT CAST(value AS INTEGER) FROM metadata WHERE key = 'query_anchor_revision') AS _delta_pre_rev
                """,
                (float(usefulness_delta), stamp, stamp, str(anchor_id)),
            ).fetchone()
            if (
                row is not None
                and self._conn.total_changes - changes_before >= 2
                and row["_delta_pre_rev"] is not None
            ):
                pre_rev = int(row["_delta_pre_rev"])
                self._stage_anchor_delta(
                    AnchorCorpusDelta(
                        pre_query_revision=pre_rev,
                        post_query_revision=pre_rev + 1,
                        rows=(
                            AnchorMutationRow(
                                anchor_id=str(row["id"]),
                                rowid=int(row["_delta_rowid"]),
                                scope=str(row["scope"]),
                                query=str(row["query"]),
                                old_encoder_id=None,
                                old_dimensions=None,
                                new_encoder_id=_row_value(row, "encoder_id"),
                                new_dimensions=int(row["dimensions"]),
                                blob=bytes(row["embedding"]),
                            ),
                        ),
                    )
                )
        return None if row is None else _query_anchor_from_row(row)

    def decay_query_anchor(
        self, anchor_id: str, reason: str, *, now: str | None = None
    ) -> QueryAnchor | None:
        """Soft-delete one anchor, keeping its row and its edges."""

        if not self._anchor_tables_present():
            return None
        stamp = now or _utc_now()
        with self.transaction():
            changes_before = self._conn.total_changes
            row = self._conn.execute(
                f"""
                UPDATE {QUERY_ANCHOR_TABLE}
                SET decayed = 1, decay_reason = ?, updated_at = ?
                WHERE id = ?
                RETURNING *, rowid AS _delta_rowid,
                    (SELECT CAST(value AS INTEGER) FROM metadata WHERE key = 'query_anchor_revision') AS _delta_pre_rev
                """,
                (str(reason), stamp, str(anchor_id)),
            ).fetchone()
            if (
                row is not None
                and self._conn.total_changes - changes_before >= 2
                and row["_delta_pre_rev"] is not None
            ):
                pre_rev = int(row["_delta_pre_rev"])
                self._stage_anchor_delta(
                    AnchorCorpusDelta(
                        pre_query_revision=pre_rev,
                        post_query_revision=pre_rev + 1,
                        rows=(
                            AnchorMutationRow(
                                anchor_id=str(row["id"]),
                                rowid=int(row["_delta_rowid"]),
                                scope=str(row["scope"]),
                                query=str(row["query"]),
                                old_encoder_id=_row_value(row, "encoder_id"),
                                old_dimensions=int(row["dimensions"]),
                                new_encoder_id=None,
                                new_dimensions=None,
                                blob=None,
                            ),
                        ),
                    )
                )
        return None if row is None else _query_anchor_from_row(row)

    def list_query_anchors(
        self,
        *,
        scope: str | None = None,
        include_decayed: bool = False,
        limit: int | None = None,
    ) -> list[QueryAnchor]:
        if not self._anchor_tables_present():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(normalize_scope(scope))
        if not include_decayed:
            clauses.append("decayed = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        suffix = ""
        if limit is not None:
            suffix = " LIMIT ?"
            params.append(int(limit))
        rows = self._conn.execute(
            f"""
            SELECT * FROM {QUERY_ANCHOR_TABLE}
            {where}
            ORDER BY last_matched_at DESC, created_at DESC
            {suffix}
            """,
            params,
        ).fetchall()
        return [_query_anchor_from_row(row) for row in rows]

    def _anchor_has_encoder(self) -> bool:
        return any(row[1] == "encoder_id" for row in self._conn.execute("PRAGMA table_info(query_anchors)"))

    def _anchor_space_filter(
        self, space: tuple[str | None, bool] | None,
    ) -> tuple[str, tuple[str | None, ...]]:
        if space is None:
            return "", ()
        encoder, compatible = space
        if not self._anchor_has_encoder():
            return ("" if (encoder is None) == compatible else " AND 0"), ()
        operator = "IS" if compatible else "IS NOT"
        return f" AND encoder_id {operator} ?", (encoder,)

    def has_scoped_anchor_text_revisions(self) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM metadata WHERE key = ?", (_ANCHOR_TEXT_SCOPED,)
        ).fetchone() is not None

    def foreign_anchor_text_revision(self, encoder: str, scope: str | None = None) -> int:
        """Probe scoped counters excluding ``encoder`` (one scope or all scopes)."""
        if scope is not None:
            return self._conn.execute(
                """WITH partition(prefix) AS (SELECT ? || hex(?))
                   SELECT COALESCE(SUM(value), 0) FROM partition CROSS JOIN metadata
                   WHERE key >= prefix || ':' AND key < prefix || ';' AND key != prefix || '::' || ?""",
                (_ANCHOR_TEXT_SCOPED, scope, encoder),
            ).fetchone()[0]
        return self._conn.execute(
            """SELECT COALESCE(SUM(value), 0) FROM metadata
               WHERE key >= ? AND key < ?
                 AND NOT (instr(key, '::') > 0 AND substr(key, instr(key, '::') + 2) = ?)""",
            (_ANCHOR_TEXT_SCOPED, _ANCHOR_TEXT_PREFIX + "0", encoder),
        ).fetchone()[0]

    def unlabelled_anchor_vector_revision(self) -> int | None:
        """Combine the two monotonic counters in one snapshot, or defer to the legacy reader."""
        row = self._conn.execute(
            "SELECT CAST(m.value AS INTEGER) + CAST(v.value AS INTEGER) "
            "FROM metadata AS m, metadata AS v WHERE m.key = ? AND v.key = 'unlabelled_anchor_vector_revision'",
            (_ANCHOR_TEXT_PREFIX,),
        ).fetchone()
        return row[0] if row else None

    def live_anchor_scopes(self) -> list[str]:
        """Enumerate broad index partitions without fetching question text."""
        return [row[0] for row in self._conn.execute(
            """WITH RECURSIVE scopes(scope) AS (
                   SELECT MIN(scope) FROM query_anchors WHERE decayed = 0
                   UNION ALL
                   SELECT (SELECT MIN(scope) FROM query_anchors
                           WHERE decayed = 0 AND scope > scopes.scope)
                   FROM scopes WHERE scope IS NOT NULL
               ) SELECT scope FROM scopes WHERE scope IS NOT NULL"""
        )]

    def iter_foreign_anchor_queries(
        self, encoder_id: str, scopes: Sequence[str] | None,
    ) -> Iterator[tuple[str, str]]:
        """Source questions available for bounded cross-space candidate discovery."""
        if not self._anchor_tables_present():
            return
        if scopes is not None and not scopes:
            return
        if (
            scopes is not None
            and encoder_id is not None
            and self._anchor_has_encoder()
            and self.has_covering_anchor_layout_index()
            and 3 * (len(scopes) + 1) <= self._variable_batch_size()
        ):
            scope_tuple = tuple(scopes)
            placeholders = ",".join("?" for _ in scope_tuple)
            sql = (
                f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
                f" WHERE decayed = 0 AND scope IN ({placeholders}) AND encoder_id IS NULL"
                f" UNION ALL "
                f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
                f" WHERE decayed = 0 AND scope IN ({placeholders}) AND encoder_id < ?"
                f" UNION ALL "
                f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
                f" WHERE decayed = 0 AND scope IN ({placeholders}) AND encoder_id > ?"
            )
            params: tuple[Any, ...] = (
                *scope_tuple,
                *scope_tuple, encoder_id,
                *scope_tuple, encoder_id,
            )
            for anchor_id, text in self._conn.execute(sql, params):
                yield anchor_id, text
            return
        condition, params = self._anchor_space_filter((encoder_id, False))
        if scopes is not None:
            condition += f" AND scope IN ({','.join('?' for _ in scopes)})"
        for anchor_id, text in self._conn.execute(
            "SELECT id, query FROM query_anchors WHERE decayed = 0" + condition,
            (*params, *(scopes or ())),
        ):
            yield anchor_id, text

    def list_pending_query_anchors(
        self,
        encoder_id: str,
        *,
        scopes: Sequence[str] | None = None,
        limit: int = 32,
        after: str | None = None,
    ) -> list[tuple[str, str]]:
        """Live anchors needing an embedding in ``encoder_id``, as ``(id, query)``."""
        if not encoder_id or limit <= 0 or not self._anchor_tables_present() or not self._anchor_has_encoder():
            return []
        enc = str(encoder_id)
        scope_list: list[str] | None = None
        if scopes is not None:
            scope_list = [normalize_scope(scope) for scope in scopes]
            if not scope_list:
                return []
        has_covering = self.has_covering_anchor_layout_index()
        use_union = (
            scope_list is not None
            and has_covering
            and 3 * (len(scope_list) + 2) + 1 <= self._variable_batch_size()
        )
        if use_union:
            assert scope_list is not None
            placeholders = ",".join("?" for _ in scope_list)
            scope_tuple = tuple(scope_list)

            def fetch(extra: str, extra_params: tuple[Any, ...], remaining: int) -> list[tuple[str, str]]:
                extra_sql = f" AND {extra}" if extra else ""
                sql = (
                    f"SELECT id, query FROM ("
                    f"  SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
                    f"  WHERE decayed = 0 AND scope IN ({placeholders}) AND encoder_id IS NULL{extra_sql}"
                    f"  UNION ALL"
                    f"  SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
                    f"  WHERE decayed = 0 AND scope IN ({placeholders}) AND encoder_id < ?{extra_sql}"
                    f"  UNION ALL"
                    f"  SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
                    f"  WHERE decayed = 0 AND scope IN ({placeholders}) AND encoder_id > ?{extra_sql}"
                    f") ORDER BY id ASC LIMIT ?"
                )
                qparams = (
                    *scope_tuple, *extra_params,
                    *scope_tuple, enc, *extra_params,
                    *scope_tuple, enc, *extra_params,
                    remaining,
                )
                return [
                    (str(row[0]), str(row[1]))
                    for row in self._conn.execute(sql, qparams)
                ]
        else:
            clauses = ["decayed = 0", "encoder_id IS NOT ?"]
            params: list[Any] = [enc]
            if scope_list is not None:
                placeholders = ",".join("?" for _ in scope_list)
                clauses.append(f"scope IN ({placeholders})")
                params.extend(scope_list)
            index_hint = " INDEXED BY idx_query_anchors_scope_active" if has_covering else ""

            def fetch(extra: str, extra_params: tuple[Any, ...], remaining: int) -> list[tuple[str, str]]:
                where = " AND ".join((*clauses, extra)) if extra else " AND ".join(clauses)
                return [
                    (str(row[0]), str(row[1]))
                    for row in self._conn.execute(
                        f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}{index_hint} WHERE {where} ORDER BY id ASC LIMIT ?",
                        (*params, *extra_params, remaining),
                    )
                ]

        if after is None:
            return fetch("", (), int(limit))
        rows = fetch("id > ?", (str(after),), int(limit))
        if len(rows) < int(limit):
            rows.extend(fetch("id <= ?", (str(after),), int(limit) - len(rows)))
        return rows

    def refresh_query_anchor_embeddings(
        self,
        updates: Sequence[tuple[str, str, Sequence[float]]],
        *,
        encoder_id: str,
        now: str | None = None,
    ) -> set[str]:
        """Persist refreshed vectors for active, unchanged foreign/unlabelled anchors."""
        if not updates or not encoder_id or not self._anchor_tables_present() or not self._anchor_has_encoder():
            return set()
        encoder = str(encoder_id)
        stamp = now or _utc_now()
        prepared: list[tuple[str, str, int, bytes]] = []
        for anchor_id, expected_query, embedding in updates:
            if not (isinstance(embedding, EncodedVector) and embedding.encoder_id == encoder):
                continue
            vector = [float(value) for value in embedding]
            if not vector:
                continue
            prepared.append((str(anchor_id), str(expected_query), len(vector), pack_chunk_embedding(vector)))
        if not prepared:
            return set()
        updated: set[str] = set()
        with self.transaction(immediate=True):
            capture_delta = self._pending_deltas is not None
            existing: dict[str, tuple[int, str, str | None, int]] = {}
            pre_query_rev: int | None = None
            applied_rows: list[AnchorMutationRow] = []
            if capture_delta:
                candidate_ids = list(dict.fromkeys(item[0] for item in prepared))
                step = self._variable_batch_size()
                for offset in range(0, len(candidate_ids), step):
                    chunk = candidate_ids[offset:offset + step]
                    placeholders = ",".join("?" for _ in chunk)
                    for row in self._conn.execute(
                        f"SELECT id, rowid, scope, encoder_id, dimensions FROM {QUERY_ANCHOR_TABLE} "
                        f"WHERE id IN ({placeholders}) AND decayed = 0",
                        chunk,
                    ):
                        existing[str(row[0])] = (
                            int(row[1]),
                            str(row[2]),
                            None if row[3] is None else str(row[3]),
                            int(row[4]),
                        )
                pre_query_rev = self.query_anchor_revision()
            for anchor_id, expected_query, dimensions, blob in prepared:
                cursor = self._conn.execute(
                    f"""
                    UPDATE {QUERY_ANCHOR_TABLE}
                    SET embedding = ?, dimensions = ?, encoder_id = ?, updated_at = ?
                    WHERE id = ? AND query = ? AND decayed = 0
                      AND (encoder_id IS NULL OR encoder_id != ?)
                    """,
                    (blob, dimensions, encoder, stamp, anchor_id, expected_query, encoder),
                )
                if cursor.rowcount > 0:
                    updated.add(anchor_id)
                    if capture_delta:
                        meta = existing.get(anchor_id)
                        if meta is not None:
                            applied_rows.append(
                                AnchorMutationRow(
                                    anchor_id=anchor_id,
                                    rowid=meta[0],
                                    scope=meta[1],
                                    query=expected_query,
                                    old_encoder_id=meta[2],
                                    old_dimensions=meta[3],
                                    new_encoder_id=encoder,
                                    new_dimensions=dimensions,
                                    blob=blob,
                                )
                            )
            if capture_delta and applied_rows and pre_query_rev is not None:
                post_query_rev = self.query_anchor_revision()
                if post_query_rev == pre_query_rev + len(applied_rows):
                    self._stage_anchor_delta(
                        AnchorCorpusDelta(
                            pre_query_revision=pre_query_rev,
                            post_query_revision=post_query_rev,
                            rows=tuple(applied_rows),
                        )
                    )
        return updated

    def has_covering_anchor_layout_index(self) -> bool:
        """True when ``idx_query_anchors_scope_active`` covers ``(scope, encoder_id, dimensions, id)``."""
        if self._covering_anchor_layout_index_cache is not None:
            return self._covering_anchor_layout_index_cache
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_query_anchors_scope_active'"
        ).fetchone()
        sql = str(row[0] or "") if row is not None else ""
        present = "dimensions" in sql and "encoder_id" in sql
        self._covering_anchor_layout_index_cache = present
        return present

    def query_anchor_vector_layout(
        self,
        dimensions: int,
        *,
        space: tuple[str | None, bool] | None = None,
        include_rowid: bool = False,
    ) -> list[tuple[str, str]] | list[tuple[str, str, int]]:
        """Live ids and scopes in vector scan order, without reading BLOBs."""

        if not self._anchor_tables_present():
            return []
        condition, params = self._anchor_space_filter(space)
        if include_rowid:
            return [
                (str(row[0]), str(row[1]), int(row[2]))
                for row in self._conn.execute(
                    f"SELECT id, scope, rowid FROM {QUERY_ANCHOR_TABLE} "
                    "WHERE decayed = 0 AND dimensions = ?" + condition,
                    (int(dimensions), *params),
                )
            ]
        return [
            (str(row[0]), str(row[1]))
            for row in self._conn.execute(
                f"SELECT id, scope FROM {QUERY_ANCHOR_TABLE} "
                "WHERE decayed = 0 AND dimensions = ?" + condition,
                (int(dimensions), *params),
            )
        ]

    def iter_query_anchor_vectors(
        self,
        scopes: Sequence[str] | None = None,
        *,
        dimensions: int | None = None,
        space: tuple[str | None, bool] | None = None,
        include_decayed: bool = False,
        limit: int | None = None,
    ) -> Iterator[tuple[str, str, int, memoryview]]:
        """Yield ``(anchor_id, scope, dimensions, embedding)`` for live anchors.

        The anchor analogue of :meth:`iter_chunk_embedding_rows`: a bare tuple
        cursor over BLOB views. Space and scope filters apply before vector
        preparation.
        ``dimensions`` is the row's own recorded width, never the BLOB length.
        A requested width filters rows in SQL before their BLOBs are read.

        Yields nothing on a pre-v7 database rather than raising.
        """

        if not self._anchor_tables_present():
            return
        clauses: list[str] = []
        params: list[Any] = []
        if not include_decayed:
            clauses.append("decayed = 0")
        if dimensions is not None:
            clauses.append("dimensions = ?")
            params.append(int(dimensions))
        scope_list = (
            [normalize_scope(scope) for scope in scopes] if scopes is not None else None
        )
        if scope_list is not None:
            if not scope_list:
                return
            placeholders = ",".join("?" for _ in scope_list)
            clauses.append(f"scope IN ({placeholders})")
            params.extend(scope_list)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        condition, encoder_params = self._anchor_space_filter(space)
        where = (where or "WHERE 1") + condition
        params.extend(encoder_params)
        suffix = ""
        if limit is not None:
            suffix = " LIMIT ?"
            params.append(int(limit))
        cursor = self._conn.cursor()
        cursor.row_factory = None
        cursor.execute(
            f"""
            SELECT id, scope, dimensions, embedding
            FROM {QUERY_ANCHOR_TABLE}
            {where}
            {suffix}
            """,
            params,
        )
        while True:
            batch = cursor.fetchmany(512)
            if not batch:
                return
            for anchor_id, scope, dimensions, blob in batch:
                yield str(anchor_id), str(scope), int(dimensions), memoryview(blob)

    def upsert_query_anchor_edge(
        self,
        anchor_id: str,
        target_id: str,
        *,
        weight: float,
        now: str | None = None,
    ) -> QueryAnchorEdge:
        """Accumulate weight onto an anchor -> node edge; never clobber it.

        Anchor weight adds, saturating at 1.0, while structural contributions
        use a maximum. Grounding the same question on the same node again is
        new evidence. ``hits`` keeps counting after weight saturates.
        """

        if not self._anchor_tables_present():
            raise RuntimeError("query anchor tables are absent (pre-v7 database)")
        stamp = now or _utc_now()
        increment = min(1.0, max(0.0, float(weight)))
        with self.transaction():
            row = self._conn.execute(
                f"""
                INSERT INTO {QUERY_ANCHOR_EDGE_TABLE} (
                    anchor_id, target_id, weight, hits, created_at, updated_at
                )
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(anchor_id, target_id) DO UPDATE SET
                    weight = MIN(1.0, {QUERY_ANCHOR_EDGE_TABLE}.weight + excluded.weight),
                    hits = {QUERY_ANCHOR_EDGE_TABLE}.hits + 1,
                    updated_at = excluded.updated_at
                RETURNING *
                """,
                (str(anchor_id), str(target_id), increment, stamp, stamp),
            ).fetchone()
        return _query_anchor_edge_from_row(row)

    def list_query_anchor_edges(
        self,
        *,
        anchor_id: str | None = None,
        target_id: str | None = None,
        active_targets_only: bool = False,
    ) -> list[QueryAnchorEdge]:
        """List anchor edges, heaviest first.

        ``active_targets_only`` joins ``nodes`` and drops soft-deleted targets:
        node deletion is soft everywhere in this store, so an edge row
        outliving its target's usefulness is normal and liveness has to be
        asked for rather than assumed.
        """

        if not self._anchor_tables_present():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if anchor_id is not None:
            clauses.append("e.anchor_id = ?")
            params.append(str(anchor_id))
        if target_id is not None:
            clauses.append("e.target_id = ?")
            params.append(str(target_id))
        join = ""
        if active_targets_only:
            join = "JOIN nodes n ON n.id = e.target_id"
            clauses.append("n.decayed = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT e.* FROM {QUERY_ANCHOR_EDGE_TABLE} e
            {join}
            {where}
            ORDER BY e.weight DESC, e.target_id ASC
            """,
            params,
        ).fetchall()
        return [_query_anchor_edge_from_row(row) for row in rows]

    def get_query_anchor_targets(
        self, anchor_ids: Iterable[str],
    ) -> dict[str, list[tuple[str, float]]]:
        """Live targets by anchor, heaviest first with target ID breaking ties."""
        targets: dict[str, list[tuple[str, float]]] = {}
        if not self._anchor_tables_present():
            return targets
        for batch in _node_read_batches(anchor_ids, batch_size=self._variable_batch_size()):
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""SELECT e.anchor_id, e.target_id, e.weight, e.hits
                    FROM {QUERY_ANCHOR_EDGE_TABLE} e JOIN nodes n ON n.id = e.target_id
                    WHERE e.anchor_id IN ({placeholders}) AND n.decayed = 0
                    ORDER BY e.anchor_id, e.weight DESC, e.target_id""",
                batch,
            )
            for key, target, weight, hits in rows:
                targets.setdefault(str(key), []).append((str(target), float(weight)))
                int(hits)  # Keep the edge decoder's validation.
        return targets

    def get_query_anchor_links(self, target_ids: Sequence[str]) -> list[QueryAnchorLink]:
        """Read edge weights and anchor label state for selected targets.

        Keep missing and decayed anchors visible to the caller's policy. The
        left join also retains dangling edges so their weights are validated.
        """

        links: list[QueryAnchorLink] = []
        if not target_ids or not self._anchor_tables_present():
            return links
        batch_size = min(999, self._conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
        for batch in _node_read_batches(map(str, target_ids), batch_size=batch_size):
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""SELECT e.target_id, e.anchor_id, e.weight, a.id, a.query, a.decayed
                FROM {QUERY_ANCHOR_EDGE_TABLE} e
                LEFT JOIN {QUERY_ANCHOR_TABLE} a ON a.id = e.anchor_id
                WHERE e.target_id IN ({placeholders})
                ORDER BY e.weight DESC, e.target_id ASC""",
                batch,
            )
            links.extend(
                QueryAnchorLink(
                    target_id=str(row["target_id"]), anchor_id=str(row["anchor_id"]),
                    weight=float(row["weight"]),
                    query=None if row["id"] is None else str(row["query"]),
                    decayed=bool(row["decayed"]),
                )
                for row in rows
            )
        return links

    def has_live_query_anchors(self) -> bool:
        if not self._anchor_tables_present():
            return False
        return self._conn.execute(
            f"SELECT 1 FROM {QUERY_ANCHOR_TABLE} WHERE decayed = 0 LIMIT 1"
        ).fetchone() is not None

    def count_query_anchors(self, *, include_decayed: bool = True) -> int:
        if not self._anchor_tables_present():
            return 0
        where = "" if include_decayed else "WHERE decayed = 0"
        row = self._conn.execute(
            f"SELECT COUNT(*) AS count FROM {QUERY_ANCHOR_TABLE} {where}"
        ).fetchone()
        return int(row["count"])

    def count_query_anchor_edges(self) -> int:
        if not self._anchor_tables_present():
            return 0
        row = self._conn.execute(
            f"SELECT COUNT(*) AS count FROM {QUERY_ANCHOR_EDGE_TABLE}"
        ).fetchone()
        return int(row["count"])

    def repoint_query_anchor_edges(
        self, from_target: str, to_target: str, *, now: str | None = None
    ) -> int:
        """Move every anchor edge on ``from_target`` onto ``to_target``.

        Merging, not overwriting: an anchor that already points at
        ``to_target`` keeps the heavier claim plus the arriving one, capped at
        1.0, and its ``hits`` add — the same accumulate-never-clobber contract
        as :meth:`upsert_query_anchor_edge`, which is why a plain
        ``UPDATE ... SET target_id = ?`` is wrong here: it raises on the
        PRIMARY KEY collision, and ``UPDATE OR REPLACE`` would silently discard
        one of the two edges' learned weight.

        Runs no transaction of its own so it can join the one that is writing
        the ``supersedes`` edge; callers outside such a transaction should wrap
        it in ``with store.connection:``. Returns the number of edge rows
        moved. No identity, existence, or cycle checking — that is policy and
        lives in :mod:`living_memory.query_anchors`.
        """

        if not self._anchor_tables_present():
            return 0
        source = str(from_target)
        destination = str(to_target)
        if source == destination:
            return 0
        rows = self._conn.execute(
            f"""
            SELECT anchor_id, weight, hits, created_at
            FROM {QUERY_ANCHOR_EDGE_TABLE}
            WHERE target_id = ?
            """,
            (source,),
        ).fetchall()
        if not rows:
            return 0
        stamp = now or _utc_now()
        for row in rows:
            self._conn.execute(
                f"""
                INSERT INTO {QUERY_ANCHOR_EDGE_TABLE} (
                    anchor_id, target_id, weight, hits, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(anchor_id, target_id) DO UPDATE SET
                    weight = MIN(1.0, {QUERY_ANCHOR_EDGE_TABLE}.weight + excluded.weight),
                    hits = {QUERY_ANCHOR_EDGE_TABLE}.hits + excluded.hits,
                    updated_at = excluded.updated_at
                """,
                (
                    str(row["anchor_id"]),
                    destination,
                    float(row["weight"]),
                    int(row["hits"]),
                    str(row["created_at"]),
                    stamp,
                ),
            )
        self._conn.execute(
            f"DELETE FROM {QUERY_ANCHOR_EDGE_TABLE} WHERE target_id = ?",
            (source,),
        )
        return len(rows)

    def query_anchor_revision(self) -> int | None:
        """Transactional revision of anchor membership, source text and vector space.

        SQLite triggers maintain it across connections and maintenance SQL,
        including decay and revival between reads. Reinforcement and edge or
        feedback bookkeeping leave it unchanged unless they revive an anchor.
        The indexed metadata lookup does not scan the anchor corpus.

        Unmigrated read-only databases return ``None``: their vectors may be
        read, but cannot be cached under a stable revision.
        """

        if not self._anchor_tables_present():
            return None
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = 'query_anchor_revision'"
        ).fetchone()
        return int(row[0]) if row is not None else None

    def list_anchor_edge_targets(self) -> list[str]:
        """Every distinct node id that some anchor edge points at."""

        if not self._anchor_tables_present():
            return []
        rows = self._conn.execute(
            f"SELECT DISTINCT target_id FROM {QUERY_ANCHOR_EDGE_TABLE} ORDER BY target_id"
        ).fetchall()
        return [str(row["target_id"]) for row in rows]

    def _ensure_index_sql(self, name: str, sql: str) -> None:
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (name,),
        ).fetchone()
        if row is not None and row[0] == sql:
            return
        if row is not None:
            self._conn.execute(f"DROP INDEX IF EXISTS {name}")
        self._conn.execute(sql)

    def _initialize_read_cache_revisions(self) -> None:
        """Install domain-revision counters and triggers for read caches."""
        expected = {sql.split()[2]: sql for sql in _READ_CACHE_REVISION_TRIGGERS}
        placeholders = ",".join("?" for _ in expected)
        with self.transaction(immediate=True):
            for key in _READ_CACHE_REVISION_KEYS:
                self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, '0')",
                    (key,),
                )
            actual = dict(
                self._conn.execute(
                    f"SELECT name, sql FROM sqlite_master "
                    f"WHERE type = 'trigger' AND name IN ({placeholders})",
                    tuple(expected),
                ).fetchall()
            )
            for name, sql in expected.items():
                if actual.get(name) != sql:
                    self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
                    self._conn.execute(sql)

    def _sync_chunk_triggers(self) -> None:
        """Install or refresh chunk revision triggers without bumping counters."""

        expected = {
            sql.split()[2]: sql
            for sql in (*_CHUNK_CORPUS_TRIGGERS, *_CHUNK_MEMBERSHIP_TRIGGERS)
        }
        placeholders = ",".join("?" for _ in expected)
        actual = dict(
            self._conn.execute(
                f"SELECT name, sql FROM sqlite_master "
                f"WHERE type = 'trigger' AND name IN ({placeholders})",
                tuple(expected),
            ).fetchall()
        )
        for name, sql in expected.items():
            if actual.get(name) != sql:
                self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
                self._conn.execute(sql)

    def _initialize_chunk_revisions(self) -> None:
        """Install scope revisions atomically, including existing membership."""

        with self.transaction(immediate=True):
            self._migrate_chunk_columns()
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_source_space ON "
                "node_chunk_embeddings(node_id, content_fingerprint, encoder_id)"
            )
            self._conn.execute("DROP INDEX IF EXISTS idx_chunk_source")
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (_CHUNK_SCOPE_REVISION_FORMAT,),
            ).fetchone()
            if row is not None and row[0] == _CHUNK_SCOPE_REVISION_VERSION:
                self._sync_chunk_triggers()
                return
            preserves_map = row is not None and row[0] == "5"
            if row is not None and row[0] in _LEGACY_CHUNK_SCOPE_REVISION_VERSIONS:
                self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) "
                    "VALUES ('pending_chunk_revision', '0')"
                )
            else:
                self._conn.execute(
                    "UPDATE metadata SET value = value + 1 WHERE key >= ? AND key < ?",
                    (_CHUNK_SCOPE_REVISION_PREFIX, "chunk_scope_revision;"),
                )
                self._conn.execute(
                    "INSERT INTO metadata (key, value) VALUES ('pending_chunk_revision', '0') "
                    "ON CONFLICT(key) DO UPDATE SET value = value + 1"
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) "
                    "SELECT DISTINCT ? || scope, '0' FROM nodes "
                    "WHERE EXISTS (SELECT 1 FROM node_chunk_embeddings WHERE node_id = nodes.id)",
                    (_CHUNK_SCOPE_REVISION_PREFIX,),
                )
                self._conn.execute("DELETE FROM metadata WHERE key = 'chunk_corpus_revision'")
                self._conn.execute(
                    "DELETE FROM metadata WHERE key >= ? AND key < ?",
                    (_PENDING_SCOPE_REVISION_PREFIX, "pending_scope_revision;"),
                )
            # Seed a pending counter for every scope this database already knows:
            # current node membership and retained (possibly empty) chunk scopes.
            # Later inserts create their scope's counter through the trigger, so a
            # missing counter afterwards is a stable zero identity.
            pending_scopes = {
                str(scope) for (scope,) in self._conn.execute("SELECT DISTINCT scope FROM nodes")
            }
            pending_scopes.update(
                key[len(_CHUNK_SCOPE_REVISION_PREFIX):]
                for (key,) in self._conn.execute(
                    "SELECT key FROM metadata WHERE key >= ? AND key < ?",
                    (_CHUNK_SCOPE_REVISION_PREFIX, "chunk_scope_revision;"),
                )
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, '0')",
                [(_PENDING_SCOPE_REVISION_PREFIX + scope,) for scope in sorted(pending_scopes)],
            )
            self._sync_chunk_triggers()
            self._conn.execute(
                ("INSERT OR IGNORE" if preserves_map else "INSERT OR REPLACE")
                + " INTO metadata (key, value) "
                "SELECT 'map_chunk_revision', COALESCE(SUM(1 + value), 0) FROM metadata "
                "WHERE key >= ? AND key < ?",
                (_CHUNK_SCOPE_REVISION_PREFIX, "chunk_scope_revision;"),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (_CHUNK_SCOPE_REVISION_FORMAT, _CHUNK_SCOPE_REVISION_VERSION),
            )

    def _initialize_schema(self) -> None:
        with self._conn:
            self._migrate_pre_v3_schema()
            self._migrate_pre_v4_schema()
            self._migrate_pre_v6_schema()
            self._migrate_pre_v7_schema()
            self._migrate_recall_map_column()
            self._migrate_recall_events_task_pattern_column()
            self._migrate_task_fts()
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kv (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    level TEXT NOT NULL CHECK (level IN ('trace', 'concept', 'schema')),
                    content TEXT NOT NULL,
                    content_fingerprint TEXT,
                    embedding TEXT,
                    scope TEXT NOT NULL DEFAULT 'global',
                    agent TEXT,
                    task TEXT,
                    context TEXT NOT NULL DEFAULT '{}',
                    timestamp TEXT NOT NULL,
                    decayed INTEGER NOT NULL DEFAULT 0 CHECK (decayed IN (0, 1)),
                    decay_reason TEXT,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed TEXT,
                    usefulness_score REAL NOT NULL DEFAULT 0.0,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    unique_agents INTEGER NOT NULL DEFAULT 0,
                    temporal_hint TEXT,
                    source_traces TEXT NOT NULL DEFAULT '[]',
                    corrections TEXT NOT NULL DEFAULT '[]',
                    provenance TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                    content,
                    task,
                    content = 'nodes',
                    content_rowid = 'rowid',
                    tokenize = 'unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS nodes_fts_insert
                AFTER INSERT ON nodes
                BEGIN
                    INSERT INTO nodes_fts(rowid, content, task)
                    VALUES (new.rowid, new.content, new.task);
                END;

                CREATE TRIGGER IF NOT EXISTS nodes_fts_delete
                AFTER DELETE ON nodes
                BEGIN
                    INSERT INTO nodes_fts(nodes_fts, rowid, content, task)
                    VALUES ('delete', old.rowid, old.content, old.task);
                END;

                CREATE TRIGGER IF NOT EXISTS nodes_fts_update
                AFTER UPDATE OF content, task ON nodes
                BEGIN
                    INSERT INTO nodes_fts(nodes_fts, rowid, content, task)
                    VALUES ('delete', old.rowid, old.content, old.task);
                    INSERT INTO nodes_fts(rowid, content, task)
                    VALUES (new.rowid, new.content, new.task);
                END;

                -- Document-frequency reader over the index the triggers above
                -- maintain, for c-TF-IDF labeling (term_document_frequencies
                -- and fts_document_count). 'row' type: one row per term with
                -- doc = how many indexed documents contain a term per column.
                -- The labeler reads content only; task is retrieval evidence.
                -- fts5vocab
                -- stores nothing — it is a stateless view of the FTS index —
                -- so this CREATE on every open *is* the whole migration for
                -- pre-existing databases (the _RECALL_ATTESTATION_SCHEMA_SQL
                -- rationale), there is no data shape a SCHEMA_VERSION bump
                -- could protect, and the statement is additive: no existing
                -- table's DDL changes by a byte.
                CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts_vocab
                USING fts5vocab('nodes_fts', 'col');

                CREATE TABLE IF NOT EXISTS connections (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES nodes(id),
                    target_id TEXT NOT NULL REFERENCES nodes(id),
                    type TEXT NOT NULL CHECK (
                        type IN ('related', 'caused', 'contradicts', 'supersedes', 'requires')
                    ),
                    weight REAL NOT NULL DEFAULT 1.0,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(source_id, target_id, type)
                );

                -- Per-chunk embeddings (schema v6): many float32 little-endian
                -- BLOB vectors per node, replacing the single JSON-text vector
                -- in nodes.embedding. `dimensions` is recorded rather than
                -- inferred from the blob length, and `content_fingerprint` is
                -- the parent's fingerprint at embed time so an edit to the
                -- parent's content is detectable without re-embedding.
                -- Soft deletion drops derived chunk rows atomically, while
                -- readers still join nodes and filter decayed = 0 as
                -- defense-in-depth for direct SQL updates or unpurged rows.
                CREATE TABLE IF NOT EXISTS node_chunk_embeddings (
                    id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL REFERENCES nodes(id),
                    chunk_index INTEGER NOT NULL,
                    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
                    embedding BLOB NOT NULL,
                    token_start INTEGER NOT NULL,
                    token_end INTEGER NOT NULL,
                    content_fingerprint TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    encoder_id TEXT,
                    char_start INTEGER,
                    char_end INTEGER,
                    UNIQUE(node_id, chunk_index)
                );

                -- `recall_map` is the recall map served with this delivery,
                -- verbatim (compact JSON: cluster labels, counts, medoid node
                -- ids, ask hints), or NULL when no map was built: what the
                -- agent was actually shown, recorded at delivery time so a
                -- later pass can ask whether the next recall followed one of
                -- its clusters.
                --
                -- `task_pattern` is the ambient recurring-work label, lifted
                -- out of `ambient_context` into a column of its own for the
                -- same reason `task` is: it is the label the recall map keys
                -- its cache on (`recall_map.cache_key`, where a task_pattern
                -- wins over a task), and a key nothing can filter on is a key
                -- whose delivery history is always empty. That was the
                -- documented debt behind a curtail rule that could never fire
                -- for a per-turn `task` — see docs/recall-map.md section 9.
                --
                -- Both are last in DDL order, in this order, because
                -- `_migrate_recall_map_column` and
                -- `_migrate_recall_events_task_pattern_column` append them
                -- with ALTER TABLE in that sequence, and a migrated file and a
                -- fresh one must end up with the same column order. Their
                -- comments live out here rather than beside the columns:
                -- SQLite reconstructs this DDL text on ALTER TABLE ... DROP
                -- COLUMN, and a comment attached to a dropped column leaves
                -- the stored statement unparseable.
                CREATE TABLE IF NOT EXISTS recall_events (
                    id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'global',
                    requested_scope TEXT NOT NULL DEFAULT 'global',
                    resolved_scopes TEXT NOT NULL DEFAULT '[]',
                    ambient_context TEXT NOT NULL DEFAULT '{}',
                    depth TEXT,
                    max_results INTEGER NOT NULL DEFAULT 10,
                    results TEXT NOT NULL DEFAULT '[]',
                    agent TEXT,
                    task TEXT,
                    session_id TEXT,
                    transport_session_id TEXT,
                    feedback_applied INTEGER NOT NULL DEFAULT 0 CHECK (feedback_applied IN (0, 1)),
                    feedback_trace_id TEXT REFERENCES nodes(id),
                    feedback_applied_at TEXT,
                    created_at TEXT NOT NULL,
                    recall_map TEXT,
                    task_pattern TEXT
                );

                CREATE TABLE IF NOT EXISTS recall_map_reads (
                    lookup_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    content_fingerprint TEXT NOT NULL,
                    PRIMARY KEY (lookup_id, node_id)
                );

                CREATE INDEX IF NOT EXISTS idx_recall_map_reads_event
                    ON recall_map_reads(event_id);

                CREATE TABLE IF NOT EXISTS retrieval_weights (
                    scope TEXT PRIMARY KEY,
                    bm25 REAL NOT NULL,
                    vector REAL NOT NULL,
                    graph REAL NOT NULL,
                    learning_rate REAL NOT NULL DEFAULT 0.05,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_nodes_trace_time
                    ON nodes(timestamp DESC)
                    WHERE level = 'trace' AND decayed = 0;

                CREATE INDEX IF NOT EXISTS idx_nodes_trace_scope_time
                    ON nodes(scope, timestamp DESC)
                    WHERE level = 'trace' AND decayed = 0;

                -- Write cadence includes replaced and decayed traces. Keep
                -- its per-scope count covering, independent of active indexes.
                CREATE INDEX IF NOT EXISTS idx_nodes_trace_scope
                    ON nodes(level, scope)
                    WHERE level = 'trace';

                -- Complement the trace range for scoped population reads
                -- and keep schema deduplication off the trace population.
                CREATE INDEX IF NOT EXISTS idx_nodes_nontrace_scope
                    ON nodes(scope, level)
                    WHERE level != 'trace';
                DROP INDEX IF EXISTS idx_nodes_concepts_level_id;

                CREATE INDEX IF NOT EXISTS idx_nodes_active_level_source
                    ON nodes(level, scope, id, content_fingerprint)
                    WHERE decayed = 0;

                DROP INDEX IF EXISTS idx_nodes_concepts_content;
                DROP INDEX IF EXISTS idx_nodes_concepts_scope_content;
                DROP INDEX IF EXISTS idx_nodes_active_scope_level;
                DROP INDEX IF EXISTS idx_nodes_level_scope_active;


                CREATE INDEX IF NOT EXISTS idx_nodes_dedup
                    ON nodes(level, scope, content_fingerprint)
                    WHERE decayed = 0 AND content_fingerprint IS NOT NULL;

                CREATE INDEX IF NOT EXISTS idx_connections_source_type
                    ON connections(source_id, type);

                CREATE INDEX IF NOT EXISTS idx_connections_target_type
                    ON connections(target_id, type);

                CREATE INDEX IF NOT EXISTS idx_connections_source_weight
                    ON connections(source_id, weight DESC, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_connections_target_weight
                    ON connections(target_id, weight DESC, created_at DESC);

                -- Partial covering index for non-'related' type-wide graph
                -- readers (supersedes, contradicts, caused, requires). Skipping
                -- the dominant 'related' rows saves ~98% of index pages while
                -- letting type-wide 'related' scans run sequentially.
                CREATE INDEX IF NOT EXISTS idx_connections_type
                    ON connections(type, source_id, target_id)
                    WHERE type != 'related';

                -- Write-path typed-edge derivation (edge_derivation.py):
                -- bounded candidate lookups on memory_remember. The commit
                -- expression must match _commit_group_candidates verbatim for
                -- the probe to be index-served; the files index bounds the
                -- R4b json_each scan to active file-citing rows.
                CREATE INDEX IF NOT EXISTS idx_nodes_commit_prefix
                    ON nodes(substr(lower(trim(json_extract(context, '$.commit'))), 1, 7))
                    WHERE json_extract(context, '$.commit') IS NOT NULL AND decayed = 0;

                CREATE INDEX IF NOT EXISTS idx_nodes_files_present
                    ON nodes(id)
                    WHERE json_extract(context, '$.files') IS NOT NULL AND decayed = 0;

                CREATE INDEX IF NOT EXISTS idx_nodes_context_nul
                    ON nodes(id)
                    WHERE instr(context, '\\u0000') > 0 AND decayed = 0;

                CREATE UNIQUE INDEX IF NOT EXISTS idx_nodes_id_decayed
                    ON nodes(id, decayed);

                -- The curtail rule's delivery window, keyed the way the map
                -- itself is keyed: equality on (scope, task_pattern), so
                -- recent_recall_map_history sorts two bounded ranges of this
                -- index instead of the scope's whole event partition. Runs
                -- after the task_pattern column migration, so the column
                -- exists on legacy DBs.
                --
                -- Deliberately NOT partial on `recall_map IS NOT NULL`, though
                -- every consumer of this read carries that predicate: a
                -- partial index naming a column makes `ALTER TABLE ... DROP
                -- COLUMN` on it fail outright, and the recall_map column's own
                -- DDL comment above is written the way it is precisely to keep
                -- that operation available. `recall_map IS NOT NULL` stays a
                -- residual filter over the range this index already narrowed.
                CREATE INDEX IF NOT EXISTS idx_recall_events_scope_pattern_created
                    ON recall_events(scope, task_pattern, created_at DESC);
                """
            )
            self._ensure_index_sql("idx_nodes_active_scope_source", _ACTIVE_SCOPE_SOURCE_INDEX_SQL)
            self._conn.execute(
                f"""CREATE INDEX IF NOT EXISTS idx_connections_duplicate_target
                    ON connections(target_id, type)
                    WHERE type IN ('related', 'supersedes') AND {_DUPLICATE_CANDIDATE_SQL}"""
            )
            self._ensure_recall_event_indexes()
            self._initialize_chunk_revisions()
            self._initialize_read_cache_revisions()
            # Query anchors (v7). Same script the pre-v7 migration runs, so a
            # fresh database and a migrated one end up with identical objects.
            self._conn.executescript(_QUERY_ANCHOR_SCHEMA_SQL)
            with self.transaction(immediate=True):
                if not self._anchor_has_encoder():
                    self._conn.execute("ALTER TABLE query_anchors ADD COLUMN encoder_id TEXT")
                    self._conn.execute("DROP TRIGGER IF EXISTS query_anchor_corpus_update")
                self._ensure_index_sql(
                    "idx_query_anchors_scope_active", _QUERY_ANCHOR_SCOPE_ACTIVE_INDEX_SQL
                )
                self._covering_anchor_layout_index_cache = True
                self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) VALUES ('query_anchor_revision', '0')"
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) VALUES ('unlabelled_anchor_vector_revision', '0')"
                )
                initialized = self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, '0')", (_ANCHOR_TEXT_PREFIX,)
                )
                if initialized.rowcount:
                    # Unique-key updates can displace a live vector via OR REPLACE.
                    self._conn.execute("DROP TRIGGER IF EXISTS query_anchor_corpus_update")
                scoped = self._conn.execute(
                    "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, '0')", (_ANCHOR_TEXT_SCOPED,)
                )
                if scoped.rowcount:
                    for trigger in _ANCHOR_TEXT_TRIGGERS:
                        self._conn.execute(f"DROP TRIGGER IF EXISTS {trigger.split()[2]}")
                for trigger in (*_QUERY_ANCHOR_CORPUS_TRIGGERS, *_ANCHOR_TEXT_TRIGGERS, _UNLABELLED_VECTOR_TRIGGER):
                    self._conn.execute(trigger.replace("CREATE TRIGGER ", "CREATE TRIGGER IF NOT EXISTS ", 1))
            self._anchor_tables_cache = None
            # Attestation ledger (v8). Runs after the main script because its
            # foreign keys name recall_events and nodes, and unconditionally on
            # every open because that *is* the pre-v8 migration — see the note
            # on _RECALL_ATTESTATION_SCHEMA_SQL for why no _migrate_pre_v8_schema
            # exists.
            self._conn.executescript(_RECALL_ATTESTATION_SCHEMA_SQL)
            # Transcript-grounding verdict ledger. Additive like the
            # attestation ledger above and created the same way — on every
            # open, because that *is* the whole migration; see the note on
            # TRANSCRIPT_GROUNDING_SCHEMA_SQL. Offline import only: no live
            # read or write path touches it.
            self._conn.executescript(TRANSCRIPT_GROUNDING_SCHEMA_SQL)
            # Recall credit ledger. Additive and created the same way, on
            # every open; see the note on _RECALL_CREDIT_LEDGER_SCHEMA_SQL.
            self._conn.executescript(_RECALL_CREDIT_LEDGER_SCHEMA_SQL)
            # Explicit credit and the explicit-mark audit: additive and
            # created the same way; see the notes on the two DDL strings.
            self._conn.executescript(_RECALL_EXPLICIT_CREDIT_SCHEMA_SQL)
            self._conn.executescript(_RECALL_FEEDBACK_MARKS_SCHEMA_SQL)
            self._conn.executescript(_CONSOLIDATION_EMBEDDING_SCHEMA_SQL)
            # Frozen relevance history. The schema is additive; the
            # idempotent reconstruction below is what populates it for a live
            # database whose recall_events predate this release.
            self._conn.executescript(_RECALL_DELIVERY_HISTORY_SCHEMA_SQL)
            if QUERY_IRRELEVANCE_TABLE in self._present_tables(QUERY_IRRELEVANCE_TABLE):
                self._conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_query_irrelevance_zero_updated "
                    f"ON {QUERY_IRRELEVANCE_TABLE}(updated_at) WHERE weight <= 0.0"
                )
            self._ensure_recall_delivery_window_index()
            # Must precede the reconstruction: the script above only creates
            # tables that are absent, so a database that already carries the
            # ledger reaches the rebuild without the tri-state column the
            # rebuild writes.
            self._migrate_recall_delivery_history_lookup_column()
            self._backfill_recall_delivery_history()
            self._create_legacy_embedding_index()
            self._backfill_missing_content_fingerprints()
            self._invalidate_derived_proxy_chunks()
            self._backfill_recall_events_task_pattern()
            self._conn.execute(
                """
                INSERT INTO metadata (key, value)
                VALUES ('schema_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(SCHEMA_VERSION),),
            )

    def _migrate_chunk_columns(self) -> None:
        """Add nullable passage coordinates and encoder identity to existing chunks."""
        columns = {row[1] for row in self._conn.execute(
            f"PRAGMA table_info({CHUNK_EMBEDDING_TABLE})"
        )}
        for column, kind in (("char_start", "INTEGER"), ("char_end", "INTEGER"), ("encoder_id", "TEXT")):
            if column not in columns:
                self._conn.execute(f"ALTER TABLE {CHUNK_EMBEDDING_TABLE} ADD COLUMN {column} {kind}")

    def _invalidate_derived_proxy_chunks(self) -> None:
        """Queue single-window materializer chunks for ordinary content encoding.

        Multi-window writes already encoded their own text. Only the two
        representative-bearing materializers need this one-time invalidation;
        node content, representatives, sources and validity remain untouched.
        """

        key = "derived_content_chunks"
        if self._conn.execute("SELECT 1 FROM metadata WHERE key = ?", (key,)).fetchone():
            return
        self._conn.execute(
            f"""
            DELETE FROM {CHUNK_EMBEDDING_TABLE} WHERE node_id IN (
                SELECT n.id FROM nodes n
                WHERE n.level = 'concept' AND (
                    json_extract(n.provenance, '$.strategy') IN (
                        'token-jaccard', 'embedding-cosine', 'cross-scope-promotion'
                    ) OR (json_extract(n.provenance, '$.strategy') IS NULL
                          AND json_type(n.provenance, '$.cluster_key') IS NOT NULL)
                ) AND (SELECT COUNT(*) FROM {CHUNK_EMBEDDING_TABLE} c
                       WHERE c.node_id = n.id) = 1
            )
            """
        )
        self._conn.execute("INSERT INTO metadata (key, value) VALUES (?, '1')", (key,))

    def _migrate_task_fts(self) -> None:
        """Rebuild the derived FTS index once when opening a pre-task database.

        FTS5 cannot add a column in place. Existing post-task databases (whether
        legacy content-storing or external-content) already have ``task`` and
        return immediately with zero writes; pre-task databases upgrade directly
        to external-content FTS5.
        """

        old_fts = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'nodes_fts'"
        ).fetchone()
        if old_fts is None:
            return
        columns = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(nodes_fts)")
        }
        if "task" in columns:
            return
        with self.transaction(immediate=True):
            self._rebuild_nodes_fts_external_content()

    def _migrate_pre_v3_schema(self) -> None:
        """Add content_fingerprint to nodes for DBs created at schema_version <= 2."""

        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='nodes'"
        ).fetchone()
        if row is None:
            return
        columns = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()
        }
        if "content_fingerprint" not in columns:
            self._conn.execute(
                "ALTER TABLE nodes ADD COLUMN content_fingerprint TEXT"
            )

    def _migrate_pre_v4_schema(self) -> None:
        """Add transport_session_id to recall_events for DBs created at schema_version <= 3."""

        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='recall_events'"
        ).fetchone()
        if row is None:
            return
        columns = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(recall_events)").fetchall()
        }
        if "transport_session_id" not in columns:
            self._conn.execute(
                "ALTER TABLE recall_events ADD COLUMN transport_session_id TEXT"
            )

    def _migrate_pre_v6_schema(self) -> None:
        """Reconcile the legacy embedding index for DBs created at schema_version <= 5.

        The ``node_chunk_embeddings`` table itself is created by the
        ``CREATE TABLE IF NOT EXISTS`` script below — a pre-v6 database and a
        fresh one need the same DDL, so duplicating it here would be two copies
        to keep in step.

        What the script cannot do is survive the *other* half of v6:
        ``idx_nodes_embedded_active_scope`` is partial on
        ``embedding IS NOT NULL``, so once an operator runs
        :meth:`drop_node_embedding_column` a plain ``CREATE INDEX IF NOT
        EXISTS`` for it raises ``no such column: embedding`` and the database
        can never be reopened. Creating that index moved to
        ``_create_legacy_embedding_index``, which runs only while the column is
        there; this migration drops the stale index object if a database still
        carries one without the column. Self-guarding and idempotent, like its
        siblings.
        """

        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='nodes'"
        ).fetchone()
        if row is None:
            return
        if self._node_embedding_column_present():
            return
        self._conn.execute("DROP INDEX IF EXISTS idx_nodes_embedded_active_scope")

    def _migrate_pre_v7_schema(self) -> None:
        """Add the query-anchor tables for DBs created at schema_version <= 6.

        Self-guarding and idempotent, in the shape of
        :meth:`_migrate_pre_v5_schema`: probe ``sqlite_master``, read
        ``PRAGMA table_info``, and only then run ``CREATE TABLE IF NOT
        EXISTS`` / ``ALTER TABLE ... ADD COLUMN``.

        Strictly additive by construction. ``nodes.level`` and
        ``connections.type`` carry baked-in CHECK constraints on a 500 MB live
        database, so an anchor could not be a new node level nor an anchor edge
        a new connection type without a full table rebuild; two new tables cost
        one ``CREATE`` each and leave both existing DDL strings byte-identical.

        The ``CREATE`` half is shared with :meth:`_initialize_schema` through
        ``_QUERY_ANCHOR_SCHEMA_SQL`` rather than copied here — see the note on
        that constant, and :meth:`_migrate_pre_v6_schema` for why a second copy
        of a table's DDL inside a migration is the wrong shape. What is local
        to this method is the ``ALTER TABLE`` half: a database that already
        carries ``query_anchors`` from a partial earlier rollout would be left
        untouched by ``CREATE TABLE IF NOT EXISTS``, so any column the current
        DDL adds is added explicitly. Only NULLable or defaulted columns can be
        added this way, which is why every optional anchor column has a
        default.
        """

        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (QUERY_ANCHOR_TABLE,),
        ).fetchone()
        edge_row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (QUERY_ANCHOR_EDGE_TABLE,),
        ).fetchone()
        if row is None or edge_row is None:
            self._conn.executescript(_QUERY_ANCHOR_SCHEMA_SQL)
            self._anchor_tables_cache = None
            return

        columns = {
            str(r["name"])
            for r in self._conn.execute(
                f"PRAGMA table_info({QUERY_ANCHOR_TABLE})"
            ).fetchall()
        }
        for name, declaration in _QUERY_ANCHOR_COLUMNS:
            if name not in columns:
                self._conn.execute(
                    f"ALTER TABLE {QUERY_ANCHOR_TABLE} ADD COLUMN {name} {declaration}"
                )

        edge_columns = {
            str(r["name"])
            for r in self._conn.execute(
                f"PRAGMA table_info({QUERY_ANCHOR_EDGE_TABLE})"
            ).fetchall()
        }
        for name, declaration in _QUERY_ANCHOR_EDGE_COLUMNS:
            if name not in edge_columns:
                self._conn.execute(
                    f"ALTER TABLE {QUERY_ANCHOR_EDGE_TABLE} "
                    f"ADD COLUMN {name} {declaration}"
                )

    def _migrate_recall_map_column(self) -> None:
        """Add ``recall_events.recall_map`` to databases created without it.

        Self-guarding and idempotent, in the shape of
        :meth:`_migrate_pre_v4_schema` and :meth:`_migrate_pre_v5_schema`:
        probe ``sqlite_master``, read ``PRAGMA table_info``, ``ALTER TABLE ...
        ADD COLUMN`` only what is missing. Reopening a migrated file is a no-op
        and the column keeps whatever it holds.

        No ``SCHEMA_VERSION`` bump goes with it, and not for want of one: every
        ``_migrate_*`` method here runs unconditionally on *every* open and
        decides for itself, so the stamped version gates nothing and a bump
        would protect no data shape. The change is additive — one nullable
        column on one table, no existing column's DDL touched — so a database
        opened by an older build simply carries a column that build never
        reads. The naming break with the ``_migrate_pre_vN_schema`` siblings is
        deliberate: this migration belongs to no version boundary.
        """

        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='recall_events'"
        ).fetchone()
        if row is None:
            return
        columns = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(recall_events)").fetchall()
        }
        if "recall_map" not in columns:
            self._conn.execute("ALTER TABLE recall_events ADD COLUMN recall_map TEXT")

    def _migrate_recall_events_task_pattern_column(self) -> None:
        """Add ``recall_events.task_pattern`` to databases created without it.

        Additive and idempotent, in the shape of
        :meth:`_migrate_recall_map_column`, and called immediately after it so
        that a migrated file and a fresh one agree on column order: both end
        ``… created_at, recall_map, task_pattern``.

        The column exists because ``task_pattern`` is the label the recall map
        keys its cache on and, until now, the one key component that was never
        a column — so ``recent_recall_map_history`` could only filter by
        ``task``, and a client sending a per-turn ``task`` (an AE chat's
        ``chat:<id>/turn-<N>``) had an empty delivery history under every key
        it ever used. Existing rows arrive NULL and are filled by
        :meth:`_backfill_recall_events_task_pattern` from the ambient JSON that
        already carried the value; rows that never carried one stay NULL, which
        is what makes the ``task`` fallback in
        :meth:`recent_recall_map_history` mean something.
        """

        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='recall_events'"
        ).fetchone()
        if row is None:
            return
        columns = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(recall_events)").fetchall()
        }
        if "task_pattern" not in columns:
            self._conn.execute("ALTER TABLE recall_events ADD COLUMN task_pattern TEXT")

    def _backfill_recall_events_task_pattern(self) -> None:
        """Lift ``ambient_context.task_pattern`` into the column for old rows.

        The value was never lost — every recall event stores its whole ambient
        context as JSON — so the column starts out as complete as the history
        it describes, rather than beginning at this release and leaving the
        curtail rule blind to everything before it.

        Guarded by a probe carrying the *same* predicate as the update, so the
        pass is genuinely terminal: after it runs, nothing matches and a reopen
        stops at the ``LIKE`` on a single column instead of parsing JSON for
        every event in the table. Only string values are lifted, which is the
        shape the write path's ``_optional_str`` produces; a caller that put an
        object or a number under that key keeps it in the JSON and gets no
        column. The ``json_valid`` CASE is not decoration — ``ambient_context``
        is declared TEXT with no JSON constraint, and ``json_type`` raises on a
        malformed document rather than returning NULL, which would make one bad
        legacy row fatal to opening the database.
        """

        pending = self._conn.execute(
            f"SELECT 1 FROM recall_events WHERE {_TASK_PATTERN_BACKFILL_PREDICATE} LIMIT 1"
        ).fetchone()
        if pending is None:
            return
        self._conn.execute(
            f"""
            UPDATE recall_events
            SET task_pattern = json_extract({_AMBIENT_JSON_OR_EMPTY}, '$.task_pattern')
            WHERE {_TASK_PATTERN_BACKFILL_PREDICATE}
            """
        )

    def _ensure_recall_event_indexes(self) -> None:
        """Drop retired recall_events indexes and ensure consolidated definitions."""

        existing = {
            str(row["name"]): " ".join(str(row["sql"] or "").split())
            for row in self._conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'recall_events'"
            ).fetchall()
        }
        to_drop = [name for name in _RETIRED_RECALL_EVENT_INDEXES if name in existing]
        to_recreate = [
            (name, ddl)
            for name, ddl in _RECALL_EVENT_CANONICAL_INDEXES
            if existing.get(name) != " ".join(ddl.split())
        ]
        if not to_drop and not to_recreate:
            return
        with self.transaction(immediate=True):
            for name in to_drop:
                self._conn.execute(f"DROP INDEX IF EXISTS {name}")
            for name, ddl in to_recreate:
                if name in existing:
                    self._conn.execute(f"DROP INDEX IF EXISTS {name}")
                self._conn.execute(ddl)

    def _ensure_recall_delivery_window_index(self) -> None:
        """Index open outcome windows for the node named by a lookup."""
        current = "idx_recall_delivery_history_node_window"
        obsolete = "idx_recall_delivery_history_node_matured"
        indexes = {row["name"] for row in self._conn.execute(
            f"PRAGMA index_list({RECALL_DELIVERY_HISTORY_TABLE})"
        )}
        if current in indexes and obsolete not in indexes:
            return
        with self.transaction(immediate=True):
            self._conn.execute(f"DROP INDEX IF EXISTS {obsolete}")
            self._conn.execute(
                f"CREATE INDEX IF NOT EXISTS {current} "
                f"ON {RECALL_DELIVERY_HISTORY_TABLE}(node_id, outcome_end)"
            )

    def _migrate_recall_delivery_history_lookup_column(self) -> None:
        """Add ``lookup_consumed`` to a ledger table that predates it.

        Additive and idempotent, in the shape ``_migrate_recall_map_column``
        uses.  The column arrives NULL on every existing row, which is the
        correct reading and not merely a convenient one — those windows closed
        before any lookup could be recorded.  The format bump then re-derives
        them through the same rule rather than leaving the value to a default.
        """

        table = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (RECALL_DELIVERY_HISTORY_TABLE,),
        ).fetchone()
        if table is None:  # pragma: no cover - the schema script just ran
            return
        columns = {
            row["name"]
            for row in self._conn.execute(
                f"PRAGMA table_info({RECALL_DELIVERY_HISTORY_TABLE})"
            ).fetchall()
        }
        if "lookup_consumed" in columns:
            return
        self._conn.execute(
            f"""
            ALTER TABLE {RECALL_DELIVERY_HISTORY_TABLE}
            ADD COLUMN lookup_consumed INTEGER
                CHECK (lookup_consumed IS NULL OR lookup_consumed IN (0, 1))
            """
        )

    def _backfill_recall_delivery_history(self) -> None:
        """Idempotently reconstruct the frozen normalized history ledger.

        One state row is the commit marker.  A completed reconstruction and a
        recorded malformed-legacy verdict are both terminal and therefore
        cheap on every later open.  If the process dies before the marker is
        written, SQLite rolls the surrounding initialization transaction back;
        the next open starts the reconstruction again.

        ``recall_lookup_events`` is deliberately absent from the tables wiped
        below.  It is a primary record, not a projection of ``recall_events``,
        so a rebuild reads it and never rewrites it; wiping it would erase the
        observability epoch and turn every re-derived window unknown.
        """

        state = self._conn.execute(
            f"""
            SELECT format_version, complete, unavailable_reason
            FROM {RECALL_DELIVERY_HISTORY_STATE_TABLE}
            WHERE singleton = 1
            """
        ).fetchone()
        if (
            state is not None
            and int(state["format_version"]) == _RECALL_DELIVERY_HISTORY_FORMAT
            and (int(state["complete"]) or state["unavailable_reason"] is not None)
        ):
            return

        for table in (
            RECALL_DELIVERY_HISTORY_TABLE,
            RECALL_HISTORY_RESULT_TABLE,
            RECALL_HISTORY_EVENT_TABLE,
        ):
            self._conn.execute(f"DELETE FROM {table}")
        self._conn.execute(f"DELETE FROM {RECALL_DELIVERY_HISTORY_STATE_TABLE}")

        rows = self._conn.execute(
            """
            SELECT id, created_at, transport_session_id, scope, task,
                   results, recall_map
            FROM recall_events
            ORDER BY created_at, rowid
            """
        ).fetchall()
        for row in rows:
            occurred_at = _normalize_recall_history_instant(row["created_at"])
            results = _decode_recall_results(row["results"])
            map_ok, recall_map = _decode_recall_map(row["recall_map"])
            if occurred_at is None or results is None or not map_ok:
                for table in (
                    RECALL_DELIVERY_HISTORY_TABLE,
                    RECALL_HISTORY_RESULT_TABLE,
                    RECALL_HISTORY_EVENT_TABLE,
                ):
                    self._conn.execute(f"DELETE FROM {table}")
                reason = (
                    "malformed_legacy_timestamp"
                    if occurred_at is None
                    else "malformed_legacy_results"
                    if results is None
                    else "malformed_legacy_recall_map"
                )
                self._mark_recall_history_unavailable(reason)
                return
            self._record_recall_history_event(
                event_id=str(row["id"]),
                occurred_at=occurred_at,
                transport_session_id=_optional_str(row["transport_session_id"] or None),
                scope=str(row["scope"]),
                task=_optional_str(row["task"] or None),
                result_ids=_recall_result_node_ids(results),
                recall_map=recall_map,
            )

        self._conn.execute(
            f"""
            INSERT INTO {RECALL_DELIVERY_HISTORY_STATE_TABLE} (
                singleton, format_version, complete, unavailable_reason, updated_at
            ) VALUES (1, ?, 1, NULL, ?)
            ON CONFLICT(singleton) DO UPDATE SET
                format_version = excluded.format_version,
                complete = 1,
                unavailable_reason = NULL,
                updated_at = excluded.updated_at
            """,
            (_RECALL_DELIVERY_HISTORY_FORMAT, _utc_now()),
        )

    def _create_legacy_embedding_index(self) -> None:
        """Create the pre-chunk vector index, but only while its column exists."""

        if not self._node_embedding_column_present():
            return
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_nodes_embedded_active_scope
                ON nodes(level, scope)
                WHERE decayed = 0 AND embedding IS NOT NULL
            """
        )

    def _backfill_missing_content_fingerprints(self) -> None:
        """Compute SHA-256 fingerprints for any rows still missing one.

        Idempotent: only touches rows where content_fingerprint IS NULL. After
        the schema-v3 migration runs once, fresh inserts populate the column
        directly and this loop becomes a no-op.
        """

        rows = self._conn.execute(
            """
            SELECT id, content
            FROM nodes
            WHERE content_fingerprint IS NULL AND content IS NOT NULL
            """
        ).fetchall()
        if not rows:
            return
        updates = [
            (_content_fingerprint(str(r["content"])), str(r["id"])) for r in rows
        ]
        self._conn.executemany(
            "UPDATE nodes SET content_fingerprint = ? WHERE id = ?",
            updates,
        )

    def get_single_chunk_embeddings(
        self, nodes: Sequence[Node], encoder: str
    ) -> dict[str, list[float]]:
        """Whole-content vectors directly reusable from single-chunk ``node_chunk_embeddings``.

        A chunk is reused only when the invariant of exact text identity holds:
        exactly one chunk (``chunk_index = 0``), matching ``content_fingerprint``
        and ``encoder_id``, and full-content span ``char_start = 0`` ..
        ``char_end = len(node.content)`` verified at chunk write time.
        """

        if not nodes or not self._chunk_table_present():
            return {}
        wanted = {
            node.id: (_content_fingerprint(node.content), len(node.content))
            for node in nodes
        }
        found: dict[str, list[float]] = {}
        ids = list(wanted)
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            rows = self._conn.execute(
                f"""
                SELECT c.node_id, c.content_fingerprint, c.dimensions, c.embedding, c.char_end
                FROM {CHUNK_EMBEDDING_TABLE} c
                WHERE c.encoder_id = ?
                  AND c.chunk_index = 0
                  AND c.char_start = 0
                  AND c.node_id IN ({",".join("?" * len(batch))})
                  AND NOT EXISTS (
                      SELECT 1
                      FROM {CHUNK_EMBEDDING_TABLE} c2
                      WHERE c2.node_id = c.node_id
                        AND c2.chunk_index != 0
                  )
                """,
                (encoder, *batch),
            ).fetchall()
            for row in rows:
                node_id = str(row["node_id"])
                expected = wanted.get(node_id)
                if expected is None:
                    continue
                expected_fp, expected_len = expected
                if row["content_fingerprint"] != expected_fp or row["char_end"] != expected_len:
                    continue
                dims = int(row["dimensions"])
                raw = bytes(row["embedding"])
                if dims <= 0 or len(raw) != dims * CHUNK_EMBEDDING_ITEMSIZE:
                    continue
                found[node_id] = EncodedVector(unpack_chunk_embedding(raw, dims), encoder)
        return found

    def get_consolidation_embeddings(
        self, nodes: Sequence[Node], encoder: str
    ) -> dict[str, list[float]]:
        """Cached whole-content vectors for ``nodes`` under ``encoder``.

        A row counts only when its fingerprint matches the node's current
        content; anything else is a miss for the caller to encode. Reads both
        float32 (current) and legacy float64 blobs transparently by byte length.
        """

        if not nodes or not self._consolidation_embedding_table_present():
            return {}
        wanted = {node.id: _content_fingerprint(node.content) for node in nodes}
        found: dict[str, list[float]] = {}
        ids = list(wanted)
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            rows = self._conn.execute(
                f"""
                SELECT node_id, content_fingerprint, dimensions, embedding
                FROM {CONSOLIDATION_EMBEDDING_TABLE}
                WHERE encoder = ? AND node_id IN ({",".join("?" * len(batch))})
                """,
                (encoder, *batch),
            ).fetchall()
            for row in rows:
                node_id = str(row["node_id"])
                if row["content_fingerprint"] != wanted.get(node_id):
                    continue
                dims = int(row["dimensions"])
                if dims <= 0:
                    continue
                raw = bytes(row["embedding"])
                if len(raw) == dims * CHUNK_EMBEDDING_ITEMSIZE:
                    found[node_id] = EncodedVector(unpack_chunk_embedding(raw, dims), encoder)
                elif len(raw) == dims * _CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE:
                    values = array("d")
                    values.frombytes(raw)
                    if sys.byteorder != "little":  # pragma: no cover - little-endian CI
                        values.byteswap()
                    if len(values) == dims:
                        found[node_id] = EncodedVector(values, encoder)
        return found

    def put_consolidation_embeddings(
        self, entries: Sequence[tuple[Node, Sequence[float]]], encoder: str
    ) -> None:
        """Upsert whole-content float32 vectors computed by a consolidation pass."""

        rows = []
        now = _utc_now()
        for node, vector in entries:
            values = [float(value) for value in vector]
            if not values:
                continue
            rows.append(
                (
                    node.id,
                    _content_fingerprint(node.content),
                    encoder,
                    len(values),
                    pack_chunk_embedding(values),
                    now,
                )
            )
        if not rows:
            return
        with self.transaction():
            self._conn.executemany(
                f"""
                INSERT INTO {CONSOLIDATION_EMBEDDING_TABLE}
                    (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    content_fingerprint = excluded.content_fingerprint,
                    encoder = excluded.encoder,
                    dimensions = excluded.dimensions,
                    embedding = excluded.embedding,
                    created_at = excluded.created_at
                """,
                rows,
            )

    def consolidation_embedding_compaction_summary(self) -> dict[str, int]:
        """Read-only counts of redundant single-chunk and legacy float64 consolidation rows."""

        if not self._consolidation_embedding_table_present():
            return {
                "total_rows": 0,
                "redundant_single_chunk": 0,
                "legacy_float64": 0,
                "affected_count": 0,
            }
        total_rows = int(
            self._conn.execute(f"SELECT COUNT(*) FROM {CONSOLIDATION_EMBEDDING_TABLE}").fetchone()[0]
        )
        if total_rows == 0:
            return {
                "total_rows": 0,
                "redundant_single_chunk": 0,
                "legacy_float64": 0,
                "affected_count": 0,
            }
        if self._chunk_table_present():
            redundant_pred = _redundant_consolidation_chunk_exists_sql("ce")
            redundant = int(
                self._conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM {CONSOLIDATION_EMBEDDING_TABLE} ce
                    WHERE {redundant_pred}
                    """
                ).fetchone()[0]
            )
            legacy_f64 = int(
                self._conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM {CONSOLIDATION_EMBEDDING_TABLE} ce
                    WHERE ce.dimensions > 0
                      AND length(ce.embedding) = ce.dimensions * {_CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE}
                      AND NOT {redundant_pred}
                    """
                ).fetchone()[0]
            )
        else:
            redundant = 0
            legacy_f64 = int(
                self._conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM {CONSOLIDATION_EMBEDDING_TABLE} ce
                    WHERE ce.dimensions > 0
                      AND length(ce.embedding) = ce.dimensions * {_CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE}
                    """
                ).fetchone()[0]
            )
        return {
            "total_rows": total_rows,
            "redundant_single_chunk": redundant,
            "legacy_float64": legacy_f64,
            "affected_count": redundant + legacy_f64,
        }

    def has_compactable_consolidation_embeddings(self) -> bool:
        """Fast read-only probe: True iff any float64 or redundant single-chunk row exists."""

        if not self._consolidation_embedding_table_present():
            return False
        if (
            self._conn.execute(
                f"""
                SELECT 1
                FROM {CONSOLIDATION_EMBEDDING_TABLE}
                WHERE dimensions > 0
                  AND length(embedding) = dimensions * {_CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE}
                LIMIT 1
                """
            ).fetchone()
            is not None
        ):
            return True
        if self._chunk_table_present():
            redundant_pred = _redundant_consolidation_chunk_exists_sql("ce")
            if (
                self._conn.execute(
                    f"""
                    SELECT 1
                    FROM {CONSOLIDATION_EMBEDDING_TABLE} ce
                    WHERE {redundant_pred}
                    LIMIT 1
                    """
                ).fetchone()
                is not None
            ):
                return True
        return False

    def compact_consolidation_embeddings(
        self,
        *,
        limit: int = DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH,
    ) -> dict[str, int]:
        """Compact one bounded batch of ``consolidation_embeddings`` rows.

        Drops rows already duplicated by a single full-content float32 row in
        ``node_chunk_embeddings`` and repacks legacy float64 blobs
        (``dimensions * 8`` bytes) into little-endian float32 (``dimensions * 4``
        bytes). Probes read-only first so an already-compact store performs zero
        write I/O.
        """

        batch_limit = int(limit)
        if batch_limit < 1:
            raise ValueError("limit must be positive")
        if not self._consolidation_embedding_table_present():
            return {"deleted_redundant": 0, "repacked_float32": 0}

        has_chunks = self._chunk_table_present()
        redundant_ids: list[str] = []
        if has_chunks:
            redundant_pred = _redundant_consolidation_chunk_exists_sql("ce")
            redundant_ids = [
                str(row[0])
                for row in self._conn.execute(
                    f"""
                    SELECT ce.node_id
                    FROM {CONSOLIDATION_EMBEDDING_TABLE} ce
                    WHERE {redundant_pred}
                    LIMIT ?
                    """,
                    (batch_limit,),
                ).fetchall()
            ]

        remaining = batch_limit - len(redundant_ids)
        legacy_ids: list[str] = []
        if remaining > 0:
            redundant_set = set(redundant_ids)
            fetch_limit = remaining + len(redundant_set)
            for row in self._conn.execute(
                f"""
                SELECT node_id
                FROM {CONSOLIDATION_EMBEDDING_TABLE}
                WHERE dimensions > 0
                  AND length(embedding) = dimensions * {_CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE}
                ORDER BY rowid
                LIMIT ?
                """,
                (fetch_limit,),
            ).fetchall():
                node_id = str(row["node_id"])
                if node_id in redundant_set:
                    continue
                legacy_ids.append(node_id)
                if len(legacy_ids) >= remaining:
                    break

        if not redundant_ids and not legacy_ids:
            return {"deleted_redundant": 0, "repacked_float32": 0}

        deleted_redundant = 0
        repacked_float32 = 0
        with self.transaction(immediate=True):
            if redundant_ids:
                redundant_pred = _redundant_consolidation_chunk_exists_sql(CONSOLIDATION_EMBEDDING_TABLE)
                for start in range(0, len(redundant_ids), 500):
                    batch = redundant_ids[start : start + 500]
                    placeholders = ",".join("?" for _ in batch)
                    cur = self._conn.execute(
                        f"""
                        DELETE FROM {CONSOLIDATION_EMBEDDING_TABLE}
                        WHERE node_id IN ({placeholders})
                          AND {redundant_pred}
                        """,
                        batch,
                    )
                    deleted_redundant += int(cur.rowcount or 0)
            if legacy_ids:
                # Repack via atomic DELETE + INSERT in rowid order rather than
                # in-place UPDATE: shrinking 3072 B cells to 1536 B in place
                # leaves 1 row per 4 KB B-tree leaf page (0 pages freed), whereas
                # DELETE + INSERT packs 2 rows/page and releases ~50% of leaf
                # pages immediately to the freelist for incremental_vacuum.
                for start in range(0, len(legacy_ids), 500):
                    batch = legacy_ids[start : start + 500]
                    placeholders = ",".join("?" for _ in batch)
                    current_rows = self._conn.execute(
                        f"""
                        SELECT node_id, content_fingerprint, encoder, dimensions, embedding, created_at
                        FROM {CONSOLIDATION_EMBEDDING_TABLE}
                        WHERE node_id IN ({placeholders})
                          AND dimensions > 0
                          AND length(embedding) = dimensions * {_CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE}
                        ORDER BY rowid
                        """,
                        batch,
                    ).fetchall()
                    if not current_rows:
                        continue
                    repacked_rows: list[tuple[str, str, str, int, bytes, str]] = []
                    repack_ids: list[str] = []
                    for row in current_rows:
                        dims = int(row["dimensions"])
                        raw = bytes(row["embedding"])
                        if len(raw) != dims * _CONSOLIDATION_EMBEDDING_LEGACY_ITEMSIZE:
                            continue
                        values = array("d")
                        values.frombytes(raw)
                        if sys.byteorder != "little":  # pragma: no cover - little-endian CI
                            values.byteswap()
                        node_id = str(row["node_id"])
                        repack_ids.append(node_id)
                        repacked_rows.append(
                            (
                                node_id,
                                str(row["content_fingerprint"]),
                                str(row["encoder"]),
                                dims,
                                pack_chunk_embedding(values),
                                str(row["created_at"]),
                            )
                        )
                    if not repacked_rows:
                        continue
                    del_placeholders = ",".join("?" for _ in repack_ids)
                    self._conn.execute(
                        f"DELETE FROM {CONSOLIDATION_EMBEDDING_TABLE} WHERE node_id IN ({del_placeholders})",
                        repack_ids,
                    )
                    self._conn.executemany(
                        f"""
                        INSERT INTO {CONSOLIDATION_EMBEDDING_TABLE}
                            (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        repacked_rows,
                    )
                    repacked_float32 += len(repacked_rows)

        return {
            "deleted_redundant": deleted_redundant,
            "repacked_float32": repacked_float32,
        }

    def get_kv(self, key: str) -> str | None:
        """Read a server-wide kv entry, or None if unset."""

        row = self._conn.execute(
            "SELECT value FROM kv WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row["value"])

    def set_kv(self, key: str, value: str) -> None:
        """Upsert a server-wide kv entry with an UTC updated_at stamp."""

        now = _utc_now()
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO kv (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (str(key), str(value), now),
            )

    def _seed_retrieval_weights(self) -> None:
        now = _utc_now()
        with self.transaction():
            for scope, weights in self.config.retrieval_weights.items():
                self._conn.execute(
                    """
                    INSERT INTO retrieval_weights (scope, bm25, vector, graph, learning_rate, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope) DO NOTHING
                    """,
                    (
                        scope,
                        weights.bm25,
                        weights.vector,
                        weights.graph,
                        weights.learning_rate,
                        now,
                    ),
                )

    @staticmethod
    def _validate_level(level: str) -> None:
        if level not in NODE_LEVELS:
            raise ValueError(f"invalid node level: {level}")

    @staticmethod
    def _validate_connection_type(relation_type: str) -> None:
        if relation_type not in CONNECTION_TYPES:
            raise ValueError(f"invalid connection type: {relation_type}")


def new_ulid() -> str:
    timestamp_ms = int(time.time() * 1000) & ((1 << 48) - 1)
    value = (timestamp_ms << 80) | secrets.randbits(80)
    chars = []
    for index in range(26):
        shift = 125 - index * 5
        chars.append(_ULID_ALPHABET[(value >> shift) & 0x1F])
    return "".join(chars)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _context_columns(context: Mapping[str, Any], scope: str, agent: str | None, task: str | None):
    return {
        "scope": str(context.get("scope") or scope),
        "agent": _optional_str(context.get("agent", agent)),
        "task": _optional_str(context.get("task", task)),
    }


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _scope_family(scope: str) -> str:
    if ":" in scope:
        return scope.split(":", 1)[0]
    return scope


def _is_session_instance_scope(scope: str) -> bool:
    return scope > _SESSION_SCOPE_PREFIX and scope < _SESSION_SCOPE_UPPER


_json_dumps = json.JSONEncoder(ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode


def _in_delivery_window(row: sqlite3.Row, earliest: datetime, latest: datetime) -> bool:
    instant = parse_timestamp(row["created_at"])
    return instant is not None and earliest <= instant.replace(microsecond=0) <= latest


def _normalize_recall_history_instant(value: str | datetime | Any) -> str | None:
    """Canonical fixed-width UTC text for exact indexed time comparisons."""

    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        else:
            parsed = parsed.astimezone(UTC)
    else:
        parsed = parse_timestamp(value)
    if parsed is None:
        return None
    return parsed.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _shift_recall_history_hours(value: str, hours: int) -> str | None:
    parsed = parse_timestamp(value)
    if parsed is None:
        return None
    return (parsed + timedelta(hours=int(hours))).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _decode_recall_results(value: Any) -> list[dict[str, Any]] | None:
    """Decode legacy results; ``None`` means the top-level data is malformed."""

    if isinstance(value, list):
        parsed = value
    else:
        try:
            parsed = json.loads(str(value or "[]"))
        except (TypeError, ValueError):
            return None
    if not isinstance(parsed, list):
        return None
    # The frozen evaluator ignores non-object entries rather than inventing an
    # identity for them; preserve that narrow fail-open behaviour.
    return [dict(item) for item in parsed if isinstance(item, Mapping)]


def _decode_recall_map(value: Any) -> tuple[bool, dict[str, Any] | None]:
    """Decode a stored map, distinguishing SQL NULL from malformed JSON."""

    if value is None or value == "":
        return True, None
    if isinstance(value, Mapping):
        return True, dict(value)
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return False, None
    if not isinstance(parsed, Mapping):
        return False, None
    return True, dict(parsed)


def _recall_result_node_ids(results: Sequence[Mapping[str, Any]]) -> list[str]:
    """The evaluator's result-id sequence, before tail slicing."""

    return [
        str(item["node_id"])
        for item in results
        if isinstance(item, Mapping) and item.get("node_id")
    ]


def _organic_tail_node_ids(result_ids: Sequence[str]) -> list[str]:
    """Frozen organic delivery: result-id ranks 3..8, de-duplicated there."""

    start = RECALL_DELIVERY_HISTORY_HEAD_CUT
    stop = start + RECALL_DELIVERY_HISTORY_ITEMS_PER_EVENT
    return list(dict.fromkeys(str(node_id) for node_id in result_ids[start:stop]))


def _recall_map_medoid_ids(recall_map: Mapping[str, Any] | None) -> list[str]:
    """Frozen map delivery: first six clusters' unique medoid node ids."""

    if not isinstance(recall_map, Mapping):
        return []
    clusters = recall_map.get("clusters")
    if not isinstance(clusters, list):
        return []
    node_ids: list[str] = []
    for cluster in clusters[:RECALL_DELIVERY_HISTORY_ITEMS_PER_EVENT]:
        if not isinstance(cluster, Mapping):
            continue
        medoid = cluster.get("medoid")
        node_id = (
            str(medoid.get("node_id") or "")
            if isinstance(medoid, Mapping)
            else ""
        )
        if node_id:
            node_ids.append(node_id)
    return list(dict.fromkeys(node_ids))


def _encode_recall_map(payload: Mapping[str, Any] | None) -> str | None:
    """Compact JSON for ``recall_events.recall_map``; nothing served stays NULL.

    An empty map and no map are the same fact — no clusters were shown — and
    both must read as NULL, so ``recall_map IS NOT NULL`` means "a map was
    delivered" for every consumer of :meth:`MemoryStore.recent_recall_map_history`.
    """

    if not payload:
        return None
    return _json_dumps(dict(payload))


def _json_loads(value: str | None, default: Any) -> Any:
    if value is None or value == "":
        return default
    return json.loads(value)


_FTS_QUERY_TERM_RE = re.compile(r"\w+\*?")
_FTS_QUERY_IDENTIFIER_RE = re.compile(r"\w+(?:[-/.]\w+)+")


def _sort_content_prefix(group: list[_ContentHit], limit: int) -> int:
    """Sort winners and leave complete ties to SQLite's original query plan."""
    group.sort(reverse=True)
    return next(
        (i for i, (left, right) in enumerate(pairwise(group)) if left[:3] == right[:3]),
        limit,
    )


def _fts_query(query: str) -> str:
    """Turn free text into an FTS5 MATCH expression of terms and identifiers.

    Every ``\\w+`` run becomes an exact quoted term, as it always has. A run
    immediately followed by ``*`` becomes a prefix term (``"миграц"*``) when
    :func:`living_memory.embeddings.fts_prefix_term_allowed` accepts it --
    an all-Cyrillic term while Cyrillic stemming is on. That is how the stems
    ``retrieval._expanded_query`` appends reach the unstemmed ``unicode61``
    index. For every other run the star is dropped, so Latin terms keep their
    exact form and ``LM_TOKENIZE_CYRILLIC_STEM=off`` yields the previous
    term expression byte for byte. Compound identifiers also supply a phrase:
    ``harbor-914-slate`` is more specific evidence than those three words in
    arbitrary positions. Keep the individual terms so partial content remains
    reachable; FTS5 scores phrase specificity in both content and task, with
    no task-equality override or extra search.
    """

    terms: list[str] = []
    for match in _FTS_QUERY_TERM_RE.findall(query):
        if match.endswith("*"):
            term = match[:-1]
            if fts_prefix_term_allowed(term):
                terms.append(f'"{term}"*')
                continue
            terms.append(f'"{term}"')
        else:
            terms.append(f'"{match}"')
    terms.extend(
        f'"{identifier}"'
        for identifier in dict.fromkeys(_FTS_QUERY_IDENTIFIER_RE.findall(query))
    )
    return " OR ".join(terms)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    raise ValueError("value must be a list")


# Models without the schema in view guess these names for the two fields;
# accepting them keeps the whole write from failing on a key spelling.
_ALTERNATIVE_APPROACH_KEYS = ("approach", "alternative", "option", "name")
_ALTERNATIVE_REASON_KEYS = (
    "rejected_because",
    "reason",
    "rejected",
    "why",
    "why_rejected",
    "rationale",
)


def _first_text(item: Mapping[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _normalize_rejected_alternatives(
    alternatives: Iterable[Mapping[str, Any]] | None,
) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for item in alternatives or ():
        if not isinstance(item, Mapping):
            raise ValueError("alternatives_considered items must be objects")
        approach = _first_text(item, _ALTERNATIVE_APPROACH_KEYS)
        reason = _first_text(item, _ALTERNATIVE_REASON_KEYS)
        if not approach:
            raise ValueError(
                "alternative approach must be non-empty: each alternatives_considered "
                'item is {"approach": ..., "rejected_because": ...}, got keys '
                f"{sorted(map(str, item))}"
            )
        if not reason:
            raise ValueError(
                "alternative rejected_because must be non-empty: each "
                'alternatives_considered item is {"approach": ..., "rejected_because": ...}, '
                f"got keys {sorted(map(str, item))}"
            )
        normalized.append({"approach": approach, "rejected_because": reason})
    return normalized


def _rejected_alternative_content(approach: str, reason: str) -> str:
    return f"Rejected alternative: {approach}\nRejected because: {reason}"


def _query_anchor_from_row(row: sqlite3.Row) -> QueryAnchor:
    dimensions = int(row["dimensions"])
    return QueryAnchor(
        id=str(row["id"]),
        scope=str(row["scope"]),
        query=str(row["query"]),
        fingerprint=str(row["fingerprint"]),
        dimensions=dimensions,
        embedding=tuple(unpack_chunk_embedding(row["embedding"], dimensions)),
        encoder_id=_row_value(row, "encoder_id"),
        reinforcement_count=int(row["reinforcement_count"]),
        usefulness_score=float(row["usefulness_score"]),
        decayed=bool(row["decayed"]),
        decay_reason=_optional_str(row["decay_reason"]),
        first_seen=str(row["first_seen"]),
        last_matched_at=_optional_str(row["last_matched_at"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _query_anchor_edge_from_row(row: sqlite3.Row) -> QueryAnchorEdge:
    return QueryAnchorEdge(
        anchor_id=str(row["anchor_id"]),
        target_id=str(row["target_id"]),
        weight=float(row["weight"]),
        hits=int(row["hits"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _chunk_embedding_from_row(row: sqlite3.Row) -> NodeChunkEmbedding:
    dimensions = int(row["dimensions"])
    return NodeChunkEmbedding(
        id=str(row["id"]),
        node_id=str(row["node_id"]),
        chunk_index=int(row["chunk_index"]),
        dimensions=dimensions,
        embedding=unpack_chunk_embedding(row["embedding"], dimensions),
        encoder_id=_row_value(row, "encoder_id"),
        token_start=int(row["token_start"]),
        token_end=int(row["token_end"]),
        content_fingerprint=str(row["content_fingerprint"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        char_start=_row_value(row, "char_start"),
        char_end=_row_value(row, "char_end"),
    )


def _row_value(row: sqlite3.Row, column: str, default: Any = None) -> Any:
    """Read a column that a given schema shape may not have.

    ``sqlite3.Row`` raises ``IndexError`` for an absent column, and after the
    operator drops ``nodes.embedding`` every ``SELECT *`` over nodes comes back
    without it.
    """

    try:
        return row[column]
    except IndexError:
        return default


def duplicate_replacements(connection: sqlite3.Connection, node_id: str) -> list[Node]:
    """Read exact duplicate successors without opening or migrating a store.

    Historical duplicate_content rows can have a procedure-key-only basis.
    Current bytes, level, scope and source identity must establish a true copy
    before bookkeeping can redirect an anchor. It never establishes correction.
    """
    return _duplicate_nodes(connection, node_id, successors=True)


def _duplicate_nodes(
    connection: sqlite3.Connection, node_id: str, *, successors: bool,
) -> list[Node]:
    return _duplicate_nodes_batch(connection, (node_id,), successors=successors)[node_id]


def _duplicate_nodes_batch(
    connection: sqlite3.Connection, node_ids: Iterable[str], *, successors: bool,
) -> dict[str, list[Node]]:
    ids = list(dict.fromkeys(node_ids))
    result: dict[str, list[Node]] = {node_id: [] for node_id in ids}
    if not ids:
        return result
    endpoint, peer = ("target_id", "source_id") if successors else ("source_id", "target_id")
    live = "AND n.decayed = 0" if successors else ""
    candidates = f"AND {_DUPLICATE_CANDIDATE_SQL}" if successors else ""
    duplicate_kind = exact_metadata_sql(
        "c.metadata", lambda m: f"json_extract({m}, '$.kind') = 'duplicate_content'",
    )
    matched_rows: list[sqlite3.Row] = []
    matched_endpoints: set[str] = set()
    for batch in _node_read_batches(ids, batch_size=900):
        placeholders = ",".join("?" for _ in batch)
        rows = connection.execute(
            f"""
            SELECT c.{endpoint} AS _dup_endpoint_id, n.*
            FROM connections c JOIN nodes n ON n.id = c.{peer}
            WHERE c.{endpoint} IN ({placeholders}) AND c.{peer} <> c.{endpoint} {live}
              AND c.type IN ('related', 'supersedes')
              AND {duplicate_kind} {candidates}
            ORDER BY c.weight DESC, c.created_at DESC
            """,
            batch,
        ).fetchall()
        for row in rows:
            matched_rows.append(row)
            matched_endpoints.add(str(row["_dup_endpoint_id"]))
    if not matched_rows:
        return result
    identities: dict[str, tuple[str, Any]] = {}
    for batch in _node_read_batches(matched_endpoints, batch_size=900):
        if len(batch) == 1:
            node_rows = connection.execute("SELECT * FROM nodes WHERE id = ?", (batch[0],)).fetchall()
        else:
            placeholders = ",".join("?" for _ in batch)
            node_rows = connection.execute(
                f"SELECT * FROM nodes WHERE id IN ({placeholders})", batch,
            ).fetchall()
        for row in node_rows:
            original = _node_from_row(row)
            # Correction history changes validity, not the source of an exact copy.
            # Keep its lineage so a later teach can refresh owners of the prior copy.
            identity = content_identity(replace(original, corrections=[]))
            if identity is not None:
                identities[original.id] = (original.level, identity)
    for row in matched_rows:
        endpoint_id = str(row["_dup_endpoint_id"])
        expected = identities.get(endpoint_id)
        if expected is None:
            continue
        node = _node_from_row(row)
        if node.level == expected[0] and content_identity(replace(node, corrections=[])) == expected[1]:
            result[endpoint_id].append(node)
    return result


# Recognize compact numeric vectors without allocating their Python values.
# Longer integer parts go through json.loads to retain its integer digit limit.
_JSON_NUMBER = r"-?(?:0|[1-9][0-9]{0,18})(?:\.[0-9]++)?(?:[eE][+-]?[0-9]++)?"
_COMPACT_VECTOR = re.compile(rf"\[{_JSON_NUMBER}(?:,{_JSON_NUMBER})*+\]")


def _node_for_output(row: sqlite3.Row) -> Node:
    return _node_from_row(row, include_embedding=False)


def _node_from_row(row: sqlite3.Row, *, include_embedding: bool = True) -> Node:
    source_traces = _json_loads(row["source_traces"], [])
    corrections = _json_loads(row["corrections"], [])
    provenance = _json_loads(row["provenance"], {})
    provenance["source_traces"] = source_traces
    provenance["corrections"] = corrections

    space = provenance.get("embedding_space")
    raw_embedding = _row_value(row, "embedding")
    if space is not None and not (
        isinstance(space, list) and len(space) == 2 and isinstance(space[0], str)
        and isinstance(raw_embedding, str) and space[1] == _content_fingerprint(raw_embedding)
    ):
        provenance.pop("embedding_space")
    embedding = None
    if include_embedding:
        embedding = _json_loads(raw_embedding, None)
    elif raw_embedding is not None and not (
        isinstance(raw_embedding, str) and _COMPACT_VECTOR.fullmatch(raw_embedding)
    ):
        _json_loads(raw_embedding, None)
    return Node(
        id=str(row["id"]),
        level=row["level"],
        content=str(row["content"]),
        embedding=embedding,
        context=_json_loads(row["context"], {}),
        scope=str(row["scope"]),
        agent=row["agent"],
        task=row["task"],
        timestamp=str(row["timestamp"]),
        decayed=bool(row["decayed"]),
        decay_reason=row["decay_reason"],
        access_count=int(row["access_count"]),
        last_accessed=row["last_accessed"],
        usefulness_score=float(row["usefulness_score"]),
        confidence=float(row["confidence"]),
        unique_agents=int(row["unique_agents"]),
        temporal_hint=row["temporal_hint"],
        source_traces=source_traces,
        corrections=corrections,
        provenance=provenance,
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _connection_metadata(raw: str | bytes) -> dict[str, Any]:
    return {} if not raw or raw == "{}" else _json_loads(raw, {})


def _connection_from_row(row: sqlite3.Row) -> Connection:
    try:
        checked = row["checked_weight"]
    except IndexError:
        checked = None
    metadata = _connection_metadata(row["metadata"])
    return Connection(
        id=str(row["id"]),
        source_id=str(row["source_id"]),
        target_id=str(row["target_id"]),
        type=row["type"],
        weight=float(row["weight"] if checked is None else checked),
        metadata=metadata,
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


_DEFAULT_CONNECTION_FROM_ROW = _connection_from_row


def _recall_event_from_row(row: sqlite3.Row) -> RecallEvent:
    return RecallEvent(
        id=str(row["id"]),
        query=str(row["query"]),
        scope=str(row["scope"]),
        requested_scope=str(row["requested_scope"]),
        resolved_scopes=[str(item) for item in _json_loads(row["resolved_scopes"], [])],
        ambient_context=_json_loads(row["ambient_context"], {}),
        depth=row["depth"],
        max_results=int(row["max_results"]),
        results=[dict(item) for item in _json_loads(row["results"], [])],
        agent=row["agent"],
        task=row["task"],
        session_id=row["session_id"],
        transport_session_id=row["transport_session_id"],
        feedback_applied=bool(row["feedback_applied"]),
        feedback_trace_id=row["feedback_trace_id"],
        feedback_applied_at=row["feedback_applied_at"],
        created_at=str(row["created_at"]),
    )


def _recall_attestation_from_row(row: sqlite3.Row) -> RecallAttestation:
    return RecallAttestation(
        id=str(row["id"]),
        recall_event_id=str(row["recall_event_id"]),
        evidence_sha256=str(row["evidence_sha256"]),
        evidence_items=int(row["evidence_items"]),
        evidence_chars=int(row["evidence_chars"]),
        min_containment=float(row["min_containment"]),
        containments=[dict(item) for item in _json_loads(row["containments"], [])],
        grounded_node_ids=[str(item) for item in _json_loads(row["grounded_node_ids"], [])],
        anchor_ids=[str(item) for item in _json_loads(row["anchor_ids"], [])],
        credited=bool(row["credited"]),
        closed=bool(row["closed"]),
        closed_by_attestation=bool(row["closed_by_attestation"]),
        feedback_trace_id=row["feedback_trace_id"],
        agent=row["agent"],
        task=row["task"],
        session_id=row["session_id"],
        transport_session_id=row["transport_session_id"],
        source_session_key=row["source_session_key"],
        created_at=str(row["created_at"]),
    )


def _recall_identity(context: Mapping[str, Any] | None) -> dict[str, str | None]:
    """Read the persisted caller fields, including the existing session alias."""
    context = context or {}
    return {
        "session_id": _optional_str(context.get("session_id") or context.get("session")),
        **{field: _optional_str(context.get(field))
           for field in ("task", "agent", "transport_session_id")},
    }


def _same_recall_identity_sql(field: str) -> str:
    return f"COALESCE({field}, '') = :{field}"


def _compatible_recall_identity_sql(field: str) -> str:
    return f"COALESCE({field}, '') IN ('', :{field})"


def _recall_scope_match_sql(context: Mapping[str, Any], *, allow_transport: bool) -> str:
    scopes = ["scope = :scope", "requested_scope = :scope"]
    if allow_transport and context["transport_session_id"]:
        scopes.append(_same_recall_identity_sql("transport_session_id"))
    return f"({' OR '.join(scopes)})"


def _pending_recall_match_sql(context: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Require a shared work/session identity or a compatible equal transport.

    Explicit session/task conflicts reject even on the same transport. An
    explicit match permits reconnects and agent handoffs within the recall's
    scope. Equal transport also permits scope-less recall/ingest divergence.
    Missing identity and matching agent names are never positive evidence.
    """

    explicit = [field for field in ("task", "session_id") if context[field]]
    scope_match = _recall_scope_match_sql(context, allow_transport=True)
    matches = []
    missing = []
    for position, field in enumerate(explicit):
        # Disjoint work matches: an equal task, then an equal session when
        # the supplied task was absent on the event. Both-present conflicts
        # remain vetoes; neither agent nor transport overrides them.
        if "task" in explicit:
            matches.append((
                "idx_recall_pending_task_session",
                " AND ".join([
                    "(COALESCE(task, '') != '' OR COALESCE(session_id, '') != '')",
                    *missing,
                    _same_recall_identity_sql(field),
                    *(_compatible_recall_identity_sql(other) for other in explicit[position + 1:]),
                    scope_match,
                ]),
            ))
        else:
            matches.append((
                "idx_recall_events_session_created",
                f"session_id = :session_id AND {scope_match}",
            ))
        missing.append(f"COALESCE({field}, '') = ''")
    if context["transport_session_id"]:
        if not explicit:
            clauses = ["transport_session_id = :transport_session_id"]
            index = "idx_recall_events_transport_created"
        elif "task" not in explicit:
            clauses = [
                "transport_session_id IS NOT NULL",
                "transport_session_id != ''",
                "(session_id IS NULL OR session_id = '')",
                "transport_session_id = :transport_session_id",
            ]
            index = "idx_recall_pending_transport_session"
        else:
            clauses = [
                "transport_session_id IS NOT NULL",
                "transport_session_id != ''",
                "(task IS NULL OR task = '')",
                "transport_session_id = :transport_session_id",
            ]
            if "session_id" in explicit:
                clauses.append("COALESCE(session_id, '') = ''")
            index = "idx_recall_pending_transport_task_session"
        if context["agent"]:
            clauses.append(_compatible_recall_identity_sql("agent"))
        matches.append((index, " AND ".join(clauses)))
    return matches


def _weights_from_row(row: sqlite3.Row) -> RetrievalWeights:
    return RetrievalWeights(
        scope=str(row["scope"]),
        bm25=float(row["bm25"]),
        vector=float(row["vector"]),
        graph=float(row["graph"]),
        learning_rate=float(row["learning_rate"]),
        updated_at=str(row["updated_at"]),
    )
