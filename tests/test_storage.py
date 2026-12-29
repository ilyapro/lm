import hashlib
import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

import living_memory.storage as storage_module
from living_memory.config import MemoryConfig, load_config
from living_memory.storage import (
    RECALL_DELIVERY_HISTORY_TABLE,
    RECALL_DELIVERY_HISTORY_STATE_TABLE,
    RECALL_HISTORY_EVENT_TABLE,
    RECALL_HISTORY_RESULT_TABLE,
    RECALL_LOOKUP_EVENT_TABLE,
    SCHEMA_VERSION,
    MemoryStore,
    _content_fingerprint,
    recall_fingerprint,
)


def test_node_scopes_read_authoritative_facts_in_batches_including_decayed(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        active = store.append_trace("Inspect the hatch.")
        decayed = store.append_trace("Release pressure first.")
        store.soft_delete_node(decayed.id)
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET scope = ?, content = CAST(x'ff' AS TEXT) WHERE id = ?",
                ("project:hatch", decayed.id),
            )
        ids = [f"missing-{i}" for i in range(1100)] + [active.id, decayed.id, active.id]
        assert store.get_node_scopes(iter(ids)) == {active.id: "global", decayed.id: "project:hatch"}
        assert store.get_node_scopes([]) == {}
        with pytest.raises(sqlite3.OperationalError, match="Could not decode to UTF-8"):
            store.get_node(decayed.id)


def test_node_contents_read_current_sources_without_unrelated_fields(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        active = store.create_node(level="concept", content="Inspect the hatch.")
        decayed = store.append_trace("Release pressure first.")
        store.soft_delete_node(decayed.id)
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET provenance = CAST(x'ff' AS TEXT) WHERE id = ?", (decayed.id,),
            )
        ids = [f"missing-{i}" for i in range(1100)] + [active.id, decayed.id, active.id]
        facts = store.get_node_contents(iter(ids))
        assert {key: (value.id, value.content, value.level) for key, value in facts.items()} == {
            active.id: (active.id, active.content, "concept"),
            decayed.id: (decayed.id, decayed.content, "trace"),
        }
        assert store.get_node_contents([]) == {}
        store.update_node(active.id, content="Open the current hatch.")
        assert store.get_node_contents([active.id])[active.id].content == "Open the current hatch."
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET content = CAST(x'ff' AS TEXT) WHERE id = ?", (decayed.id,),
            )
        with pytest.raises(sqlite3.OperationalError, match="Could not decode to UTF-8"):
            store.get_node_contents([decayed.id])


def test_recent_traces_page_across_scopes_skips_older_history(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        for index, name in enumerate("abcyzx"):
            store.create_node(
                node_id=name, level="trace", content=f"Reading {name}",
                context={"scope": ("global", "project:harbor")[index % 2]},
                timestamp=f"2026-01-0{2 - index // 3}T00:00:00Z",
            )

        def page_steps() -> int:
            steps = 0

            def progress() -> int:
                nonlocal steps
                steps += 1
                return 0

            store.connection.set_progress_handler(progress, 1)
            try:
                page = store.list_nodes(level="trace", offset=1, limit=3)
            finally:
                store.connection.set_progress_handler(None, 0)
            assert [node.id for node in page] == ["b", "a", "z"]
            return steps

        small = page_steps()
        with store.transaction():
            for i in range(300):
                store.create_node(
                    level="trace", content=f"Archive {i}", timestamp="2025-01-01T00:00:00Z",
                )
        assert page_steps() < 2 * small


def test_list_nodes_filters_source_citations_with_scope_level_and_pagination(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        source = store.append_trace("Harbor inspection evidence.")
        trace_owner = store.create_node(
            level="concept", content="Harbor inspection digest.", context={"scope": "project:harbor"},
            provenance={"source_traces": [source.id]},
        )
        concept_owner = store.create_node(
            level="concept", content="Harbor project synthesis.", context={"scope": "project:harbor"},
            provenance={"source_concepts": [source.id]},
        )
        edge_only = store.create_node(
            level="concept", content="Harbor related policy.", context={"scope": "project:harbor"},
        )
        store.create_connection(edge_only.id, source.id, "related", metadata={"kind": "derived_from"})
        for scope, level in (("project:other", "concept"), ("project:harbor", "schema")):
            store.create_node(level=level, content=f"Other citation {scope} {level}.",
                              context={"scope": scope}, provenance={"source_traces": [source.id]})
        retired = store.create_node(
            level="concept", content="Retired harbor digest.", context={"scope": "project:harbor"},
            provenance={"source_traces": [source.id]},
        )
        store.soft_delete_node(retired.id)
        selection = {"scope": "project:harbor", "level": "concept"}
        expected = sorted([trace_owner.id, concept_owner.id], reverse=True)
        # Source sets can include long replacement chains without SQL variable limits.
        ids = [f"missing-{i}" for i in range(1100)] + [source.id, source.id]
        assert [node.id for node in store.list_nodes(**selection, source_ids=iter(ids))] == expected
        assert [node.id for node in store.list_nodes(**selection, source_ids=ids, limit=1, offset=1)] == expected[1:]
        assert store.list_nodes(**selection, source_ids=[]) == []
        assert {node.id for node in store.list_nodes(**selection, source_ids=ids, include_decayed=True)} == {
            *expected, retired.id,
        }
        assert edge_only.id in {node.id for node in store.list_nodes(**selection)}


def test_storage_schema_has_uniform_nodes_fts_edges_indexes_and_weights(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    try:
        tables = {
            row["name"]
            for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
            )
        }
        assert "nodes" in tables
        assert "nodes_fts" in tables
        assert "connections" in tables
        assert "recall_events" in tables
        assert RECALL_HISTORY_EVENT_TABLE in tables
        assert RECALL_HISTORY_RESULT_TABLE not in tables
        assert RECALL_DELIVERY_HISTORY_TABLE not in tables
        assert RECALL_DELIVERY_HISTORY_STATE_TABLE not in tables
        assert RECALL_LOOKUP_EVENT_TABLE in tables
        assert "recall_fingerprints" not in tables
        assert "retrieval_weights" in tables

        node_columns = {
            row["name"] for row in store.connection.execute("PRAGMA table_info(nodes)").fetchall()
        }
        assert {
            "level",
            "content",
            "embedding",
            "scope",
            "context",
            "access_count",
            "usefulness_score",
            "confidence",
            "unique_agents",
            "temporal_hint",
            "source_traces",
            "corrections",
            "provenance",
            "decayed",
        }.issubset(node_columns)

        indexes = {
            row["name"]: row["sql"]
            for row in store.connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL"
            )
        }
        assert "idx_nodes_trace_time" in indexes
        assert "WHERE level = 'trace' AND decayed = 0" in indexes["idx_nodes_trace_time"]
        assert "idx_nodes_concepts_content" not in indexes
        assert "idx_nodes_concepts_scope_content" not in indexes
        assert "idx_nodes_nontrace_scope" in indexes
        assert "level != 'trace'" in indexes["idx_nodes_nontrace_scope"]
        assert "idx_nodes_active_level_source" in indexes
        assert "idx_nodes_embedded_active_scope" in indexes
        assert "embedding IS NOT NULL" in indexes["idx_nodes_embedded_active_scope"]
        assert "idx_nodes_dedup" in indexes
        dedup_sql = indexes["idx_nodes_dedup"]
        assert "level" in dedup_sql
        assert "scope" in dedup_sql
        assert "content_fingerprint" in dedup_sql
        assert "decayed = 0" in dedup_sql
        assert "content_fingerprint IS NOT NULL" in dedup_sql

        assert "content_fingerprint" in node_columns

        project_weights = store.get_retrieval_weights("project:alpha")
        assert project_weights.scope == "project"
        assert project_weights.bm25 == pytest.approx(0.7)
        assert project_weights.vector == pytest.approx(0.3)
        assert project_weights.graph == pytest.approx(0.0)
    finally:
        store.close()


def test_task_fts_rebuilds_old_index_and_tracks_new_and_edited_tasks(tmp_path: Path) -> None:
    db = tmp_path / "old-index.sqlite3"
    with MemoryStore(db) as store:
        old = store.append_trace(
            "The release comparison was recorded.",
            {"scope": "project:alpha", "task": "prism673old", "procedure": "hidden581"},
        )

    # A committed old-format index and triggers beside current nodes emulate an
    # existing database without rewriting its source rows.
    raw = sqlite3.connect(db)
    try:
        raw.executescript(
            """
            DROP TRIGGER nodes_fts_insert;
            DROP TRIGGER nodes_fts_delete;
            DROP TRIGGER nodes_fts_update;
            DROP TABLE nodes_fts_vocab;
            DROP TABLE nodes_fts;
            CREATE VIRTUAL TABLE nodes_fts USING fts5(
                node_id UNINDEXED, content, level UNINDEXED,
                scope UNINDEXED, tokenize = 'unicode61'
            );
            INSERT INTO nodes_fts(rowid, node_id, content, level, scope)
            SELECT rowid, id, content, level, scope FROM nodes;
            CREATE TRIGGER nodes_fts_insert AFTER INSERT ON nodes BEGIN
                INSERT INTO nodes_fts(rowid, node_id, content, level, scope)
                VALUES (new.rowid, new.id, new.content, new.level, new.scope);
            END;
            CREATE TRIGGER nodes_fts_delete AFTER DELETE ON nodes BEGIN
                DELETE FROM nodes_fts WHERE rowid = old.rowid;
            END;
            CREATE TRIGGER nodes_fts_update
            AFTER UPDATE OF content, level, scope ON nodes BEGIN
                DELETE FROM nodes_fts WHERE rowid = old.rowid;
                INSERT INTO nodes_fts(rowid, node_id, content, level, scope)
                VALUES (new.rowid, new.id, new.content, new.level, new.scope);
            END;
            CREATE VIRTUAL TABLE nodes_fts_vocab USING fts5vocab('nodes_fts', 'row');
            """
        )
        raw.commit()
    finally:
        raw.close()

    with MemoryStore(db) as store:
        assert [node.id for node, _ in store.search_content("prism673old")] == [old.id]
        assert store.search_content("hidden581") == []
        assert store.term_document_frequencies(["prism", "release"]) == {
            "prism": 0,
            "release": 1,
        }
        new = store.append_trace(
            "A second comparison was recorded.",
            {"scope": "project:alpha", "task": "prism674new"},
        )
        assert [node.id for node, _ in store.search_content("prism674new")] == [new.id]
        store.update_node(old.id, context={"scope": "project:alpha", "task": "prism675edited"})
        assert store.search_content("prism673old") == []
        assert [node.id for node, _ in store.search_content("prism675edited")] == [old.id]
        assert store.get_node(old.id).content == "The release comparison was recorded."

    # Reopening a migrated database must keep the index and row identities.
    with MemoryStore(db) as store:
        assert [node.id for node, _ in store.search_content("prism675edited")] == [old.id]


def test_memory_store_crud_search_connections_and_append_only_traces(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        trace = store.append_trace(
            "deploy failed because migration 42 was missing",
            {"scope": "project:alpha", "agent": "agent-a", "task": "deploy"},
        )
        assert len(trace.id) == 26
        assert trace.level == "trace"
        assert trace.scope == "project:alpha"
        assert trace.confidence <= 0.5
        assert trace.context["agent"] == "agent-a"

        concept = store.create_node(
            level="concept",
            content="missing migration files cause deploy failures",
            context={"scope": "project:alpha", "agent": "agent-b"},
            provenance={"source_traces": [trace.id]},
            stats={"confidence": 0.9, "unique_agents": 2, "usefulness_score": 0.8},
        )
        assert concept.source_traces == [trace.id]
        assert concept.provenance["source_traces"] == [trace.id]
        assert concept.confidence == pytest.approx(0.9)
        assert concept.to_dict()["stats"]["confidence"] == pytest.approx(0.9)

        connection = store.create_connection(trace.id, concept.id, "caused", weight=0.75)
        assert connection.source_id == trace.id
        assert connection.target_id == concept.id
        assert connection.type == "caused"
        assert store.get_connection(connection.id) == connection

        updated_connection = store.update_connection(
            connection.id,
            weight=0.9,
            metadata={"source": "test"},
        )
        assert updated_connection.weight == pytest.approx(0.9)
        assert updated_connection.metadata == {"source": "test"}

        results = store.search_content("migration", scope="project:alpha")
        assert [node.id for node, _score in results] == [concept.id, trace.id]

        accessed = store.record_access(trace.id)
        assert accessed.access_count == 1
        assert accessed.last_accessed is not None

        corrected = store.add_correction(
            trace.id,
            old="migration 42",
            new="migration 43",
            by="agent-c",
        )
        assert corrected.corrections[-1]["new"] == "migration 43"
        assert corrected.stats == accessed.stats
        assert corrected.content == accessed.content
        assert corrected.context == accessed.context

        with pytest.raises(ValueError, match="append-only"):
            store.update_node(trace.id, content="mutated raw trace")

        decayed = store.soft_delete_node(trace.id, "ttl")
        assert decayed.decayed is True
        assert decayed.decay_reason == "ttl"
        assert store.get_node(trace.id) is not None

        active_ids = [node.id for node in store.list_nodes(level="trace")]
        assert trace.id not in active_ids
        all_trace_ids = [node.id for node in store.list_nodes(level="trace", include_decayed=True)]
        assert trace.id in all_trace_ids

        store.delete_connection(connection.id)
        assert store.get_connection(connection.id) is None


def test_toml_config_loads_storage_and_retrieval_settings(tmp_path: Path) -> None:
    config_path = tmp_path / "memory.toml"
    config_path.write_text(
        """
[storage]
db_path = "custom.sqlite3"
default_scope = "project:test"
trace_ttl_days = 30
embedding_model = "custom-multilingual-model"

[retrieval_weights."project:test"]
bm25 = 0.6
vector = 0.2
graph = 0.2
learning_rate = 0.1
""".strip(),
        encoding="utf-8",
    )

    config = load_config(config_path)
    assert config.db_path == Path("custom.sqlite3")
    assert config.default_scope == "project:test"
    assert config.trace_ttl_days == 30
    assert config.embedding_model == "custom-multilingual-model"
    assert config.retrieval_weights["project:test"].graph == pytest.approx(0.2)

    with MemoryStore(MemoryConfig(db_path=tmp_path / "configured.sqlite3", default_scope="project:test")) as store:
        trace = store.append_trace("stored under configured scope")
        assert trace.scope == "project:test"


def test_schema_version_is_eight_after_initialize(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 8
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        row = store.connection.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()
        assert row is not None
        assert row["value"] == "8"


def test_schema_v2_database_migrates_to_v3_with_backfill(tmp_path: Path) -> None:
    """A pre-v3 fixture DB must gain content_fingerprint + idx_nodes_dedup on open.

    The version stamp lands on the current SCHEMA_VERSION because every
    migration in the chain runs on open.
    """

    db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES ('schema_version', '2')"
        )
        conn.execute(
            """
            CREATE TABLE nodes (
                id TEXT PRIMARY KEY,
                level TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT,
                scope TEXT NOT NULL DEFAULT 'global',
                agent TEXT,
                task TEXT,
                context TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL,
                decayed INTEGER NOT NULL DEFAULT 0,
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
            )
            """
        )
        seeded = []
        for index in range(50):
            content = f"legacy trace number {index}"
            node_id = f"LEGACY{index:020d}"
            conn.execute(
                """
                INSERT INTO nodes (id, level, content, scope, timestamp, created_at, updated_at)
                VALUES (?, 'trace', ?, 'project:legacy', '2024-01-01T00:00:00Z', '2024-01-01T00:00:00Z', '2024-01-01T00:00:00Z')
                """,
                (node_id, content),
            )
            seeded.append((node_id, content))
        conn.commit()
    finally:
        conn.close()

    with MemoryStore(db) as store:
        row = store.connection.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()
        assert row["value"] == str(SCHEMA_VERSION)

        columns = {
            r["name"]
            for r in store.connection.execute("PRAGMA table_info(nodes)").fetchall()
        }
        assert "content_fingerprint" in columns

        indexes = {
            r["name"]
            for r in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_nodes_dedup" in indexes

        for node_id, content in seeded:
            row = store.connection.execute(
                "SELECT content_fingerprint FROM nodes WHERE id = ?",
                (node_id,),
            ).fetchone()
            assert row is not None
            assert row["content_fingerprint"] == hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()
            assert row["content_fingerprint"] == _content_fingerprint(content)


def test_schema_v3_database_migrates_to_v4_with_transport_column(tmp_path: Path) -> None:
    """A pre-v4 fixture DB must gain recall_events.transport_session_id on open."""

    db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES ('schema_version', '3')"
        )
        conn.execute(
            """
            CREATE TABLE recall_events (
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
                feedback_applied INTEGER NOT NULL DEFAULT 0 CHECK (feedback_applied IN (0, 1)),
                feedback_trace_id TEXT REFERENCES nodes(id),
                feedback_applied_at TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        seeded = (
            ("LEGACYEVENT01", "alpha bravo charlie delta", 0, None),
            ("LEGACYEVENT02", "echo foxtrot golf hotel", 1, "2026-01-01T00:00:01Z"),
            ("LEGACYEVENT03", "india juliett kilo lima", 0, None),
        )
        for index, (event_id, query, feedback_applied, applied_at) in enumerate(seeded):
            conn.execute(
                """
                INSERT INTO recall_events (
                    id, query, scope, requested_scope, resolved_scopes,
                    ambient_context, feedback_applied, feedback_applied_at, created_at
                )
                VALUES (?, ?, 'project:legacy', 'project:legacy',
                        '["project:legacy"]', '{"note":"legacy"}', ?, ?, ?)
                """,
                (event_id, query, feedback_applied, applied_at, f"2026-01-01T00:00:0{index}Z"),
            )
        conn.commit()
    finally:
        conn.close()

    with MemoryStore(db) as store:
        row = store.connection.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()
        assert row["value"] == str(SCHEMA_VERSION)

        columns = {
            r["name"]
            for r in store.connection.execute(
                "PRAGMA table_info(recall_events)"
            ).fetchall()
        }
        assert "transport_session_id" in columns
        assert {"fingerprint", "gated"}.isdisjoint(columns)

        # The transport index lands on the same open: the pre-v4 column
        # migration must run before the unconditional CREATE INDEX.
        index_names = {
            r["name"]
            for r in store.connection.execute(
                "PRAGMA index_list('recall_events')"
            ).fetchall()
        }
        assert "idx_recall_events_transport_created" in index_names

        by_id = {event.id: event for event in store.list_recall_events(scope="project:legacy")}
        assert set(by_id) == {"LEGACYEVENT01", "LEGACYEVENT02", "LEGACYEVENT03"}
        assert by_id["LEGACYEVENT01"].feedback_applied is False
        assert by_id["LEGACYEVENT02"].feedback_applied is True
        assert by_id["LEGACYEVENT03"].feedback_applied is False
        assert all(event.transport_session_id is None for event in by_id.values())
        assert by_id["LEGACYEVENT02"].ambient_context == {"note": "legacy"}

        recorded = store.record_recall_event(
            query="mike november oscar papa",
            scope="project:fresh",
            ambient_context={"transport_session_id": "transport-1"},
        )
        fetched = store.get_recall_event(recorded.id)
        assert fetched is not None
        assert fetched.transport_session_id == "transport-1"
        assert fetched.ambient_context == {"transport_session_id": "transport-1"}

        # Equal transport ids match...
        pending = store.pending_recall_events(
            scope="project:fresh",
            context={"transport_session_id": "transport-1"},
        )
        assert [event.id for event in pending] == [recorded.id]

        # ...while differing transport ids reject.
        mismatched = store.pending_recall_events(
            scope="project:fresh",
            context={"transport_session_id": "transport-2"},
        )
        assert mismatched == []


@pytest.mark.parametrize("writer_fills_fingerprint", [True, False])
def test_reopen_fingerprints_current_content_after_concurrent_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer_fills_fingerprint: bool,
) -> None:
    db = tmp_path / "edit.sqlite3"
    with MemoryStore(db) as writer:
        node = writer.create_node(level="concept", content="old source")
        with writer.transaction():
            writer.connection.execute("UPDATE nodes SET content_fingerprint = NULL")

        def edit_during_hash(content: str) -> str:
            if content == node.content:
                if writer_fills_fingerprint:
                    writer.update_node(node.id, content="new source")
                else:
                    with writer.transaction():
                        writer.connection.execute("UPDATE nodes SET content = 'new source'")
            return _content_fingerprint(content)

        with monkeypatch.context() as patch:
            patch.setattr(storage_module, "_content_fingerprint", edit_during_hash)
            with MemoryStore(db) as reopened:
                row = reopened.connection.execute(
                    "SELECT content, content_fingerprint FROM nodes"
                ).fetchone()
                assert tuple(row) == ("new source", _content_fingerprint("new source"))

    with MemoryStore(db) as consumer:
        copy = consumer.create_node(level="concept", content="new source")
        assert not copy.decayed
        assert consumer.get_node(node.id).decay_reason == "duplicate_content"


def test_reopen_rolls_back_partial_fingerprint_repair(tmp_path: Path) -> None:
    db = tmp_path / "rollback.sqlite3"
    with MemoryStore(db) as writer:
        writer.append_trace("first")
        writer.soft_delete_node(writer.append_trace("second").id)
        with writer.transaction():
            writer.connection.execute("UPDATE nodes SET content_fingerprint = NULL")
            writer.connection.execute(
                """CREATE TRIGGER fail_second BEFORE UPDATE OF content_fingerprint ON nodes
                   WHEN EXISTS (SELECT 1 FROM nodes WHERE content_fingerprint IS NOT NULL)
                   BEGIN SELECT RAISE(ABORT, 'second fingerprint'); END"""
            )

        with pytest.raises(sqlite3.IntegrityError, match="second fingerprint"):
            MemoryStore(db)
        assert writer.connection.execute("SELECT COUNT(content_fingerprint) FROM nodes").fetchone()[0] == 0
        writer.connection.execute("DROP TRIGGER fail_second")

    with MemoryStore(db) as reopened:
        assert dict(reopened.connection.execute("SELECT content, content_fingerprint FROM nodes")) == {
            text: _content_fingerprint(text) for text in ("first", "second")
        }


def test_repeated_initialize_does_not_rewrite_existing_fingerprints(
    tmp_path: Path,
) -> None:
    db = tmp_path / "stable.sqlite3"
    with MemoryStore(db) as store:
        trace = store.append_trace(
            "stable content fixture", {"scope": "project:demo"}
        )
        store.connection.execute(
            """CREATE TRIGGER reject_rewrite BEFORE UPDATE OF content_fingerprint ON nodes
               BEGIN SELECT RAISE(ABORT, 'unexpected rewrite'); END"""
        )

    with MemoryStore(db) as store:
        row = store.connection.execute(
            "SELECT content_fingerprint FROM nodes WHERE id = ?", (trace.id,)
        ).fetchone()
        assert row["content_fingerprint"] == _content_fingerprint(trace.content)

        statements = []
        store.connection.set_trace_callback(statements.append)
        store._backfill_missing_content_fingerprints()
        store.connection.set_trace_callback(None)
        query, = statements
        plan = store.connection.execute("EXPLAIN QUERY PLAN " + query)
        assert any("idx_nodes_missing_fingerprint" in step["detail"] for step in plan)


def _record_event_at(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    at: str,
    *,
    results: list[dict[str, object]],
    scope: str = "project:history",
    task: str | None = "task-a",
    transport: str | None = None,
):
    monkeypatch.setattr(storage_module, "_utc_now", lambda: at)
    ambient: dict[str, str] = {}
    if task is not None:
        ambient["task"] = task
    if transport is not None:
        ambient["transport_session_id"] = transport
    return store.record_recall_event(
        query=f"query at {at}",
        scope=scope,
        ambient_context=ambient,
        results=results,
    )


def _organic_tail(node_id: str, prefix: str) -> list[dict[str, object]]:
    return [
        {"node_id": f"{prefix}-HEAD-0"},
        {"node_id": f"{prefix}-HEAD-1"},
        {"node_id": f"{prefix}-HEAD-2"},
        {"node_id": node_id},
    ]


@pytest.mark.parametrize("interrupted", [False, True])
def test_restore_event_times_for_lookup_work_without_decoding_bodies(tmp_path, monkeypatch, interrupted):
    db = tmp_path / "events.db"
    headers = "SELECT recall_event_id, occurred_at, scope, transport_session_id, task FROM recall_history_events"
    with MemoryStore(db) as store:
        event = _record_event_at(
            store, monkeypatch, "2026-03-01T01:00:00.123456+01:00", results=[], transport="T",
        )
        expected = [(event.id, "2026-03-01T00:00:00.123456Z", "project:history", None, None)]
        assert [tuple(row) for row in store.connection.execute(headers)] == expected
        with store.transaction():
            store.connection.execute("UPDATE recall_events SET results = '{'")
            if interrupted:
                store.connection.execute("DELETE FROM recall_history_events")
                store.connection.execute(_HISTORY_STATE)
            else:
                store.connection.execute("DROP TABLE recall_history_events")

    with MemoryStore(db) as store:
        assert [tuple(row) for row in store.connection.execute(headers)] == expected
        for microsecond in (123455, 123456):
            store.record_lookup_event(
                ["A"], transport_session_id="T", occurred_at=f"2026-03-01T00:00:00.{microsecond}Z",
            )
        assert [row[0] for row in store.connection.execute(
            "SELECT work_key FROM recall_map_observations WHERE action='lookup'"
        )] == ['["project:history","work","task-a"]']
        with store.transaction():
            store.connection.execute("DELETE FROM recall_history_events")
    with MemoryStore(db) as store:
        assert not store.connection.execute("SELECT 1 FROM recall_history_events").fetchone()


_HISTORY_STATE = """CREATE TABLE recall_delivery_history_state (
    singleton INTEGER PRIMARY KEY, format_version INTEGER NOT NULL,
    complete INTEGER NOT NULL, unavailable_reason TEXT, updated_at TEXT NOT NULL
)"""


def test_record_lookup_event_stores_exactly_what_was_requested(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        event_id = store.record_lookup_event(
            # A duplicate, a blank, and an id that resolves to nothing.
            ["ASKED-A", "ASKED-A", "  ", "ASKED-GONE"],
            transport_session_id="agent-transport",
            occurred_at="2026-08-01T00:00:00Z",
        )
        assert event_id
        rows = [
            dict(row)
            for row in store.connection.execute(
                f"SELECT * FROM {RECALL_LOOKUP_EVENT_TABLE} ORDER BY node_id"
            )
        ]
        assert [row["node_id"] for row in rows] == ["ASKED-A", "ASKED-GONE"]
        assert {row["lookup_event_id"] for row in rows} == {event_id}
        assert {row["occurred_at"] for row in rows} == {
            "2026-08-01T00:00:00.000000Z"
        }
        assert {row["transport_session_id"] for row in rows} == {"agent-transport"}

        # Lazy iterators preserve first-occurrence order and exact non-blank bytes,
        # while dropping blank-after-strip and None inputs.
        inserts = []
        store.connection.set_trace_callback(inserts.append)
        lazy_event_id = store.record_lookup_event(
            (item for item in ("q ", "  ", None, "q", "q ", 42, "42", " q")),  # type: ignore[arg-type]
            transport_session_id="agent-transport",
            occurred_at="2026-08-01T00:00:01Z",
        )
        assert lazy_event_id
        store.connection.set_trace_callback(None)
        statements = [sql for sql in inserts if "INSERT INTO recall_lookup_events" in sql]
        assert len(statements) == 4
        for sql, key in zip(statements, ["q ", "q", "42", " q"]):
            assert f"'{key}'" in sql
        lazy_rows = [
            row["node_id"]
            for row in store.connection.execute(
                f"SELECT node_id FROM {RECALL_LOOKUP_EVENT_TABLE} "
                "WHERE lookup_event_id = ? ORDER BY node_id",
                (lazy_event_id,),
            )
        ]
        assert lazy_rows == sorted(["q ", "q", "42", " q"])

        # Nothing to record is not an event (including lazy blank-only inputs).
        assert store.record_lookup_event([]) is None
        assert store.record_lookup_event(["", None]) is None  # type: ignore[list-item]
        assert store.record_lookup_event(item for item in ("", " \t ", None)) is None  # type: ignore[arg-type]
        assert (
            store.connection.execute(
                f"SELECT COUNT(*) FROM {RECALL_LOOKUP_EVENT_TABLE}"
            ).fetchone()[0]
            == 6
        )

        with pytest.raises(ValueError):
            store.record_lookup_event(["ASKED-A"], occurred_at="not a timestamp")


@pytest.mark.parametrize("outcome", ["absent_column", None, 0, 1])
def test_legacy_delivery_evidence_survives_open_map_changes_and_lookup(tmp_path, monkeypatch, outcome):
    db = tmp_path / "history.sqlite3"
    with MemoryStore(db) as store:
        old = _record_event_at(
            store, monkeypatch, "2026-01-01T00:00:00Z",
            results=_organic_tail("A", "old"), transport="T",
        )
        conn = store.connection
        conn.execute(_HISTORY_STATE)
        conn.executescript("""
            INSERT INTO recall_delivery_history_state VALUES (1, 2, 1, NULL, '2026-01-01');
            CREATE TABLE recall_delivery_history (
                delivery_event_id TEXT NOT NULL REFERENCES recall_history_events(recall_event_id),
                node_id TEXT NOT NULL, delivered_at TEXT NOT NULL, outcome_end TEXT NOT NULL,
                transport_session_id TEXT, scope TEXT NOT NULL, task TEXT,
                transport_matched INTEGER NOT NULL DEFAULT 0,
                transport_consumed INTEGER NOT NULL DEFAULT 0,
                fallback_consumed INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(delivery_event_id, node_id)
            ) WITHOUT ROWID;
            CREATE TABLE recall_history_result_nodes (
                recall_event_id TEXT NOT NULL REFERENCES recall_history_events(recall_event_id),
                node_id TEXT NOT NULL, PRIMARY KEY(recall_event_id, node_id)
            ) WITHOUT ROWID;
            CREATE INDEX idx_recall_delivery_history_transport_time
                ON recall_delivery_history(transport_session_id, delivered_at, outcome_end);
            CREATE INDEX idx_recall_history_events_scope_task_time
                ON recall_history_events(scope, task, occurred_at);
            CREATE INDEX idx_recall_delivery_history_node_window ON recall_delivery_history(node_id, outcome_end);
            CREATE INDEX other_delivery_index ON recall_delivery_history(task);
            UPDATE recall_history_events SET transport_session_id = 'T', task = 'task-a';
            INSERT INTO recall_history_result_nodes SELECT recall_event_id, 'A' FROM recall_history_events;
            INSERT INTO recall_delivery_history
                SELECT recall_event_id, 'A', occurred_at, '2026-01-02T00:00:00.000000Z',
                       transport_session_id, scope, task, 1, 0, 1 FROM recall_history_events;
        """)
        if outcome == "absent_column":
            conn.execute("UPDATE recall_delivery_history_state SET format_version = 1")
        else:
            conn.execute("ALTER TABLE recall_delivery_history ADD COLUMN lookup_consumed INTEGER")
            conn.execute("UPDATE recall_delivery_history SET lookup_consumed = ?", (outcome,))
        conn.commit()

    def outcomes():
        return [tuple(row) for row in conn.execute(
            """SELECT node_id, transport_matched, transport_consumed, fallback_consumed, lookup_consumed
               FROM recall_delivery_history ORDER BY delivered_at, node_id"""
        )]

    historical = ("A", 1, 0, 1, None if outcome == "absent_column" else outcome)
    with MemoryStore(db) as store:
        conn = store.connection
        assert outcomes() == [historical]
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert "idx_recall_delivery_history_transport_time" not in indexes
        assert "idx_recall_history_events_scope_task_time" not in indexes
        assert "other_delivery_index" in indexes
        assert "idx_recall_delivery_history_node_window" not in indexes
        assert "idx_recall_delivery_history_outcome_end" in indexes
        assert tuple(conn.execute(
            "SELECT complete, unavailable_reason FROM recall_delivery_history_state"
        ).fetchone()) == (0, "not_recorded")
        statements = []
        conn.set_trace_callback(statements.append)
        _record_event_at(
            store, monkeypatch, "2026-01-01T02:00:00Z",
            results=_organic_tail("A", "new"), transport="T",
        )
        store.attach_recall_map(old.id, {"clusters": [{"medoid": {"node_id": "B"}}]})
        store.record_lookup_event(["A", "B"], occurred_at="2026-01-01T03:00:00Z")
        store.attach_recall_map(old.id, None)
        conn.set_trace_callback(None)
        assert not any("recall_delivery_history" in sql for sql in statements)
        assert outcomes() == [historical]
        conn.execute("DELETE FROM recall_delivery_history_state")
        conn.commit()

    with MemoryStore(db) as store:
        conn = store.connection
        assert outcomes() == [historical]
        assert [tuple(row) for row in conn.execute(
            "SELECT transport_session_id, task FROM recall_history_events ORDER BY occurred_at"
        )] == [("T", "task-a"), (None, None)]
        assert [tuple(row) for row in conn.execute("SELECT * FROM recall_history_result_nodes")] == [(old.id, "A")]
        now = datetime(2026, 1, 3, 1, tzinfo=timezone.utc)
        preview = store.recall_telemetry_prune_summary(now=now, max_age_days=1)
        assert preview["counts"][RECALL_HISTORY_RESULT_TABLE] == 1
        pruned = store.prune_recall_telemetry(now=now, max_age_days=1)
        assert pruned[RECALL_HISTORY_RESULT_TABLE] == 1
        assert pruned[RECALL_DELIVERY_HISTORY_TABLE] == 1
        assert outcomes() == []
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_recall_delivery_history_is_bounded_and_isolated(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        receipt = {"kind": "full", "content_sha256": "source", "delivered_sha256": "source"}
        events = [
            store.record_recall_event(
                query="alpha", scope="project:alpha",
                ambient_context={"transport_session_id": "transport-1"},
                results=[{"node_id": f"NODE-{index}", "score": 0.5, "delivery": receipt}],
            )
            for index in range(5)
        ]
        store.record_recall_event(
            query="other", scope="project:other",
            ambient_context={"transport_session_id": "transport-2"},
            results=[{"node_id": "OTHER"}],
        )
        args = {"transport_session_id": "transport-1"}
        history = store.recall_delivery_history(**args)
        assert [row["node_id"] for row in history] == [f"NODE-{i}" for i in reversed(range(5))]
        assert all(row["score"] == 0.5 for row in history)
        assert len(store.recall_delivery_history(**args, max_events=2)) == 2
        assert store.recall_delivery_history(**args, max_events=0) == []
        assert store.recall_delivery_history() == []
        assert store.recall_delivery_history("missing") == []
        assert store.get_recall_event(events[0].id).result_ids == ["NODE-0"]


def test_recall_events_transport_index_exists_and_serves_the_probe(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        store.recall_delivery_history("transport-1")
        store.connection.set_trace_callback(None)
        query, = statements
        plan = " ".join(row["detail"] for row in store.connection.execute("EXPLAIN QUERY PLAN " + query))
        assert "idx_recall_events_transport_created" in plan
        assert "TEMP B-TREE" not in plan


@pytest.mark.parametrize(("index", "column"), [
    ("idx_recall_events_transport_created", "transport_session_id"),
    ("idx_recall_events_session_created", "session_id"),
])
@pytest.mark.parametrize("order", ["ASC", "DESC"])
def test_session_window_index_migrates_once(tmp_path: Path, index: str, column: str, order: str) -> None:
    db = tmp_path / "memory.sqlite3"
    with MemoryStore(db) as store, store.transaction():
        store.connection.execute(f"DROP INDEX {index}")
        store.connection.execute(f"CREATE INDEX {index} ON recall_events({column}, created_at {order})")
        store.connection.executemany(
            f"INSERT INTO recall_events(id, query, created_at, {column}) VALUES (?, 'alpha', '2026-01-01T00:00:00Z', ?)",
            [("missing", None), ("empty", ""), ("first", "a"), ("last", "a")],
        )
        rows = store.connection.execute("SELECT rowid, * FROM recall_events ORDER BY rowid").fetchall()

    with MemoryStore(db) as store:
        assert store.connection.execute("SELECT rowid, * FROM recall_events ORDER BY rowid").fetchall() == rows
        assert [(r["name"], r["desc"]) for r in store.connection.execute(f"PRAGMA index_xinfo({index})")] == [
            (column, 0), ("created_at", 0), (None, 0),
        ]
        indexed = store.connection.execute(
            f"SELECT id FROM recall_events INDEXED BY {index} WHERE {column} IS NOT NULL "
            "ORDER BY created_at DESC, rowid DESC"
        )
        assert [row["id"] for row in indexed] == ["last", "first", "empty"]
        # A rebuild discards the index statistics, even if it reuses its root page.
        store.connection.execute(f"ANALYZE {index}")
        stats = store.connection.execute("SELECT stat FROM sqlite_stat1 WHERE idx = ?", (index,)).fetchone()
        assert stats["stat"].split()[0] == "3"

    with MemoryStore(db) as store:
        assert store.connection.execute("SELECT stat FROM sqlite_stat1 WHERE idx = ?", (index,)).fetchone() == stats


def test_recall_fingerprint_collapses_whitespace_and_binds_scope() -> None:
    base = recall_fingerprint("goal api recipe", "project:alpha")
    assert base == recall_fingerprint("  goal   api\trecipe \n", "project:alpha")
    assert base != recall_fingerprint("goal api recipe", "project:beta")
    assert base != recall_fingerprint("goal api recipes", "project:alpha")
    assert base != recall_fingerprint("goal api recipe", None)
    # The payload encoding is a stability contract: stored fingerprints must
    # keep matching recomputed ones across releases.
    assert base == hashlib.sha256(b"goal api recipe\nproject:alpha").hexdigest()


# ----------------------------------------------------------------------
# recall_events.task_pattern — the map's cache label, as a column
# ----------------------------------------------------------------------


def _recall_event_columns(store: MemoryStore) -> list[str]:
    return [
        str(row["name"])
        for row in store.connection.execute("PRAGMA table_info(recall_events)")
    ]


def test_recall_events_lifts_task_pattern_out_of_the_ambient_context(
    tmp_path: Path,
) -> None:
    """Written on the same pass as ``task``, from the same place.

    ``task_pattern`` is the label the recall map keys its cache on, and until
    it was a column the delivery history could not be filtered by it — so a
    client whose ``task`` changes every turn had an empty history under every
    key it ever used. The value was never missing, only unqueryable: it has
    always been in the ambient JSON.
    """

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        event = store.record_recall_event(
            query="what is nearby",
            scope="project:lm",
            ambient_context={
                "task": "chat:5f3a91/turn-7",
                "task_pattern": "lm/recall-map",
            },
        )
        row = store.connection.execute(
            "SELECT task, task_pattern, ambient_context FROM recall_events WHERE id = ?",
            (event.id,),
        ).fetchone()

        assert row["task"] == "chat:5f3a91/turn-7"
        assert row["task_pattern"] == "lm/recall-map"
        # The column is a lift, not a move: the ambient JSON is unchanged, so
        # every existing reader of it keeps working.
        assert json.loads(row["ambient_context"])["task_pattern"] == "lm/recall-map"

        # A caller that sends none leaves NULL, which is what the read's
        # fallback to `task` keys on.
        bare = store.record_recall_event(query="q", scope="project:lm")
        assert (
            store.connection.execute(
                "SELECT task_pattern FROM recall_events WHERE id = ?", (bare.id,)
            ).fetchone()["task_pattern"]
            is None
        )


def test_recent_recall_map_history_filters_on_the_map_key_label(
    tmp_path: Path,
) -> None:
    """The read the curtail rule needs: one pattern, whatever the turn said.

    Three deliveries of one tree-goal, each under a task string no other
    delivery uses. Filtering by ``task`` returns one row per turn — which is
    why the streak never accumulated. Filtering by the pattern returns the
    history that actually belongs to the key.
    """

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        ids = [
            store.record_recall_event(
                query=f"turn {index}",
                scope="project:lm",
                ambient_context={
                    "task": f"chat:5f3a91/turn-{index}",
                    "task_pattern": "lm/recall-map",
                },
                recall_map={"clusters": [{"label": "alpha", "count": 2}], "pool": 9},
            ).id
            for index in range(3)
        ]
        other = store.record_recall_event(
            query="a different tree goal",
            scope="project:lm",
            ambient_context={
                "task": "chat:5f3a91/turn-9",
                "task_pattern": "lm/decay-sweep",
            },
            recall_map={"clusters": [{"label": "beta", "count": 1}], "pool": 4},
        ).id

        by_pattern = store.recent_recall_map_history(
            scope="project:lm", task="chat:5f3a91/turn-3", task_pattern="lm/recall-map"
        )
        assert [row["id"] for row in by_pattern] == list(reversed(ids))

        # ...and the neighbouring pattern in the same scope is not in it.
        assert other not in {row["id"] for row in by_pattern}
        assert [
            row["id"]
            for row in store.recent_recall_map_history(
                scope="project:lm", task_pattern="lm/decay-sweep"
            )
        ] == [other]

        # The task-only read is untouched: same call, same answer as before
        # the column existed.
        assert [
            row["id"]
            for row in store.recent_recall_map_history(
                scope="project:lm", task="chat:5f3a91/turn-1"
            )
        ] == [ids[1]]


def test_recent_recall_map_history_falls_back_to_task_for_patternless_rows(
    tmp_path: Path,
) -> None:
    """A row with no pattern is offered its only other identity, and no more.

    Every row written before the column existed is this shape. Without the
    fallback, deploying the column would blank every accrued delivery history
    in the database; with a fallback that ignored ``task`` it would merge every
    legacy delivery in the scope into whichever pattern asked first.
    """

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        payload = {"clusters": [{"label": "alpha", "count": 2}], "pool": 9}
        legacy = store.record_recall_event(
            query="before the column",
            scope="project:lm",
            ambient_context={"task": "recall-map/ae-contract-doc"},
            recall_map=payload,
        ).id
        stranger = store.record_recall_event(
            query="somebody else's legacy row",
            scope="project:lm",
            ambient_context={"task": "decay/ttl-sweep"},
            recall_map=payload,
        ).id

        matched = store.recent_recall_map_history(
            scope="project:lm",
            task="recall-map/ae-contract-doc",
            task_pattern="lm/recall-map",
        )
        assert [row["id"] for row in matched] == [legacy]
        assert stranger not in {row["id"] for row in matched}

        # A task-less pattern key sees only task-less legacy rows.
        assert (
            store.recent_recall_map_history(
                scope="project:lm", task_pattern="lm/recall-map"
            )
            == []
        )


def test_task_pattern_column_migrates_additively_and_keeps_column_order(
    tmp_path: Path,
) -> None:
    """A migrated file and a fresh one must be indistinguishable.

    Column *order* and not merely membership, because the DDL text is what
    SQLite reconstructs on ``ALTER TABLE ... DROP COLUMN`` and what every
    positional read of this table is written against. The two append-migrations
    run in DDL order — ``recall_map`` then ``task_pattern`` — so a database
    that has neither, one that has only the first, and a fresh one all converge.
    """

    fresh = tmp_path / "fresh.sqlite3"
    with MemoryStore(fresh) as store:
        expected = _recall_event_columns(store)
    assert expected[-2:] == ["recall_map", "task_pattern"]

    migrated = tmp_path / "migrated.sqlite3"
    with MemoryStore(migrated) as store:
        store.record_recall_event(query="seed", scope="project:lm")

    connection = sqlite3.connect(migrated)
    try:
        # A database predating the column predates the index that names it,
        # and SQLite refuses to drop a column any index still mentions.
        connection.execute("DROP INDEX idx_recall_events_scope_work_created")
        connection.execute("DROP INDEX idx_recall_events_scope_pattern")
        connection.execute("ALTER TABLE recall_events DROP COLUMN task_pattern")
        connection.execute("ALTER TABLE recall_events DROP COLUMN recall_map")
        connection.commit()
    finally:
        connection.close()

    # Reopening reconciles both, in order, and reopening again changes nothing.
    for _ in range(2):
        with MemoryStore(migrated) as store:
            assert _recall_event_columns(store) == expected
            index_names = {
                str(row["name"])
                for row in store.connection.execute(
                    "PRAGMA index_list('recall_events')"
                )
            }
            assert "idx_recall_events_scope_work_created" in index_names


def test_task_pattern_backfills_from_the_ambient_json_of_legacy_rows(
    tmp_path: Path,
) -> None:
    """The column starts as complete as the history it describes.

    Backfilled rather than left NULL because the value was never lost — every
    recall event stores its whole ambient context — and a curtail rule that
    began counting only at deploy time would be blind to exactly the accrued
    silence it exists to notice.
    """

    db = tmp_path / "legacy.sqlite3"
    with MemoryStore(db) as store:
        store.record_recall_event(
            query="carried a pattern",
            scope="project:lm",
            ambient_context={"task": "t", "task_pattern": "lm/recall-map"},
        )
        store.record_recall_event(
            query="carried none",
            scope="project:lm",
            ambient_context={"task": "t"},
        )

    connection = sqlite3.connect(db)
    try:
        # The shape of a database written before the column existed: the JSON
        # still has the value, the column does not exist yet.
        connection.execute("DROP INDEX idx_recall_events_scope_work_created")
        connection.execute("DROP INDEX idx_recall_events_scope_pattern")
        connection.execute("ALTER TABLE recall_events DROP COLUMN task_pattern")
        # ...plus one row no json_* function may be pointed at. A single
        # malformed legacy document must not make the database unopenable.
        connection.execute(
            """
            INSERT INTO recall_events (
                id, query, scope, requested_scope, resolved_scopes,
                ambient_context, created_at
            ) VALUES ('LEGACYBROKEN', 'q', 'project:lm', 'project:lm',
                      '["project:lm"]', 'not json at all{"task_pattern"', '2026-01-01T00:00:00Z')
            """
        )
        connection.commit()
    finally:
        connection.close()

    with MemoryStore(db) as store:
        lifted = {
            str(row["query"]): row["task_pattern"]
            for row in store.connection.execute(
                "SELECT query, task_pattern FROM recall_events"
            )
        }
        assert lifted["carried a pattern"] == "lm/recall-map"
        assert lifted["carried none"] is None
        assert lifted["q"] is None

    # Idempotent, and terminal: a second open finds nothing left to do.
    with MemoryStore(db) as store:
        before = store.connection.total_changes
        store._backfill_recall_events_task_pattern()
        assert store.connection.total_changes == before


def test_task_pattern_backfill_ignores_non_string_ambient_values(
    tmp_path: Path,
) -> None:
    """Only what the write path itself would have stored gets lifted.

    ``_optional_str`` on the write path yields a string or nothing, so a caller
    that put an object under the key never had a column; the backfill must not
    invent one for it by stringifying JSON.
    """

    db = tmp_path / "odd.sqlite3"
    with MemoryStore(db) as store:
        store.record_recall_event(query="seed", scope="project:lm")

    connection = sqlite3.connect(db)
    try:
        connection.execute("DROP INDEX idx_recall_events_scope_work_created")
        connection.execute("DROP INDEX idx_recall_events_scope_pattern")
        connection.execute("ALTER TABLE recall_events DROP COLUMN task_pattern")
        connection.execute(
            """
            UPDATE recall_events
            SET ambient_context = '{"task_pattern":{"nested":"object"}}'
            WHERE query = 'seed'
            """
        )
        connection.commit()
    finally:
        connection.close()

    with MemoryStore(db) as store:
        assert (
            store.connection.execute(
                "SELECT task_pattern FROM recall_events WHERE query = 'seed'"
            ).fetchone()["task_pattern"]
            is None
        )
