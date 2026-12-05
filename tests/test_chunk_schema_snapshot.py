"""One chunk-column projection per owned recall snapshot, shared by its readers.

The paired mode below reproduces the pre-change schema probe (one
``PRAGMA table_info(node_chunk_embeddings)`` per consumer call) on a byte-cloned
fixture, so every comparison isolates the projection lifetime from retrieval
behaviour.
"""

from dataclasses import asdict
import re
import sqlite3

import pytest

from fixture_vectors import fixture_vector
from living_memory import server
from living_memory.chunking import chunk_text
from living_memory.delivery import DeliveryHistory, shape_recall_results
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.retrieval import MemoryRecallService
from living_memory.storage import MemoryStore
from test_mcp_server import FakeMCP


SCOPES = ("global", "project:alpha", "project:beta")
QUERY = "orbital telemetry drift"
FILLER = "Ordinary archive material about schedules and meetings. "
TARGET_VECTOR = [1.0, 0.0, 0.0]
BACKGROUND_VECTOR = [0.32, 0.947, 0.0]
VOLATILE_KEYS = {"recall_event_id", "last_accessed", "updated_at", "created_at"}
ULID = re.compile(r"\b[0-9A-HJKMNP-TV-Z]{26}\b")
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
WRITE_OPS = {"INSERT", "UPDATE", "DELETE", "BEGIN", "COMMIT", "SAVEPOINT", "RELEASE", "ROLLBACK"}


class FixedEmbedder:
    def embed(self, text):
        return fixture_vector([1.0, 0.0, 0.0])


@pytest.fixture(autouse=True)
def deterministic_runtime(monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)


def add_node(store, node_id, scope, *, vector, target=False):
    content = (
        f"Public fact {node_id}: orbital telemetry drift note. " if target
        else f"Archive record {node_id}. "
    ) + FILLER * 80 + " The amber hatch stays closed during migration."
    node = store.create_node(
        node_id=node_id, level="trace", content=content, context={"scope": scope},
    )
    store.replace_node_chunks(node.id, [
        (chunk, fixture_vector(vector)) for chunk in chunk_text(content)
    ])


def build_fixture(path):
    with MemoryStore(path) as store:
        for index in range(12):
            add_node(
                store, f"node-{index:02d}", SCOPES[index % 3],
                vector=TARGET_VECTOR if index == 0 else BACKGROUND_VECTOR,
                target=index == 0,
            )
        add_node(store, "node-correct", "project:alpha", vector=BACKGROUND_VECTOR)
        store.create_connection("node-correct", "node-00", "supersedes")


@pytest.fixture(scope="module")
def base_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("chunk-schema-snapshot") / "base.sqlite3"
    build_fixture(path)
    return path


def clone_database(source, destination):
    origin = sqlite3.connect(source)
    copy = sqlite3.connect(destination)
    try:
        origin.backup(copy)
    finally:
        copy.close()
        origin.close()


def legacy_columns(store):
    return frozenset(
        str(row[1])
        for row in store.connection.execute("PRAGMA table_info(node_chunk_embeddings)")
    )


def use_per_read_probes(store):
    """The pre-change behaviour: every chunk reader asks SQLite itself."""
    store._chunk_columns = lambda: legacy_columns(store)


def service(store):
    return MemoryRecallService(store, embedder=FixedEmbedder())


def direct_recall(reader, scope):
    results = reader.memory_recall(
        QUERY, scope=scope, depth=0, max_results=3,
        log_access=False, log_event=False, repair_pending=False,
    )
    relevance = reader.last_query_relevance
    return {
        "results": [asdict(result) for result in results],
        "residual": [asdict(result) for result in reader.last_residual],
        "ranked": [
            (result.node_id, result.score, result.bm25_score, result.vector_score,
             result.graph_score, result.trigger_score, result.withheld, result.superseded)
            for result in (relevance.ranked if relevance is not None else ())
        ],
        "corrections": dict(relevance.corrections_by_superseded or {})
        if relevance is not None else {},
    }


def canonical(value):
    if isinstance(value, dict):
        return {
            key: canonical(item) for key, item in value.items()
            if key not in VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def is_schema_probe(sql):
    return "PRAGMA table_info(node_chunk_embeddings)" in sql


def read_signature(statements):
    return [
        ULID.sub("<ulid>", TIMESTAMP.sub("<time>", sql)) for sql in statements
        if not is_schema_probe(sql) and sql.split()[0].upper() not in WRITE_OPS
    ]


def open_mcp(path, monkeypatch, *, legacy):
    monkeypatch.setattr(
        server, "MemoryRecallService",
        lambda store: MemoryRecallService(store, embedder=FixedEmbedder()),
    )
    mcp = server.create_mcp_server(path, mcp_factory=FakeMCP)
    if legacy:
        use_per_read_probes(mcp.memory_store)
    return mcp


def traced_recalls(mcp, calls):
    store = mcp.memory_store
    statements = []
    passage_calls = []
    original_passages = store.get_chunk_passages

    def counted_passages(ids):
        passage_calls.append(len(list(ids)))
        return original_passages(ids)

    store.get_chunk_passages = counted_passages
    store.connection.set_trace_callback(statements.append)
    try:
        payloads = []
        phases = []
        marks = [0]
        for scope, view in calls:
            payloads.append(mcp.tools["memory_recall"](
                QUERY, scope=scope, depth=0, max_results=3, view=view,
            ))
            marks.append(len(statements))
        for before, after in zip(marks, marks[1:]):
            phases.append(statements[before:after])
    finally:
        store.connection.set_trace_callback(None)
        store.get_chunk_passages = original_passages
    return payloads, phases, passage_calls


def assert_non_degenerate(payload):
    results = payload["results"]
    bodies = [
        (result.get("node") or result, result.get("delivery")) for result in results
    ]
    assert results
    assert any(
        delivery == "snippet" and body.get("content")
        for body, delivery in bodies
    ), [(body.get("id"), delivery, len(body.get("content") or "")) for body, delivery in bodies]
    assert any(result.get("superseded") for result in results)
    recall_map = payload["recall_map"]
    assert recall_map["pool"] > 0
    assert recall_map["clusters"] or recall_map["filtered"]["names"]


@pytest.mark.parametrize("scope", [None, "project:alpha"])
def test_direct_results_residuals_and_ranking_match_on_cloned_fixtures(
    base_db, tmp_path, scope,
):
    observed = {}
    for mode in ("shared", "legacy"):
        path = tmp_path / f"{mode}.sqlite3"
        clone_database(base_db, path)
        with MemoryStore(path) as store:
            if mode == "legacy":
                use_per_read_probes(store)
            observed[mode] = direct_recall(service(store), scope)

    assert observed["shared"] == observed["legacy"]
    assert observed["shared"]["results"]
    assert observed["shared"]["residual"]
    assert any(
        result["semantic_passage"] for result in observed["shared"]["results"]
    )
    assert observed["shared"]["corrections"]


@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("scope", [None, "project:alpha"])
def test_real_mcp_payloads_match_cold_and_warm_on_cloned_fixtures(
    base_db, tmp_path, monkeypatch, view, scope,
):
    monkeypatch.setenv("LM_RECALL_MAP", "1")
    observed = {}
    for mode in ("shared", "legacy"):
        path = tmp_path / f"{mode}.sqlite3"
        clone_database(base_db, path)
        mcp = open_mcp(path, monkeypatch, legacy=(mode == "legacy"))
        try:
            payloads, _, passages = traced_recalls(mcp, [(scope, view), (scope, view)])
        finally:
            mcp.memory_store.close()
        assert passages == [3, 3]
        observed[mode] = [canonical(payload) for payload in payloads]

    assert observed["shared"] == observed["legacy"]
    assert_non_degenerate(observed["shared"][0])


@pytest.mark.parametrize(
    "scope,legacy_cold",
    [(None, 4), ("project:alpha", 3)],
)
def test_sql_trace_cold_n_plus_one_to_one_and_warm_one(
    base_db, tmp_path, monkeypatch, scope, legacy_cold,
):
    monkeypatch.setenv("LM_RECALL_MAP", "0")
    observed = {}
    for mode in ("shared", "legacy"):
        path = tmp_path / f"{mode}.sqlite3"
        clone_database(base_db, path)
        mcp = open_mcp(path, monkeypatch, legacy=(mode == "legacy"))
        try:
            payloads, phases, passages = traced_recalls(
                mcp, [(scope, "knowledge"), (scope, "knowledge")],
            )
        finally:
            mcp.memory_store.close()
        observed[mode] = {
            "pragmas": [
                sum(is_schema_probe(sql) for sql in phase) for phase in phases
            ],
            "reads": [read_signature(phase) for phase in phases],
            "payloads": [canonical(payload) for payload in payloads],
            "passages": passages,
        }

    shared, legacy = observed["shared"], observed["legacy"]
    assert shared["pragmas"] == [1, 1]
    assert legacy["pragmas"] == [legacy_cold, 1]
    assert shared["reads"] == legacy["reads"]
    assert any("nodes_fts" in sql for sql in shared["reads"][0])
    assert shared["payloads"] == legacy["payloads"]
    assert shared["passages"] == legacy["passages"] == [3, 3]


def test_projection_is_one_immutable_value_only_inside_an_owned_snapshot(tmp_path):
    path = tmp_path / "memory.sqlite3"
    build_fixture(path)
    with MemoryStore(path) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            with store.read_snapshot():
                first = store._chunk_columns()
                assert store._chunk_columns() is first
                with store.read_snapshot():
                    assert store._chunk_columns() is first
                assert sum(is_schema_probe(sql) for sql in statements) == 1
            assert store._chunk_columns_snapshot is None

            # Unowned reads keep the current per-call probe.
            first = store._chunk_columns()
            second = store._chunk_columns()
            assert first is not second
            assert store._chunk_columns_snapshot is None
            assert sum(is_schema_probe(sql) for sql in statements) == 3

            # A caller-owned transaction cannot publish a rollbackable projection.
            with store.transaction():
                inside = store._chunk_columns()
                assert store._chunk_columns() is not inside
                assert store._chunk_columns_snapshot is None
            assert sum(is_schema_probe(sql) for sql in statements) == 5
        finally:
            store.connection.set_trace_callback(None)


def test_schema_projection_disappears_on_snapshot_exit_and_caller_rollback(tmp_path):
    path = tmp_path / "memory.sqlite3"
    build_fixture(path)
    with MemoryStore(path) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            with store.read_snapshot():
                assert "rolled_back" not in store._chunk_columns()
            with pytest.raises(RuntimeError, match="roll back"):
                with store.transaction():
                    store.connection.execute(
                        "ALTER TABLE node_chunk_embeddings ADD COLUMN rolled_back TEXT"
                    )
                    with store.read_snapshot():
                        assert "rolled_back" in store._chunk_columns()
                        assert store._chunk_columns_snapshot is None
                    raise RuntimeError("roll back")
            assert store._chunk_columns_snapshot is None
            with store.read_snapshot():
                assert "rolled_back" not in store._chunk_columns()

            # A later snapshot sees columns added after the previous one exited.
            with store.transaction():
                store.connection.execute(
                    "ALTER TABLE node_chunk_embeddings ADD COLUMN later_column TEXT"
                )
            with store.read_snapshot():
                assert "later_column" in store._chunk_columns()
            assert store._chunk_columns_snapshot is None
            assert sum(is_schema_probe(sql) for sql in statements) == 4
        finally:
            store.connection.set_trace_callback(None)


def test_every_read_only_chunk_consumer_shares_the_snapshot_projection(tmp_path):
    path = tmp_path / "memory.sqlite3"
    build_fixture(path)
    with MemoryStore(path) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            with store.read_snapshot():
                rows = list(store.iter_chunk_embedding_rows(
                    include_identity=True, include_encoder=True, known_only=True,
                ))
                node_id = rows[0][0]
                chunk_id = rows[0][3]
                assert store.get_chunk_passages([chunk_id])
                with store.iter_node_chunk_vectors(
                    [node_id], current_encoded_only=True,
                ) as groups:
                    assert [group[0] for group in groups] == [node_id]
                assert sum(is_schema_probe(sql) for sql in statements) == 1

            # The same three unowned readers probe separately, as before.
            rows = list(store.iter_chunk_embedding_rows(
                include_identity=True, include_encoder=True, known_only=True,
            ))
            store.get_chunk_passages([rows[0][3]])
            with store.iter_node_chunk_vectors(
                [rows[0][0]], current_encoded_only=True,
            ) as groups:
                list(groups)
            assert sum(is_schema_probe(sql) for sql in statements) == 4
        finally:
            store.connection.set_trace_callback(None)


def test_missing_encoder_column_keeps_lexical_recall_and_one_probe(tmp_path):
    path = tmp_path / "memory.sqlite3"
    build_fixture(path)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER chunk_corpus_update")
        connection.execute("DROP INDEX idx_chunk_source_space")
        connection.execute("ALTER TABLE node_chunk_embeddings DROP COLUMN encoder_id")

    with ReadOnlyAuditStore.open_path(path) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            results = service(store).memory_recall(
                QUERY, scope="project:alpha", depth=0, max_results=3,
                log_access=False, log_event=False, repair_pending=False,
            )
            assert results
            assert all(result.vector_score == 0 for result in results)
            assert all(result.bm25_score > 0 for result in results)
            assert sum(is_schema_probe(sql) for sql in statements) == 1
            rows = list(store.iter_chunk_embedding_rows(
                include_identity=True, include_encoder=True, known_only=True,
            ))
            assert rows == []
            with store.iter_node_chunk_vectors(
                [results[0].node_id], current_encoded_only=True,
            ) as groups:
                assert list(groups) == []
        finally:
            store.connection.set_trace_callback(None)

    # Reopening migrates the column in; the next snapshot must see it.
    with MemoryStore(path) as migrated:
        with migrated.read_snapshot():
            assert "encoder_id" in migrated._chunk_columns()
        assert migrated._chunk_columns_snapshot is None


def test_missing_coordinates_keep_full_content_fallback_and_shared_probe(tmp_path):
    path = tmp_path / "memory.sqlite3"
    build_fixture(path)
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE node_chunk_embeddings DROP COLUMN char_start")
        connection.execute("ALTER TABLE node_chunk_embeddings DROP COLUMN char_end")

    with ReadOnlyAuditStore.open_path(path) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            with store.read_snapshot():
                rows = list(store.iter_chunk_embedding_rows(
                    include_identity=True, include_encoder=True, known_only=True,
                ))
                assert store.get_chunk_passages([rows[0][3]]) == {}
                assert sum(is_schema_probe(sql) for sql in statements) == 1

            results = service(store).memory_recall(
                QUERY, scope="project:alpha", depth=0, max_results=3,
                log_access=False, log_event=False, repair_pending=False,
            )
            assert results
            assert all(result.vector_score > 0 for result in results)
            assert all(result.semantic_passage is None for result in results)
            shaped = shape_recall_results(
                results, delivery_history=DeliveryHistory(), snippet_max_chars=300,
                snippet_ladder=(300,), context_value_max_chars=160,
                session_dedup=False, query=QUERY, view="knowledge",
            )
            assert all(entry["delivery"] == "snippet" for entry in shaped)
            assert any(entry.get("content") for entry in shaped)
        finally:
            store.connection.set_trace_callback(None)


def test_missing_chunk_table_degrades_to_lexical_without_a_schema_probe(tmp_path):
    path = tmp_path / "memory.sqlite3"
    build_fixture(path)
    with sqlite3.connect(path) as connection:
        for suffix in ("insert", "delete", "update", "membership", "node_insert", "node_delete"):
            connection.execute(f"DROP TRIGGER chunk_corpus_{suffix}")
        connection.execute("DROP INDEX idx_chunk_source_space")
        connection.execute("DROP TABLE node_chunk_embeddings")

    with ReadOnlyAuditStore.open_path(path) as store:
        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            results = service(store).memory_recall(
                QUERY, scope="project:alpha", depth=0, max_results=3,
                log_access=False, log_event=False, repair_pending=False,
            )
            assert results
            assert all(result.vector_score == 0 for result in results)
            assert all(result.bm25_score > 0 for result in results)
            assert not any(is_schema_probe(sql) for sql in statements)
        finally:
            store.connection.set_trace_callback(None)
