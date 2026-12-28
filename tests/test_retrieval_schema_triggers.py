"""Trigger contributions reuse selected bodies and retain current identity reads."""

from collections import Counter
from threading import RLock
import sqlite3

import pytest

from living_memory import storage
from living_memory.feedback import prepared_feedback
from living_memory.retrieval import MemoryRecallService, SCHEMA_TRIGGER_BASE_SCORE, _Candidate
from living_memory.scope import ScopePlan
from living_memory.storage import MemoryStore


SCOPE = "project:harbor"
QUERY = "harbor inspection"


class Encoder:
    def embed(self, text):
        return []


@pytest.fixture(autouse=True)
def ordinary_recall(monkeypatch):
    monkeypatch.delenv("LM_RECALL_SCHEMA_TRIGGER", raising=False)
    monkeypatch.delenv("LM_RECALL_SCHEMA_DEDUP", raising=False)


def node(store, name, *, level="schema", scope=SCOPE, trigger=QUERY, content=None):
    return store.create_node(
        node_id=name, level=level, content=content if content is not None else f"{QUERY} {name}",
        context={"scope": scope, "trigger": trigger},
    )


def service(store):
    return MemoryRecallService(store, embedder=Encoder())


def recall(retriever, **kwargs):
    return retriever.memory_recall(
        QUERY, scope=SCOPE, depth=0, max_results=10,
        log_access=False, log_event=False, repair_pending=False, **kwargs,
    )


@pytest.mark.parametrize("existing", [(), ("concept", "schema"), ("concept",)])
@pytest.mark.parametrize("scopes", [(SCOPE, "global", SCOPE), (SCOPE, "global", "*")])
def test_collector_hydrates_only_missing_bodies_and_keeps_channel_evidence(
    tmp_path, monkeypatch, existing, scopes,
):
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        nodes = {level: node(store, level, level=level) for level in ("concept", "schema")}
        node(store, "unmatched", trigger="cedar quartz")
        node(store, "decayed")
        store.soft_delete_node("decayed")
        node(store, "trace", level="trace")
        candidates = {
            name: _Candidate(node=nodes[name], bm25_score=0.4, vector_score=0.7)
            for name in existing
        }
        selected = dict(candidates)
        hydrated = []
        hydrate = storage._node_from_row

        def read(row):
            hydrated.append(row["id"])
            return hydrate(row)

        monkeypatch.setattr(storage, "_node_from_row", read)
        service(store)._collect_schema_triggers(
            QUERY + " weather", ScopePlan(SCOPE, scopes), candidates,
        )
        assert Counter(hydrated) == Counter(set(nodes) - set(existing))
        assert set(candidates) == set(nodes)
        for name, candidate in candidates.items():
            assert candidate.trigger_score == pytest.approx(SCHEMA_TRIGGER_BASE_SCORE + 0.05)
            assert candidate.trigger_coverage == pytest.approx(2 / 3)
            if name in selected:
                assert candidate is selected[name]
                assert candidate.node is nodes[name]
                assert (candidate.bm25_score, candidate.vector_score) == (0.4, 0.7)


@pytest.mark.parametrize("query", ["", "cedar quartz"])
def test_no_matching_triggers_read_no_bodies(tmp_path, monkeypatch, query):
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node(store, "schema")

        def unexpected(row):
            pytest.fail("unmatched trigger hydrated a body")

        monkeypatch.setattr(storage, "_node_from_row", unexpected)
        candidates = {}
        service(store)._collect_schema_triggers(query, ScopePlan(SCOPE, (SCOPE,)), candidates)
        assert candidates == {}


@pytest.mark.parametrize("existing", [False, True])
def test_partial_trigger_overlap_keeps_coverage_and_prior_maxima(tmp_path, existing):
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        partial = node(store, "partial", trigger="harbor weather")
        node(store, "below-overlap", trigger="harbor weather forecast")
        candidates = {partial.id: _Candidate(node=partial)} if existing else {}
        retriever = service(store)
        plan = ScopePlan(SCOPE, (SCOPE, "global", SCOPE))
        retriever._collect_schema_triggers(QUERY, plan, candidates)
        assert set(candidates) == {partial.id}
        candidate = candidates[partial.id]
        assert candidate.trigger_score == pytest.approx(SCHEMA_TRIGGER_BASE_SCORE + 0.025)
        assert candidate.trigger_coverage == 0.5
        candidate.trigger_score, candidate.trigger_coverage = 1.0, 0.9
        retriever._collect_schema_triggers(QUERY, plan, candidates)
        assert (candidate.trigger_score, candidate.trigger_coverage) == (1.0, 0.9)


def test_trigger_only_admission_keeps_reader_order_across_sql_batches(tmp_path):
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        with store.transaction():
            for index in range(1005):
                node(store, f"n{index:04}")
        discovered = dict(store.schema_triggers(SCOPE))
        assert len(discovered) == 1005
        ordered = store.get_nodes(discovered)
        existing = dict(list(ordered.items())[::2])
        candidates = {name: _Candidate(node=body) for name, body in existing.items()}
        service(store)._collect_schema_triggers(QUERY, ScopePlan(SCOPE, (SCOPE,)), candidates)
        assert list(candidates) == [*existing, *(name for name in ordered if name not in existing)]


@pytest.mark.parametrize("existing", [False, True])
def test_external_deletion_after_discovery_suppresses_trigger_contribution(tmp_path, monkeypatch, existing):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        selected = node(store, "removed")
        candidates = {selected.id: _Candidate(node=selected, bm25_score=0.8)} if existing else {}
        discover = store.schema_triggers
        guard = RLock()

        def discover_then_delete(scope):
            assert guard._is_owned()
            assert not store.connection.in_transaction
            found = discover(scope)
            with writer.connection:
                writer.connection.execute("DELETE FROM nodes WHERE id = ?", (selected.id,))
            return found

        monkeypatch.setattr(store, "schema_triggers", discover_then_delete)
        with prepared_feedback(store, guard=lambda: guard):
            service(store)._collect_schema_triggers(QUERY, ScopePlan(SCOPE, (SCOPE,)), candidates)
        if existing:
            assert candidates[selected.id].node is selected
            assert candidates[selected.id].trigger_score == 0.0
            assert candidates[selected.id].trigger_coverage == 0.0
            assert candidates[selected.id].bm25_score == 0.8
        else:
            assert candidates == {}


def test_trigger_only_deletion_after_identity_read_does_not_admit_a_body(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        node(store, "removed")
        identities = store.get_node_scopes

        def read_then_delete(ids):
            found = identities(ids)
            with writer.connection:
                writer.connection.execute("DELETE FROM nodes WHERE id = 'removed'")
            return found

        monkeypatch.setattr(store, "get_node_scopes", read_then_delete)
        candidates = {}
        service(store)._collect_schema_triggers(QUERY, ScopePlan(SCOPE, (SCOPE,)), candidates)
        assert candidates == {}


@pytest.mark.parametrize("mutation", ["content", "scope", "decay"])
def test_trigger_identity_read_keeps_the_already_selected_body(tmp_path, monkeypatch, mutation):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        selected = node(store, "selected")
        candidates = {selected.id: _Candidate(node=selected)}
        discover = store.schema_triggers

        def discover_then_update(scope):
            found = discover(scope)
            if mutation == "content":
                writer.update_node(selected.id, content="Updated instruction")
            elif mutation == "scope":
                writer.update_node(selected.id, context={"scope": "project:elsewhere"})
            else:
                writer.soft_delete_node(selected.id)
            return found

        monkeypatch.setattr(store, "schema_triggers", discover_then_update)
        service(store)._collect_schema_triggers(QUERY, ScopePlan(SCOPE, (SCOPE,)), candidates)
        assert candidates[selected.id].node is selected
        assert candidates[selected.id].trigger_score > 0


def test_actual_recall_hydrates_each_body_once_and_reads_changes_next_call(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        for index in range(4):
            node(store, f"selected-{index}", level="concept" if index % 2 else "schema")
        node(store, "trigger-only", content="Zebra quartz xylophone")
        retriever = service(store)
        hydrated = Counter()
        hydrate = storage._node_from_row

        def read(row):
            hydrated[row["id"]] += 1
            return hydrate(row)

        monkeypatch.setattr(storage, "_node_from_row", read)
        before = list(store.connection.iterdump())
        results = recall(retriever)
        assert hydrated == Counter({**{f"selected-{i}": 1 for i in range(4)}, "trigger-only": 1})
        assert {result.node.id for result in results} == set(hydrated)
        assert all(result.trigger_score > 0 for result in results)
        assert list(store.connection.iterdump()) == before
        writer.update_node("selected-0", content=QUERY + " revised instruction", context={"trigger": "cedar quartz"})
        current = {result.node.id: result for result in recall(retriever)}
        assert current["selected-0"].node.content == QUERY + " revised instruction"
        assert current["selected-0"].trigger_score == 0.0


@pytest.mark.parametrize("column,existing", [("scope", True), ("content", False)])
def test_required_trigger_read_errors_abort_before_consumption(tmp_path, monkeypatch, column, existing):
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node(store, "target", content=QUERY if existing else "Zebra quartz xylophone")
        discover = store.schema_triggers

        def discover_then_deny(scope):
            found = discover(scope)
            if scope == "global":
                store.connection.set_authorizer(
                    lambda action, table, field, *_: sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_READ and table == "nodes" and field == column
                    else sqlite3.SQLITE_OK
                )
            return found

        monkeypatch.setattr(store, "schema_triggers", discover_then_deny)
        before = list(store.connection.iterdump())
        retriever = service(store)
        try:
            with pytest.raises(sqlite3.DatabaseError):
                retriever.memory_recall(QUERY, scope=SCOPE, depth=0, repair_pending=False)
        finally:
            store.connection.set_authorizer(None)
        assert retriever.last_recall_event_id is None
        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before


def test_native_trigger_read_failure_keeps_feedback_available_for_retry(tmp_path, monkeypatch):
    from living_memory import server
    from test_explicit_feedback import FakeMCP

    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_RECALL_MAP", "0")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setattr(server, "_transport_session_id", lambda: "trigger-client")
    mcp = server.create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    store = mcp.memory_store
    try:
        selected = node(store, "selected", level="concept")
        call = mcp.tools["memory_recall"]
        first = call(QUERY, scope=SCOPE, depth=0)
        assert first["results"][0]["id"] == selected.id
        before = list(store.connection.iterdump())
        collect = MemoryRecallService._collect_schema_triggers

        def fail(self, query, plan, candidates):
            def unavailable(ids):
                raise sqlite3.OperationalError("trigger identity read unavailable")

            with monkeypatch.context() as fault:
                fault.setattr(self.store, "get_node_scopes", unavailable)
                return collect(self, query, plan, candidates)

        with monkeypatch.context() as fault:
            fault.setattr(MemoryRecallService, "_collect_schema_triggers", fail)
            with pytest.raises(sqlite3.OperationalError, match="identity read unavailable"):
                call(QUERY, scope=SCOPE, depth=0, used=[selected.id])
        assert list(store.connection.iterdump()) == before
        retried = call(QUERY, scope=SCOPE, depth=0, used=[selected.id])
        assert retried["feedback_marks"]["accepted"] == 1
        assert store.credited_node_ids(first["recall_event_id"]) == {selected.id}
    finally:
        mcp.auto_consolidation.close()
        store.close()


def test_nul_aliased_trigger_excluded_across_all_schema_trigger_paths_and_recall(monkeypatch):
    with MemoryStore(":memory:") as store:
        spurious = store.create_node(
            level="schema",
            content="harbor inspection sample cargo 1",
            provenance={"strategy": "procedural"},
            context={"scope": "project:test", "trigger\u0000else": "harbor inspection"},
        )
        assert store.get_node(spurious.id).context.get("trigger") is None

        # Warm cache path, direct uncached path, ranked node_ids (scoped & unscoped), and strategy.
        assert store.schema_triggers(None) == []
        assert store.schema_triggers("project:test") == []
        with monkeypatch.context() as patch:
            patch.setattr(store, "_get_schema_triggers_cache", lambda: None)
            assert store.schema_triggers(None) == []
            assert store.schema_triggers("project:test") == []
        assert store.schema_triggers("project:test", node_ids=[spurious.id]) == []
        assert store.schema_triggers(None, node_ids=[spurious.id]) == []
        assert store.schema_triggers(None, strategy="procedural") == []
        assert store.schema_triggers("project:test", strategy="procedural") == []

        # Real MemoryRecallService with empty embedder, depth=0: no trigger boost or method.
        results = MemoryRecallService(store, embedder=Encoder()).memory_recall(
            "harbor inspection",
            scope="project:test",
            depth=0,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        by_id = {r.node.id: r for r in results}
        assert spurious.id in by_id
        assert by_id[spurious.id].trigger_score == 0.0
        assert by_id[spurious.id].methods == ("bm25",)

        # Real trigger paired with spurious NUL key (spurious stored first) still triggers
        # on the real key and never on the spurious key.
        paired = store.create_node(
            level="schema",
            content="harbor inspection sample cargo 2",
            provenance={"strategy": "procedural"},
            context={"scope": "project:test"},
        )
        store.connection.execute(
            "UPDATE nodes SET context = ? WHERE id = ?",
            (r'{"scope":"project:test","trigger\u0000else":"dock manifest","trigger":"harbor inspection"}', paired.id),
        )
        store.connection.commit()
        expected = [(paired.id, "harbor inspection")]
        assert store.schema_triggers(None) == expected
        assert store.schema_triggers("project:test") == expected
        with monkeypatch.context() as patch:
            patch.setattr(store, "_get_schema_triggers_cache", lambda: None)
            assert store.schema_triggers(None) == expected
            assert store.schema_triggers("project:test") == expected
        assert store.schema_triggers("project:test", node_ids=[spurious.id, paired.id]) == expected
        assert store.schema_triggers(None, node_ids=[spurious.id, paired.id]) == expected
        assert store.schema_triggers(None, strategy="procedural") == expected

        recall_real = MemoryRecallService(store, embedder=Encoder()).memory_recall(
            "harbor inspection",
            scope="project:test",
            depth=0,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        by_id = {r.node.id: r for r in recall_real}
        assert by_id[paired.id].trigger_score > 0.0
        assert "trigger" in by_id[paired.id].methods
        assert by_id[spurious.id].trigger_score == 0.0
        assert "trigger" not in by_id[spurious.id].methods
        assert recall_real[0].node.id == paired.id

        # Query matching only the spurious key must not trigger either schema.
        recall_spurious = MemoryRecallService(store, embedder=Encoder()).memory_recall(
            "dock manifest",
            scope="project:test",
            depth=0,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        assert all(r.trigger_score == 0.0 and "trigger" not in r.methods for r in recall_spurious)


def test_exact_schema_trigger_handles_non_strict_blob_scope_decay_and_preserves_plans(monkeypatch):
    with MemoryStore(":memory:") as store:
        def insert_raw(node_id, raw_context, *, scope="project:test", level="schema", decayed=0):
            store.create_node(node_id=node_id, level=level, content=f"body {node_id}", context={"scope": scope})
            store.connection.execute(
                "UPDATE nodes SET context = ?, decayed = ? WHERE id = ?",
                (raw_context, decayed, node_id),
            )

        insert_raw("normal", '{"scope":"project:test","trigger":"normal key"}')
        insert_raw("trigger-first", '{"trigger":"first key","scope":"project:test","procedure":"' + "x" * 512 + '"}')
        insert_raw("escaped-real", r'{"scope":"project:test","\u0074rigger":"escaped key"}')
        insert_raw("escaped-nul", r'{"scope":"project:test","\u0074rigger\u0000x":"bad"}')
        insert_raw("json5-x00", r'{"scope":"project:test","trigger\x00x":"bad"}')
        insert_raw("json5-oct0", r'{"scope":"project:test","trigger\0x":"bad"}')
        insert_raw("dup-null-first", '{"scope":"project:test","trigger":null,"trigger":"later"}')
        insert_raw("dup-empty-first", '{"scope":"project:test","trigger":"","trigger":"later"}')
        insert_raw("non-object-array", '[1, 2, "trigger"]')
        insert_raw("sql-int", 123)
        insert_raw("missing-trigger", '{"scope":"project:test","procedure":"' + "y" * 512 + '"}')
        insert_raw("blob-spurious", b'{"scope":"project:test","trigger\\u0000x":"bad"}')
        insert_raw("blob-real", b'{"scope":"project:test","trigger\\u0000x":"bad","trigger":"blob key"}')
        jsonb_spurious = store.connection.execute(
            "SELECT jsonb(?)", (r'{"scope":"project:test","trigger\u0000x":"bad"}',),
        ).fetchone()[0]
        jsonb_real = store.connection.execute(
            "SELECT jsonb(?)", (r'{"scope":"project:test","trigger\u0000x":"bad","trigger":"jsonb key"}',),
        ).fetchone()[0]
        insert_raw("jsonb-spurious", jsonb_spurious)
        insert_raw("jsonb-real", jsonb_real)
        insert_raw("decayed-real", '{"scope":"project:test","trigger":"decayed key"}', decayed=1)
        insert_raw("other-scope", '{"scope":"project:other","trigger":"other key"}', scope="project:other")
        insert_raw("trace-row", '{"scope":"project:test","trigger":"trace key"}', level="trace")
        store.connection.commit()

        expected_test = sorted([
            ("normal", "normal key"),
            ("trigger-first", "first key"),
            ("escaped-real", "escaped key"),
            ("blob-real", "blob key"),
            ("jsonb-real", "jsonb key"),
        ])
        expected_all = sorted([*expected_test, ("other-scope", "other key")])
        assert sorted(store.schema_triggers("project:test")) == expected_test
        assert sorted(store.schema_triggers(None)) == expected_all
        with monkeypatch.context() as patch:
            patch.setattr(store, "_get_schema_triggers_cache", lambda: None)
            assert sorted(store.schema_triggers("project:test")) == expected_test
            assert sorted(store.schema_triggers(None)) == expected_all

            # SQL filters missing/null/NUL-aliased/non-object triggers before yielding rows to Python.
            # Only the 5 triggered rows plus dup-empty-first ("" is non-NULL in SQL, falsy in Python) reach Python.
            rows_seen = []

            def observe_rows(cursor, values):
                rows_seen.append(values)
                return sqlite3.Row(cursor, values)

            store.connection.row_factory = observe_rows
            try:
                assert sorted(store.schema_triggers("project:test")) == expected_test
                assert len(rows_seen) == len(expected_test) + 1
                rows_seen.clear()
                assert store.schema_triggers("project:test", strategy="procedural") == []
                assert len(rows_seen) == len(expected_test) + 1
            finally:
                store.connection.row_factory = sqlite3.Row

        # Verify query plans across every unified query shape keep index access,
        # single-pass json_each evaluation via co-routine, and no full scans or temp B-trees.
        for label, kwargs, expected_index, expected_json_each_scans in [
            ("cache", {"include_scope": True}, "idx_nodes_active_level_source", 1),
            ("direct_all", {}, "idx_nodes_active_level_source", 1),
            ("direct_scope", {"scope": "project:test"}, "idx_nodes_active_level_source", 1),
            ("ranked_unscoped", {"node_ids": ["normal", "blob-real"]}, "idx_nodes_id_decayed", 1),
            ("ranked_scoped", {"scope": "project:test", "node_ids": ["normal", "blob-real"]}, "idx_nodes_active_level_source", 2),
            ("strategy_all", {"include_provenance": True}, "idx_nodes_active_level_source", 1),
            ("strategy_scope", {"scope": "project:test", "include_provenance": True}, "idx_nodes_active_level_source", 1),
            ("strategy_ranked_unscoped", {"node_ids": ["normal", "blob-real"], "include_provenance": True}, "idx_nodes_id_decayed", 1),
            ("strategy_ranked_scoped", {"scope": "project:test", "node_ids": ["normal", "blob-real"], "include_provenance": True}, "idx_nodes_active_level_source", 2),
        ]:
            sql, params = storage._schema_triggers_query(**kwargs)
            steps = [str(row[3]) for row in store.connection.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()]
            assert any(expected_index in s for s in steps), (label, steps)
            assert any("CO-ROUTINE" in s for s in steps), (label, steps)
            assert sum(1 for s in steps if "SCAN json_each" in s) == expected_json_each_scans, (label, steps)
            assert not any(s.startswith("SCAN nodes") for s in steps), (label, steps)
            assert not any("TEMP B-TREE" in s for s in steps), (label, steps)

        # Truncated JSON after a valid trigger key and malformed BLOB still fail strictly.
        store.connection.execute("CREATE TEMP TABLE nodes AS SELECT * FROM main.nodes WHERE id = 'normal'")
        for bad_context in ('{"trigger":"ok", bad', b"{bad"):
            store.connection.execute("UPDATE temp.nodes SET context = ?", (bad_context,))
            with pytest.raises(sqlite3.OperationalError):
                store.schema_triggers("project:test")
            with monkeypatch.context() as patch:
                patch.setattr(store, "_get_schema_triggers_cache", lambda: None)
                with pytest.raises(sqlite3.OperationalError):
                    store.schema_triggers("project:test")
                with pytest.raises(sqlite3.OperationalError):
                    store.schema_triggers("project:test", strategy="procedural")
