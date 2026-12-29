"""Bounded graph evidence keeps traversal order, freshness and score provenance."""

import sqlite3
from collections import Counter
from dataclasses import asdict

import pytest

import living_memory.retrieval as retrieval
import living_memory.storage as storage
from fixture_vectors import fixture_vector
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.retrieval import MemoryRecallService
from living_memory.scope import resolve_scope
from living_memory.storage import MemoryStore


class Encoder:
    def embed(self, text):
        return fixture_vector([1.0, 0.0] if "needle" in text else [0.0, 1.0])


def node(store, name, *, scope="project:graph", content=None, task=None):
    text = content or name
    context = {"scope": scope}
    if task:
        context["task"] = task
    return store.create_node(
        level="trace", node_id=name, content=text,
        context=context, embedding=Encoder().embed(text),
    )


def anchor(store, *targets):
    value = store.insert_query_anchor(
        scope="project:graph", query="needle", fingerprint="needle",
        embedding=[1.0, 0.0],
    )
    for target in targets:
        store.upsert_query_anchor_edge(value.id, target, weight=1.0)


def recall(service, depth=1):
    delivered = service.memory_recall(
        "needle", scope="project:graph", depth=depth, max_results=5,
        log_access=False, log_event=False,
    )
    return [asdict(r) for r in delivered], [asdict(r) for r in service.last_residual]


class RecordingService(MemoryRecallService):
    def rank_candidates(self, candidates, *args, **kwargs):
        self.evidence = {
            key: (value.graph_score, value.anchor_score, value.path)
            for key, value in candidates.items()
        }
        return super().rank_candidates(candidates, *args, **kwargs)


@pytest.mark.parametrize("readonly", [False, True])
def test_search_graph_and_recall_share_connection_with_chunk_stream(tmp_path, monkeypatch, readonly):
    path = tmp_path / "graph.sqlite3"
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    ids = ["root", "leaf", "other", "shared", "gone"]
    with MemoryStore(path) as writer, writer.transaction():
        for name, scope in zip(ids, ("project:graph", "project:graph", "project:other", "global", "global")):
            node(writer, name, content=f"needle {name}", scope=scope)
        for name in ids[1:]:
            writer.create_connection("root", name, "related")
        writer.soft_delete_node("gone", "inactive")

    def read(store):
        service = MemoryRecallService(store, embedder=Encoder())
        results = [recall(service)]
        for scope in ("project:graph", "project:other", None):
            plan = resolve_scope(scope=scope)
            results.append(store.search_content_ids("needle", scope=scope))
            results.append(store.recall_content_ids_by_limit("needle", plan, (1, 5)))
            for frontier in (ids, ids + [f"missing{i}" for i in range(400)]):
                results.append(store._list_recall_graph_edges(frontier, limit=1, plan=plan))
        return results

    with ReadOnlyAuditStore.open_path(path) as oracle:
        monkeypatch.setattr(oracle, "_get_active_node_meta", lambda **kw: None)
        expected = read(oracle)
        with oracle.iter_node_chunk_vectors(ids) as rows:
            vectors = list(rows)
    with (ReadOnlyAuditStore.open_path(path) if readonly else MemoryStore(path)) as reader:
        assert read(reader) == expected
        changes = reader.connection.total_changes
        with reader.iter_node_chunk_vectors(ids) as rows:
            assert next(rows) == vectors[0]
            with ReadOnlyAuditStore.from_store(reader) as borrowed:
                assert read(borrowed) == expected
            assert read(reader) == expected
            assert list(rows) == vectors[1:]
        assert reader.connection.total_changes == changes


def test_nested_sql_filters_restore_outer_plan_and_clear_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    scope = "project:graph"
    other = "project:other"
    with MemoryStore(tmp_path / "nested.sqlite3") as store:
        node(store, "root", scope="global", content="needle root")
        for name, project in (("visible", scope), ("hidden", other)):
            node(store, name, scope=project, content=f"needle {name}")
            store.create_connection("root", name, "related")
        plan = resolve_scope(scope=scope)
        expected = store.list_recall_connections(["root"], limit=1, plan=plan)
        assert [edge.target_id for edge in expected["root"]] == ["visible"]
        calls = []

        def nested(sql):
            if "_lm_node_ok" in sql and not calls:
                calls.append(store.search_content_ids("needle", scope=other))
                calls.append(store.list_recall_connections(["root"], limit=1, plan=resolve_scope(scope=other)))

        store.connection.set_trace_callback(nested)
        try:
            assert store.list_recall_connections(["root"], limit=1, plan=plan) == expected
        finally:
            store.connection.set_trace_callback(None)
        assert [key for key, _ in calls[0]] == ["hidden"]
        assert [edge.target_id for edge in calls[1]["root"]] == ["hidden"]

        def fail(*args):
            raise ValueError("decode failure")

        monkeypatch.setattr(store, "_decode_recall_connection", fail)
        with pytest.raises(ValueError, match="decode failure"):
            store.list_recall_connections(["root"], limit=1, plan=plan)
        assert tuple(store.connection.execute(
            "SELECT _lm_node_ok('visible'), _lm_fts_ok(rowid) FROM nodes WHERE id='hidden'"
        ).fetchone()) == (0, 0)


@pytest.mark.parametrize("size", [61, 400, 401])
def test_recall_frontier_matches_cold_and_warm_at_low_variable_limit(tmp_path, size):
    path = tmp_path / "frontier.sqlite3"
    with MemoryStore(path) as store, store.transaction():
        for i in range(3):
            node(store, f"root{i}", content=f"needle root{i}")
        for i in range(size):
            node(store, f"a{i}")
            store.create_connection(f"root{i % 3}", f"a{i}", "related", weight=0.2)

    def read(cap):
        with ReadOnlyAuditStore.open_path(path) as store:
            if cap:
                store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, cap)
            service = MemoryRecallService(store, embedder=Encoder())
            runs = []
            for _ in range(2):
                results = service.memory_recall(
                    "needle", scope="project:graph", depth=2, max_results=10,
                    log_access=False, log_event=False,
                )
                runs.append((results, list(service.last_residual)))
            assert store.connection.total_changes == 0
            return runs

    cold, warm = read(None)
    assert len(cold[0]) == 10 and cold == warm
    assert read(64) == [cold, warm]


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("active_meta", [True, False])
def test_frontier_preserves_ids_and_first_batch_winners(tmp_path, monkeypatch, indexed, active_meta):
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0 if active_meta else 1000)
    path = tmp_path / "batches.sqlite3"
    first, last, tail = "001", 'y\0"\\,\n🌐', "z"
    ids = [first, *(f"missing{i}" for i in range(398)), last, tail]
    with MemoryStore(path) as store, store.transaction():
        for name in (first, last, tail, "1", "y"):
            node(store, name, content=f"body {name}")
        node(store, "hidden", scope="project:other")
        store.create_connection(first, last, "related", weight=0.1)
        loop = store.create_connection(last, last, "requires", weight=0.8)
        shared = store.create_connection(last, tail, "caused", weight=0.5)
        store.create_connection(tail, tail, "related")
        store.create_connection("hidden", last, "related")
        store.create_connection("1", "y", "contradicts")
        if not indexed:
            store.connection.execute("DROP INDEX idx_connections_source_weight")
            store.connection.execute("DROP INDEX idx_connections_target_weight")

    with ReadOnlyAuditStore.open_path(path) as store:
        store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 3 if active_meta else 1)
        plan = resolve_scope(scope="project:graph")
        assert store.has_any_connection_of_types(ids, ("caused", "requires"))
        assert not store.has_any_connection_of_types(ids, ("contradicts",))
        for source_only in (False, True):
            options = dict(limit=1, plan=plan, source_only=source_only)
            full = store.list_recall_connections(reversed(ids), **options)
            # last competes within batch one, tail fills before its own batch.
            assert full[last] == [loop]
            assert full[tail] == [shared]
            compact = store._list_recall_graph_edges(ids, **options)
            assert compact[last][0][:2] == (last, last)
            assert compact[tail][0][:2] == (last, tail)
        assert (store._active_node_meta is not None) == active_meta


def test_analyzed_fallback_preserves_in_list_tie_order(tmp_path):
    with MemoryStore(tmp_path / "ties.sqlite3") as store, store.transaction():
        ids = [f"n{i:03}" for i in range(400)]
        for name in ids:
            node(store, name)
        for name in reversed(ids):
            store.create_connection(name, ids[0], "related")
            store.create_connection(name, name, "requires")
        db = store.connection
        db.execute("DROP INDEX idx_connections_source_weight")
        db.execute("DROP INDEX idx_connections_target_weight")
        db.execute("UPDATE connections SET created_at = '2000-01-01'")
        db.execute("ANALYZE")
        # A scan and a multi-index OR visit these tied edges in opposite orders.
        keys = ",".join("?" for _ in ids)
        winner = db.execute(
            f"SELECT id FROM connections WHERE source_id IN ({keys}) OR target_id IN ({keys}) "
            "ORDER BY weight DESC, created_at DESC LIMIT 1", ids + ids,
        ).fetchone()[0]
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1)
        assert store.list_recall_connections(ids, limit=1)[ids[0]][0].id == winner


@pytest.mark.parametrize("size", [12, 430])
@pytest.mark.parametrize("limit", [0, 1, 5, 200, 2**80])
def test_reader_preserves_bulk_order_ties_self_edges_and_batch_boundaries(tmp_path, size, limit):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            for i in range(size):
                node(store, str(i))
            for i in range(size):
                store.create_connection(str(i), str((i + 1) % size), "related")
                store.create_connection(str(i), str(i), "requires", weight=0.5)
                store.create_connection(str(i), "0", "caused")
            store.connection.execute("UPDATE connections SET created_at = '2000-01-01'")
        ids = [str(i) for i in range(size)] + ["missing", "0"]
        complete = store.list_connections_for_nodes(ids)
        bounded = store.list_recall_connections(ids, limit=limit, plan=resolve_scope(scope="project:graph"))
        assert bounded == {key: edges[:limit] for key, edges in complete.items()}
        assert store.list_connections_for_nodes(ids) == complete
        assert store.list_recall_connections([], limit=limit) == {}


@pytest.mark.parametrize("indexed", [True, False])
def test_bulk_projection_preserves_cross_batch_source_edges(tmp_path, monkeypatch, indexed):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            for name in ("a", "z", "other"):
                node(store, name)
            node(store, "hidden", scope="project:other")
            store.create_connection("hidden", "a", "requires")
            store.create_connection("other", "a", "related", metadata={"basis": "co_access"})
            shared = store.create_connection("a", "z", "related", weight=0.9, metadata={"basis": "cluster"})
            loop = store.create_connection("z", "z", "requires")
            if not indexed:
                store.connection.execute("DROP INDEX idx_connections_source_weight")
                store.connection.execute("DROP INDEX idx_connections_target_weight")

        ids = ["a", *[f"missing{i}" for i in range(399)], "z"]
        plan = resolve_scope(scope="project:graph")
        monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)

        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == "connections" and column == "updated_at":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.connection.set_authorizer(authorize)
        try:
            edges = store._list_recall_graph_edges(ids, limit=3, plan=plan, source_only=True)
        finally:
            store.connection.set_authorizer(None)
        assert [edge[3] for edge in edges["z"]] == [0.2, 1.0]
        assert edges["a"] == [edges["z"][0]]
        assert edges["a"][0] is edges["z"][0]

        full = store.list_recall_connections(ids, limit=3, plan=plan, source_only=True)
        assert [edge.id for edge in full["z"]] == [shared.id, loop.id]
        assert full["a"][0] is full["z"][0]
        decoded = []

        def decode(row):
            decoded.append((row["weight"], row["checked_weight"], row["updated_at"]))
            return storage._DEFAULT_CONNECTION_FROM_ROW(row)

        monkeypatch.setattr(storage, "_connection_from_row", decode)
        assert store.list_recall_connections(ids, limit=3, plan=plan, source_only=True) == full
        assert decoded == [(0.9, 0.2, shared.updated_at), (1.0, 1.0, loop.updated_at)]


def test_read_work_stays_bounded_as_hub_grows(tmp_path):
    with MemoryStore(tmp_path / "hub.sqlite3") as store, store.transaction():
        node(store, "hub")

        def read_steps():
            steps = 0

            def progress():
                nonlocal steps
                steps += 1
                return 0

            store.connection.set_progress_handler(progress, 1)
            try:
                edges = store.list_recall_connections(["hub"], limit=1)
            finally:
                store.connection.set_progress_handler(None, 0)
            assert [edge.source_id for edge in edges["hub"]] == ["0"]
            return steps

        for i in range(640):
            node(store, str(i))
            store.create_connection(str(i), "hub", "related", weight=1 - i / 1000)
            if i == 63:
                small = read_steps()
        assert read_steps() < 2 * small


def test_hub_bound_precedes_materialization_and_traversal_filters(tmp_path, monkeypatch):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            node(store, "root", content="needle")
            for i in range(260):
                name = f"leaf-{i:03}"
                node(store, name, scope="project:other" if i == 0 else "project:graph")
                store.create_connection("root", name, "related", weight=1 - i / 1000)
            store.soft_delete_node("leaf-001", "inactive")
            anchor(store, "root")
        service = MemoryRecallService(store, embedder=Encoder())
        counts = Counter()
        original = storage._connection_from_row
        traversal = retrieval._traversal

        def convert(row):
            counts["objects"] += 1
            return original(row)

        def traverse(*args, **kwargs):
            counts["traversals"] += 1
            return traversal(*args, **kwargs)

        def trace(sql):
            if (
                "FROM connections WHERE (source_id IN" in sql
                or (
                    "WITH requested" in sql
                    and "FROM connections INDEXED BY idx_connections_source_type" in sql
                )
            ):
                counts["adjacency_queries"] += 1

        monkeypatch.setattr(storage, "_connection_from_row", convert)
        monkeypatch.setattr(retrieval, "_traversal", traverse)
        store.connection.set_trace_callback(trace)
        delivered, residual = recall(service)
        store.connection.set_trace_callback(None)
        ids = {r["node"]["id"] for r in delivered + residual}
        assert counts == {"objects": 200, "traversals": 200, "adjacency_queries": 1}
        assert {"leaf-199", "leaf-200", "leaf-201"} <= ids
        assert not {"leaf-000", "leaf-001", "leaf-202"} & ids
        assert len(ids) == 201


@pytest.mark.parametrize("second_connection", [False, True])
def test_graph_walks_share_the_selection_snapshot(tmp_path, monkeypatch, second_connection):
    path = tmp_path / "graph.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as other:
        node(store, "root", content="needle")
        node(store, "leaf")
        edge = store.create_connection("root", "leaf", "related", weight=0.8)
        anchor(store, "root")
        service = RecordingService(store, embedder=Encoder())
        original = service._admit_anchor_seeds
        writer = other if second_connection else store

        def change(*args, **kwargs):
            writer.update_connection(edge.id, weight=0.2)
            return original(*args, **kwargs)

        monkeypatch.setattr(service, "_admit_anchor_seeds", change)
        recall(service)
        graph, anchored, path = service.evidence["leaf"]
        assert graph == pytest.approx(0.8 * 0.65)
        assert anchored == pytest.approx((0.8 if second_connection else 0.2) * 0.65)
        assert path == ("root", "leaf")
        monkeypatch.setattr(service, "_admit_anchor_seeds", original)
        first = recall(service)
        assert service.evidence["leaf"][:2] == pytest.approx((0.2 * 0.65, 0.2 * 0.65))
        assert first == recall(RecordingService(store, embedder=Encoder()))
        writer.delete_connection(edge.id)
        second = recall(service)
        assert second != first
        assert second == recall(RecordingService(store, embedder=Encoder()))
        assert "leaf" not in service.evidence


def test_transaction_observations_do_not_survive_rollback_between_walks(tmp_path, monkeypatch):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        node(store, "root", content="needle")
        node(store, "leaf")
        edge = store.create_connection("root", "leaf", "related", weight=0.8)
        anchor(store, "root")
        service = RecordingService(store, embedder=Encoder())
        original = service._admit_anchor_seeds
        store.connection.execute("BEGIN")
        store.update_connection(edge.id, weight=0.2)

        def rollback(*args, **kwargs):
            store.connection.rollback()
            return original(*args, **kwargs)

        monkeypatch.setattr(service, "_admit_anchor_seeds", rollback)
        recall(service)
        graph, anchored, path = service.evidence["leaf"]
        assert graph == pytest.approx(0.2 * 0.65)
        assert anchored == pytest.approx(0.8 * 0.65)
        assert path == ("root", "leaf")
        monkeypatch.setattr(service, "_admit_anchor_seeds", original)
        assert recall(service) == recall(RecordingService(store, embedder=Encoder()))


def test_same_level_best_score_recheck_preserves_strongest_path(tmp_path):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        for name in ("root", "strong", "weak", "shared", "tail"):
            node(store, name, content="needle" if name == "root" else name)
        for source, target, weight in (
            ("root", "strong", 1.0), ("root", "weak", 0.8),
            ("strong", "shared", 1.0), ("weak", "shared", 0.8),
            ("shared", "tail", 0.9), ("tail", "root", 0.1),
        ):
            store.create_connection(source, target, "requires", weight=weight)
        anchor(store, "root")
        service = RecordingService(store, embedder=Encoder())
        recall(service, depth=3)
        graph, anchored, path = service.evidence["shared"]
        assert graph == pytest.approx(0.85 * 0.85 * 0.72)
        assert anchored == graph
        assert path == ("root", "strong", "shared")
        assert service.evidence["tail"][2] == ("root", "strong", "shared", "tail")


def test_same_level_improvements_expand_in_arrival_order(tmp_path):
    adjacency = {
        "first": [("shared", 0.5)],
        "middle": [("other", 1.0)],
        "last": [("shared", 1.0)],
        "shared": [("tail", 1.0)],
        "other": [("side", 1.0), ("tail", 1.0)],
    }
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        for name in ("shared", "other", "tail", "side"):
            node(store, name)
        candidates = {}
        MemoryRecallService(store, embedder=Encoder())._walk_graph(
            resolve_scope(scope="project:graph"), candidates,
            [("first", 1.0), ("middle", 1.0), ("last", 1.0)],
            max_depth=2, neighbors_for_nodes=lambda ids: {key: adjacency[key] for key in ids},
            anchor_pass=False,
        )

        # The weaker visit discovers tail before side. The stronger visit
        # ties the intervening route through other, so that route keeps tail.
        assert list(candidates) == ["shared", "other", "tail", "side"]
        assert candidates["shared"].path == ("last", "shared")
        assert candidates["tail"].path == ("middle", "other", "tail")
        assert candidates["tail"].graph_score == 0.72


def test_frontier_dependent_ties_keep_the_bulk_readers_neighbors(tmp_path, monkeypatch):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        for name in ("a", "c", "d"):
            node(store, name, content="needle" if name == "c" else name)
        store.create_connection("c", "d", "related")
        store.create_connection("a", "c", "related")
        store.connection.execute("UPDATE connections SET created_at = '2000-01-01'")
        anchor(store, "a", "c")
        monkeypatch.setattr(retrieval, "MAX_NEIGHBORS_PER_NODE", 1)
        service = RecordingService(store, embedder=Encoder())
        recall(service)
        # Ordinary root c selects c->d; the anchor frontier a,c selects a->c.
        assert service.evidence["d"][0] == pytest.approx(0.65)
        assert service.evidence["d"][1] == 0
        assert service.evidence["d"][2] == ("c", "d")
        assert service.evidence["a"][0] == 0
        assert service.evidence["a"][1] == 1


@pytest.mark.parametrize(("degree", "winner"), [(32, ("a", "c")), (33, ("c", "d"))])
def test_raw_degree_controls_tied_neighbor_at_variable_limit(tmp_path, degree, winner):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            for name in "acdz":
                node(store, name)
            store.create_connection("a", "c", "related")
            store.create_connection("c", "d", "related")
            store.create_connection("a", "a", "related", weight=0.1)
            for i in range(degree - 3):
                node(store, str(i), scope="project:other")
                store.create_connection(str(i), "a", "related")
            store.connection.execute("UPDATE connections SET created_at = '2000-01-01'")

        # Only a low-degree a joins c's bulk frontier and wins the tie against c->d.
        ids = ["c", "z", "a", "missing", "x", "y", "w"]
        plan = resolve_scope(scope="project:graph")
        store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1)
        full = store.list_recall_connections(ids, limit=1, plan=plan)
        compact = store._list_recall_graph_edges(ids, limit=1, plan=plan)
        assert [(e.source_id, e.target_id) for e in full["c"]] == [winner]
        assert [e[:2] for e in compact["c"]] == [winner]
        assert full["z"] == full["missing"] == compact["z"] == compact["missing"] == []


@pytest.mark.parametrize("source_only", [False, True])
@pytest.mark.parametrize("hub", [False, True])
def test_warm_source_keeps_the_independent_low_degree_frontier(tmp_path, monkeypatch, source_only, hub):
    monkeypatch.setattr(storage, "_RECALL_CONNECTION_INDEX_EXCESS", 1)
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            for name in "acdefg":
                node(store, name)
            store.create_connection("c", "d", "related")
            store.create_connection("a", "c", "related")
            if hub:
                for i, leaf in enumerate("efg", 1):
                    store.create_connection("a", leaf, "related", weight=i / 4)
            store.connection.execute("UPDATE connections SET created_at = '2000-01-01'")
        store._list_recall_graph_edges(["a"], limit=3, source_only=source_only)
        expected = store.list_recall_connections(["a", "c"], limit=3, source_only=source_only)
        actual = store._list_recall_graph_edges(["a", "c"], limit=3, source_only=source_only)
        assert [edge[:2] for edge in actual["c"]] == [
            (edge.source_id, edge.target_id) for edge in expected["c"]
        ]


@pytest.mark.parametrize("source_only", [False, True])
@pytest.mark.parametrize("linked", [False, True])
def test_partial_frontier_rechecks_capped_and_uncapped_ties_together(tmp_path, monkeypatch, source_only, linked):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            for name in "abcdemx":
                node(store, name)
            # c fills before a->c is visible in the order for [c, m].
            # m has room for both edges. The reverse edge c->x never needs a recheck.
            for target in "dex":
                store.create_connection("c", target, "related")
            store.create_connection("m", "d", "related")
            store.create_connection("a", "c" if linked else "e", "related")
            store.create_connection("b", "m", "related", weight=1 if linked else 0.5)
            store.connection.execute("UPDATE connections SET created_at = '2000-01-01'")

        read = store._list_recall_graph_edges
        options = dict(limit=3, plan=resolve_scope(scope="project:graph"), source_only=source_only)
        # The cache revision read needs three bindings.
        store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 3)
        read("abx", **options)
        queries = []
        store.connection.set_trace_callback(queries.append)
        actual = read("abxcm", **options)
        store.connection.set_trace_callback(None)
        assert sum("source_rows AS" in sql for sql in queries) == (2 if linked else 1)
        if linked:
            assert actual["c"][0][:2] == ("a", "c")
            assert actual["m"][0][:2] == ("b", "m")

        # Removing b also exercises the tie order cached by the second read.
        dropped = read("cm", **options)
        monkeypatch.setattr(store, "_get_graph_edge_cache", lambda: None)
        assert actual == read("abxcm", **options)
        assert dropped == read("cm", **options)


class GraphViews(MemoryRecallService):
    def __init__(self, store):
        super().__init__(store, embedder=Encoder())
        self.views = []

    def _walk_graph(self, *args, neighbors_for_nodes, **kwargs):
        def capture(ids):
            view = neighbors_for_nodes(ids)
            self.views.append((ids, view))
            return view

        super()._walk_graph(*args, neighbors_for_nodes=capture, **kwargs)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize(("case", "incoming", "outgoing", "source_reads"), [
    ("same", 1, 1, []),
    ("drop", 1, 1, [("c",)]),
    ("drop", 0.6, 1, []),
    ("partial", 1, 1, [("c",), ("a", "c")]),
    ("partial", 0.6, 1, [("c",)]),
    ("projected", 0.6, 0.8, [("c",), ("a", "c")]),
])
def test_source_frontier_order_and_reads_match_independent_recall(
    tmp_path, monkeypatch, fallback, case, incoming, outgoing, source_reads,
):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            # A task match seeds discovery only. With two seed slots the
            # task-only root 0 displaces c until the source walk.
            if case == "partial":
                node(store, "0", task="needle")
                monkeypatch.setattr(retrieval, "GRAPH_SEED_LIMIT", 2)
            node(store, "a", content="a" if case == "drop" else "needle alpha", task="needle")
            node(store, "c", content="needle")
            node(store, "d")
            node(store, "x")
            metadata = {"basis": "cluster"} if case == "projected" else {}
            store.create_connection("c", "d", "related", weight=outgoing, metadata=metadata)
            store.create_connection("a", "c", "related", weight=incoming, metadata=metadata)
            store.create_connection("c", "x", "related", weight=0.5, metadata={"basis": "co_access"})
            store.connection.execute("UPDATE connections SET created_at = '2000-01-01'")
        assert store.cacheable_read
        if fallback:
            original = store.list_recall_connections
            monkeypatch.setattr(store, "list_recall_connections", lambda *a, **kw: original(*a, **kw))

        reads = []
        read = store._read_recall_connections

        def record(ids, **kwargs):
            assert kwargs["lightweight"] != fallback
            reads.append((tuple(ids), kwargs["source_only"]))
            return read(ids, **kwargs)

        monkeypatch.setattr(store, "_read_recall_connections", record)
        service = GraphViews(store)
        actual = recall(service)
        actual_reads = reads.copy()
        monkeypatch.setattr(MemoryStore, "cacheable_read", property(lambda self: False))
        oracle = GraphViews(store)
        assert actual == recall(oracle)
        assert service.views == oracle.views
        discovery = ("0", "a") if case == "partial" else ("a", "c")
        assert actual_reads == [(discovery, False)] + [(ids, True) for ids in source_reads]


@pytest.mark.parametrize("size", [400, 401])
def test_anchor_path_uses_its_own_frontier_across_batch_boundary(tmp_path, monkeypatch, size):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        with store.transaction():
            for i in range(3):
                node(store, f"root{i}", content=f"needle root{i}")
            for i, name in enumerate([f"a{j}" for j in range(size - 1)] + ["z"]):
                node(store, name)
                store.create_connection(f"root{i % 3}", name, "related", weight=0.2)
            node(store, "zz")
            node(store, "join")
            # At 401, a0->z arrives one batch before z->zz. Both routes
            # to join have equal strength, so anchor order selects the path.
            store.create_connection("a0", "z", "related", weight=0.5)
            store.create_connection("z", "zz", "related")
            store.create_connection("a0", "join", "related")
            store.create_connection("zz", "join", "related", weight=0.5)
            anchor(store, "z")

        def run(service):
            return service.memory_recall(
                "needle", scope="project:graph", depth=2, max_results=10,
                log_access=False, log_event=False,
            )

        service = GraphViews(store)
        actual = run(service)
        assert len(service.views[1][0]) == size
        assert next(r.path for r in actual if r.node.id == "join") == ("z", "zz", "join")
        monkeypatch.setattr(MemoryStore, "cacheable_read", property(lambda self: False))
        assert actual == run(GraphViews(store))


def test_missing_neighbor_after_observation_is_filtered(tmp_path, monkeypatch):
    with MemoryStore(tmp_path / "graph.sqlite3") as store:
        node(store, "root", content="needle")
        node(store, "leaf")
        store.create_connection("root", "leaf", "related")
        original = store.list_recall_connections

        def read(*args, **kwargs):
            result = original(*args, **kwargs)
            store.delete_node("leaf")
            return result

        monkeypatch.setattr(store, "list_recall_connections", read)
        delivered, residual = recall(MemoryRecallService(store, embedder=Encoder()))
        assert [r["node"]["id"] for r in delivered + residual] == ["root"]


@pytest.mark.parametrize("basis,source_weight", [("co_access", 0), ("cluster", 0.2)])
def test_historical_edge_weights_change_discovery_but_not_source_activation(tmp_path, basis, source_weight):
    with MemoryStore(tmp_path / "history.sqlite3") as store:
        node(store, "root", content="needle")
        node(store, "leaf")
        edge = store.create_connection("root", "leaf", "related", weight=0.25,
                                       metadata={"basis": basis})
        service = MemoryRecallService(store, embedder=Encoder())
        recall(service)
        before = {r.node_id: r for r in service.last_query_relevance.ranked}["leaf"]
        store.update_connection(edge.id, weight=1)
        recall(service)
        after = {r.node_id: r for r in service.last_query_relevance.ranked}["leaf"]
        assert after.graph_score > before.graph_score
        assert after.score > before.score
        assert before.source_graph_score == after.source_graph_score == pytest.approx(source_weight * 0.65)


def test_source_walk_keeps_weaker_genuine_path_beside_stronger_history(tmp_path):
    with MemoryStore(tmp_path / "paths.sqlite3") as store:
        for name in ("root", "history", "source", "shared", "tail"):
            node(store, name, content="needle" if name == "root" else name)
        store.create_connection("root", "history", "related", metadata={"basis": "co_access"})
        store.create_connection("root", "source", "requires", weight=0.5)
        for a, b in (("history", "shared"), ("source", "shared"), ("shared", "tail")):
            store.create_connection(a, b, "requires")
        anchor(store, "history")
        service = MemoryRecallService(store, embedder=Encoder())
        recall(service, depth=3)
        results = {r.node_id: r for r in service.last_query_relevance.ranked}
        assert results["shared"].graph_score > results["shared"].source_graph_score
        assert results["shared"].source_graph_score == pytest.approx(0.5 * 0.85**2 * 0.72)
        assert results["tail"].source_graph_score == pytest.approx(0.5 * 0.85**3 * 0.72**3)


@pytest.mark.parametrize("kind,rule,source_weight,factor", [
    ("content_reference", "R6", 0.9, 0.75),
    ("derived_from", "R5a", 0.6, 0.5),
])
@pytest.mark.parametrize("basis", ["implicit_recall_feedback", "co_access", "cluster"])
def test_merged_source_relation_retains_its_own_contribution(tmp_path, kind, rule, source_weight, factor, basis):
    with MemoryStore(tmp_path / "merged.sqlite3") as store:
        node(store, "root", content="needle")
        node(store, "leaf")
        edge = store.create_connection("root", "leaf", "related", weight=source_weight,
                                       metadata={"kind": kind, "rule": rule, "basis": basis})
        service = MemoryRecallService(store, embedder=Encoder())
        recall(service)
        before = {r.node_id: r for r in service.last_query_relevance.ranked}["leaf"]
        store.update_connection(edge.id, weight=1)
        recall(service)
        after = {r.node_id: r for r in service.last_query_relevance.ranked}["leaf"]
        assert before.source_graph_score == after.source_graph_score == pytest.approx(source_weight * factor)
        assert after.graph_score > before.graph_score


def test_anchor_only_discovery_does_not_become_source_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0.35")
    with MemoryStore(tmp_path / "anchor.sqlite3") as store:
        node(store, "leaf")
        anchor(store, "leaf")
        service = MemoryRecallService(store, embedder=Encoder())
        delivered, _ = recall(service)
        assert len(delivered) == 1
        assert delivered[0]["graph_score"] == 1
        assert delivered[0]["source_graph_score"] == 0
        assert delivered[0]["withheld"] == "below_threshold"
        assert service.last_query_relevance.eligible_ids() == set()


@pytest.mark.parametrize("causal", [False, True])
def test_source_adjacency_bound_is_independent_of_history_weights(tmp_path, causal):
    from living_memory.scope import ScopePlan
    from living_memory.score_gate import gate_score, passes_gate

    with MemoryStore(tmp_path / "bound.sqlite3") as store:
        for name in ("root", "target", *(f"history-{i}" for i in range(200))):
            node(store, name)
        source = store.create_connection("root", "target", "requires" if causal else "related",
                    weight=0.9, metadata={"kind": "content_reference", "rule": "R6"})
        history = [store.create_connection("root", f"history-{i}", "related", weight=0.25,
                                           metadata={"basis": "co_access"}) for i in range(200)]
        service = MemoryRecallService(store, embedder=Encoder())
        plan = ScopePlan("project:graph", ("project:graph",))

        def snapshot():
            candidates = {key: retrieval._Candidate(node=store.get_node(key), vector_score=score)
                          for key, score in (("root", 1), ("target", 0.6))}
            service._collect_graph(plan, candidates, max_depth=1, causal_mode=causal)
            target = candidates["target"]
            return retrieval.RecallResult(target.node, score=0, vector_score=target.vector_score,
                        graph_score=target.graph_score, source_graph_score=target.source_graph_score)

        before = snapshot()
        for edge in history:
            store.update_connection(edge.id, weight=1)
        after = snapshot()
        assert before.source_graph_score == after.source_graph_score > 0
        assert gate_score(before, causal_mode=causal) == gate_score(after, causal_mode=causal)
        assert passes_gate(before, 0.35, causal_mode=causal)
        assert passes_gate(after, 0.35, causal_mode=causal)
        ordinary = store.list_recall_connections(["root"], limit=200)["root"]
        sourced = store.list_recall_connections(["root"], limit=200, source_only=True)["root"]
        assert len(ordinary) == 200 and source.id not in {c.id for c in ordinary}
        assert [c.id for c in sourced] == [source.id]
