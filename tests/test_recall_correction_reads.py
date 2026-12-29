"""Incident correction reads preserve membership without graph closure."""

from dataclasses import asdict
import sqlite3

import pytest

from fixture_vectors import fixture_vector
import living_memory.storage as storage
from living_memory.replay import make_ranking_service
from living_memory.retrieval import MemoryRecallService, _Candidate
from living_memory.scope import ScopePlan
from living_memory.storage import MemoryStore
from living_memory.validity import read_validity


class Encoder:
    def embed(self, text):
        return fixture_vector([1.0, 0.0])


def node(store, name, scope="project:focus"):
    return store.create_node(
        node_id=name, level="trace", content=f"Harbor signal {name}",
        context={"scope": scope}, embedding=fixture_vector([1.0, 0.0]),
    )


def test_recall_isolates_disconnected_corrections_across_revisions(tmp_path):
    path = tmp_path / "pairs.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        with store.transaction():
            for i in range(32):
                node(store, f"n{i}")
            for name in ("a", "b"):
                node(store, name, "project:other")
            store.create_connection("a", "b", "supersedes")
            store.create_connection("n1", "n0", "supersedes")
        service = MemoryRecallService(store, embedder=Encoder())

        def recall():
            return service.memory_recall(
                "Harbor", scope="project:focus", depth=0, max_results=32,
                log_access=False, log_event=False,
            )

        expected = recall()
        assert len(expected) == 32
        assert [r.node.id for r in expected if r.superseded] == ["n0"]
        with writer.transaction():
            writer.connection.execute("UPDATE connections SET metadata = '{' WHERE source_id = 'a'")
        with store.transaction():
            assert recall() == expected
        assert recall() == expected
        statements = []
        store.connection.set_trace_callback(statements.append)
        assert recall() == expected
        store.connection.set_trace_callback(None)
        assert not any("FROM connections" in sql for sql in statements)

        for endpoint in ("a", "b"):
            with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
                store.list_supersedes_pairs([endpoint], for_recall=True)
        with writer.transaction():
            writer.connection.execute("UPDATE connections SET metadata = '{' WHERE source_id = 'n1'")
        for _ in range(2):
            with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
                recall()


def test_only_selected_directions_are_complete_in_the_read_snapshot(tmp_path):
    path = tmp_path / "pairs.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        for name in ("a", "b", "c", "d"):
            node(store, name)
        for source, target in [("a", "b"), ("a", "c"), ("b", "d")]:
            store.create_connection(source, target, "supersedes")

        def deny_metadata(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and (table, column) == ("connections", "metadata"):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        pairs = store.list_supersedes_pairs
        with store.read_snapshot():
            assert pairs(["b"], incoming_only=True) == [("a", "b")]
            writer.create_connection("c", "b", "supersedes")
            store.connection.set_authorizer(deny_metadata)
            try:
                assert pairs(["b"], incoming_only=True) == [("a", "b")]
                with pytest.raises(sqlite3.DatabaseError):
                    pairs(["b"], for_recall=True)
            finally:
                store.connection.set_authorizer(None)
            assert pairs(["b"], for_recall=True) == [("a", "b"), ("b", "d")]
            assert pairs(["a"], for_recall=True) == [("a", "b"), ("a", "c")]
        assert pairs(["b"], incoming_only=True) == [("a", "b"), ("c", "b")]


def test_incident_pairs_keep_both_directions_across_batches_and_node_states(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    with MemoryStore(tmp_path / "pairs.sqlite3") as store:
        ids = [f"n{i:03}" for i in range(405)]
        for name in ids + ["outside", "unrelated-a", "unrelated-b"]:
            node(store, name, scope="project:other" if name == "outside" else "project:focus")
        expected = [("n000", "n400"), ("n001", "n001"), ("n002", "outside"), ("outside", "n003")]
        for source, target in expected + [("unrelated-a", "unrelated-b")]:
            store.create_connection(source, target, "supersedes")
        store.create_connection("n000", "outside", "related")
        store.soft_delete_node("outside")
        with store.transaction():
            store.connection.execute("UPDATE connections SET metadata = '{' WHERE source_id = 'unrelated-a'")
        store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 64)
        with store.transaction():
            assert store.list_supersedes_pairs(iter(ids + ["n000", "missing"])) == expected
            scopes = store.get_node_scopes(reversed(ids))
        assert store.list_supersedes_pairs(reversed(ids)) == expected
        assert list(store.get_node_scopes(ids).items()) == list(scopes.items())
        assert store._active_node_meta is not None
        assert store._supersedes_index is not None
        statements = []
        store.connection.set_trace_callback(statements.append)
        assert store.list_supersedes_pairs([]) == []
        assert store.get_node_scopes(iter(())) == {}
        assert statements == []


def test_selected_validity_reads_only_incoming_pairs_at_any_batch_size(tmp_path, monkeypatch):
    plan = ScopePlan("project:focus", ("project:focus",))
    targets = [f"b{i:03}" for i in range(500)]
    with MemoryStore(tmp_path / "pairs.sqlite3") as store:
        with store.transaction():
            for name in ["a", "c", *targets]:
                node(store, name)
            store.create_connection("c", "a", "supersedes")
            for target in targets:
                store.create_connection("a", target, "supersedes")

        read_pairs = store.list_supersedes_pairs
        observed = []

        def observe(ids, **kwargs):
            pairs = read_pairs(ids, **kwargs)
            observed.append(pairs)
            return pairs

        monkeypatch.setattr(store, "list_supersedes_pairs", observe)
        expected = {"a": {"superseded": True, "superseded_by": ["c"]}}
        assert read_validity(store, ["a"], plan) == expected
        statements = []
        store.connection.set_trace_callback(statements.append)
        assert read_validity(store, ["a"], plan) == expected
        store.connection.set_trace_callback(None)
        assert not any("FROM connections" in sql for sql in statements)
        assert observed == [[("c", "a")], [("c", "a")]]

        with store.transaction():
            store.connection.execute("UPDATE connections SET metadata = '{' WHERE target_id = 'b000'")
        assert read_validity(store, ["a"], plan) == expected
        for size in (400, 401):
            ids = targets[1:size + 1]
            assert read_validity(store, ids, plan) == {
                key: {"superseded": True, "superseded_by": ["a"]} for key in ids
            }
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            read_validity(store, ["b000"], plan)


@pytest.mark.parametrize("ranking", [False, True])
def test_small_selection_does_not_walk_independent_correction_history(tmp_path, monkeypatch, ranking):
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    plan = ScopePlan("project:focus", ("project:focus",))
    ids = [f"g{i}v{v}" for i in range(10) for v in (3, 0)]
    with MemoryStore(tmp_path / "pairs.sqlite3") as store:
        def add_groups(start, stop):
            for group in range(start, stop):
                ids = [f"g{group}v{version}" for version in range(4)]
                for name in ids:
                    node(store, name)
                for old, new in zip(ids, ids[1:]):
                    store.create_connection(new, old, "supersedes")

        def read_work():
            steps = 0

            def progress():
                nonlocal steps
                steps += 1
                return 0

            store.connection.set_progress_handler(progress, 1)
            try:
                with store.read_snapshot():
                    if ranking:
                        pairs = store.list_supersedes_pairs(ids, for_recall=True)
                        assert len(pairs) == len(ids)
                        return steps
                    validity = read_validity(store, iter(ids + ids), plan)
            finally:
                store.connection.set_progress_handler(None, 0)
            assert list(validity) == ids
            for key in ids:
                stale = key.endswith("0")
                assert validity[key] == {
                    "superseded": stale, "superseded_by": [key[:-1] + "1"] if stale else [],
                }
            return steps

        add_groups(0, 12)
        small = read_work()
        add_groups(12, 120)
        large = read_work()
        # A type-wide index scan would grow with the tenfold independent history.
        assert large < small * 2


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_selected_validity_reuses_only_current_domains(tmp_path, monkeypatch, legacy, drop):
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    path = tmp_path / "pairs.sqlite3"
    plan = ScopePlan("project:focus", ("project:focus",))
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        if drop:
            store.drop_node_embedding_column()
        for name in ("a", "b", "c", "d", "e"):
            node(store, name)
        store.create_connection("b", "a", "supersedes")
        store.create_connection("d", "a", "supersedes")
        store.soft_delete_node("b")
        if legacy:
            with store.transaction():
                store.connection.execute("DELETE FROM metadata WHERE key = 'connections_revision'")

        def check(refs):
            with store.read_snapshot():
                assert read_validity(store, ["a", "b"], plan) == {
                    "a": {"superseded": True, "superseded_by": refs},
                    "b": {"superseded": False, "superseded_by": []},
                }

        check(["b", "d"])
        assert store._active_node_meta is None
        meta = store._get_active_node_meta()
        assert meta is not None
        check(["b", "d"])
        service = MemoryRecallService(store, embedder=Encoder())
        service.memory_recall("Harbor", depth=1, log_access=False, log_event=False)
        index = store._supersedes_index
        assert index is not None
        statements = []
        store.connection.set_trace_callback(statements.append)
        check(["b", "d"])
        store.connection.set_trace_callback(None)
        assert not any("FROM connections" in sql or "'d'" in sql for sql in statements)
        assert list(store.get_node_scopes(iter(["d", "b", "a", "absent"]))) == ["a", "b", "d"]

        writer.create_connection("c", "a", "supersedes")
        check(["b", "c", "d"])
        with writer.transaction():
            writer.connection.execute("UPDATE nodes SET scope = 'project:other' WHERE id = 'd'")
        check(["b", "c"])
        assert store._active_node_meta is meta
        assert store._supersedes_index is not index

        with writer.transaction():
            writer.connection.execute("UPDATE connections SET metadata = '{' WHERE source_id = 'c'")
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            check([])
        assert store.list_supersedes_pairs(["e"]) == []


@pytest.mark.parametrize("selected", [[], ["a"], ["d"], ["a", "d"], ["a", "b", "c", "d"]])
def test_standalone_rank_and_replay_preserve_full_graph_result(tmp_path, selected):
    with MemoryStore(tmp_path / "pairs.sqlite3") as store:
        for name in ["a", "b", "c", "d", "outside", "x", "y"]:
            node(store, name, scope="project:other" if name == "outside" else "project:focus")
        store.soft_delete_node("c")
        pairs = [("b", "a"), ("c", "b"), ("d", "c"), ("a", "d"), ("outside", "d"), ("x", "y")]
        for source, target in pairs:
            store.create_connection(source, target, "supersedes")
        mapping = {}
        for source, target in pairs:
            mapping.setdefault(target, []).append(source)
        full = ({target: tuple(sorted(sources)) for target, sources in mapping.items()},
                {source for source, _ in pairs})
        candidates = {
            name: _Candidate(node=store.get_node(name), bm25_score=0.9, vector_score=0.7)
            for name in selected
        }
        plan = ScopePlan(requested_scope="project:focus", scopes=("project:focus", "global"))
        service = MemoryRecallService(store, embedder=Encoder())
        replay = make_ranking_service(store.get_retrieval_weights, pairs + pairs[:1])
        for modes in ({}, {"causal_mode": True}, {"decision_mode": True}, {"demotions": {"d": 0.1}}):
            expected = service.rank_candidates(candidates, plan, supersedes=full, **modes)
            assert [asdict(r) for r in service.rank_candidates(candidates, plan, **modes)] == [asdict(r) for r in expected]
            assert [asdict(r) for r in replay.rank_candidates(candidates, plan, **modes)] == [asdict(r) for r in expected]


def test_recall_reads_once_and_observes_external_changes_and_rollback(tmp_path, monkeypatch):
    path = tmp_path / "pairs.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        node(store, "stale")
        node(store, "correction", scope="project:other")
        service = MemoryRecallService(store, embedder=Encoder())
        original = store.list_supersedes_pairs
        calls = []

        def read(ids, **kwargs):
            ids = tuple(ids)
            calls.append(ids)
            return original(ids, **kwargs)

        monkeypatch.setattr(store, "list_supersedes_pairs", read)

        def recall():
            calls.clear()
            result = service.memory_recall(
                "Harbor", scope="project:focus", depth=0, max_results=1,
                log_access=False, log_event=False,
            )
            assert calls == [("stale",)]
            return result[0]

        before = recall()
        edge = writer.create_connection("correction", "stale", "supersedes")
        corrected = recall()
        assert corrected.superseded and corrected.score < before.score
        store.connection.execute("BEGIN")
        store.connection.execute("DELETE FROM connections WHERE id = ?", (edge.id,))
        assert not recall().superseded
        store.connection.rollback()
        assert recall() == corrected
        writer.delete_connection(edge.id)
        assert recall() == before
