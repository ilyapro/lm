"""Parity regressions for partitioned BM25 and bounded graph fast paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from living_memory.health_audit import open_read_only_store
from living_memory.retrieval import MemoryRecallService, _Candidate
from living_memory.scope import ScopePlan, resolve_scope
from living_memory.storage import MemoryStore


SCOPE = "project:fast"


def _put(
    store: MemoryStore,
    node_id: str,
    content: str,
    *,
    scope: str = SCOPE,
    confidence: float = 0.5,
    usefulness: float = 0.0,
    files: list[str] | None = None,
):
    return store.create_node(
        level="trace",
        node_id=node_id,
        content=content,
        context={
            "scope": scope,
            **({"repo": "lm", "files": files} if files is not None else {}),
        },
        stats={"confidence": confidence, "usefulness_score": usefulness},
    )


@pytest.mark.parametrize("scopes", [
    (SCOPE, "global"),
    ("session:fast", SCOPE, "global"),
    ("project:empty", SCOPE, "global"),
])
def test_restricted_partitioned_bm25_matches_per_scope_oracle(
    tmp_path: Path, scopes: tuple[str, ...],
) -> None:
    with MemoryStore(tmp_path / "bm25.sqlite3") as store:
        with store.transaction():
            for scope in (*scopes, "project:foreign"):
                if scope == "project:empty":
                    continue
                for index in range(24):
                    tied = index < 4
                    _put(
                        store,
                        f"{scope}-{index:02}",
                        "harbor calibration shared exact tie" if tied else (
                            "harbor calibration " + "alpha " * (index % 5) + f"record {index}"
                        ),
                        scope=scope,
                        confidence=0.9 if tied else 0.4 + index * 0.01,
                        usefulness=0.2 if tied else float(index % 3),
                    )
        plan = ScopePlan(scopes[0], scopes)
        limits = (1, 3, 8, 20)
        actual = store.recall_content_ids_by_limit("harbor calibration", plan, limits)
        expected = {
            limit: [
                item
                for scope in scopes
                for item in store.search_content_ids(
                    "harbor calibration", scope=scope, limit=limit,
                )
            ]
            for limit in limits
        }
        assert actual == expected


@pytest.mark.parametrize("scopes", [(SCOPE, "global"), ("session:fast", SCOPE, "global")])
def test_restricted_multi_scope_bm25_uses_one_fts_scan(
    tmp_path: Path, scopes: tuple[str, ...],
) -> None:
    with MemoryStore(tmp_path / "one-scan.sqlite3") as store:
        with store.transaction():
            for scope in scopes:
                for index in range(8):
                    _put(
                        store,
                        f"{scope}-{index}",
                        f"harbor calibration record {index}",
                        scope=scope,
                        confidence=0.4 + index * 0.01,
                        usefulness=float(index),
                    )
        statements: list[str] = []
        store.connection.set_trace_callback(statements.append)
        actual = store.recall_content_ids_by_limit(
            "harbor calibration", ScopePlan(scopes[0], scopes), (5,),
        )
        store.connection.set_trace_callback(None)
        scans = [sql for sql in statements if "nodes_fts MATCH" in sql]
        assert len(scans) == 1
        assert "n.scope IN (" in scans[0]
        assert len(actual[5]) == 5 * len(scopes)


def _seed_connection_hubs(store: MemoryStore) -> list[str]:
    leaves = [f"leaf-{index:03}" for index in range(405)]
    with store.transaction():
        _put(store, "hub-a", "hub a", files=["src/f0.py"])
        _put(store, "hub-b", "hub b", files=["src/f1.py"])
        for index, leaf in enumerate(leaves):
            _put(store, leaf, f"leaf {index}", files=[f"src/f{index % 9}.py"])
        _put(store, "foreign", "foreign", scope="project:foreign")
        for index, leaf in enumerate(leaves):
            source, target = ("hub-a", leaf) if index % 2 == 0 else (leaf, "hub-a")
            kind = index % 12
            relation = "related"
            weight = 0.35 + (index % 13) * 0.04
            metadata = {}
            if kind == 0:
                metadata = {"rule": "R4b", "files": [f"f{index % 9}.py"]}
            elif kind == 1:
                metadata = {"basis": "cluster", "co_access": 2}
            elif kind == 2:
                metadata = {"basis": "co_access"}
            elif kind == 3:
                metadata = {"basis": "implicit_recall_feedback"}
            elif kind == 4:
                relation = "supersedes"
            elif kind == 5:
                relation = "supersedes"
                metadata = {"kind": "duplicate_content"}
            elif kind == 6:
                relation = "caused"
                metadata = {"basis": "explicit"}
            elif kind == 7:
                relation = "caused"
                metadata = {"rule": "R2a"}
            elif kind == 8:
                relation = "requires"
            elif kind == 9:
                metadata = {
                    "basis": "implicit_recall_feedback", "kind": "content_reference",
                }
            elif kind == 10:
                metadata = {"basis": "cluster", "kind": "derived_from"}
            else:
                metadata = {"rule": "R4a", "files": [f"f{index % 9}.py"]}
            store.create_connection(source, target, relation, weight=weight, metadata=metadata)
            store.create_connection(
                "hub-b", leaf, "requires", weight=0.3 + (index % 7) * 0.1,
            )
        store.create_connection("hub-a", "foreign", "requires", weight=1.0)
        store.connection.execute(
            "UPDATE connections SET created_at = '2026-01-01T00:00:00Z'"
        )
    return ["hub-a", "hub-b", *leaves, "foreign"]


def test_weight_indexed_top_k_exact_bulk_parity_and_read_only_fallback(tmp_path: Path) -> None:
    path = tmp_path / "connections.sqlite3"
    with MemoryStore(path) as store:
        ids = _seed_connection_hubs(store)
        ordered_ids = list(set(["hub-a", "hub-b", *ids[2:102]]))
        plan = resolve_scope(scope=SCOPE)
        statements: list[str] = []
        indexed_results = {}
        store.connection.set_trace_callback(statements.append)
        for source_only in (False, True):
            for current_plan in (None, plan):
                for limit in (1, 7, 200):
                    actual = store.list_recall_connections(
                        ordered_ids, limit=limit, source_only=source_only, plan=current_plan,
                    )
                    indexed_results[(source_only, current_plan is not None, limit)] = actual
        store.connection.set_trace_callback(None)
        assert any("idx_connections_source_weight" in sql for sql in statements)
        with store.transaction():
            store.connection.execute("DROP INDEX idx_connections_source_weight")
            store.connection.execute("DROP INDEX idx_connections_target_weight")

    with open_read_only_store(path) as store:
        assert not store._has_connection_weight_indexes()
        for source_only in (False, True):
            for current_plan in (None, plan):
                for limit in (1, 7, 200):
                    expected = store._list_recall_connections_bulk(
                        ordered_ids, limit=limit, source_only=source_only,
                        plan=current_plan, use_fast_decode=True,
                    )
                    key = (source_only, current_plan is not None, limit)
                    indexed = indexed_results[key]
                    if indexed != expected:
                        node_id = next(key for key in indexed if indexed[key] != expected[key])
                        left = [
                            (edge.id, edge.weight, edge.type, edge.source_id, edge.target_id)
                            for edge in indexed[node_id]
                        ]
                        right = [
                            (edge.id, edge.weight, edge.type, edge.source_id, edge.target_id)
                            for edge in expected[node_id]
                        ]
                        first = next(
                            (index for index, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                            min(len(left), len(right)),
                        )
                        raise AssertionError((
                            key, node_id, len(left), len(right), first,
                            left[max(0, first - 2):first + 3],
                            right[max(0, first - 2):first + 3],
                        ))
                    assert store.list_recall_connections(
                        ordered_ids, limit=limit, source_only=source_only, plan=current_plan,
                    ) == expected


def _graph_candidates(store: MemoryStore) -> dict[str, _Candidate]:
    return {
        "a_task_drop": _Candidate(
            node=store.get_node("a_task_drop"), bm25_score=0.9, lexical_score=0.0,
        ),
        "hub": _Candidate(node=store.get_node("hub"), bm25_score=0.8, lexical_score=0.8),
    }


def test_source_graph_reuses_projected_file_and_zero_weight_tied_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "source-reuse.sqlite3") as store:
        with store.transaction():
            _put(store, "a_task_drop", "task", files=["src/a.py"])
            _put(store, "hub", "hub", files=["src/a.py"])
            _put(store, "out", "out", files=["src/a.py"])
            _put(store, "file", "file", files=["src/a.py"])
            store.create_connection("hub", "out", "requires", weight=1.0)
            store.create_connection(
                "a_task_drop", "hub", "related", weight=1.0,
                metadata={"basis": "co_access"},
            )
            store.create_connection(
                "hub", "file", "related", weight=0.65,
                metadata={"rule": "R4b", "files": ["a.py"]},
            )
            store.connection.execute(
                "UPDATE connections SET created_at = '2026-01-01T00:00:00Z'"
            )
        plan = resolve_scope(scope=SCOPE)
        service = MemoryRecallService(store, embedder=None)
        candidates = _graph_candidates(store)
        calls: list[bool] = []
        original = store.list_recall_connections

        def spy(ids, *, limit, source_only=False, plan=None):
            calls.append(source_only)
            return original(ids, limit=limit, source_only=source_only, plan=plan)

        monkeypatch.setattr(store, "list_recall_connections", spy)
        service._collect_graph(plan, candidates, max_depth=1, causal_mode=False)
        assert calls == [False]

        monkeypatch.setattr(MemoryStore, "cacheable_read", property(lambda _self: False))
        oracle = _graph_candidates(store)
        MemoryRecallService(store, embedder=None)._collect_graph(
            plan, oracle, max_depth=1, causal_mode=False,
        )
        assert candidates == oracle


def test_source_graph_requeries_projection_created_ties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "projection-ties.sqlite3") as store:
        with store.transaction():
            for node_id in ("a_task_drop", "hub", "out-first", "out-second"):
                _put(store, node_id, node_id)
            store.create_connection("a_task_drop", "hub", "requires", weight=1.0)
            store.create_connection(
                "hub", "out-second", "related", weight=0.6,
                metadata={"basis": "cluster"},
            )
            store.create_connection(
                "hub", "out-first", "related", weight=0.8,
                metadata={"basis": "cluster"},
            )
            store.connection.execute(
                "UPDATE connections SET created_at = '2026-01-01T00:00:00Z'"
            )
        plan = resolve_scope(scope=SCOPE)
        service = MemoryRecallService(store, embedder=None)
        candidates = _graph_candidates(store)
        calls: list[bool] = []
        original = store.list_recall_connections

        def spy(ids, *, limit, source_only=False, plan=None):
            calls.append(source_only)
            return original(ids, limit=limit, source_only=source_only, plan=plan)

        monkeypatch.setattr(store, "list_recall_connections", spy)
        service._collect_graph(plan, candidates, max_depth=1, causal_mode=False)
        assert calls == [False, True]

        monkeypatch.setattr(MemoryStore, "cacheable_read", property(lambda _self: False))
        oracle = _graph_candidates(store)
        MemoryRecallService(store, embedder=None)._collect_graph(
            plan, oracle, max_depth=1, causal_mode=False,
        )
        assert candidates == oracle


def test_source_graph_does_not_reuse_across_large_chunk_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "large-frontier.sqlite3") as store:
        candidates = {}
        for index in range(402):
            node_id = f"n-{index:03}"
            _put(store, node_id, node_id)
            dropped = index >= 401
            candidates[node_id] = _Candidate(
                node=store.get_node(node_id),
                bm25_score=0.9,
                lexical_score=0.0 if dropped else 0.9,
            )
        monkeypatch.setattr("living_memory.retrieval.GRAPH_SEED_LIMIT", 500)
        plan = resolve_scope(scope=SCOPE)
        service = MemoryRecallService(store, embedder=None)
        calls: list[tuple[int, bool]] = []
        original = store.list_recall_connections

        def spy(ids, *, limit, source_only=False, plan=None):
            ids = list(ids)
            calls.append((len(ids), source_only))
            return original(ids, limit=limit, source_only=source_only, plan=plan)

        monkeypatch.setattr(store, "list_recall_connections", spy)
        service._collect_graph(plan, candidates, max_depth=1, causal_mode=False)
        assert calls == [(402, False), (401, True)]
