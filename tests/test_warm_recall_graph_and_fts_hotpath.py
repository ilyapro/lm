"""Parity and freshness regressions for warm recall graph, FTS, and lexical hot paths."""

from __future__ import annotations

from dataclasses import asdict, fields
import json
from pathlib import Path
from typing import Any

import pytest

from fixture_vectors import fixture_vector
from living_memory import recall_map, relations, retrieval, storage
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.models import Connection
from living_memory.retrieval import (
    MemoryRecallService,
    _LexicalMatcher,
    _lexical_terms,
    _traversal,
    _traversal_from_graph_edge,
)
from living_memory.scope import ScopePlan, resolve_scope
from living_memory.storage import MemoryStore


class _StaticEncoder:
    def embed(self, text: str) -> list[float]:
        low = text.lower()
        return fixture_vector([1.0, 0.0] if ("harbor" in low or "alpha" in low) else [0.0, 1.0])

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def _seed_node(
    store: MemoryStore,
    node_id: str,
    content: str,
    *,
    scope: str = "project:hot",
    confidence: float = 0.6,
    usefulness: float = 0.1,
    files: list[str] | None = None,
    extra_context: dict[str, Any] | None = None,
):
    ctx: dict[str, Any] = {"scope": scope}
    if files is not None:
        ctx.update({"repo": "lm", "files": files})
    if extra_context:
        ctx.update(extra_context)
    return store.create_node(
        level="trace",
        node_id=node_id,
        content=content,
        context=ctx,
        stats={"confidence": confidence, "usefulness_score": usefulness},
        embedding=_StaticEncoder().embed(content),
    )


def test_summarize_connection_metadata_matches_full_relation_helpers_and_rejects_bad_json() -> None:
    raw_samples: list[str] = [
        "",
        "{}",
        '{"basis":"cluster"}',
        '{"basis":"cluster","co_access":0}',
        '{"basis":"cluster","co_access":17}',
        '{"basis": "cluster", "co_access": 4}',
        '{"basis":"co_access"}',
        '{"basis":"co_access","left":0,"right":12}',
        '{"basis":"co_access","left":8,"right":7}',
        '{"basis": "co_access", "left": 2, "right": 3}',
        json.dumps({"basis": "cluster", "kind": "derived_from"}),
        json.dumps({"basis": "co_access", "kind": "content_reference"}),
        json.dumps({"basis": "implicit_recall_feedback", "kind": "derived_from"}),
        json.dumps({"basis": "implicit_recall_feedback", "kind": "content_reference"}),
        json.dumps({"rule": "R4a"}),
        json.dumps({"rule": "R4a", "files": ["a.py"]}),
        json.dumps({"rule": "R4b", "files": ["a.py", "b.py"]}),
        json.dumps({"rule": "R4b", "basis": "co_access", "files": ["a.py"]}),
        json.dumps({"rule": "R4b", "basis": "cluster"}),
        json.dumps({"rule": "R5a", "kind": "derived_from"}),
        json.dumps({"rule": "R6", "kind": "content_reference"}),
        json.dumps({"basis": "shared_files"}),
        json.dumps({"rule_basis": "shared_files"}),
        json.dumps({"kind": "rejected_alternative"}),
        json.dumps({"basis": "explicit"}),
        r'{"basis":"\u0063o_access"}',
    ]
    conn_types = ("related", "caused", "requires", "supersedes", "contradicts")
    weights = (-0.5, 0.0, 0.15, 0.2, 0.5, 0.6, 0.65, 0.8, 0.9, 1.0, float("nan"))

    for raw in raw_samples:
        parsed = json.loads(raw) if raw else {}
        kind_code, file_ev, file_proj_forced, source_cap = relations.summarize_connection_metadata(raw)
        assert file_ev is relations.has_file_evidence(parsed), raw
        for ctype in conn_types:
            if not relations.is_semantic_relation(ctype, parsed):
                continue
            for w in weights:
                expected_proj = relations.needs_source_projection(ctype, w, parsed)
                actual_proj = relations.needs_source_projection_from_summary(
                    ctype, w, file_proj_forced, source_cap,
                )
                assert actual_proj is expected_proj, (raw, ctype, w)

                expected_sw = relations.source_relation_weight(ctype, w, parsed)
                actual_sw = relations.source_weight_from_summary(ctype, w, source_cap)
                assert actual_sw == expected_sw, (raw, ctype, w)

                conn = Connection(
                    id="c1", source_id="a", target_id="b", type=ctype, weight=w,
                    metadata=parsed, created_at="2026-01-01T00:00:00Z", updated_at="2026-01-01T00:00:00Z",
                )
                gedge = ("a", "b", ctype, w, "2026-01-01T00:00:00Z", kind_code, file_ev, file_proj_forced, source_cap)
                for current_id in ("a", "b", "c"):
                    for causal_mode, decision_mode in ((False, False), (True, False), (False, True)):
                        assert _traversal_from_graph_edge(
                            gedge, current_id, causal_mode=causal_mode, decision_mode=decision_mode,
                        ) == _traversal(
                            conn, current_id, causal_mode=causal_mode, decision_mode=decision_mode,
                        ), (raw, ctype, w, current_id, causal_mode, decision_mode)

    for bad in ("{bad", '{"basis":"cluster","co_access":01}', '{"basis":"co_access","left":08,"right":7}'):
        with pytest.raises(json.JSONDecodeError):
            relations.summarize_connection_metadata(bad)


def test_fast_graph_edge_reader_matches_public_oracle_and_respects_monkeypatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "graph.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            _seed_node(store, "root", "harbor alpha root", files=["src/a.py"])
            _seed_node(store, "mid-cluster", "cluster middle", files=["src/b.py"])
            _seed_node(store, "mid-coacc", "coaccess middle", files=["src/c.py"])
            _seed_node(store, "mid-file", "file middle", files=["src/a.py"])
            _seed_node(store, "mid-derived", "derived middle")
            _seed_node(store, "mid-ref", "reference middle")
            _seed_node(store, "mid-alt", "rejected alt", extra_context={"is_rejected_alternative": True})
            _seed_node(store, "leaf", "final leaf")
            _seed_node(store, "foreign", "foreign node", scope="project:other")

            store.create_connection("root", "mid-cluster", "related", weight=0.8, metadata={"basis": "cluster", "co_access": 3})
            store.create_connection("root", "mid-coacc", "related", weight=0.9, metadata={"basis": "co_access", "left": 5, "right": 4})
            store.create_connection("root", "mid-file", "related", weight=0.75, metadata={"rule": "R4b", "files": ["a.py"]})
            store.create_connection("root", "mid-derived", "related", weight=0.85, metadata={"basis": "cluster", "kind": "derived_from"})
            store.create_connection("root", "mid-ref", "related", weight=0.95, metadata={"basis": "co_access", "kind": "content_reference"})
            store.create_connection("root", "mid-alt", "contradicts", weight=0.9, metadata={"kind": "rejected_alternative"})
            store.create_connection("root", "foreign", "requires", weight=1.0)
            store.create_connection("mid-cluster", "leaf", "requires", weight=0.7)
            store.create_connection("mid-coacc", "leaf", "caused", weight=0.8, metadata={"basis": "explicit"})
            store.create_connection("mid-file", "leaf", "related", weight=0.6)

        for depth in (1, 2, "causal", "decision"):
            decode_calls = 0
            orig_decode = MemoryStore._decode_recall_connection

            def count_decode(self, *args, **kwargs):
                nonlocal decode_calls
                decode_calls += 1
                return orig_decode(self, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(MemoryStore, "_decode_recall_connection", count_decode)
                fast_svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
                fast = fast_svc.memory_recall(
                    "harbor alpha", scope="project:hot", depth=depth, max_results=10,
                    log_access=False, log_event=False, repair_pending=False,
                )
                fast_res = list(fast_svc.last_residual)
                assert decode_calls == 0

            # Compare against public list_recall_connections oracle via monkeypatch fallback
            public_calls = 0
            orig_public = store.list_recall_connections

            def spy_public(*args, **kwargs):
                nonlocal public_calls
                public_calls += 1
                return orig_public(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(store, "list_recall_connections", spy_public)
                oracle_svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
                oracle = oracle_svc.memory_recall(
                    "harbor alpha", scope="project:hot", depth=depth, max_results=10,
                    log_access=False, log_event=False, repair_pending=False,
                )
                oracle_res = list(oracle_svc.last_residual)
                assert public_calls > 0

            assert [asdict(r) for r in fast] == [asdict(r) for r in oracle], depth
            assert [asdict(r) for r in fast_res] == [asdict(r) for r in oracle_res], depth


def test_causal_zero_edge_fast_path_still_obeys_hub_limit_when_causal_edge_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "causal-hub.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            _seed_node(store, "root", "harbor alpha root")
            for idx in range(5):
                _seed_node(store, f"rel-{idx}", f"related {idx}")
                store.create_connection("root", f"rel-{idx}", "related", weight=0.95 - idx * 0.01)
            _seed_node(store, "cause-low", "caused low weight")
            store.create_connection("root", "cause-low", "caused", weight=0.2, metadata={"basis": "explicit"})

        monkeypatch.setattr(retrieval, "MAX_NEIGHBORS_PER_NODE", 3)
        fast = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False).memory_recall(
            "harbor alpha", scope="project:hot", depth="causal", max_results=10,
            log_access=False, log_event=False, repair_pending=False,
        )
        # cause-low is ranked 6th behind 5 related edges, so hub limit=3 excludes it.
        assert [r.node.id for r in fast] == ["root"]


def test_active_node_meta_parity_freshness_transactions_and_recall_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "meta.sqlite3"
    with MemoryStore(db_path, chunk_embedder=_StaticEncoder().embed_batch) as store, MemoryStore(db_path) as other:
        with store.transaction():
            for scope in ("project:hot", "global", "project:other"):
                for idx in range(8):
                    _seed_node(
                        store,
                        f"{scope}-{idx:02d}",
                        f"harbor alpha record {idx} in {scope}",
                        scope=scope,
                        confidence=0.45 + idx * 0.05,
                        usefulness=0.1 * idx,
                    )
            for idx in range(7):
                store.create_connection(
                    f"project:hot-{idx:02d}", f"project:hot-{idx + 1:02d}", "related", weight=0.8,
                )
            store.create_connection("project:hot-00", "project:other-00", "requires", weight=1.0)

        plan_restricted = resolve_scope(scope="project:hot")
        plan_broad = resolve_scope(store=store)

        # 1. Parity with _ACTIVE_NODE_META_MIN_NODES=0 vs disabled (10**9)
        monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
        fast_bm25_r = store.recall_content_ids_by_limit("harbor alpha", plan_restricted, (3, 10))
        fast_bm25_b = store.recall_content_ids_by_limit("harbor alpha", plan_broad, (3, 10))
        fast_conns = store.list_recall_connections(["project:hot-00", "project:hot-01"], limit=10, plan=plan_restricted)
        initial_meta = store._active_node_meta
        assert initial_meta is not None

        with monkeypatch.context() as patch:
            patch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 10**9)
            store._active_node_meta = None
            store._active_node_meta_state = None
            assert store.recall_content_ids_by_limit("harbor alpha", plan_restricted, (3, 10)) == fast_bm25_r
            assert store.recall_content_ids_by_limit("harbor alpha", plan_broad, (3, 10)) == fast_bm25_b
            assert store.list_recall_connections(["project:hot-00", "project:hot-01"], limit=10, plan=plan_restricted) == fast_conns

        # 2. Stays warm across recall logging, map attachment, delivery receipt, usefulness update, and FTS folding
        warm_meta = store._get_active_node_meta()
        assert warm_meta is not None
        node0 = store.get_node("project:hot-00")
        assert node0 is not None
        _nodes, event_id = store.record_recall(
            nodes=[node0], query="harbor alpha", scope="project:hot",
            results=[{"node_id": node0.id}], event_id_only=True,
        )
        assert isinstance(event_id, str)
        store.attach_recall_map(event_id, {"clusters": [], "pool": 0, "covered": 0, "more": 0})
        store.record_recall_delivery(event_id, {node0.id: {"kind": "full"}})
        store.record_access(node0.id)
        stats0 = store.get_node_feedback_stats(node0.id)
        assert stats0 is not None
        store.update_usefulness(stats0, 0.77)
        store.term_document_frequencies(["harbor", "alpha"])
        assert store._get_active_node_meta() is warm_meta
        assert warm_meta.by_rowid[warm_meta.rowid_by_id[node0.id]][3] == pytest.approx(0.77)

        # 3. Raw SQL mutation invalidates immediately
        store.connection.execute("UPDATE nodes SET decayed = 1 WHERE id = 'project:hot-00'")
        store.connection.commit()
        refreshed = store._get_active_node_meta()
        assert refreshed is not warm_meta
        assert "project:hot-00" not in refreshed.scope_by_id
        assert "project:hot-00" not in {nid for nid, _ in store.recall_content_ids_by_limit("harbor alpha", plan_restricted, (20,))[20]}

        # 4. Uncommitted transaction bypasses cache and rollback preserves committed view
        store.connection.execute("BEGIN")
        store.connection.execute("UPDATE nodes SET decayed = 1 WHERE id = 'project:hot-01'")
        assert store._get_active_node_meta() is None
        assert "project:hot-01" not in {nid for nid, _ in store.recall_content_ids_by_limit("harbor alpha", plan_restricted, (20,))[20]}
        store.connection.rollback()
        assert "project:hot-01" in {nid for nid, _ in store.recall_content_ids_by_limit("harbor alpha", plan_restricted, (20,))[20]}

        # 5. Cross-connection commit bumps data_version and invalidates
        before_other = store._get_active_node_meta()
        other.soft_delete_node("project:hot-02", "inactive")
        after_other = store._get_active_node_meta()
        assert after_other is not before_other
        assert "project:hot-02" not in after_other.scope_by_id

    # 6. ReadOnlyAuditStore stays zero total_changes even with _ActiveNodeMeta active
    with ReadOnlyAuditStore.open_path(db_path) as ro_store:
        assert ro_store.connection.total_changes == 0
        _ = ro_store.recall_content_ids_by_limit("harbor alpha", plan_restricted, (5,))
        _ = ro_store.list_recall_connections(["project:hot-01"], limit=10, plan=plan_restricted)
        assert ro_store.connection.total_changes == 0


def test_lexical_matcher_unicode_casefold_and_head_case_parity() -> None:
    query_terms = _lexical_terms("foo-strasse foo_bar_baz Dashboard AE HTTPServer auth")
    matcher = _LexicalMatcher(query_terms)
    bodies = [
        "Кириллица и foo_bar_baz в Dashboard и AE",
        "Visit foo-Straße and foo-ẞ and foo-ſ-bar and ﬀ-test ﬁ-test ǰ-test",
        "HTTPServerError auTh AUTH auth DashboardData",
        "Миграции без совпадений по идентификаторам",
    ]
    for body in bodies:
        expected = set(query_terms.intersection(_lexical_terms(body)))
        assert matcher.matched_terms(body) == expected, body


def test_scope_plan_cached_layout_and_ballast_reason_parity() -> None:
    plan = ScopePlan("project:a", ("project:a", "global", "*"))
    assert [f.name for f in fields(ScopePlan)] == ["requested_scope", "scopes"]
    assert asdict(plan) == {"requested_scope": "project:a", "scopes": ("project:a", "global", "*")}
    assert plan.restricted is False
    assert plan.named_scopes == ("project:a", "global")
    assert plan.rank("project:a") == 0
    assert plan.rank("global") == 1
    assert plan.rank("project:other") == 1
    assert plan.boost_steps("project:a") == 1
    assert plan.boost_steps("global") == 0

    dup_plan = ScopePlan("project:a", ("project:a", "project:a", "global"))
    assert dup_plan.rank("project:a") == 0
    assert dup_plan.boost_steps("project:a") == 2

    assert recall_map._ballast_reason("Plain prose", {}, {}) is None
    assert recall_map._ballast_reason("  [monitoring-journal]\nbody", {}, {}) == "sj"
    assert recall_map._ballast_reason("Plain prose", {"kind": "execution-journal"}, {}) == "sj"
    assert recall_map._ballast_reason("Strategy stagnation detected on node-1\nreason: stuck", {}, {}) == "ss"


def test_large_frontier_lightweight_edges_and_type_check_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "large.sqlite3") as store:
        with store.transaction():
            ids = [f"n-{i:03d}" for i in range(410)]
            for nid in ids:
                _seed_node(store, nid, f"body {nid}")
            for i in range(0, 408, 2):
                store.create_connection(
                    ids[i], ids[i + 1], "related", weight=0.7,
                    metadata={"basis": "cluster", "co_access": i % 5},
                )
            store.create_connection(ids[405], ids[406], "caused", weight=0.9, metadata={"basis": "explicit"})

        plan = resolve_scope(scope="project:hot")
        monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
        assert store.has_any_connection_of_types(ids, ("caused", "requires")) is True
        assert store.has_any_connection_of_types(ids[:405], ("caused", "requires")) is False
        assert store.has_any_connection_of_types(ids, ("contradicts",)) is False

        public_edges = store.list_recall_connections(ids, limit=10, plan=plan)
        graph_edges = store._list_recall_graph_edges(ids, limit=10, plan=plan)
        assert set(graph_edges) == set(public_edges)
        for nid in ids:
            assert [(e[0], e[1], e[2], e[3], e[4]) for e in graph_edges[nid]] == [
                (c.source_id, c.target_id, c.type, c.weight, c.created_at) for c in public_edges[nid]
            ]
