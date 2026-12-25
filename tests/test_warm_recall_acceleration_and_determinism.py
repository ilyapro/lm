"""Regressions for warm-recall acceleration caches, BM25 short-circuiting, and batch determinism."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from fixture_vectors import fixture_vector
from living_memory import embeddings, retrieval, storage
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.retrieval import MemoryRecallService, _LexicalMatcher, _lexical_terms
from living_memory.scope import resolve_scope
from living_memory.storage import MemoryStore, _RecallGraphEdgeCache, _node_read_batches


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
    scope: str = "project:accel",
    level: str = "trace",
    confidence: float = 0.6,
    usefulness: float = 0.2,
    extra_context: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    source_traces: list[str] | None = None,
):
    ctx: dict[str, Any] = {"scope": scope}
    if extra_context:
        ctx.update(extra_context)
    node = store.create_node(
        level=level,  # type: ignore[arg-type]
        node_id=node_id,
        content=content,
        context=ctx,
        provenance=provenance,
        stats={"confidence": confidence, "usefulness_score": usefulness},
        embedding=_StaticEncoder().embed(content),
    )
    if source_traces is not None:
        store.connection.execute(
            "UPDATE nodes SET source_traces = ? WHERE id = ?",
            (json.dumps(source_traces), node.id),
        )
    return node


def test_pythonhashseed_determinism_for_large_batches_and_depth2_recall(tmp_path: Path) -> None:
    """Identical batching and depth=2 recall across distinct PYTHONHASHSEED values."""
    db_path = tmp_path / "det.sqlite3"
    with MemoryStore(db_path, chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            ids = [f"node-{i:04d}" for i in range(440)]
            _seed_node(store, "seed-root", "harbor alpha anchor root", confidence=0.9)
            for idx, nid in enumerate(ids):
                _seed_node(
                    store,
                    nid,
                    f"harbor record {idx} cluster payload",
                    confidence=0.5 + (idx % 7) * 0.05,
                    usefulness=0.1 + (idx % 5) * 0.05,
                )
            # Connect seed-root to first 120 nodes, and chain/cross-connect >400 nodes
            for i in range(120):
                store.create_connection("seed-root", ids[i], "related", weight=0.8)
            for i in range(438):
                store.create_connection(
                    ids[i], ids[(i + 1) % 440], "related", weight=0.6,
                    metadata={"basis": "cluster", "co_access": i % 3},
                )
                if i < 420:
                    store.create_connection(
                        ids[i], ids[(i + 201) % 440], "related", weight=0.55,
                    )

    script = (
        "import json, sys\n"
        "from dataclasses import asdict\n"
        "from living_memory.health_audit import ReadOnlyAuditStore\n"
        "from living_memory.retrieval import MemoryRecallService\n"
        "from living_memory.scope import resolve_scope\n"
        "from living_memory.storage import _node_read_batches\n"
        "from fixture_vectors import fixture_vector\n"
        "class Enc:\n"
        "    def embed(self, text):\n"
        "        return fixture_vector([1.0, 0.0] if 'harbor' in text.lower() else [0.0, 1.0])\n"
        "    def embed_batch(self, texts):\n"
        "        return [self.embed(t) for t in texts]\n"
        "ids = [f'node-{i:04d}' for i in range(440)]\n"
        "batches = list(_node_read_batches(ids, batch_size=100))\n"
        "with ReadOnlyAuditStore.open_path(sys.argv[1]) as store:\n"
        "    plan = resolve_scope(scope='project:accel', store=store)\n"
        "    conns = {k: [c.id for c in v] for k, v in store.list_connections_for_nodes(ids).items()}\n"
        "    edges = {k: [list(e) for e in v] for k, v in store._list_recall_graph_edges(ids, limit=5, plan=plan).items()}\n"
        "    svc = MemoryRecallService(store, embedder=Enc(), anchor_seeding=False)\n"
        "    res = svc.memory_recall('harbor alpha', scope='project:accel', depth=2, max_results=10, log_access=False, log_event=False, repair_pending=False)\n"
        "    out = {\n"
        "        'batches': batches,\n"
        "        'conns': conns,\n"
        "        'edges': edges,\n"
        "        'recall': [(r.node.id, round(r.score, 9), round(r.graph_score, 9)) for r in res],\n"
        "        'residual': [(r.node.id, round(r.score, 9)) for r in svc.last_residual],\n"
        "    }\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    env_base = os.environ.copy()
    tests_dir = str(Path(__file__).resolve().parent)
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    existing_pp = env_base.get("PYTHONPATH", "")
    env_base["PYTHONPATH"] = os.pathsep.join(p for p in (src_dir, tests_dir, existing_pp) if p)

    outputs: dict[str, str] = {}
    for seed in ("0", "42", "9999"):
        env = env_base.copy()
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [sys.executable, "-c", script, str(db_path)],
            env=env, capture_output=True, text=True, check=True, timeout=30,
        )
        outputs[seed] = proc.stdout

    assert outputs["0"] == outputs["42"]
    assert outputs["0"] == outputs["9999"]
    # Also verify _node_read_batches produces strictly sorted chunks directly.
    batches = list(_node_read_batches([f"k-{i:03d}" for i in reversed(range(250))], batch_size=100))
    assert [len(b) for b in batches] == [100, 100, 50]
    assert [x for b in batches for x in b] == [f"k-{i:03d}" for i in range(250)]


def test_supersedes_index_parity_freshness_transactions_and_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "sup.sqlite3"
    with MemoryStore(db_path, chunk_embedder=_StaticEncoder().embed_batch) as store, MemoryStore(db_path) as other:
        with store.transaction():
            _seed_node(store, "old-1", "harbor old one")
            _seed_node(store, "new-1", "harbor new one")
            _seed_node(store, "old-2", "harbor old two", scope="project:other")
            _seed_node(store, "new-2", "harbor new two", scope="project:other")
            _seed_node(store, "dup-new", "harbor dup copy")
            store.create_connection("new-1", "old-1", "supersedes", weight=1.0)
            store.create_connection("new-2", "old-2", "supersedes", weight=1.0)
            # Duplicate bookkeeping must be excluded from correction pairs.
            store.create_connection(
                "dup-new", "old-1", "supersedes", weight=1.0,
                metadata={"kind": "duplicate_content"},
            )
        store.soft_delete_node("old-2", "replaced")

        query_ids = ["old-1", "new-1", "old-2", "new-2", "dup-new", "missing"] + [
            f"pad-{i:02d}" for i in range(12)
        ]
        cached_pairs = store.list_supersedes_pairs(query_ids)
        assert cached_pairs == [("new-1", "old-1"), ("new-2", "old-2")]
        warm_idx = store._supersedes_index
        assert warm_idx is not None

        # Parity with SQL fallback (cache bypassed)
        with monkeypatch.context() as patch:
            patch.setattr(store, "_get_supersedes_index", lambda: None)
            assert store.list_supersedes_pairs(query_ids) == cached_pairs

        # Stays warm across recall logging, access, map attachment, delivery, usefulness, and FTS fold
        node = store.get_node("new-1")
        assert node is not None
        _nodes, event_id = store.record_recall(
            nodes=[node], query="harbor", scope="project:accel",
            results=[{"node_id": node.id}], event_id_only=True,
        )
        assert isinstance(event_id, str)
        store.attach_recall_map(event_id, {"clusters": [], "pool": 0, "covered": 0, "more": 0})
        store.record_recall_delivery(event_id, {node.id: {"kind": "full"}})
        store.record_access(node.id)
        stats = store.get_node_feedback_stats(node.id)
        assert stats is not None
        store.update_usefulness(stats, 0.85)
        store.term_document_frequencies(["harbor"])
        assert store._get_supersedes_index() is warm_idx

        # Uncommitted transaction bypasses cache; rollback restores committed pairs
        store.connection.execute("BEGIN")
        store.connection.execute("DELETE FROM connections WHERE source_id = 'new-1'")
        assert store._get_supersedes_index() is None
        assert store.list_supersedes_pairs(["old-1", "new-1"]) == []
        store.connection.rollback()
        assert store.list_supersedes_pairs(["old-1", "new-1"]) == [("new-1", "old-1")]

        # Cross-connection commit invalidates cache immediately
        other.create_connection("new-2", "old-1", "supersedes", weight=1.0)
        assert store.list_supersedes_pairs(["old-1"]) == [("new-1", "old-1"), ("new-2", "old-1")]
        assert store.list_supersedes_pairs(query_ids) == [
            ("new-1", "old-1"), ("new-2", "old-1"), ("new-2", "old-2"),
        ]
        assert store._supersedes_index is not warm_idx

    # ReadOnlyAuditStore keeps total_changes == 0
    with ReadOnlyAuditStore.open_path(db_path) as ro:
        assert ro.connection.total_changes == 0
        assert ro.list_supersedes_pairs(["old-1", "new-2"]) == [
            ("new-1", "old-1"), ("new-2", "old-1"), ("new-2", "old-2"),
        ]
        assert ro.connection.total_changes == 0


def test_graph_edge_cache_tied_edges_hi_and_lo_parity_eviction_and_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "graph_cache.sqlite3"
    with MemoryStore(db_path, chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            for name in ("hub", "lo-a", "lo-b", "lo-c", "ext-1", "ext-2", "ext-3"):
                _seed_node(store, name, f"harbor {name}")
            # Create tied-weight / identical-timestamp edges to test both hi and lo tie order.
            ts = "2026-06-01T00:00:00Z"
            for idx, (src, tgt, w, meta) in enumerate([
                ("ext-1", "hub", 0.5, '{"basis":"cluster","co_access":1}'),
                ("lo-a", "hub", 0.5, '{"basis":"cluster","co_access":1}'),
                ("ext-2", "hub", 0.5, '{"basis":"cluster","co_access":2}'),
                ("hub", "ext-3", 0.8, '{"basis":"explicit"}'),
                ("lo-a", "lo-b", 0.4, '{"basis":"cluster","co_access":0}'),
                ("ext-1", "lo-b", 0.4, '{"basis":"cluster","co_access":0}'),
                ("lo-c", "lo-b", 0.4, '{"basis":"cluster","co_access":0}'),
                ("ext-2", "lo-a", 0.4, '{"basis":"cluster","co_access":0}'),
            ]):
                store.connection.execute(
                    "INSERT INTO connections(id, source_id, target_id, type, weight, metadata, created_at, updated_at)"
                    " VALUES (?, ?, ?, 'related', ?, ?, ?, ?)",
                    (f"c-{idx}", src, tgt, w, meta, ts, ts),
                )

        plan = resolve_scope(scope="project:accel", store=store)
        monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
        # Force hub into hi path by lowering _RECALL_CONNECTION_INDEX_EXCESS
        monkeypatch.setattr(storage, "_RECALL_CONNECTION_INDEX_EXCESS", 1)

        frontiers = [
            ["hub", "lo-b"],
            ["hub", "lo-a", "lo-b"],
            ["lo-b", "lo-c", "ext-1"],
            ["hub", "ext-1", "ext-2"],
        ]
        for limit in (3, 10):
            for source_only in (False, True):
                for frontier in frontiers:
                    cached = store._list_recall_graph_edges(
                        frontier, limit=limit, source_only=source_only, plan=plan,
                    )
                    with monkeypatch.context() as patch:
                        patch.setattr(store, "_get_graph_edge_cache", lambda: None)
                        oracle = store._list_recall_graph_edges(
                            frontier, limit=limit, source_only=source_only, plan=plan,
                        )
                    assert cached == oracle, (limit, source_only, frontier)

        # Verify bounded LRU eviction on _RecallGraphEdgeCache
        lru = _RecallGraphEdgeCache(max_edges=5)
        e_dummy = ("a", "b", "related", 0.5, "2026-01-01T00:00:00Z", 0, False, False, None)
        lru.put(((), False, 10, "n1"), ((e_dummy,) * 3, (), True, None))
        lru.put(((), False, 10, "n2"), ((e_dummy,) * 3, (), True, None))
        assert lru._total_edges <= 5
        assert lru.get(((), False, 10, "n1")) is None
        assert lru.get(((), False, 10, "n2")) is not None

        # Verify cache invalidation on new connection
        before = store._list_recall_graph_edges(["lo-c"], limit=10, plan=plan)["lo-c"]
        store.create_connection("lo-c", "ext-3", "requires", weight=0.95)
        after = store._list_recall_graph_edges(["lo-c"], limit=10, plan=plan)["lo-c"]
        assert len(after) == len(before) + 1


def test_bm25_short_circuit_and_rowid_readers_match_sql_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "bm25_rowid.sqlite3"
    with MemoryStore(db_path, chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            for scope in ("project:accel", "global", "project:other"):
                for i in range(15):
                    # Give several nodes identical text to exercise exact BM25 score ties.
                    body = (
                        "harbor alpha signal repeated"
                        if i < 6
                        else f"harbor alpha signal unique {i} extra words"
                    )
                    _seed_node(
                        store,
                        f"{scope}-{i:02d}",
                        body,
                        scope=scope,
                        level="schema" if i == 0 else "trace",
                        confidence=0.4 + (i % 4) * 0.15,
                        usefulness=0.1 + (i % 3) * 0.2,
                        extra_context={"trigger": f"harbor run {scope}"} if i == 0 else None,
                        provenance={"strategy": "procedural", "procedure_key": f"proc-{scope}"} if i == 0 else None,
                        source_traces=[f"{scope}-01"] if i == 0 else None,
                    )
        store.soft_delete_node("project:other-14", "retired")

        plan_r = resolve_scope(scope="project:accel", store=store)
        plan_b = resolve_scope(store=store)
        all_ids = [f"{s}-{i:02d}" for s in ("project:accel", "global", "project:other") for i in range(15)]

        monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
        fast_bm25_r = store.recall_content_ids_by_limit("harbor alpha signal", plan_r, (3, 7))
        fast_bm25_b = store.recall_content_ids_by_limit("harbor alpha signal", plan_b, (3, 7))
        fast_cands = store.get_recall_candidates(all_ids, plan_r)
        fast_ids = store.get_recall_node_ids(all_ids, plan_r)
        fast_scopes = store.get_node_scopes(all_ids)
        fast_map_meta = store.get_recall_map_metadata(all_ids)
        fast_dedup = store.get_recall_schema_dedup_metadata(all_ids)
        fast_trigs_all = store.schema_triggers(None)
        fast_trigs_sc = store.schema_triggers("project:accel")
        # Direct memory_recall() uses read_snapshot() in _collect_bm25 so _ActiveNodeMeta stays warm.
        svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        direct_fast = svc.memory_recall(
            "harbor alpha signal", scope="project:accel", depth=1, max_results=5,
            log_access=False, log_event=False, repair_pending=False,
        )
        assert store._active_node_meta is not None

        with monkeypatch.context() as patch:
            patch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 10**9)
            store._clear_read_caches()
            patch.setattr(store, "_get_schema_triggers_cache", lambda: None)
            patch.setattr(store, "_get_schema_dedup_cache", lambda: None)
            assert store.recall_content_ids_by_limit("harbor alpha signal", plan_r, (3, 7)) == fast_bm25_r
            assert store.recall_content_ids_by_limit("harbor alpha signal", plan_b, (3, 7)) == fast_bm25_b
            assert store.get_recall_candidates(all_ids, plan_r) == fast_cands
            assert list(store.get_recall_candidates(all_ids, plan_r)) == list(fast_cands)
            assert store.get_recall_node_ids(all_ids, plan_r) == fast_ids
            assert store.get_node_scopes(all_ids) == fast_scopes
            assert "project:other-14" in fast_scopes
            assert store.get_recall_map_metadata(all_ids) == fast_map_meta
            assert store.get_recall_schema_dedup_metadata(all_ids) == fast_dedup
            assert store.schema_triggers(None) == fast_trigs_all
            assert store.schema_triggers("project:accel") == fast_trigs_sc
            oracle_svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
            direct_oracle = oracle_svc.memory_recall(
                "harbor alpha signal", scope="project:accel", depth=1, max_results=5,
                log_access=False, log_event=False, repair_pending=False,
            )
            assert [asdict(r) for r in direct_fast] == [asdict(r) for r in direct_oracle]


def test_lexical_matcher_fast_path_and_custom_canonical_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query_terms = _lexical_terms("database HTTPServer миграции foo_bar r4b")
    matcher = _LexicalMatcher(query_terms)
    samples = [
        "database and db and HTTPServerError and миграция and foo_bar and R4B",
        "MyDatabaseHelper myDB fooBar bazR4bTest",
        "Ёлка и миграции в базе данных",
        "no matches here at all",
    ]
    for sample in samples:
        assert matcher.matched_terms(sample) == set(query_terms.intersection(_lexical_terms(sample)))

    # Custom _canonical_token monkeypatch (use_default_canonical=False) still resolves exact-length matches.
    orig_canon = embeddings._canonical_token
    monkeypatch.setattr(
        embeddings, "_canonical_token", lambda tok: "alpha" if tok == "alpha" else orig_canon(tok),
    )
    custom_terms = _lexical_terms("alpha")
    custom_matcher = _LexicalMatcher(custom_terms)
    assert custom_matcher.matched_terms("alpha beta") == {"alpha"}
    assert custom_matcher.matched_terms("ALPHA beta") == {"alpha"}
