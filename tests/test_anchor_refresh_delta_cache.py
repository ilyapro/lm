"""Delta synchronization for warm query-anchor caches and non-blocking server backlog drain."""

from __future__ import annotations

import asyncio
from threading import Event
import time

from fastmcp import Client
import pytest

from living_memory import prompts, query_anchors as qa, retrieval, server
from living_memory.embeddings import EncodedVector, LocalEmbeddingModel
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.recall_map import RecallMapBuilder
from living_memory.retrieval import MemoryRecallService
from living_memory.storage import MemoryStore, recall_fingerprint


class _FakeMCP:
    def __init__(self, name: str, instructions: str | None = None) -> None:
        self.name = name
        self.instructions = instructions
        self.tools: dict = {}
        self.resources: dict = {}
        self.prompts: dict = {}

    def tool(self, func=None, **kwargs):
        def decorate(inner):
            self.tools[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)

    def resource(self, uri: str, **_kwargs):
        def decorate(inner):
            self.resources[uri] = inner
            return inner

        return decorate

    def prompt(self, func=None, **kwargs):
        def decorate(inner):
            self.prompts[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)


def _count_foreign(store: MemoryStore, encoder_id: str) -> int:
    return int(
        store.connection.execute(
            "SELECT COUNT(*) FROM query_anchors WHERE decayed = 0 AND encoder_id IS NOT ?",
            (encoder_id,),
        ).fetchone()[0]
    )


def _recall_signature(results):
    return [
        (
            r.node_id,
            r.score,
            r.bm25_score,
            r.vector_score,
            r.graph_score,
            r.methods,
            r.path,
            r.superseded,
        )
        for r in results
    ]


def _seed_mixed_corpus(store: MemoryStore, model: LocalEmbeddingModel, *, count: int = 30) -> list[str]:
    """Create nodes and mixed unlabelled, foreign, and labelled anchors across scopes."""
    scopes = ("global", "project:alpha", "project:beta")
    node_ids: list[str] = []
    for i in range(18):
        scope = scopes[i % len(scopes)]
        node = store.create_node(
            node_id=f"node-{i:02d}",
            level="trace",
            content=f"opaque target payload {i} in {scope}",
            context={"scope": scope},
        )
        node_ids.append(node.id)

    current_encoder = model.encoder_id()
    assert current_encoder
    # Include exact-tie anchors (identical normalized vectors, distinct anchor ids)
    # and different vector widths (legacy 2-dim vs current width).
    for i in range(count):
        scope = scopes[i % len(scopes)]
        query = f"deploy pipeline check {i % 6} variant {i}"
        kind = i % 4
        if kind == 0:
            # Unlabelled with current width (compatible with unlabelled matrix)
            vec = list(model.embed(query))
        elif kind == 1:
            # Unlabelled with legacy 2-dim width (width transition on refresh)
            vec = [1.0, 0.0]
        elif kind == 2:
            # Foreign encoder id
            vec = EncodedVector(list(model.embed(f"old {query}")), "legacy:v1")
        else:
            # Already labelled in current encoder
            vec = model.embed(query)
        anchor = store.insert_query_anchor(
            anchor_id=f"anc-{i:03d}",
            scope=scope,
            query=query,
            fingerprint=recall_fingerprint(query, scope),
            embedding=vec,
        )
        store.upsert_query_anchor_edge(anchor.id, node_ids[i % len(node_ids)], weight=0.6 + 0.01 * (i % 5))

    # Add tied anchors with identical query text in different scopes + tied vectors.
    tie_vec = list(model.embed("tie breaker query"))
    for idx, aid in enumerate(("tie-b", "tie-a", "tie-c")):
        anchor = store.insert_query_anchor(
            anchor_id=aid,
            scope="global",
            query=f"tie breaker query {idx}",
            fingerprint=recall_fingerprint(f"tie breaker query {idx}", "global"),
            embedding=tie_vec,
        )
        store.upsert_query_anchor_edge(anchor.id, node_ids[idx], weight=0.8)

    MemoryRecallService(store, embedder=model).refresh_pending_chunks(encoder_id=current_encoder)
    return node_ids


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "python"])
@pytest.mark.parametrize("analyzed", [False, True], ids=["index-order", "analyzed-rowid-order"])
def test_delta_sync_matches_cold_service_results_scores_ties_and_recall_map(
    tmp_path, monkeypatch, numpy, analyzed,
):
    if not numpy:
        monkeypatch.setattr(qa, "_np", None)
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    path = tmp_path / "parity.db"

    with MemoryStore(path) as store:
        _seed_mixed_corpus(store, model)
        if analyzed:
            store.connection.execute("ANALYZE")

        warm = MemoryRecallService(store, embedder=model)
        # Warm all three caches (_anchor_text_cache, _unlabelled_vectors, _anchor_vectors)
        # across both scoped and broad plans.
        warm.memory_recall(
            "deploy pipeline check 0 variant 0", scope="project:alpha",
            depth=1, max_results=3, repair_pending=False, log_access=False, log_event=False,
        )
        warm.memory_recall(
            "deploy pipeline check 1 variant 1", scope=None,
            depth=1, max_results=3, repair_pending=False, log_access=False, log_event=False,
        )
        assert warm._anchor_vectors is not None
        assert warm._unlabelled_vectors is not None
        assert warm._anchor_text_cache is not None

        # Drain in small batches, verifying parity against a fresh cold service after every step.
        queries = [
            ("deploy pipeline check 0 variant 0", "global"),
            ("deploy pipeline check 1 variant 1", "project:alpha"),
            ("deploy pipeline check 2 variant 2", "project:beta"),
            ("deploy pipeline check 3 variant 3", None),
            ("tie breaker query 0", "global"),
        ]
        warm_map_builder = RecallMapBuilder(store)
        cold_map_builder = RecallMapBuilder(store)

        while _count_foreign(store, current_encoder) > 0:
            persisted = warm.refresh_pending_anchors(encoder_id=current_encoder, limit=5)
            assert persisted > 0
            for q_text, q_scope in queries:
                cold = MemoryRecallService(store, embedder=model)
                warm_res = warm.memory_recall(
                    q_text, scope=q_scope, depth=1, max_results=3,
                    repair_pending=False, log_access=False, log_event=False,
                )
                cold_res = cold.memory_recall(
                    q_text, scope=q_scope, depth=1, max_results=3,
                    repair_pending=False, log_access=False, log_event=False,
                )
                assert _recall_signature(warm_res) == _recall_signature(cold_res)
                assert _recall_signature(warm.last_residual) == _recall_signature(cold.last_residual)
                if warm.last_residual:
                    warm_map = warm_map_builder.build(
                        warm.last_residual, relevance=warm.last_query_relevance, scope=q_scope or "global",
                    )
                    cold_map = cold_map_builder.build(
                        cold.last_residual, relevance=cold.last_query_relevance, scope=q_scope or "global",
                    )
                    assert (warm_map.to_dict() if warm_map else None) == (
                        cold_map.to_dict() if cold_map else None
                    )


def test_delta_sync_zero_full_reloads_and_external_write_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    path = tmp_path / "counts.db"

    with MemoryStore(path) as store, MemoryStore(path) as external:
        _seed_mixed_corpus(store, model, count=80)
        service = MemoryRecallService(store, embedder=model)

        # Warm all caches across all scopes.
        service.memory_recall(
            "deploy pipeline check 0 variant 0", scope=None,
            depth=1, repair_pending=False, log_access=False, log_event=False,
        )
        assert service._anchor_vectors is not None
        assert service._unlabelled_vectors is not None
        assert service._anchor_text_cache is not None

        foreign_calls = 0
        vector_calls = 0
        layout_calls = 0
        orig_foreign = store.iter_foreign_anchor_queries
        orig_vectors = store.iter_query_anchor_vectors
        orig_layout = store.query_anchor_vector_layout

        def count_foreign(*args, **kwargs):
            nonlocal foreign_calls
            foreign_calls += 1
            return orig_foreign(*args, **kwargs)

        def count_vectors(*args, **kwargs):
            nonlocal vector_calls
            vector_calls += 1
            return orig_vectors(*args, **kwargs)

        def count_layout(*args, **kwargs):
            nonlocal layout_calls
            layout_calls += 1
            return orig_layout(*args, **kwargs)

        monkeypatch.setattr(store, "iter_foreign_anchor_queries", count_foreign)
        monkeypatch.setattr(store, "iter_query_anchor_vectors", count_vectors)
        monkeypatch.setattr(store, "query_anchor_vector_layout", count_layout)

        # Sequential refresh batches + prepare_anchor_history(repair_pending=True) + recalls
        # must keep all warm caches synchronized with ZERO full reloads.
        for step in range(4):
            assert service.refresh_pending_anchors(encoder_id=current_encoder, limit=4) > 0
            prepared = service.prepare_anchor_history(
                service.prepare_query(f"deploy pipeline check {step} variant {step}"),
                scope=None, ambient_context=None, depth=1, repair_pending=True,
            )
            res = service.memory_recall(
                prepared, scope=None, depth=1, repair_pending=False, log_access=False, log_event=False,
            )
            cold = MemoryRecallService(external, embedder=model).memory_recall(
                f"deploy pipeline check {step} variant {step}",
                scope=None, depth=1, repair_pending=False, log_access=False, log_event=False,
            )
            assert _recall_signature(res) == _recall_signature(cold)

        assert foreign_calls == 0
        assert vector_calls == 0
        assert layout_calls == 0

        # An outer uncommitted transaction that rolls back must never poison warm caches.
        before_rev = service._anchor_vectors.revision
        with store.connection:
            pass
        store.connection.execute("BEGIN")
        try:
            service.refresh_pending_anchors(encoder_id=current_encoder, limit=2)
            assert service._anchor_vectors.revision == before_rev
        finally:
            store.connection.rollback()
        assert service._anchor_vectors.revision == before_rev

        # External concurrent write from a second connection must trigger fallback reload cleanly.
        target = external.create_node(
            node_id="ext-node", level="trace", content="external concurrent sentinel",
        )
        ext_anchor = external.insert_query_anchor(
            anchor_id="ext-anchor",
            scope="global",
            query="external concurrent question",
            fingerprint=recall_fingerprint("external concurrent question", "global"),
            embedding=list(model.embed("external concurrent question")),
        )
        external.upsert_query_anchor_edge(ext_anchor.id, target.id, weight=0.95)

        # Even if our next batch commits right after the external write, mismatching pre-revision
        # must invalidate and fall back to full reload so ext-anchor is seen.
        service.refresh_pending_anchors(encoder_id=current_encoder, limit=2)
        res = service.memory_recall(
            "external concurrent question", scope="global", depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert "ext-node" in {r.node_id for r in res}
        assert foreign_calls > 0 or vector_calls > 0


def test_exhaustion_releases_unlabelled_vectors_and_text_cache(tmp_path):
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    path = tmp_path / "exhaust.db"

    with MemoryStore(path) as store:
        node = store.create_node(node_id="n1", level="trace", content="opaque artifact")
        for i in range(12):
            scope = "global" if i % 2 == 0 else "project:alpha"
            aid = f"u-{i:02d}"
            q = f"legacy topic {i}"
            store.insert_query_anchor(
                anchor_id=aid,
                scope=scope,
                query=q,
                fingerprint=recall_fingerprint(q, scope),
                embedding=list(model.embed(q)),
            )
            store.upsert_query_anchor_edge(aid, node.id, weight=0.7)

        service = MemoryRecallService(store, embedder=model)
        # Warm caches across all scopes.
        service.memory_recall(
            "legacy topic 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert service._unlabelled_vectors is not None
        assert service._anchor_text_cache is not None
        assert set(service._anchor_text_cache.by_scope) == {"global", "project:alpha"}

        # Drain all 12 unlabelled anchors in batches of 5.
        while _count_foreign(store, current_encoder) > 0:
            assert service.refresh_pending_anchors(encoder_id=current_encoder, limit=5) > 0

        # Exhaustion via delta-sync immediately frees _unlabelled_vectors and empties _AnchorTextCache.
        assert service._unlabelled_vectors is None
        assert service._anchor_text_cache.by_scope == {}
        assert service._anchor_text_cache.empty_all is not None

        # Read-only audit store stays untouched and never writes.
        with ReadOnlyAuditStore.open_path(path) as reader:
            ro_service = MemoryRecallService(reader, embedder=model)
            res = ro_service.memory_recall(
                "legacy topic 0", scope=None, depth=1,
                repair_pending=True, log_access=False, log_event=False,
            )
            assert [r.node_id for r in res] == ["n1"]


def test_server_background_drain_nonblocking_unlocks_embed_and_zero_idle_io(tmp_path, monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 4)
    monkeypatch.setattr(server, "_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS", 0.002)

    path = tmp_path / "bg.db"
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    with MemoryStore(path) as seed_store:
        node = seed_store.create_node(node_id="n1", level="trace", content="background drain target")
        for i in range(15):
            aid = f"bg-{i:02d}"
            q = f"historical backlog query {i}"
            seed_store.insert_query_anchor(
                anchor_id=aid,
                scope="global" if i % 2 == 0 else "project:bg",
                query=q,
                fingerprint=recall_fingerprint(q, "global" if i % 2 == 0 else "project:bg"),
                embedding=list(model.embed(q)),
            )
            seed_store.upsert_query_anchor_edge(aid, node.id, weight=0.8)
        MemoryRecallService(seed_store, embedder=model).refresh_pending_chunks(encoder_id=current_encoder)

    # First verify LM_BACKGROUND_ANCHOR_REFRESH=0 disables background drain and
    # foreground memory_recall / prompt do NOT call refresh_pending_anchors.
    monkeypatch.setenv("LM_BACKGROUND_ANCHOR_REFRESH", "0")
    mcp_off = server.create_mcp_server(path, mcp_factory=_FakeMCP)
    try:
        backlog_calls = []
        monkeypatch.setattr(
            MemoryRecallService,
            "refresh_pending_anchors",
            lambda *a, **kw: backlog_calls.append((a, kw)) or 0,
        )
        mcp_off.tools["memory_recall"]("unrelated query with no matching anchors", scope="global")
        mcp_off.prompts["memory://prompt/retrieval_context"](
            task="unrelated query with no matching anchors", scope="global",
        )
        assert backlog_calls == []
        assert _count_foreign(mcp_off.memory_store, current_encoder) > 0
    finally:
        mcp_off.auto_consolidation.close()
        mcp_off.memory_store.close()
    monkeypatch.undo()

    # Now enable background drain and verify:
    # 1) runtime_lock is released during embed_batch (concurrent memory_lookup completes while held)
    # 2) all pending anchors drain to 0 in bounded batches
    # 3) after exhaustion, 0 extra reads/writes happen during idle and after current-encoder writes
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
        "LM_BACKGROUND_ANCHOR_REFRESH": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 4)
    monkeypatch.setattr(server, "_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS", 0.002)

    entered = Event()
    release = Event()
    held_once = False
    orig_embed_batch = LocalEmbeddingModel.embed_batch

    def gated_embed_batch(self, texts):
        nonlocal held_once
        if not held_once:
            held_once = True
            entered.set()
            assert release.wait(10), "background embed_batch was not released"
        return orig_embed_batch(self, texts)

    monkeypatch.setattr(LocalEmbeddingModel, "embed_batch", gated_embed_batch)

    mcp = server.create_mcp_server(path, mcp_factory=_FakeMCP)
    store = mcp.memory_store
    try:
        assert entered.wait(5), "background drain did not start at server boot"
        # runtime_lock MUST be free while background embed_batch is blocked!
        assert not mcp.runtime_lock._is_owned()
        lookup = mcp.tools["memory_lookup"](node_id="n1")
        assert lookup["count"] == 1
        release.set()

        assert mcp.auto_consolidation.wait_anchor_drain_idle(timeout=10)
        assert _count_foreign(store, current_encoder) == 0
        status = mcp.auto_consolidation.anchor_drain_status()
        assert status["running"] is False
        assert status["needed"] is False
        assert status["batches_completed"] >= 2
        assert status["last_outcome"] == "done"

        # After exhaustion: zero idle I/O and zero background scans.
        pending_calls = []
        refresh_calls = []
        orig_list_pending = store.list_pending_query_anchors
        orig_refresh = store.refresh_query_anchor_embeddings

        def counted_pending(*args, **kwargs):
            pending_calls.append(True)
            return orig_list_pending(*args, **kwargs)

        def counted_refresh(*args, **kwargs):
            refresh_calls.append(True)
            return orig_refresh(*args, **kwargs)

        monkeypatch.setattr(store, "list_pending_query_anchors", counted_pending)
        monkeypatch.setattr(store, "refresh_query_anchor_embeddings", counted_refresh)

        time.sleep(0.05)
        mcp.tools["memory_recall"]("historical backlog query 0", scope="global")
        time.sleep(0.05)
        assert pending_calls == []
        assert refresh_calls == []
    finally:
        release.set()
        mcp.auto_consolidation.close()
        store.close()


def test_server_background_drain_wakes_on_late_foreign_anchor_and_shuts_down_cleanly(
    tmp_path, monkeypatch,
):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
        "LM_BACKGROUND_ANCHOR_REFRESH": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 3)
    monkeypatch.setattr(server, "_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS", 0.002)

    path = tmp_path / "late.db"
    mcp = server.create_mcp_server(path)
    store = mcp.memory_store
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    try:
        # Empty DB at boot: worker must not even be started.
        assert mcp.auto_consolidation._thread is None

        # External writer inserts > ANCHOR_MATCH_LIMIT unlabelled anchors after boot.
        with MemoryStore(path) as writer:
            node = writer.create_node(node_id="late-node", level="trace", content="late target")
            for i in range(10):
                aid = f"late-{i:02d}"
                q = f"late migration question {i}"
                writer.insert_query_anchor(
                    anchor_id=aid,
                    scope="global",
                    query=q,
                    fingerprint=recall_fingerprint(q, "global"),
                    embedding=list(model.embed(q)),
                )
                writer.upsert_query_anchor_edge(aid, node.id, weight=0.75)

        assert _count_foreign(store, current_encoder) == 10

        async def call_once():
            async with Client(mcp) as client:
                await client.call_tool("memory_recall", {
                    "query": "late migration question 0",
                    "scope": "global",
                    "depth": 1,
                })

        asyncio.run(call_once())
        assert mcp.auto_consolidation.wait_anchor_drain_idle(timeout=10)
        assert _count_foreign(store, current_encoder) == 0
    finally:
        mcp.auto_consolidation.close()
        store.close()


def test_background_drain_stops_on_stalled_encoder_and_mid_drain_shutdown(tmp_path, monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
        "LM_BACKGROUND_ANCHOR_REFRESH": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 2)
    monkeypatch.setattr(server, "_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS", 0.002)

    path = tmp_path / "stall.db"
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    with MemoryStore(path) as seed_store:
        for i in range(6):
            q = f"stall query {i}"
            seed_store.insert_query_anchor(
                anchor_id=f"s-{i}",
                scope="global",
                query=q,
                fingerprint=recall_fingerprint(q, "global"),
                embedding=[1.0, 0.0],
            )

    # Return mismatched encoder_id so refresh persists 0 rows; worker must stop cleanly, not spin.
    monkeypatch.setattr(
        LocalEmbeddingModel,
        "embed_batch",
        lambda self, texts: [EncodedVector([1.0, 0.0], "wrong:encoder") for _ in texts],
    )
    mcp = server.create_mcp_server(path, mcp_factory=_FakeMCP)
    try:
        assert mcp.auto_consolidation.wait_anchor_drain_idle(timeout=5)
        status = mcp.auto_consolidation.anchor_drain_status()
        assert status["running"] is False
        assert status["needed"] is False
        assert status["last_outcome"] == "stalled"
        assert _count_foreign(mcp.memory_store, current_encoder) == 6
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()

    # Also verify mid-drain shutdown joins cleanly without hanging.
    monkeypatch.undo()
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_BACKGROUND_ANCHOR_REFRESH": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 2)
    monkeypatch.setattr(server, "_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS", 5.0)
    first_batch = Event()
    orig_batch = LocalEmbeddingModel.embed_batch

    def signal_batch(self, texts):
        first_batch.set()
        return orig_batch(self, texts)

    monkeypatch.setattr(LocalEmbeddingModel, "embed_batch", signal_batch)
    mcp2 = server.create_mcp_server(path, mcp_factory=_FakeMCP)
    try:
        assert first_batch.wait(5)
        started = time.perf_counter()
        mcp2.auto_consolidation.close(timeout=5.0)
        elapsed = time.perf_counter() - started
        # Interruptible handoff sleep: close() must not wait 5s!
        assert elapsed < 1.0
    finally:
        mcp2.auto_consolidation.close()
        mcp2.memory_store.close()
