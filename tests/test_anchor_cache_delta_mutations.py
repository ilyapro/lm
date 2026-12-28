"""Committed-delta cache synchronization across ordinary query_anchors mutations."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import sqlite3

import pytest

from living_memory import query_anchors as qa
from living_memory.embeddings import EncodedVector, LocalEmbeddingModel
from living_memory.feedback import apply_explicit_marks
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.irrelevance import QUERY_IRRELEVANCE_SCHEMA_SQL
from living_memory.recall_map import RecallMapBuilder
from living_memory.retrieval import MemoryRecallService
from living_memory.storage import (
    _ANCHOR_DELTA_RING_LIMIT,
    MemoryStore,
    recall_fingerprint,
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


def _assert_full_parity(
    store: MemoryStore,
    warm: MemoryRecallService,
    model: LocalEmbeddingModel,
    queries: list[tuple[str, str | None]],
    *,
    cold_store: MemoryStore | None = None,
) -> None:
    reference_store = cold_store or store
    warm_map_builder = RecallMapBuilder(store)
    cold_map_builder = RecallMapBuilder(reference_store)
    for query, scope in queries:
        cold = MemoryRecallService(reference_store, embedder=model)
        warm_res = warm.memory_recall(
            query, scope=scope, depth=1, max_results=3,
            repair_pending=False, log_access=False, log_event=False,
        )
        cold_res = cold.memory_recall(
            query, scope=scope, depth=1, max_results=3,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert _recall_signature(warm_res) == _recall_signature(cold_res)
        assert _recall_signature(warm.last_residual) == _recall_signature(cold.last_residual)
        if warm.last_residual:
            warm_map = warm_map_builder.build(
                warm.last_residual, relevance=warm.last_query_relevance, scope=scope or "global",
            )
            cold_map = cold_map_builder.build(
                cold.last_residual, relevance=cold.last_query_relevance, scope=scope or "global",
            )
            assert (warm_map.to_dict() if warm_map else None) == (
                cold_map.to_dict() if cold_map else None
            )


def _count_reloads(monkeypatch: pytest.MonkeyPatch, store: MemoryStore) -> dict[str, int]:
    counts = {
        "layout": 0,
        "vectors": 0,
        "foreign_queries": 0,
        "live_scopes": 0,
    }
    orig_layout = store.query_anchor_vector_layout
    orig_vectors = store.iter_query_anchor_vectors
    orig_foreign = store.iter_foreign_anchor_queries
    orig_scopes = store.live_anchor_scopes

    def wrap_layout(*args, **kwargs):
        counts["layout"] += 1
        return orig_layout(*args, **kwargs)

    def wrap_vectors(*args, **kwargs):
        counts["vectors"] += 1
        return orig_vectors(*args, **kwargs)

    def wrap_foreign(*args, **kwargs):
        counts["foreign_queries"] += 1
        return orig_foreign(*args, **kwargs)

    def wrap_scopes(*args, **kwargs):
        counts["live_scopes"] += 1
        return orig_scopes(*args, **kwargs)

    monkeypatch.setattr(store, "query_anchor_vector_layout", wrap_layout)
    monkeypatch.setattr(store, "iter_query_anchor_vectors", wrap_vectors)
    monkeypatch.setattr(store, "iter_foreign_anchor_queries", wrap_foreign)
    monkeypatch.setattr(store, "live_anchor_scopes", wrap_scopes)
    return counts


def _seed_corpus(store: MemoryStore, model: LocalEmbeddingModel, *, include_foreign: bool = True) -> list[str]:
    scopes = ("global", "project:alpha", "project:beta")
    node_ids: list[str] = []
    for i in range(12):
        scope = scopes[i % len(scopes)]
        node = store.create_node(
            node_id=f"node-{i:02d}",
            level="trace",
            content=f"opaque target record {i} in {scope}",
            context={"scope": scope},
        )
        node_ids.append(node.id)
    for i in range(18):
        scope = scopes[i % len(scopes)]
        query = f"seed operation query {i}"
        if include_foreign and i % 3 == 0:
            vec = list(model.embed(query))  # unlabelled
        elif include_foreign and i % 3 == 1:
            vec = EncodedVector(list(model.embed(f"legacy {query}")), "legacy:v1")
        else:
            vec = model.embed(query)  # current encoder
        anchor = store.insert_query_anchor(
            anchor_id=f"seed-{i:02d}",
            scope=scope,
            query=query,
            fingerprint=recall_fingerprint(query, scope),
            embedding=vec,
        )
        store.upsert_query_anchor_edge(anchor.id, node_ids[i % len(node_ids)], weight=0.75)
    MemoryRecallService(store, embedder=model).refresh_pending_chunks(encoder_id=model.encoder_id())
    return node_ids


def test_current_encoder_insert_zero_reloads_and_no_live_anchor_scopes_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all anchors use the current encoder, inserting a new current-encoder anchor
    must sync both _AnchorVectorCache and _AnchorTextCache in O(1) without touching
    live_anchor_scopes() or reloading vectors.
    """
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "fast.db"
    with MemoryStore(path) as store, MemoryStore(path) as cold_store:
        node_ids = _seed_corpus(store, model, include_foreign=False)
        warm = MemoryRecallService(store, embedder=model)

        # Warm broad + scoped recalls; zero foreign anchors => empty_all is cached.
        warm.memory_recall(
            "seed operation query 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert warm._anchor_vectors is not None
        assert warm._anchor_text_cache is not None
        assert warm._anchor_text_cache.empty_all is not None

        counts = _count_reloads(monkeypatch, store)
        foreign_rev_calls = 0
        orig_foreign_rev = store.foreign_anchor_text_revision

        def wrap_foreign_rev(*args, **kwargs):
            nonlocal foreign_rev_calls
            foreign_rev_calls += 1
            return orig_foreign_rev(*args, **kwargs)

        monkeypatch.setattr(store, "foreign_anchor_text_revision", wrap_foreign_rev)

        # Insert a brand-new current-encoder anchor in a brand-new scope + existing scope.
        for idx, scope in enumerate(("project:alpha", "project:gamma")):
            query = f"brand new feedback question {idx}"
            anchor = store.insert_query_anchor(
                anchor_id=f"new-cur-{idx}",
                scope=scope,
                query=query,
                fingerprint=recall_fingerprint(query, scope),
                embedding=model.embed(query),
            )
            store.upsert_query_anchor_edge(anchor.id, node_ids[idx], weight=0.95)

            _assert_full_parity(
                store, warm, model,
                [(query, scope), (query, None), ("seed operation query 0", None)],
                cold_store=cold_store,
            )

        assert counts == {
            "layout": 0,
            "vectors": 0,
            "foreign_queries": 0,
            "live_scopes": 0,
        }
        assert foreign_rev_calls == 0
        assert warm._anchor_text_cache.empty_all is not None


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "python"])
@pytest.mark.parametrize("analyzed", [False, True], ids=["scope-rowid", "rowid"])
def test_heterogeneous_mutation_chain_zero_reloads_and_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, numpy: bool, analyzed: bool,
) -> None:
    """Insert (current, foreign, unlabelled), decay, reinforce (revive & no-op),
    and refresh chained together must stay O(delta) with exact parity against cold service.
    """
    if not numpy:
        monkeypatch.setattr(qa, "_np", None)
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_QUERY_IRRELEVANCE_FACTOR", "0.4")
    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.encoder_id()
    assert current_encoder

    path = tmp_path / "chain.db"
    with MemoryStore(path) as store, MemoryStore(path) as cold_store:
        node_ids = _seed_corpus(store, model, include_foreign=True)
        with store.connection:
            store.connection.execute(QUERY_IRRELEVANCE_SCHEMA_SQL)
            store.connection.execute(
                "INSERT INTO query_irrelevance (anchor_id, node_id, weight, marks, created_at, updated_at) "
                "VALUES ('seed-02', ?, 0.9, 1, '2026-12-10T00:00:00Z', '2026-12-10T00:00:00Z')",
                (node_ids[2],),
            )
        if analyzed:
            store.connection.execute("ANALYZE")

        warm = MemoryRecallService(store, embedder=model)
        # Warm all three caches across all scopes.
        warm.memory_recall(
            "seed operation query 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert warm._anchor_vectors is not None
        assert warm._unlabelled_vectors is not None
        assert warm._anchor_text_cache is not None

        counts = _count_reloads(monkeypatch, store)
        queries = [
            ("seed operation query 0", None),
            ("seed operation query 2", "project:beta"),
            ("chain current query", "project:alpha"),
            ("chain foreign query", "project:beta"),
            ("chain unlabelled query", "global"),
            ("chain revive query", "project:alpha"),
        ]

        # 1. Insert current-encoder anchor
        a_cur = store.insert_query_anchor(
            anchor_id="mut-cur",
            scope="project:alpha",
            query="chain current query",
            fingerprint=recall_fingerprint("chain current query", "project:alpha"),
            embedding=model.embed("chain current query"),
        )
        store.upsert_query_anchor_edge(a_cur.id, node_ids[3], weight=0.9)

        # 2. Insert foreign-encoder anchor
        a_for = store.insert_query_anchor(
            anchor_id="mut-for",
            scope="project:beta",
            query="chain foreign query",
            fingerprint=recall_fingerprint("chain foreign query", "project:beta"),
            embedding=EncodedVector(list(model.embed("old foreign")), "legacy:v2"),
        )
        store.upsert_query_anchor_edge(a_for.id, node_ids[4], weight=0.9)

        # 3. Insert unlabelled anchor (encoder_id=None)
        a_unl = store.insert_query_anchor(
            anchor_id="mut-unl",
            scope="global",
            query="chain unlabelled query",
            fingerprint=recall_fingerprint("chain unlabelled query", "global"),
            embedding=list(model.embed("chain unlabelled query")),
        )
        store.upsert_query_anchor_edge(a_unl.id, node_ids[5], weight=0.9)

        # 4. Reinforce already-live anchor (must be a revision no-op)
        rev_before_noop = store.query_anchor_revision()
        store.reinforce_query_anchor(a_cur.id, usefulness_delta=0.2)
        assert store.query_anchor_revision() == rev_before_noop

        # 5. Decay one live current anchor + one live unlabelled anchor
        store.decay_query_anchor("seed-02", "retired")
        store.decay_query_anchor("seed-00", "retired")
        # Decaying an already-decayed anchor must be a no-op
        rev_before_decay_noop = store.query_anchor_revision()
        store.decay_query_anchor("seed-02", "still retired")
        assert store.query_anchor_revision() == rev_before_decay_noop

        # 6. Insert -> decay -> revive same anchor in one window
        a_rev = store.insert_query_anchor(
            anchor_id="mut-rev",
            scope="project:alpha",
            query="chain revive query",
            fingerprint=recall_fingerprint("chain revive query", "project:alpha"),
            embedding=model.embed("chain revive query"),
        )
        store.upsert_query_anchor_edge(a_rev.id, node_ids[6], weight=0.9)
        store.decay_query_anchor(a_rev.id, "temp")
        store.reinforce_query_anchor(a_rev.id)

        # Verify parity after the entire chained burst — ZERO full reloads!
        _assert_full_parity(store, warm, model, queries, cold_store=cold_store)
        assert counts == {
            "layout": 0,
            "vectors": 0,
            "foreign_queries": 0,
            "live_scopes": 0,
        }

        # 7. Revive a previously decayed anchor and refresh foreign/unlabelled anchors
        store.reinforce_query_anchor("seed-02")
        assert warm.refresh_pending_anchors(encoder_id=current_encoder, limit=4) > 0
        _assert_full_parity(store, warm, model, queries, cold_store=cold_store)
        assert counts == {
            "layout": 0,
            "vectors": 0,
            "foreign_queries": 0,
            "live_scopes": 0,
        }


@contextmanager
def _deny_transaction(store, action, operation):
    def authorize(code, op, *_):
        if (code, op) == (action, operation):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def deny():
        store.connection.set_authorizer(authorize)

    try:
        with pytest.raises(sqlite3.DatabaseError) as error:
            yield deny
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
    finally:
        store.connection.set_authorizer(None)


@pytest.mark.parametrize("failure", ["busy", "savepoint", "nested", "deep"])
def test_failed_open_preserves_committed_cache_updates(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    monkeypatch.setattr("living_memory.storage._ACTIVE_NODE_META_MIN_NODES", 0)
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "cache.db"
    with MemoryStore(path) as store, MemoryStore(path) as peer:
        ids = _seed_corpus(store, model, include_foreign=False)
        warm = MemoryRecallService(store, embedder=model)
        warm.memory_recall(
            "seed operation query 0", depth=1, repair_pending=False, log_access=False, log_event=False,
        )
        meta = store._get_active_node_meta()
        assert meta is not None and warm._anchor_vectors is not None
        counts = _count_reloads(monkeypatch, store)
        before = store.query_anchor_revision()

        def write(query):
            node = store.append_trace(f"target for {query}")
            anchor = store.insert_query_anchor(
                scope="global", query=query, fingerprint=recall_fingerprint(query, "global"),
                embedding=model.embed(query),
            )
            store.upsert_query_anchor_edge(anchor.id, node.id, weight=0.95)
            return node.id

        nested = failure in ("nested", "deep")
        with ExitStack() as stack:
            if nested:
                stack.enter_context(store.transaction(immediate=failure == "deep"))
                first = write("first pending anchor")
                if failure == "deep":
                    stack.enter_context(store.transaction())
            parent = store._pending_deltas
            if failure == "busy":
                store.connection.execute("PRAGMA busy_timeout=0")
                with peer.transaction(immediate=True), pytest.raises(sqlite3.OperationalError) as error:
                    store.create_connection(ids[0], ids[1], "related")
                assert error.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            else:
                with _deny_transaction(store, sqlite3.SQLITE_SAVEPOINT, "BEGIN") as deny:
                    deny()
                    with store.transaction(immediate=nested):
                        pytest.fail("denied savepoint entered")
            assert store.connection.in_transaction == nested
            assert store._pending_deltas is parent
            last = write("last accepted anchor")
            if nested:
                assert peer.query_anchor_revision() == before
                assert store.anchor_deltas_since(before, before + 2) is None
                assert first not in meta.rowid_by_id and last not in meta.rowid_by_id

        assert not store.connection.in_transaction
        assert store._pending_deltas is None
        queries = (["first pending anchor"] if nested else []) + ["last accepted anchor"]
        assert peer.query_anchor_revision() == before + len(queries)
        deltas = store.anchor_deltas_since(before, peer.query_anchor_revision())
        assert deltas and [row.query for d in deltas for row in d.rows] == queries
        assert store._get_active_node_meta() is meta
        assert last in meta.rowid_by_id and meta.by_rowid == peer._get_active_node_meta().by_rowid
        _assert_full_parity(store, warm, model, [(q, None) for q in queries], cold_store=peer)
        assert not any(counts.values())

        peer.append_trace("external change")
        store.append_trace("local change after revision gap")
        assert store._get_active_node_meta() is not meta
        assert store._get_active_node_meta().by_rowid == peer._get_active_node_meta().by_rowid


@pytest.mark.parametrize("end", ["commit", "release", "external_commit", "external_rollback"])
def test_only_confirmed_store_commit_publishes_deltas(tmp_path, monkeypatch, end):
    monkeypatch.setattr("living_memory.storage._ACTIVE_NODE_META_MIN_NODES", 0)
    path = tmp_path / "commit.db"
    with MemoryStore(path) as store, MemoryStore(path) as peer:
        meta = store._get_active_node_meta()
        before = store.query_anchor_revision()
        external = end.startswith("external")
        if external:
            store.connection.execute("BEGIN")

        def write():
            store.append_trace("pending node", node_id="pending")
            store.insert_query_anchor(
                scope="global", query="pending", fingerprint="pending", embedding=[0.1],
            )

        if external:
            with store.transaction(immediate=True):
                write()
        else:
            action = sqlite3.SQLITE_TRANSACTION if end == "commit" else sqlite3.SQLITE_SAVEPOINT
            with _deny_transaction(store, action, end.upper()) as deny:
                with store.transaction(immediate=end == "commit"):
                    write()
                    deny()
        assert store.connection.in_transaction == external
        assert store._pending_deltas is None
        if external:
            assert peer.query_anchor_revision() == before
            if end == "external_commit":
                store.connection.commit()
            else:
                store.connection.rollback()
        assert "pending" not in meta.rowid_by_id
        assert store.anchor_deltas_since(before, before + 1) is None
        assert peer.query_anchor_revision() == before + int(end == "external_commit")
        assert store._get_active_node_meta().by_rowid == peer._get_active_node_meta().by_rowid


def test_transaction_rollback_and_nested_savepoint_rollback_never_leak_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "tx.db"
    with MemoryStore(path) as store, MemoryStore(path) as cold_store:
        node_ids = _seed_corpus(store, model, include_foreign=False)
        warm = MemoryRecallService(store, embedder=model)
        warm.memory_recall(
            "seed operation query 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        counts = _count_reloads(monkeypatch, store)
        rev_before = store.query_anchor_revision()
        ring_len_before = len(store._anchor_delta_ring)

        # Outer store.transaction() rollback must discard staged delta completely.
        with pytest.raises(RuntimeError, match="abort outer"):
            with store.transaction():
                store.insert_query_anchor(
                    anchor_id="rolled-back",
                    scope="global",
                    query="phantom rolled back query",
                    fingerprint=recall_fingerprint("phantom rolled back query", "global"),
                    embedding=model.embed("phantom rolled back query"),
                )
                raise RuntimeError("abort outer")

        assert store.query_anchor_revision() == rev_before
        assert len(store._anchor_delta_ring) == ring_len_before
        assert warm._anchor_vectors.revision == rev_before
        _assert_full_parity(store, warm, model, [("phantom rolled back query", None)], cold_store=cold_store)

        # Nested savepoint rollback inside a committed outer transaction must keep
        # only the committed writes and remain contiguous with zero full reloads.
        with store.transaction():
            a1 = store.insert_query_anchor(
                anchor_id="outer-keep-1",
                scope="project:alpha",
                query="outer kept query one",
                fingerprint=recall_fingerprint("outer kept query one", "project:alpha"),
                embedding=model.embed("outer kept query one"),
            )
            store.upsert_query_anchor_edge(a1.id, node_ids[0], weight=0.9)
            try:
                with store.transaction():
                    store.insert_query_anchor(
                        anchor_id="inner-drop",
                        scope="project:alpha",
                        query="inner dropped query",
                        fingerprint=recall_fingerprint("inner dropped query", "project:alpha"),
                        embedding=model.embed("inner dropped query"),
                    )
                    raise ValueError("abort inner savepoint")
            except ValueError:
                pass
            a2 = store.insert_query_anchor(
                anchor_id="outer-keep-2",
                scope="project:beta",
                query="outer kept query two",
                fingerprint=recall_fingerprint("outer kept query two", "project:beta"),
                embedding=model.embed("outer kept query two"),
            )
            store.upsert_query_anchor_edge(a2.id, node_ids[1], weight=0.9)

        assert store.get_query_anchor("inner-drop") is None
        assert store.query_anchor_revision() == rev_before + 2
        _assert_full_parity(
            store, warm, model,
            [
                ("outer kept query one", "project:alpha"),
                ("inner dropped query", "project:alpha"),
                ("outer kept query two", "project:beta"),
            ],
            cold_store=cold_store,
        )
        assert counts == {
            "layout": 0,
            "vectors": 0,
            "foreign_queries": 0,
            "live_scopes": 0,
        }


def test_external_connection_write_and_ring_overflow_fall_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "fallback.db"

    with MemoryStore(path) as store, MemoryStore(path) as external:
        node_ids = _seed_corpus(store, model, include_foreign=False)
        warm = MemoryRecallService(store, embedder=model)
        warm.memory_recall(
            "seed operation query 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )

        # Case 1: External second-connection write creates a revision gap -> full reload.
        counts = _count_reloads(monkeypatch, store)
        ext_anchor = external.insert_query_anchor(
            anchor_id="ext-1",
            scope="global",
            query="external writer question",
            fingerprint=recall_fingerprint("external writer question", "global"),
            embedding=model.embed("external writer question"),
        )
        external.upsert_query_anchor_edge(ext_anchor.id, node_ids[0], weight=0.95)
        _assert_full_parity(store, warm, model, [("external writer question", None)], cold_store=external)
        assert counts["layout"] >= 1
        assert counts["vectors"] >= 1

        # Case 2: Ring buffer overflow (> _ANCHOR_DELTA_RING_LIMIT commits) -> full reload.
        counts["layout"] = 0
        counts["vectors"] = 0
        for i in range(_ANCHOR_DELTA_RING_LIMIT + 5):
            q = f"overflow query {i}"
            a = store.insert_query_anchor(
                anchor_id=f"ovf-{i:03d}",
                scope="global",
                query=q,
                fingerprint=recall_fingerprint(q, "global"),
                embedding=model.embed(q),
            )
            if i == _ANCHOR_DELTA_RING_LIMIT + 4:
                store.upsert_query_anchor_edge(a.id, node_ids[1], weight=0.95)

        _assert_full_parity(
            store, warm, model,
            [(f"overflow query {_ANCHOR_DELTA_RING_LIMIT + 4}", None)],
            cold_store=external,
        )
        assert counts["layout"] >= 1
        assert counts["vectors"] >= 1

        # After reload, subsequent single insert is back to O(delta) with 0 reloads!
        counts["layout"] = 0
        counts["vectors"] = 0
        a_after = store.insert_query_anchor(
            anchor_id="post-overflow",
            scope="global",
            query="post overflow delta query",
            fingerprint=recall_fingerprint("post overflow delta query", "global"),
            embedding=model.embed("post overflow delta query"),
        )
        store.upsert_query_anchor_edge(a_after.id, node_ids[2], weight=0.95)
        _assert_full_parity(store, warm, model, [("post overflow delta query", None)], cold_store=external)
        assert counts["layout"] == 0
        assert counts["vectors"] == 0


def test_apply_explicit_marks_delta_syncs_warm_recall_without_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real production hot path: memory_recall -> apply_explicit_marks(used/irrelevant) -> memory_recall."""
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_QUERY_IRRELEVANCE_FACTOR", "0.4")
    model = LocalEmbeddingModel(backend="hash")

    path = tmp_path / "feedback.db"
    with MemoryStore(path) as store, MemoryStore(path) as cold_store:
        store.set_chunk_embedder(model.embed_batch)
        _seed_corpus(store, model, include_foreign=False)
        warm = MemoryRecallService(store, embedder=model)

        # First recall logs an event and warms anchor caches.
        results = warm.memory_recall(
            "opaque target record project:alpha",
            scope="project:alpha",
            ambient_context={"transport_session_id": "sess-delta-test"},
            depth=1,
            max_results=3,
            repair_pending=False,
            log_access=True,
            log_event=True,
        )
        assert len(results) >= 2
        event_id = warm.last_recall_event_id
        assert event_id is not None

        counts = _count_reloads(monkeypatch, store)
        rev_before = store.query_anchor_revision()

        marks = apply_explicit_marks(
            store,
            used=[results[0].node_id],
            irrelevant=[results[1].node_id],
            via_tool="memory_recall",
            source_id="call-2",
            transport_session_id="sess-delta-test",
            context={"scope": "project:alpha"},
        )
        assert marks.summary()["accepted"] >= 2
        assert marks.anchor_ids
        assert store.query_anchor_revision() > rev_before

        # Subsequent recall must sync the newly inserted anchor via committed delta, 0 full reloads!
        _assert_full_parity(
            store, warm, model,
            [("opaque target record project:alpha", "project:alpha")],
            cold_store=cold_store,
        )
        assert counts == {
            "layout": 0,
            "vectors": 0,
            "foreign_queries": 0,
            "live_scopes": 0,
        }


def test_unsupported_order_mode_falls_back_to_full_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "ordermode.db"
    with MemoryStore(path) as store, MemoryStore(path) as cold_store:
        node_ids = _seed_corpus(store, model, include_foreign=False)
        warm = MemoryRecallService(store, embedder=model)
        warm.memory_recall(
            "seed operation query 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert warm._anchor_vectors is not None
        for key in list(warm._anchor_vectors.order_modes):
            warm._anchor_vectors.order_modes[key] = None

        counts = _count_reloads(monkeypatch, store)
        a = store.insert_query_anchor(
            anchor_id="unknown-order-anchor",
            scope="global",
            query="unknown order fallback query",
            fingerprint=recall_fingerprint("unknown order fallback query", "global"),
            embedding=model.embed("unknown order fallback query"),
        )
        store.upsert_query_anchor_edge(a.id, node_ids[0], weight=0.95)
        _assert_full_parity(
            store, warm, model,
            [("unknown order fallback query", None)],
            cold_store=cold_store,
        )
        assert counts["layout"] >= 1
        assert counts["vectors"] >= 1


def test_readonly_audit_store_and_legacy_schema_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "ro.db"

    with MemoryStore(path) as store:
        _seed_corpus(store, model, include_foreign=False)

    with ReadOnlyAuditStore.open_path(path) as reader:
        assert reader.anchor_deltas_since(0, 1) is None
        service = MemoryRecallService(reader, embedder=model)
        res = service.memory_recall(
            "seed operation query 0", scope=None, depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert res

    # Legacy schema missing query_anchor_revision must still insert/decay/reinforce cleanly.
    legacy_path = tmp_path / "legacy.db"
    with MemoryStore(legacy_path) as store:
        store.connection.execute("DELETE FROM metadata WHERE key = 'query_anchor_revision'")
        store.connection.commit()
        anchor = store.insert_query_anchor(
            anchor_id="leg-1",
            scope="global",
            query="legacy schema question",
            fingerprint=recall_fingerprint("legacy schema question", "global"),
            embedding=model.embed("legacy schema question"),
        )
        assert store.decay_query_anchor(anchor.id, "old") is not None
        assert store.reinforce_query_anchor(anchor.id) is not None
        assert list(store._anchor_delta_ring) == []


def test_empty_corpus_to_live_transition_via_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    model = LocalEmbeddingModel(backend="hash")
    with MemoryStore(tmp_path / "empty.db") as store:
        node = store.create_node(
            node_id="only-node", level="trace", content="opaque unique payload",
            context={"scope": "global"},
        )
        warm = MemoryRecallService(store, embedder=model)
        # Warm with 0 anchors -> has_anchors=False cached.
        warm.memory_recall(
            "first ever anchor", scope="global", depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert warm._anchor_vectors is not None
        assert warm._anchor_vectors.has_anchors is False

        # Insert first anchor -> delta must flip has_anchors=True so anchor is discovered.
        a = store.insert_query_anchor(
            anchor_id="first-anchor",
            scope="global",
            query="first ever anchor",
            fingerprint=recall_fingerprint("first ever anchor", "global"),
            embedding=model.embed("first ever anchor"),
        )
        store.upsert_query_anchor_edge(a.id, node.id, weight=0.95)
        _assert_full_parity(store, warm, model, [("first ever anchor", "global")])
        assert warm._anchor_vectors.has_anchors is True


@pytest.mark.parametrize("mode", ["scope_id", "scope_rowid", "rowid"])
def test_partial_warmup_delta_preserves_base_matrix_and_deferred_expansion_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """Small delta inserts/decays/revives into a warmed scope must reuse the base matrix
    while other scopes remain pending, and stay equivalent through deferred scope expansion.
    """
    np = pytest.importorskip("numpy")
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    width = 16
    model = LocalEmbeddingModel(backend="hash", dimensions=width)
    enc = model.encoder_id()
    assert enc is not None
    rng = np.random.default_rng(5150)
    tie = np.ones(width, dtype="<f4")
    path = tmp_path / f"partial-{mode}.db"

    with MemoryStore(path) as store, MemoryStore(path) as cold_store:
        node = store.create_node(
            node_id="target-0", level="trace", content="anchor target payload",
            context={"scope": "global"},
        )
        # Seed 1050 global (>= _INCREMENTAL_MIN_ROWS) plus two pending scopes interleaved.
        rows = []
        for k in range(1050):
            prefix = "z" if k % 2 == 0 else "a"
            for sc in ("global", "project:alpha", "project:beta"):
                if sc != "global" and k >= 80:
                    continue
                aid = f"{prefix}-{sc.replace(':', '-')}-{k:04d}"
                vec = tie.tolist() if k < 3 else rng.uniform(-1.0, 1.0, width).astype("<f4").tolist()
                rows.append((aid, sc, f"query {aid}", vec))
        with store.transaction():
            for aid, sc, qtext, vec in rows:
                store.insert_query_anchor(
                    anchor_id=aid, scope=sc, query=qtext,
                    fingerprint=recall_fingerprint(qtext, sc),
                    embedding=EncodedVector(vec, enc),
                )
        store.upsert_query_anchor_edge(rows[0][0], node.id, weight=0.9)

        if mode != "scope_id":
            store.connection.execute("DROP INDEX IF EXISTS idx_query_anchors_scope_active")
            if mode == "scope_rowid":
                store.connection.execute(
                    "CREATE INDEX idx_query_anchors_scope_active "
                    "ON query_anchors(scope) WHERE decayed = 0"
                )
            store.connection.commit()
            store._has_covering_anchor_layout_index = None
            if mode == "rowid":
                store.connection.execute("ANALYZE")
                store.connection.commit()

        warm = MemoryRecallService(store, embedder=model)
        space = (enc, True)
        key = (width, space)
        src = warm._anchor_vector_source(enc)
        assert src is not None
        base_matrix = src.query_anchor_corpus(width, ["global"], space=space).matrix
        assert src.order_modes[key] == mode
        assert src.pending[key] == {"project:alpha", "project:beta"}
        counts = _count_reloads(monkeypatch, store)

        # Single insert into warmed global + batch (global, pending alpha, brand-new scope) + decay/revive.
        store.insert_query_anchor(
            anchor_id="m-ins-single", scope="global", query="single warm insert",
            fingerprint=recall_fingerprint("single warm insert", "global"),
            embedding=EncodedVector(tie.tolist(), enc),
        )
        src = warm._anchor_vector_source(enc)
        assert src.by_width[key].matrix is base_matrix
        assert src.pending[key] == {"project:alpha", "project:beta"}

        with store.transaction():
            store.decay_query_anchor("z-global-0200", "retired")
            store.decay_query_anchor("z-project-alpha-0010", "retired")
            store.insert_query_anchor(
                anchor_id="m-ins-batch-g", scope="global", query="batch warm",
                fingerprint=recall_fingerprint("batch warm", "global"),
                embedding=EncodedVector(rng.uniform(-1.0, 1.0, width).astype("<f4").tolist(), enc),
            )
            store.insert_query_anchor(
                anchor_id="m-ins-batch-p", scope="project:alpha", query="batch pending",
                fingerprint=recall_fingerprint("batch pending", "project:alpha"),
                embedding=EncodedVector(tie.tolist(), enc),
            )
            store.insert_query_anchor(
                anchor_id="m-ins-batch-new", scope="project:new", query="batch new scope",
                fingerprint=recall_fingerprint("batch new scope", "project:new"),
                embedding=EncodedVector(tie.tolist(), enc),
            )
        store.reinforce_query_anchor("z-global-0200")

        src = warm._anchor_vector_source(enc)
        assert src.by_width[key].matrix is base_matrix
        assert src.pending[key] == {"project:alpha", "project:beta"}
        assert "m-ins-batch-p" not in src.by_width[key].ids
        assert counts == {"layout": 0, "vectors": 0, "foreign_queries": 0, "live_scopes": 0}

        # Verify exact ranking parity before and after expanding deferred scopes.
        query_vec = tie.tolist()
        for scopes in (["global"], ["project:new", "global"], ["project:alpha", "global"], None):
            warm_src = warm._anchor_vector_source(enc)
            cold_src = MemoryRecallService(cold_store, embedder=model)._anchor_vector_source(enc)
            assert qa._rank_anchors(
                warm_src, query_vec, scopes, min_similarity=-1.0, limit=25, space=space,
            ) == qa._rank_anchors(
                cold_src, query_vec, scopes, min_similarity=-1.0, limit=25, space=space,
            )

        assert warm._anchor_vector_source(enc).pending[key] == set()
        assert counts["layout"] == 0
        assert counts["vectors"] == 2  # exactly once for project:alpha, once for project:beta
