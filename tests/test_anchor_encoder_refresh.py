"""Persisted query-anchor encoder refresh drains foreign rows without breaking read-only reads."""

from __future__ import annotations

import asyncio
from threading import RLock

from fastmcp import Client
import pytest

from living_memory import retrieval, server
from living_memory.embeddings import EncodedVector, LocalEmbeddingModel
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.irrelevance import QUERY_IRRELEVANCE_SCHEMA_SQL
from living_memory.retrieval import MemoryRecallService
from living_memory.storage import MemoryStore, recall_fingerprint


def _count_foreign_anchors(store: MemoryStore, encoder_id: str) -> int:
    return store.connection.execute(
        "SELECT COUNT(*) FROM query_anchors WHERE decayed = 0 AND encoder_id IS NOT ?",
        (encoder_id,),
    ).fetchone()[0]


def _recall_signature(results):
    return [
        (
            r.node_id,
            pytest.approx(r.score, rel=1e-5, abs=1e-6),
            pytest.approx(r.bm25_score, rel=1e-5, abs=1e-6),
            pytest.approx(r.vector_score, rel=1e-5, abs=1e-6),
            pytest.approx(r.graph_score, rel=1e-5, abs=1e-6),
            r.methods,
            r.path,
        )
        for r in results
    ]


@pytest.mark.parametrize(
    "mode", ["repair-false", "read-only-store", "read-only-borrowed", "old-read-only-schema"],
)
def test_read_only_contracts_never_write_anchors(tmp_path, mode):
    model = LocalEmbeddingModel(backend="hash")
    path = tmp_path / "ro.db"
    with MemoryStore(path) as store:
        target = store.create_node(node_id="n1", level="trace", content="opaque artifact")
        anchor = store.insert_query_anchor(
            anchor_id="a1", scope="global", query="legacy migration question",
            fingerprint=recall_fingerprint("legacy migration question", "global"),
            embedding=[1.0, 0.0],
        )
        foreign = store.insert_query_anchor(
            anchor_id="a2", scope="global", query="foreign encoder question",
            fingerprint=recall_fingerprint("foreign encoder question", "global"),
            embedding=EncodedVector([0.0, 1.0], "old:encoder"),
        )
        store.upsert_query_anchor_edge(anchor.id, target.id, weight=0.8)
        store.upsert_query_anchor_edge(foreign.id, target.id, weight=0.6)
        if mode == "old-read-only-schema":
            store.connection.executescript("""
                DROP TRIGGER unlabelled_anchor_vector_update;
                DELETE FROM metadata WHERE key='unlabelled_anchor_vector_revision';
                DROP TRIGGER anchor_text_insert;
                DROP TRIGGER anchor_text_update;
                DROP TRIGGER anchor_text_delete;
                DELETE FROM metadata WHERE key LIKE 'anchor_text_revision:%';
                DROP TRIGGER query_anchor_corpus_update;
                DROP INDEX idx_query_anchors_scope_active;
                ALTER TABLE query_anchors DROP COLUMN encoder_id;
                CREATE INDEX idx_query_anchors_scope_active ON query_anchors(scope) WHERE decayed = 0;
            """)
        if mode == "read-only-borrowed":
            with ReadOnlyAuditStore.from_store(store) as reader:
                before = list(reader.connection.iterdump())
                service = MemoryRecallService(reader, embedder=model)
                results = service.memory_recall(
                    "legacy migration question", scope="global", depth=1,
                    repair_pending=True, log_access=False, log_event=False,
                )
                assert [r.node_id for r in results] == ["n1"]
                assert list(reader.connection.iterdump()) == before
            return

    opener = MemoryStore if mode == "repair-false" else ReadOnlyAuditStore.open_path
    with opener(path) as reader:
        before = list(reader.connection.iterdump())
        service = MemoryRecallService(reader, embedder=model)
        repair = mode != "repair-false"
        results = service.memory_recall(
            "legacy migration question", scope="global", depth=1,
            repair_pending=repair, log_access=False, log_event=False,
        )
        assert [r.node_id for r in results] == ["n1"]
        assert list(reader.connection.iterdump()) == before


def test_drain_persists_legacy_and_foreign_anchors_preserving_recall_and_stopping_reencoding(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_QUERY_IRRELEVANCE_FACTOR", "0.5")
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 4)

    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.embed("probe").encoder_id
    assert current_encoder is not None
    path = tmp_path / "drain.db"

    with MemoryStore(path) as store:
        store.connection.execute(QUERY_IRRELEVANCE_SCHEMA_SQL)
        good = store.create_node(node_id="good", level="trace", content="opaque target alpha")
        demoted = store.create_node(
            node_id="demoted", level="trace", content="database migration rollback checklist",
        )
        other_scope_node = store.create_node(
            node_id="outside", level="trace", content="opaque target outside",
            context={"scope": "project:other"},
        )
        # Seed legacy (encoder_id IS NULL) and foreign-encoder anchors across scopes.
        # Include an unlabelled anchor linked to a positive target, one linked to
        # query_irrelevance, and > LAZY_ANCHOR_LIMIT filler anchors so draining spans batches.
        seed_queries = [
            ("a-good", "global", "database migration rollback", None, good.id, 0.85, False),
            ("a-irrel", "global", "database migration rollback checklist", "legacy:v1", None, 0.0, True),
            ("a-outside", "project:other", "database migration rollback", None, other_scope_node.id, 0.9, False),
        ]
        for i in range(10):
            seed_queries.append((
                f"a-fill-{i:02d}",
                "global",
                f"historical gardening topic {i}",
                None if i % 2 == 0 else "legacy:v1",
                None,
                0.0,
                False,
            ))

        for aid, scope, text, enc, target_id, weight, mark_irrel in seed_queries:
            vec = list(model.embed("unrelated filler")) if enc is None else EncodedVector(
                list(model.embed("unrelated filler")), enc,
            )
            store.insert_query_anchor(
                anchor_id=aid, scope=scope, query=text,
                fingerprint=recall_fingerprint(text, scope), embedding=vec,
            )
            if target_id is not None:
                store.upsert_query_anchor_edge(aid, target_id, weight=weight)
            if mark_irrel:
                with store.transaction():
                    store.connection.execute(
                        "INSERT INTO query_irrelevance (anchor_id, node_id, weight, marks, created_at, updated_at) "
                        "VALUES (?, ?, 1.0, 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                        (aid, demoted.id),
                    )

        # Match production: chunks are already indexed in current_encoder, while anchors are legacy/foreign.
        MemoryRecallService(store, embedder=model).refresh_pending_chunks(encoder_id=current_encoder)

        # Reference results BEFORE any migration (strictly read-only).
        ref_service = MemoryRecallService(store, embedder=model)
        ref_global = ref_service.memory_recall(
            "database migration rollback", scope="global", depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        ref_irrel = ref_service.memory_recall(
            "database migration rollback checklist", scope="global", depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        assert {r.node_id for r in ref_global} >= {"good"}
        assert "outside" not in {r.node_id for r in ref_global}

        # Verify demotion is genuinely active in the reference baseline.
        monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "audit")
        undemoted = MemoryRecallService(store, embedder=model).memory_recall(
            "database migration rollback checklist", scope="global", depth=1,
            repair_pending=False, log_access=False, log_event=False,
        )
        monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
        ref_demoted_score = next(r.score for r in ref_irrel if r.node_id == "demoted")
        undemoted_score = next(r.score for r in undemoted if r.node_id == "demoted")
        assert ref_demoted_score < undemoted_score

        assert _count_foreign_anchors(store, current_encoder) == 13

        # Now run writable recalls with repair_pending=True until drained.
        batch_calls: list[list[str]] = []
        orig_batch = model.embed_batch

        def tracked_batch(texts):
            batch_calls.append(list(texts))
            return orig_batch(texts)

        monkeypatch.setattr(model, "embed_batch", tracked_batch)
        service = MemoryRecallService(store, embedder=model)

        # Drain across unrestricted recalls so every scope drains to zero.
        saw_unlabelled_cache = False
        for step in range(8):
            service.memory_recall(
                f"drain probe {step}", scope=None, depth=1,
                repair_pending=True, log_access=False, log_event=False,
            )
            if service._unlabelled_vectors is not None:
                saw_unlabelled_cache = True
            if _count_foreign_anchors(store, current_encoder) == 0:
                break

        assert saw_unlabelled_cache
        assert _count_foreign_anchors(store, current_encoder) == 0
        assert len(batch_calls) > 0

        # Warm one steady-state pass to seal emptiness caches, then verify zero scans & zero embed_batch.
        service.memory_recall(
            "steady warmup", scope=None, depth=1,
            repair_pending=True, log_access=False, log_event=False,
        )
        service.memory_recall(
            "steady warmup global", scope="global", depth=1,
            repair_pending=True, log_access=False, log_event=False,
        )
        assert service._unlabelled_vectors is None
        assert service._anchor_text_cache is not None
        assert service._anchor_text_cache.by_scope == {}

        # Insert a fresh current-encoder anchor; foreign caches & O(1) pending plan must stay hot.
        store.insert_query_anchor(
            scope="global", query="fresh current anchor",
            fingerprint=recall_fingerprint("fresh current anchor", "global"),
            embedding=model.embed("fresh current anchor"),
        )

        batch_calls.clear()
        foreign_scans: list[str] = []
        pending_scans: list[tuple[str, str]] = []
        orig_foreign = store.iter_foreign_anchor_queries
        orig_pending = store.list_pending_query_anchors

        def counted_foreign(*args, **kwargs):
            for row in orig_foreign(*args, **kwargs):
                foreign_scans.append(row[0])
                yield row
            else:
                foreign_scans.append("__invoked__")

        def counted_pending(*args, **kwargs):
            pending_scans.append(("__invoked__", ""))
            return orig_pending(*args, **kwargs)

        monkeypatch.setattr(store, "iter_foreign_anchor_queries", counted_foreign)
        monkeypatch.setattr(store, "list_pending_query_anchors", counted_pending)

        migrated_global = service.memory_recall(
            "database migration rollback", scope="global", depth=1,
            repair_pending=True, log_access=False, log_event=False,
        )
        migrated_irrel = service.memory_recall(
            "database migration rollback checklist", scope="global", depth=1,
            repair_pending=True, log_access=False, log_event=False,
        )
        service.memory_recall(
            "another broad query", scope=None, depth=1,
            repair_pending=True, log_access=False, log_event=False,
        )

        assert batch_calls == []
        assert foreign_scans == []
        assert pending_scans == []
        assert service._unlabelled_vectors is None
        assert service._anchor_text_cache.by_scope == {}

        # Full recall parity before vs after migration (ranking, scores, scope isolation, demotions).
        assert _recall_signature(migrated_global) == _recall_signature(ref_global)
        assert _recall_signature(migrated_irrel) == _recall_signature(ref_irrel)

        # Late insertion of a new unlabelled anchor must invalidate the O(1) caches and drain cleanly.
        monkeypatch.undo()
        store.insert_query_anchor(
            anchor_id="a-late", scope="global", query="late unlabelled question",
            fingerprint=recall_fingerprint("late unlabelled question", "global"),
            embedding=[1.0, 0.0],
        )
        assert _count_foreign_anchors(store, current_encoder) == 1
        service.memory_recall(
            "late unlabelled question", scope="global", depth=1,
            repair_pending=True, log_access=False, log_event=False,
        )
        assert _count_foreign_anchors(store, current_encoder) == 0
        assert store.get_query_anchor("a-late").encoder_id == current_encoder


def test_prepare_anchor_history_persists_only_validated_vectors_outside_guard(tmp_path):
    guard = RLock()
    batch_calls: list[list[str]] = []

    class Encoder:
        def embed(self, text):
            return EncodedVector([1.0, 0.0], "first")

        def embed_batch(self, texts):
            assert not guard._is_owned()
            batch_calls.append(list(texts))
            return [
                {
                    "valid": EncodedVector([1.0, 0.0], "first"),
                    "fallback": EncodedVector([1.0, 0.0], "second"),
                    "missing": [1.0, 0.0],
                    "short": EncodedVector([1.0], "first"),
                }[text]
                for text in texts
            ]

    with MemoryStore(tmp_path / "validate.db") as store:
        for text in ("valid", "fallback", "missing", "short"):
            store.insert_query_anchor(
                anchor_id=text, query=text, embedding=[0.0, 1.0],
                fingerprint=text, scope="global",
            )
        service = MemoryRecallService(store, embedder=Encoder())
        prepared = service.prepare_anchor_history(
            service.prepare_query("question"),
            scope=None, ambient_context=None, guard=lambda: guard, repair_pending=True,
        )
        assert len(batch_calls) == 1
        assert store.get_query_anchor("valid").encoder_id == "first"
        assert store.get_query_anchor("valid").embedding == pytest.approx((1.0, 0.0))
        assert "valid" not in (prepared.historical_scores or {})
        for rejected in ("fallback", "missing", "short"):
            row = store.get_query_anchor(rejected)
            assert row.encoder_id is None
            assert row.embedding == pytest.approx((0.0, 1.0))


def test_concurrent_query_edit_and_decay_refuse_stale_anchor_write(tmp_path):
    guard = RLock()
    path = tmp_path / "race.db"

    with MemoryStore(path) as store, MemoryStore(path) as concurrent:
        for aid, text in (("edited", "original query"), ("decayed", "soon decayed"), ("stable", "steady query")):
            store.insert_query_anchor(
                anchor_id=aid, scope="global", query=text,
                fingerprint=aid, embedding=[0.0, 1.0],
            )

        class RacingEncoder:
            def embed(self, text):
                return EncodedVector([1.0, 0.0], "cur")

            def embed_batch(self, texts):
                assert not guard._is_owned()
                assert not store.connection.in_transaction
                with concurrent.transaction():
                    concurrent.connection.execute(
                        "UPDATE query_anchors SET query = 'concurrently edited' WHERE id = 'edited'"
                    )
                    concurrent.decay_query_anchor("decayed", "retired during encode")
                return [EncodedVector([1.0, 0.0], "cur") for _ in texts]

        service = MemoryRecallService(store, embedder=RacingEncoder())
        updated = service.refresh_pending_anchors(
            query=service.prepare_query("probe"), scope="global", guard=lambda: guard,
        )
        assert updated == 1

        edited = store.get_query_anchor("edited")
        assert edited.query == "concurrently edited"
        assert edited.encoder_id is None
        assert edited.embedding == pytest.approx((0.0, 1.0))

        decayed = store.get_query_anchor("decayed")
        assert decayed.decayed is True
        assert decayed.encoder_id is None
        assert decayed.embedding == pytest.approx((0.0, 1.0))

        stable = store.get_query_anchor("stable")
        assert stable.encoder_id == "cur"
        assert stable.embedding == pytest.approx((1.0, 0.0))


def test_mcp_server_recall_drains_legacy_anchors_outside_runtime_lock(tmp_path, monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(retrieval, "LAZY_ANCHOR_LIMIT", 3)

    mcp = server.create_mcp_server(tmp_path / "mcp.db")
    store = mcp.memory_store
    try:
        model = LocalEmbeddingModel(backend="hash")
        current_encoder = model.embed("probe").encoder_id
        node = store.create_node(level="trace", content="opaque artifact", context={"scope": "global"})
        for i in range(5):
            aid = f"legacy-{i}"
            store.insert_query_anchor(
                anchor_id=aid, scope="global", query=f"legacy question {i}",
                fingerprint=aid, embedding=[1.0, 0.0],
            )
            store.upsert_query_anchor_edge(aid, node.id, weight=0.7)

        assert _count_foreign_anchors(store, current_encoder) == 5

        async def run():
            async with Client(mcp) as client:
                for i in range(3):
                    await client.call_tool("memory_recall", {
                        "query": f"legacy question {i}", "scope": "global", "depth": 1,
                    })

        asyncio.run(run())
        assert _count_foreign_anchors(store, current_encoder) == 0
    finally:
        mcp.auto_consolidation.close()
        store.close()


def test_prompt_builder_respects_repair_pending_for_legacy_anchors(tmp_path):
    from living_memory import prompts

    model = LocalEmbeddingModel(backend="hash")
    current_encoder = model.embed("probe").encoder_id
    with MemoryStore(tmp_path / "prompt.db") as store:
        node = store.create_node(
            level="concept", content="Prompt anchor target", context={"scope": "global"},
            embedding=model.embed("Prompt anchor target"),
        )
        anchor = store.insert_query_anchor(
            anchor_id="p1", scope="global", query="prompt legacy question",
            fingerprint=recall_fingerprint("prompt legacy question", "global"),
            embedding=[1.0, 0.0],
        )
        store.upsert_query_anchor_edge(anchor.id, node.id, weight=0.9)
        service = MemoryRecallService(store, embedder=model)

        before = list(store.connection.iterdump())
        prompts.retrieval_context_prompt(
            store, task="prompt legacy question", scope="global",
            repair_pending=False, recall_service=service,
        )
        assert list(store.connection.iterdump()) == before

        prompts.retrieval_context_prompt(
            store, task="prompt legacy question", scope="global",
            repair_pending=True, recall_service=service,
        )
        assert _count_foreign_anchors(store, current_encoder) == 0
        assert store.get_query_anchor("p1").encoder_id == current_encoder
