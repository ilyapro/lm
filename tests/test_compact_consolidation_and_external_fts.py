"""Tests for float32 consolidation embeddings, single-chunk reuse, and external-content FTS5."""

from __future__ import annotations

from array import array
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest

from living_memory import maintenance
from living_memory.config import MemoryConfig
from living_memory.consolidation import _trace_embeddings
from living_memory.embeddings import EncodedVector, LocalEmbeddingModel
from living_memory.health_audit import ReadOnlyAuditStore, open_read_only_store
from living_memory.postsession.counterfactual import assert_cohort_absent, assert_database_coherent
from living_memory.retrieval import MemoryRecallService
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore, _content_fingerprint, pack_chunk_embedding


def _pack_f64(values: list[float]) -> bytes:
    buf = array("d", values)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _install_legacy_post_task_fts(db_path: Path) -> None:
    """Replace external-content nodes_fts with the legacy content-storing post-task layout."""

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS nodes_fts_insert;
            DROP TRIGGER IF EXISTS nodes_fts_delete;
            DROP TRIGGER IF EXISTS nodes_fts_update;
            DROP TABLE IF EXISTS nodes_fts_vocab;
            DROP TABLE IF EXISTS nodes_fts;
            CREATE VIRTUAL TABLE nodes_fts USING fts5(
                node_id UNINDEXED,
                content,
                task,
                level UNINDEXED,
                scope UNINDEXED,
                tokenize = 'unicode61'
            );
            INSERT INTO nodes_fts(rowid, node_id, content, task, level, scope)
            SELECT rowid, id, content, task, level, scope FROM nodes;
            CREATE TRIGGER nodes_fts_insert AFTER INSERT ON nodes BEGIN
                INSERT INTO nodes_fts(rowid, node_id, content, task, level, scope)
                VALUES (new.rowid, new.id, new.content, new.task, new.level, new.scope);
            END;
            CREATE TRIGGER nodes_fts_delete AFTER DELETE ON nodes BEGIN
                DELETE FROM nodes_fts WHERE rowid = old.rowid;
            END;
            CREATE TRIGGER nodes_fts_update
            AFTER UPDATE OF content, task, level, scope ON nodes BEGIN
                DELETE FROM nodes_fts WHERE rowid = old.rowid;
                INSERT INTO nodes_fts(rowid, node_id, content, task, level, scope)
                VALUES (new.rowid, new.id, new.content, new.task, new.level, new.scope);
            END;
            CREATE VIRTUAL TABLE nodes_fts_vocab USING fts5vocab('nodes_fts', 'col');
            """
        )


def test_consolidation_embeddings_writes_float32_and_reads_legacy_float64(tmp_path: Path) -> None:
    db_path = tmp_path / "ce.sqlite3"
    with MemoryStore(db_path) as store:
        n_f32 = store.append_trace("fresh float32 vector node\n\nsecond paragraph", {"scope": "project:lm"})
        n_f64 = store.append_trace("legacy float64 vector node\n\nsecond paragraph", {"scope": "project:lm"})
        n_bad = store.append_trace("corrupt blob length node\n\nsecond paragraph", {"scope": "project:lm"})

        vec_f32 = [0.1, -0.25, 0.3333333333, 0.9]
        vec_f64 = [0.2, 0.4, -0.6666666667, 0.8]
        store.put_consolidation_embeddings([(n_f32, vec_f32)], "st:test:4")

        # Written blob must be little-endian float32 (dimensions * 4 bytes).
        row = store.connection.execute(
            "SELECT dimensions, length(embedding) FROM consolidation_embeddings WHERE node_id = ?",
            (n_f32.id,),
        ).fetchone()
        assert (int(row[0]), int(row[1])) == (4, 16)

        # Insert legacy float64 (dimensions * 8 bytes) and corrupt blob directly.
        with store.transaction():
            store.connection.execute(
                """
                INSERT INTO consolidation_embeddings
                    (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                VALUES (?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')
                """,
                (n_f64.id, _content_fingerprint(n_f64.content), "st:test:4", 4, _pack_f64(vec_f64)),
            )
            store.connection.execute(
                """
                INSERT INTO consolidation_embeddings
                    (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                VALUES (?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')
                """,
                (n_bad.id, _content_fingerprint(n_bad.content), "st:test:4", 4, b"short"),
            )

        found = store.get_consolidation_embeddings([n_f32, n_f64, n_bad], "st:test:4")
        assert set(found) == {n_f32.id, n_f64.id}
        assert isinstance(found[n_f32.id], EncodedVector)
        assert isinstance(found[n_f64.id], EncodedVector)
        assert found[n_f32.id].encoder_id == "st:test:4"
        assert found[n_f64.id].encoder_id == "st:test:4"
        assert found[n_f32.id] == pytest.approx(vec_f32, abs=1e-6)
        assert found[n_f64.id] == pytest.approx(vec_f64, abs=1e-12)


def test_single_chunk_reuse_enforces_strict_identity_invariant(tmp_path: Path) -> None:
    db_path = tmp_path / "reuse.sqlite3"
    embedder = LocalEmbeddingModel(backend="hash")
    with MemoryStore(db_path) as store:
        store.set_chunk_embedder(embedder.embed_batch)
        single = store.create_node(
            level="trace",
            content="short single paragraph content",
            embedding=embedder.embed("short single paragraph content"),
            context={"scope": "project:lm"},
        )
        multi = store.create_node(
            level="trace",
            content="paragraph one\n\nparagraph two",
            embedding=embedder.embed("paragraph one\n\nparagraph two"),
            context={"scope": "project:lm"},
        )
        partial = store.create_node(
            level="trace",
            content="partial span node content",
            embedding=embedder.embed("partial span node content"),
            context={"scope": "project:lm"},
        )
        no_span = store.create_node(
            level="trace",
            content="null span node content",
            embedding=embedder.embed("null span node content"),
            context={"scope": "project:lm"},
        )

        chunks = store.list_node_chunks(single.id)
        assert len(chunks) == 1
        encoder = chunks[0].encoder_id
        assert encoder is not None

        # Simulate partial span and NULL span chunks in DB: neither may be reused.
        with store.transaction():
            store.connection.execute(
                "UPDATE node_chunk_embeddings SET char_end = char_end - 1 WHERE node_id = ?",
                (partial.id,),
            )
            store.connection.execute(
                "UPDATE node_chunk_embeddings SET char_start = NULL, char_end = NULL WHERE node_id = ?",
                (no_span.id,),
            )

        reusable = store.get_single_chunk_embeddings([single, multi, partial, no_span], encoder)
        assert list(reusable) == [single.id]
        assert isinstance(reusable[single.id], EncodedVector)
        assert reusable[single.id].encoder_id == encoder
        assert reusable[single.id] == pytest.approx(chunks[0].embedding, abs=1e-7)

        # Wrong encoder or mutated content fingerprint must miss.
        assert store.get_single_chunk_embeddings([single], "st:other:384") == {}
        single_mutated = store.get_node(single.id)
        assert single_mutated is not None
        single_mutated.content = single_mutated.content + " edited"
        assert store.get_single_chunk_embeddings([single_mutated], encoder) == {}


def test_compact_consolidation_embeddings_cli_and_readonly_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "compact.sqlite3"
    embedder = LocalEmbeddingModel(backend="hash")
    with MemoryStore(db_path) as store:
        store.set_chunk_embedder(embedder.embed_batch)
        store.vacuum_store(enable_incremental=True)
        single = store.create_node(
            level="trace",
            content="single chunk trace for compaction",
            embedding=embedder.embed("single chunk trace for compaction"),
            context={"scope": "project:lm"},
        )
        multis = [
            store.create_node(
                level="trace",
                content=f"multi paragraph trace {i}\n\nsecond paragraph {i}",
                embedding=embedder.embed(f"multi paragraph trace {i}\n\nsecond paragraph {i}"),
                context={"scope": "project:lm"},
            )
            for i in range(5)
        ]
        single_chunk = store.list_node_chunks(single.id)[0]
        encoder = str(single_chunk.encoder_id)
        dims = len(single_chunk.embedding)

        # Seed legacy float64 blobs for both single-chunk (redundant) and multi-chunk rows.
        with store.transaction():
            store.connection.execute(
                """
                INSERT INTO consolidation_embeddings
                    (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                VALUES (?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')
                """,
                (
                    single.id,
                    _content_fingerprint(single.content),
                    encoder,
                    dims,
                    _pack_f64(list(single_chunk.embedding)),
                ),
            )
            for idx, node in enumerate(multis):
                vec = [float((idx + j) % 17) / 17.0 for j in range(dims)]
                store.connection.execute(
                    """
                    INSERT INTO consolidation_embeddings
                        (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                    VALUES (?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')
                    """,
                    (
                        node.id,
                        _content_fingerprint(node.content),
                        encoder,
                        dims,
                        _pack_f64(vec),
                    ),
                )

    # Dry-run CLI must be read-only and report exact breakdown.
    rc = maintenance.main(["compact-consolidation-embeddings", str(db_path)])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["mode"] == "dry-run"
    assert dry["applied"] is False
    assert dry["redundant_single_chunk"] == 1
    assert dry["legacy_float64"] == 5
    assert dry["affected_count"] == 6

    # ReadOnlyAuditStore must refuse direct write compaction.
    with open_read_only_store(db_path) as ro:
        assert isinstance(ro, ReadOnlyAuditStore)
        assert ro.has_compactable_consolidation_embeddings() is True
        with pytest.raises(RuntimeError, match="read-only"):
            ro.compact_consolidation_embeddings()

    # Apply in small batches (batch_size=2).
    rc = maintenance.main([
        "compact-consolidation-embeddings", str(db_path), "--apply", "--batch-size", "2",
    ])
    assert rc == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["mode"] == "apply"
    assert applied["applied"] is True
    assert applied["deleted_redundant"] == 1
    assert applied["repacked_float32"] == 5
    assert applied["affected_count"] == 6
    assert applied["batches"] >= 3
    assert applied["vacuum"]["freed_pages"] >= 3

    # Verify DB state: single-chunk row deleted, multi-chunk rows repacked to float32, vectors preserved.
    with MemoryStore(db_path) as store:
        assert store.has_compactable_consolidation_embeddings() is False
        rows = store.connection.execute(
            "SELECT node_id, dimensions, length(embedding) FROM consolidation_embeddings"
        ).fetchall()
        assert len(rows) == 5
        assert {str(r[0]) for r in rows} == {m.id for m in multis}
        assert all(int(r[2]) == int(r[1]) * 4 for r in rows)
        loaded = store.get_consolidation_embeddings(multis, encoder)
        assert set(loaded) == {m.id for m in multis}
        for idx, node in enumerate(multis):
            expected = [float((idx + j) % 17) / 17.0 for j in range(dims)]
            assert loaded[node.id] == pytest.approx(expected, abs=1e-6)

        # Idempotent second pass does zero work.
        assert store.compact_consolidation_embeddings() == {
            "deleted_redundant": 0,
            "repacked_float32": 0,
        }


def test_background_server_drain_compacts_legacy_consolidation_embeddings_and_vacuums(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bg.sqlite3"
    with MemoryStore(db_path) as seed:
        seed.vacuum_store(enable_incremental=True)
        node = seed.append_trace("background compaction\n\nsecond paragraph", {"scope": "project:lm"})
        vec = [float(i % 13) / 13.0 for i in range(384)]
        with seed.transaction():
            seed.connection.execute(
                """
                INSERT INTO consolidation_embeddings
                    (node_id, content_fingerprint, encoder, dimensions, embedding, created_at)
                VALUES (?, ?, 'st:bg:384', 384, ?, '2026-01-01T00:00:00Z')
                """,
                (node.id, _content_fingerprint(node.content), _pack_f64(vec)),
            )

    mcp = create_mcp_server(db_path=db_path)
    try:
        scheduler = mcp.auto_consolidation
        assert scheduler.wait_consolidation_embedding_compaction_idle(timeout=15)
        assert scheduler.wait_incremental_vacuum_idle(timeout=15)
        status = scheduler.consolidation_embedding_compaction_status()
        assert status["batches_completed"] >= 1
        row = mcp.memory_store.connection.execute(
            "SELECT length(embedding) FROM consolidation_embeddings WHERE node_id = ?",
            (node.id,),
        ).fetchone()
        assert int(row[0]) == 384 * 4
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()

    # Reopening an already-compact DB must not schedule compaction work.
    mcp_clean = create_mcp_server(db_path=db_path)
    try:
        assert mcp_clean.memory_store.has_compactable_consolidation_embeddings() is False
        assert mcp_clean.auto_consolidation.consolidation_embedding_compaction_status()["batches_completed"] == 0
    finally:
        mcp_clean.auto_consolidation.close()
        mcp_clean.memory_store.close()


def test_external_content_fts_fresh_db_and_triggers_integrity(tmp_path: Path) -> None:
    db_path = tmp_path / "external.sqlite3"
    with MemoryStore(db_path) as store:
        status = store.nodes_fts_status()
        assert status["mode"] == "external-content"
        assert status["needs_migration"] is False
        assert status["has_content_shadow_table"] is False
        assert status["columns"] == ["content", "task"]

        n1 = store.append_trace("Café deployment alpha check", {"scope": "project:lm", "task": "deploy-alpha"})
        n2 = store.create_node(level="concept", content="Beta telemetry check", context={"scope": "project:lm"})
        assert [n.id for n, _ in store.search_content("cafe")] == [n1.id]
        assert [n.id for n, _ in store.search_content("deploy alpha")] == [n1.id]
        assert store.term_document_frequencies(["cafe", "check", "deploy"]) == {
            "cafe": 1,
            "check": 2,
            "deploy": 0,  # task-only term excluded from content DF
        }
        assert store.fts_document_count() == 2

        # Update content and task (including NULL -> non-NULL -> NULL).
        store.update_node(n2.id, content="Gamma telemetry check", context={"scope": "project:lm", "task": "zanzibar-task"})
        assert store.search_content("beta") == []
        assert [n.id for n, _ in store.search_content("zanzibar")] == [n2.id]
        store.update_node(n2.id, context={"scope": "project:lm", "task": None})
        assert store.search_content("zanzibar") == []

        # Hard delete exercises external-content delete trigger.
        with store.transaction():
            store.connection.execute("DELETE FROM node_chunk_embeddings WHERE node_id = ?", (n1.id,))
            store.connection.execute("DELETE FROM nodes WHERE id = ?", (n1.id,))
        assert store.search_content("cafe") == []
        assert store.fts_document_count() == 1

        # Coherence and integrity-check must pass on external-content FTS5.
        coherence = assert_database_coherent(
            store.connection, stage="external-fts", fts_check_connection=store.connection
        )
        assert coherence["nodes"] == coherence["nodes_fts"] == 1
        assert coherence["fts_integrity_checked"] is True
        assert assert_cohort_absent(store.connection, [n1.id])["nodes_fts"] == 0


def test_legacy_fts_survives_open_and_migrates_with_bit_identical_bm25_and_vocab(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "legacy-fts.sqlite3"
    embedder = LocalEmbeddingModel(backend="hash")
    with MemoryStore(db_path) as store:
        store.set_chunk_embedder(embedder.embed_batch)
        store.vacuum_store(enable_incremental=True)
        for text, task in [
            ("SQLite external content FTS5 migration preserves bm25 scoring exactly.", "fts-migration"),
            ("Café résumé naïve unicode61 folding checks vocabulary frequencies.", "unicode-folding"),
            *[
                (f"Background corpus document {i} discussing sqlite storage compaction and telemetry {i * 7}.", f"corpus-task-{i}")
                for i in range(40)
            ],
        ]:
            store.create_node(
                level="trace",
                content=text,
                embedding=embedder.embed(text),
                context={"scope": "project:lm", "task": task},
            )
    _install_legacy_post_task_fts(db_path)

    # Opening a legacy post-task DB via MemoryStore or open_read_only_store must NOT rebuild.
    with open_read_only_store(db_path) as ro:
        assert ro.nodes_fts_status()["mode"] == "legacy-content"
        assert ro.nodes_fts_status()["has_content_shadow_table"] is True
        with pytest.raises(RuntimeError, match="read-only"):
            ro.migrate_nodes_fts_external_content()

    queries = ["sqlite compaction", "external content fts5", "cafe", "fts-migration", "corpus document"]
    with MemoryStore(db_path) as store:
        assert store.nodes_fts_status()["mode"] == "legacy-content"
        assert store.nodes_fts_status()["has_content_shadow_table"] is True
        before_search = {q: [(n.id, score) for n, score in store.search_content(q, limit=20)] for q in queries}
        before_vocab = store.connection.execute(
            "SELECT term, col, doc, cnt FROM nodes_fts_vocab ORDER BY term, col"
        ).fetchall()
        before_docsize = store.fts_document_count()
        svc = MemoryRecallService(store, embedder=embedder)
        before_recall = {
            q: [(r.node.id, r.bm25_score, r.score) for r in svc.memory_recall(q, scope="project:lm", log_access=False, log_event=False)]
            for q in queries
        }
        assert assert_database_coherent(
            store.connection, stage="legacy-before", fts_check_connection=store.connection
        )["fts_integrity_checked"] is True

    # Dry-run CLI must leave DB untouched.
    assert maintenance.main(["migrate-fts", str(db_path)]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["mode"] == "dry-run"
    assert dry["applied"] is False
    assert dry["status"]["mode"] == "legacy-content"
    assert dry["status"]["needs_migration"] is True

    # Apply migration via CLI.
    assert maintenance.main(["migrate-fts", str(db_path), "--apply"]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["mode"] == "apply"
    assert applied["applied"] is True
    assert applied["migrated"] is True
    assert applied["integrity_checked"] is True
    assert applied["after"]["mode"] == "external-content"
    assert applied["after"]["has_content_shadow_table"] is False

    # Verify bit-identical search, BM25, vocab, docsize, and memory_recall.
    with MemoryStore(db_path) as store:
        after_search = {q: [(n.id, score) for n, score in store.search_content(q, limit=20)] for q in queries}
        after_vocab = store.connection.execute(
            "SELECT term, col, doc, cnt FROM nodes_fts_vocab ORDER BY term, col"
        ).fetchall()
        after_docsize = store.fts_document_count()
        svc = MemoryRecallService(store, embedder=embedder)
        after_recall = {
            q: [(r.node.id, r.bm25_score, r.score) for r in svc.memory_recall(q, scope="project:lm", log_access=False, log_event=False)]
            for q in queries
        }
        assert after_search == before_search
        assert [tuple(r) for r in after_vocab] == [tuple(r) for r in before_vocab]
        assert after_docsize == before_docsize
        assert after_recall == before_recall
        assert assert_database_coherent(
            store.connection, stage="external-after", fts_check_connection=store.connection
        )["fts_integrity_checked"] is True

    # Idempotent second --apply performs no migration.
    assert maintenance.main(["migrate-fts", str(db_path), "--apply"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["migrated"] is False
    assert second["after"]["mode"] == "external-content"


def test_migrate_fts_succeeds_without_incremental_auto_vacuum(tmp_path: Path) -> None:
    db_path = tmp_path / "no-incvac.sqlite3"
    with MemoryStore(db_path) as store:
        store.append_trace("auto_vacuum none test document", {"scope": "project:lm"})
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA auto_vacuum = NONE")
        conn.execute("VACUUM")
    _install_legacy_post_task_fts(db_path)
    with MemoryStore(db_path) as store:
        assert store.storage_vacuum_status()["auto_vacuum"] == 0
        result = store.migrate_nodes_fts_external_content()
        assert result["migrated"] is True
        assert result["integrity_checked"] is True
        assert result["after"]["mode"] == "external-content"
        assert result["vacuum"]["freed_pages"] == 0
