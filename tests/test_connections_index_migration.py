"""Tests for partial idx_connections_type schema, query plans, and maintenance migration."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from living_memory import decay, edge_backfill, maintenance, replay
from living_memory.health_audit import open_read_only_store
from living_memory.relations import correction_sql, current_relation_sql
from living_memory.storage import MemoryStore


def _install_legacy_full_connections_type_index(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DROP INDEX IF EXISTS idx_connections_type")
        conn.execute(
            "CREATE INDEX idx_connections_type ON connections(type, source_id, target_id)"
        )


def _seed_connections(store: MemoryStore) -> dict[str, str]:
    nodes = [
        store.append_trace(f"trace {i} about storage and graph edges", {"scope": "project:lm"})
        for i in range(6)
    ]
    # Dominant 'related' rows plus non-'related' rows (supersedes, contradicts, caused).
    store.create_connection(nodes[0].id, nodes[1].id, "related", weight=0.9, metadata={"basis": "explicit"})
    store.create_connection(nodes[1].id, nodes[2].id, "related", weight=0.8, metadata={"basis": "explicit"})
    store.create_connection(
        nodes[2].id,
        nodes[3].id,
        "supersedes",
        weight=1.0,
        metadata={"correction": "fixed fact"},
    )
    store.create_connection(
        nodes[3].id,
        nodes[4].id,
        "contradicts",
        weight=0.7,
        metadata={"basis": "explicit"},
    )
    store.create_connection(
        nodes[4].id,
        nodes[5].id,
        "caused",
        weight=0.8,
        metadata={"basis": "explicit"},
    )
    return {f"n{i}": n.id for i, n in enumerate(nodes)}


def test_fresh_store_creates_partial_idx_connections_type(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.sqlite3"
    with MemoryStore(db_path) as store:
        _seed_connections(store)
        status = store.connections_index_status()
        assert status["index_name"] == "idx_connections_type"
        assert status["mode"] == "partial"
        assert status["needs_migration"] is False
        assert status["total_connections"] == 5
        assert status["related_connections"] == 2
        assert status["non_related_connections"] == 3
        assert "WHERE type != 'related'" in (status["index_sql"] or "")

        # Idempotent migration on fresh DB performs zero writes.
        res = store.migrate_connections_type_index()
        assert res["migrated"] is False
        assert res["after"]["mode"] == "partial"


def test_partial_idx_connections_type_used_by_non_related_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "plans.sqlite3"
    with MemoryStore(db_path) as store:
        _seed_connections(store)
        conn = store.connection

        def plan_for(sql: str, params: list[object] | tuple[object, ...] = ()) -> str:
            return " ; ".join(
                str(row["detail"])
                for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
            )

        corr_c = correction_sql("c")
        curr = current_relation_sql()

        # decay._iter_superseded uses partial idx_connections_type.
        decay_plan = plan_for(
            f"""
            SELECT c.id, c.source_id, c.target_id
            FROM connections c
            JOIN nodes source ON source.id = c.source_id
            JOIN nodes target ON target.id = c.target_id
            WHERE c.type != 'related' AND {corr_c} AND target.decayed = 0 AND source.decayed = 0
            """
        )
        assert "idx_connections_type" in decay_plan

        # replay.load_supersedes_pairs uses partial idx_connections_type.
        replay_plan = plan_for(
            f"SELECT source_id, target_id FROM connections WHERE type != 'related' AND {correction_sql()}"
        )
        assert "idx_connections_type" in replay_plan

        # list_connections(relation_type=...) uses partial idx_connections_type for non-related types.
        list_plan = plan_for(
            "SELECT * FROM connections WHERE type = ? AND type != 'related'",
            ["contradicts"],
        )
        assert "idx_connections_type" in list_plan

        # edge_backfill strict count uses partial idx_connections_type.
        strict_plan = plan_for(
            f"SELECT COUNT(*) FROM connections WHERE type IN ('caused','contradicts','supersedes','requires') AND type != 'related' AND {curr}"
        )
        assert "idx_connections_type" in strict_plan

        # Verify actual functional outputs match across migrated partial index.
        assert len(store.list_connections(relation_type="supersedes")) == 1
        assert len(store.list_connections(relation_type="contradicts")) == 1
        assert len(store.list_connections(relation_type="caused")) == 1
        assert len(store.list_connections(relation_type="related")) == 2
        assert len(replay.load_supersedes_pairs(conn)) == 1
        counts = edge_backfill._type_counts(store)
        assert counts["supersedes"] == 1
        assert counts["contradicts"] == 1
        assert counts["caused"] == 1
        assert counts["related"] == 2
        shares = edge_backfill._share_counts(store)
        assert shares["strict_typed"] == 3
        decayed_nodes = decay.soft_delete_superseded(store)
        assert len(decayed_nodes) == 1


def test_legacy_full_index_read_only_audit_and_cli_migration_with_vacuum(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    with MemoryStore(db_path) as store:
        _seed_connections(store)
        # Seed enough related rows so dropping the full index creates reclaimable pages.
        nodes = [
            store.append_trace(f"bulk node {i} content payload", {"scope": "project:bulk"})
            for i in range(40)
        ]
        for i in range(len(nodes)):
            for j in range(i + 1, min(i + 12, len(nodes))):
                store.create_connection(
                    nodes[i].id, nodes[j].id, "related", weight=0.5, metadata={"basis": "explicit"}
                )
        # Enable incremental auto_vacuum so incremental_vacuum reclaims freed index pages.
        store.vacuum_store(enable_incremental=True)

    _install_legacy_full_connections_type_index(db_path)

    # Read-only open preserves legacy full index and blocks writes.
    with open_read_only_store(db_path) as ro:
        assert ro.connections_index_status()["mode"] == "legacy-full"
        assert ro.connections_index_status()["needs_migration"] is True
        assert len(ro.list_connections(relation_type="supersedes")) == 1
        assert len(ro.list_connections(relation_type="contradicts")) == 1
        assert len(replay.load_supersedes_pairs(ro.connection)) == 1
        with pytest.raises(RuntimeError, match="read-only"):
            ro.migrate_connections_type_index()

    # CLI --dry-run (default) performs zero writes and leaves legacy index intact.
    rc = maintenance.main(["migrate-connections-index", str(db_path)])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["command"] == "migrate-connections-index"
    assert dry["mode"] == "dry-run"
    assert dry["applied"] is False
    assert dry["migrated"] is False
    assert dry["status"]["mode"] == "legacy-full"
    assert dry["status"]["needs_migration"] is True

    # Opening MemoryStore normally does NOT silently rewrite legacy idx_connections_type.
    with MemoryStore(db_path) as store:
        assert store.connections_index_status()["mode"] == "legacy-full"

    # CLI --apply converts atomically to partial index and reclaims freelist pages.
    rc = maintenance.main(["migrate-connections-index", "--apply", str(db_path)])
    assert rc == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["command"] == "migrate-connections-index"
    assert applied["mode"] == "apply"
    assert applied["applied"] is True
    assert applied["migrated"] is True
    assert applied["before"]["mode"] == "legacy-full"
    assert applied["after"]["mode"] == "partial"
    assert applied["after"]["needs_migration"] is False
    assert applied["vacuum"]["freed_pages"] >= 1
    assert applied["vacuum"]["status"]["freelist_count"] == 0

    # Second --apply is an idempotent no-op.
    rc = maintenance.main(["migrate-connections-index", "--apply", str(db_path)])
    assert rc == 0
    second = json.loads(capsys.readouterr().out)
    assert second["migrated"] is False
    assert second["after"]["mode"] == "partial"
    assert second["vacuum"]["freed_pages"] == 0
