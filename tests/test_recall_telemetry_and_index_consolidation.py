"""Tests for recall telemetry pruning/compaction, recall_events index consolidation, and decayed connection cleanup."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from threading import Event
import json
import sqlite3
import subprocess
import sys

import pytest

from living_memory import decay, hubs, maintenance, server, storage
from living_memory.config import MemoryConfig, load_config
from living_memory.health_audit import ReadOnlyAuditStore, open_read_only_store
from living_memory.resources import memory_health
from living_memory.scope import resolve_scope
from living_memory.storage import (
    MemoryStore,
    _RECALL_EVENT_CANONICAL_INDEXES,
    _RETIRED_RECALL_EVENT_INDEXES,
)
from living_memory.validity import read_validity
from test_lookup import FakeMCP


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _hist_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _record_sql(conn: sqlite3.Connection, fn):
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        return fn(), statements
    finally:
        conn.set_trace_callback(None)


def _is_write_sql(sql: str) -> bool:
    head = sql.lstrip().upper()
    return head.startswith(("BEGIN IMMEDIATE", "INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP"))


def _backdate_recall_event(store: MemoryStore, event_id: str, created_at: datetime) -> None:
    ts = _iso(created_at)
    hist_ts = _hist_iso(created_at)
    with store.transaction():
        store.connection.execute(
            "UPDATE recall_events SET created_at = ? WHERE id = ?",
            (ts, event_id),
        )
        store.connection.execute(
            "UPDATE recall_history_events SET occurred_at = ? WHERE recall_event_id = ?",
            (hist_ts, event_id),
        )
        store.connection.execute(
            "UPDATE recall_map_observations SET offered_at = ? WHERE action = 'offer' AND event_id = ?",
            (ts, event_id),
        )


def test_config_loads_recall_telemetry_retention_days(tmp_path: Path) -> None:
    cfg_path = tmp_path / "lm.toml"
    cfg_path.write_text("[storage]\nrecall_telemetry_retention_days = 21.5\n", encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.recall_telemetry_retention_days == 21.5

    bad_path = tmp_path / "bad.toml"
    bad_path.write_text("[storage]\nrecall_telemetry_retention_days = nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        load_config(bad_path)


def test_recall_events_index_consolidation_migration_and_plans(tmp_path: Path) -> None:
    db_path = tmp_path / "indexes.sqlite3"
    with MemoryStore(db_path) as store:
        # Simulate a legacy database carrying retired and old DESC/unfiltered indexes.
        store.connection.executescript(
            """
            ALTER TABLE recall_events ADD COLUMN fingerprint TEXT;
            DROP INDEX idx_recall_events_scope_work_created;
            DROP INDEX idx_recall_events_scope_pattern;
            CREATE INDEX idx_recall_events_scope_pattern_created
                ON recall_events(scope, task_pattern, created_at DESC);
            CREATE INDEX idx_recall_events_fingerprint_created
                ON recall_events(fingerprint, created_at DESC);
            CREATE INDEX idx_recall_events_session_pending_created
                ON recall_events(session_id, feedback_applied, created_at DESC);
            CREATE INDEX idx_recall_events_requested_scope_pending_created
                ON recall_events(requested_scope, feedback_applied, created_at DESC);
            CREATE INDEX idx_recall_pending_transport
                ON recall_events(COALESCE(transport_session_id, ''), created_at DESC)
                WHERE feedback_applied = 0;
            CREATE INDEX idx_recall_pending_session
                ON recall_events(COALESCE(session_id, ''), created_at DESC)
                WHERE feedback_applied = 0;
            DROP INDEX idx_recall_pending_transport_missing;
            CREATE INDEX idx_recall_pending_transport_session
                ON recall_events(transport_session_id, created_at)
                WHERE feedback_applied = 0 AND transport_session_id IS NOT NULL AND transport_session_id != ''
                AND (session_id IS NULL OR session_id = '');
            CREATE INDEX idx_recall_pending_transport_task_session
                ON recall_events(transport_session_id, COALESCE(session_id, ''), created_at)
                WHERE feedback_applied = 0 AND transport_session_id IS NOT NULL AND transport_session_id != ''
                AND (task IS NULL OR task = '');
            DROP INDEX idx_recall_events_session_created;
            CREATE INDEX idx_recall_events_session_created
                ON recall_events(session_id, created_at DESC);
            DROP INDEX idx_recall_events_created;
            """
        )

    # First reopen drops retired indexes and upgrades canonical indexes.
    with MemoryStore(db_path) as reopened:
        indexes = {
            row["name"]: " ".join(str(row["sql"] or "").split())
            for row in reopened.connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'recall_events'"
            ).fetchall()
        }
        for retired in _RETIRED_RECALL_EVENT_INDEXES:
            assert retired not in indexes
        for name, ddl in _RECALL_EVENT_CANONICAL_INDEXES:
            assert indexes[name] == " ".join(ddl.split())

        # Verify idx_recall_events_created serves windowed and recent queries.
        plan_window = " | ".join(
            row[3]
            for row in reopened.connection.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM recall_events WHERE created_at >= '2026-12-01T00:00:00Z'"
            ).fetchall()
        )
        assert "idx_recall_events_created" in plan_window

        plan_recent = " | ".join(
            row[3]
            for row in reopened.connection.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM recall_events ORDER BY created_at DESC, rowid DESC LIMIT 50"
            ).fetchall()
        )
        assert "idx_recall_events_created" in plan_recent
        assert "TEMP B-TREE" not in plan_recent

    # Second reopen is a no-op (no DDL changes).
    with MemoryStore(db_path) as again:
        _, statements = _record_sql(again.connection, again._ensure_recall_event_indexes)
        assert not any(_is_write_sql(sql) for sql in statements)


def test_recall_telemetry_prune_preserves_active_windows_hubs_and_attestations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_HUB_SUPPRESSION_FACTOR", "0.35")
    monkeypatch.setenv("LM_HUB_MIN_QUERIES", "2")

    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=20)
    recent = now - timedelta(days=2)
    db_path = tmp_path / "telemetry.sqlite3"

    with MemoryStore(db_path) as store:
        hub_node = store.append_trace("noisy hub trace", {"scope": "project:lm"})
        normal_node = store.append_trace("useful trace", {"scope": "project:lm"})
        sample_results = [
            {"node_id": normal_node.id, "bm25_score": 0.9, "vector_score": 0.2, "graph_score": 0.0},
            {"node_id": hub_node.id, "bm25_score": 0.5, "vector_score": 0.1, "graph_score": 0.0},
        ]
        sample_map = {"c": [{"l": "topic", "n": 1, "m": normal_node.id, "a": "topic"}]}

        # 1. Old unreferenced pending & closed events -> deleted.
        ev_old_pending = store.record_recall_event(
            query="old pending query",
            scope="project:lm",
            ambient_context={"session_id": "old-sess", "transport_session_id": "old-tr", "task": "old-task"},
            results=sample_results,
            recall_map=sample_map,
        )
        _backdate_recall_event(store, ev_old_pending.id, old)

        ev_old_closed = store.record_recall_event(
            query="old closed query",
            scope="project:lm",
            ambient_context={"transport_session_id": "old-tr-2"},
            results=sample_results,
            recall_map=sample_map,
        )
        store.mark_recall_event_feedback(ev_old_closed.id, normal_node.id)
        with store.transaction():
            store.connection.execute(
                "UPDATE recall_events SET feedback_applied_at = ? WHERE id = ?",
                (_iso(old + timedelta(minutes=5)), ev_old_closed.id),
            )
        _backdate_recall_event(store, ev_old_closed.id, old)

        # 2. Old events referenced by accepted irrelevant marks (hub evidence) -> compacted in place.
        ev_hub_1 = store.record_recall_event(
            query="hub question alpha",
            scope="project:lm",
            ambient_context={"session_id": "hub-s1", "transport_session_id": "hub-tr1"},
            results=sample_results,
            recall_map=sample_map,
        )
        ev_hub_2 = store.record_recall_event(
            query="hub question beta",
            scope="project:lm",
            ambient_context={"session_id": "hub-s2", "transport_session_id": "hub-tr2"},
            results=sample_results,
            recall_map=sample_map,
        )
        _backdate_recall_event(store, ev_hub_1.id, old)
        _backdate_recall_event(store, ev_hub_2.id, old)
        store.record_feedback_marks([
            {
                "recall_event_id": ev_hub_1.id,
                "node_id": hub_node.id,
                "mark": "irrelevant",
                "accepted": True,
                "via_tool": "memory_recall",
                "source_id": "s1",
                "marked_at": _iso(old + timedelta(seconds=10)),
            },
            {
                "recall_event_id": ev_hub_2.id,
                "node_id": hub_node.id,
                "mark": "irrelevant",
                "accepted": True,
                "via_tool": "memory_recall",
                "source_id": "s2",
                "marked_at": _iso(old + timedelta(seconds=20)),
            },
            # Old dropped mark (not max id) -> deleted.
            {
                "recall_event_id": "",
                "node_id": "missing",
                "mark": "irrelevant",
                "accepted": False,
                "reject_reason": "not_delivered",
                "via_tool": "memory_recall",
                "source_id": "s3",
                "marked_at": _iso(old + timedelta(seconds=30)),
            },
        ])

        # 3. Old event referenced by recall_attestations -> strictly preserved untouched.
        ev_attested = store.record_recall_event(
            query="attested old query",
            scope="project:lm",
            results=sample_results,
        )
        _backdate_recall_event(store, ev_attested.id, old)
        store.claim_recall_attestation(
            recall_event_id=ev_attested.id,
            evidence_sha256="abc123",
            evidence_items=1,
            evidence_chars=10,
            min_containment=0.22,
        )

        # 4. Old event whose feedback was applied recently -> strictly preserved untouched.
        ev_recent_close = store.record_recall_event(
            query="old event recently closed",
            scope="project:lm",
            results=sample_results,
        )
        store.mark_recall_event_feedback(ev_recent_close.id, normal_node.id)
        with store.transaction():
            store.connection.execute(
                "UPDATE recall_events SET feedback_applied_at = ? WHERE id = ?",
                (_iso(recent), ev_recent_close.id),
            )
        _backdate_recall_event(store, ev_recent_close.id, old)

        # 5. Recent event within retention window -> strictly preserved untouched.
        ev_recent = store.record_recall_event(
            query="recent active query",
            scope="project:lm",
            ambient_context={"transport_session_id": "recent-tr"},
            results=sample_results,
            recall_map=sample_map,
        )
        _backdate_recall_event(store, ev_recent.id, recent)
        store.record_feedback_marks([
            {
                "recall_event_id": ev_recent.id,
                "node_id": normal_node.id,
                "mark": "used",
                "accepted": True,
                "via_tool": "memory_recall",
                "source_id": "s4",
                "marked_at": _iso(recent + timedelta(seconds=10)),
            },
        ])

        hubs_before = hubs.hub_counts(store.connection, min_queries=2)
        demotions_before = hubs.hub_demotions(store)
        health_window_before = memory_health(store, window_hours=168)["activity"]["recall_in_window"]

        # Read-only dry-run reports work without writing.
        with open_read_only_store(db_path) as ro:
            dry = maintenance.prune_recall_telemetry(ro, max_age_days=14, now=now, apply=False)
            assert dry["mode"] == "dry-run"
            assert dry["applied"] is False
            assert dry["counts"]["recall_events_deleted"] == 2
            assert dry["counts"]["recall_events_compacted"] == 2
            assert dry["counts"]["recall_feedback_marks"] == 1
            with pytest.raises(RuntimeError, match="read-only"):
                ro.prune_recall_telemetry(max_age_days=14, now=now)

        # Apply in small bounded batches.
        applied = maintenance.prune_recall_telemetry(
            store, max_age_days=14, batch_size=2, now=now, apply=True,
        )
        assert applied["applied"] is True
        assert applied["counts"]["recall_events_deleted"] == 2
        assert applied["counts"]["recall_events_compacted"] == 2
        assert applied["counts"]["recall_feedback_marks"] == 1
        assert applied["counts"]["recall_history_events"] >= 4

        # Unreferenced old events are gone.
        assert store.get_recall_event(ev_old_pending.id) is None
        assert store.get_recall_event(ev_old_closed.id) is None

        # Hub-referenced old events are compacted in place while preserving id/query/scope/feedback_applied.
        for hid, expected_query in [(ev_hub_1.id, "hub question alpha"), (ev_hub_2.id, "hub question beta")]:
            row = store.connection.execute("SELECT * FROM recall_events WHERE id = ?", (hid,)).fetchone()
            assert row is not None
            assert row["query"] == expected_query
            assert row["scope"] == "project:lm"
            assert row["results"] == "[]"
            assert row["recall_map"] is None
            assert row["ambient_context"] == "{}"
            assert row["resolved_scopes"] == "[]"
            assert row["session_id"] is None
            assert row["transport_session_id"] is None
            assert row["feedback_applied"] == 0

        # Hub suppression verdicts and demotions are 100% identical!
        assert hubs.hub_counts(store.connection, min_queries=2) == hubs_before
        assert hubs.hub_demotions(store) == demotions_before
        assert hub_node.id in demotions_before

        # Attested, recently-closed, and recent active events are completely untouched.
        assert len(store.get_recall_event(ev_attested.id).results) == 2
        assert len(store.get_recall_event(ev_recent_close.id).results) == 2
        assert len(store.get_recall_event(ev_recent.id).results) == 2
        assert memory_health(store, window_hours=168)["activity"]["recall_in_window"] == health_window_before

        # Idempotent and zero write I/O when clean.
        second, stmts = _record_sql(
            store.connection,
            lambda: store.prune_recall_telemetry(max_age_days=14, now=now),
        )
        assert sum(second.values()) == 0
        assert not any(_is_write_sql(sql) for sql in stmts)

        # Next prune delay is positive (waiting for ev_recent to expire) and not 0 (no spin).
        delay = store.next_recall_telemetry_prune_delay(max_age_days=14, now=now)
        assert delay is not None and delay > 10 * 86400

        # Disabled when max_age_days <= 0.
        assert store.next_recall_telemetry_prune_delay(max_age_days=0, now=now) is None
        disabled, stmts_off = _record_sql(
            store.connection,
            lambda: store.prune_recall_telemetry(max_age_days=0, now=now),
        )
        assert sum(disabled.values()) == 0
        assert not any(_is_write_sql(sql) for sql in stmts_off)


def test_decayed_connections_purge_preserves_supersedes_provenance_and_lookup_validity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "connections.sqlite3"
    with MemoryStore(db_path) as store:
        live_a = store.append_trace("live alpha", {"scope": "project:lm"})
        live_b = store.append_trace("live beta", {"scope": "project:lm"})
        old_v1 = store.append_trace("original v1 fact", {"scope": "project:lm"})
        old_v2 = store.append_trace("correction v2 fact", {"scope": "project:lm"})
        live_v3 = store.append_trace("correction v3 fact", {"scope": "project:lm"})
        dup_old = store.append_trace("duplicate original", {"scope": "project:lm"})
        concept = store.create_node(level="concept", content="derived concept", context={"scope": "project:lm"})

        # Dead non-correction edges (must be deleted once endpoints decay).
        # Include both-decayed and target-only-decayed edges to verify disjoint batching.
        dead_related = store.create_connection(live_a.id, old_v1.id, "related", weight=0.8)
        dead_both = store.create_connection(old_v1.id, old_v2.id, "related", weight=0.6)
        dead_target_only = store.create_connection(live_b.id, old_v2.id, "related", weight=0.65)
        dead_ref = store.create_connection(
            old_v2.id, live_b.id, "related", weight=0.9, metadata={"kind": "content_reference"},
        )
        dead_contra = store.create_connection(
            old_v1.id, live_a.id, "contradicts", weight=0.7, metadata={"kind": "rejected_alternative"},
        )
        dead_caused = store.create_connection(
            old_v2.id, live_a.id, "caused", weight=0.8, metadata={"kind": "failure_resolution"},
        )

        # Edges that MUST be strictly preserved!
        keep_live = store.create_connection(live_a.id, live_b.id, "related", weight=0.9)
        keep_sup_1 = store.create_connection(old_v2.id, old_v1.id, "supersedes")
        keep_sup_2 = store.create_connection(live_v3.id, old_v2.id, "supersedes")
        keep_dup_rel = store.create_connection(
            live_a.id, dup_old.id, "related", metadata={"kind": "duplicate_content"},
        )
        keep_derived = store.create_connection(
            concept.id, old_v1.id, "related", metadata={"kind": "derived_from"},
        )
        keep_malformed = store.create_connection(old_v1.id, live_b.id, "requires", weight=0.5)
        with store.transaction():
            store.connection.execute(
                "UPDATE connections SET metadata = '{bad json' WHERE id = ?",
                (keep_malformed.id,),
            )

        store.soft_delete_node(old_v1.id, "superseded")
        store.soft_delete_node(old_v2.id, "superseded")
        store.soft_delete_node(dup_old.id, "duplicate_content")

        plan = resolve_scope(scope="project:lm")
        validity_before = read_validity(store, [old_v1.id, old_v2.id, live_v3.id], plan)
        assert validity_before[old_v1.id] == {"superseded": True, "superseded_by": [old_v2.id]}
        assert validity_before[old_v2.id] == {"superseded": True, "superseded_by": [live_v3.id]}
        assert validity_before[live_v3.id] == {"superseded": False, "superseded_by": []}

        # Dry-run is read-only and counts exactly the 6 dead non-correction edges.
        with open_read_only_store(db_path) as ro:
            dry = maintenance.prune_decayed_connections(ro, apply=False)
            assert dry == {"mode": "dry-run", "applied": False, "affected_count": 6}
            with pytest.raises(RuntimeError, match="read-only"):
                ro.purge_decayed_connections()

        # Apply in small bounded batches (batch_size=4 crosses source->target boundary).
        applied = maintenance.prune_decayed_connections(store, batch_size=4, apply=True)
        assert applied["applied"] is True
        assert applied["affected_count"] == 6
        assert applied["batches"] == 2

        remaining_ids = {
            str(row[0])
            for row in store.connection.execute("SELECT id FROM connections").fetchall()
        }
        for gone in (dead_related, dead_both, dead_target_only, dead_ref, dead_contra, dead_caused):
            assert gone.id not in remaining_ids
        for kept in (keep_live, keep_sup_1, keep_sup_2, keep_dup_rel, keep_derived, keep_malformed):
            assert kept.id in remaining_ids

        # Validity & decayed supersession chain are 100% preserved.
        assert read_validity(store, [old_v1.id, old_v2.id, live_v3.id], plan) == validity_before

        # Zero write I/O when clean.
        purged, stmts = _record_sql(store.connection, lambda: store.purge_decayed_connections())
        assert purged == 0
        assert not any(_is_write_sql(sql) for sql in stmts)
        assert store.has_decayed_connections() is False


def test_apply_decay_purges_dead_connections_and_keeps_supersedes(tmp_path: Path) -> None:
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    with MemoryStore(tmp_path / "decay.sqlite3") as store:
        old = store.append_trace("superseded original", {"scope": "project:lm"})
        corr = store.append_trace("new correction", {"scope": "project:lm"})
        peer = store.append_trace("neighbor", {"scope": "project:lm"})
        sup = store.create_connection(corr.id, old.id, "supersedes")
        rel = store.create_connection(old.id, peer.id, "related", weight=0.7)

        result = decay.apply_decay(store, scope="project:lm", now=now)
        assert [n.id for n in result.superseded] == [old.id]
        assert store.get_connection(sup.id) is not None
        assert store.get_connection(rel.id) is None


def test_maintenance_cli_dry_run_and_apply_subcommands(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.sqlite3"
    old = datetime.now(UTC) - timedelta(days=30)
    with MemoryStore(db_path) as store:
        a = store.append_trace("trace a", {"scope": "project:lm"})
        b = store.append_trace("trace b", {"scope": "project:lm"})
        store.create_connection(a.id, b.id, "related", weight=0.5)
        store.soft_delete_node(a.id, "expired")
        ev = store.record_recall_event(query="old q", scope="project:lm", results=[{"node_id": b.id}])
        _backdate_recall_event(store, ev.id, old)

    def run_cli(*args: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "living_memory.maintenance", *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    dry_tel = run_cli("prune-recall-telemetry", str(db_path))
    assert dry_tel["mode"] == "dry-run"
    assert dry_tel["counts"]["recall_events_deleted"] == 1

    apply_tel = run_cli("prune-recall-telemetry", str(db_path), "--apply")
    assert apply_tel["mode"] == "apply"
    assert apply_tel["counts"]["recall_events_deleted"] == 1

    dry_conn = run_cli("prune-decayed-connections", str(db_path))
    assert dry_conn["mode"] == "dry-run"
    assert dry_conn["affected_count"] == 1

    apply_conn = run_cli("prune-decayed-connections", str(db_path), "--apply")
    assert apply_conn["mode"] == "apply"
    assert apply_conn["affected_count"] == 1


def test_server_background_drains_expired_telemetry_and_decayed_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_RECALL_TELEMETRY_RETENTION_DAYS", "14")
    monkeypatch.setattr(server, "_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES", 4)
    monkeypatch.setattr(server, "_BACKGROUND_INCREMENTAL_VACUUM_PAGES", 4)

    db_path = tmp_path / "server.sqlite3"
    old = datetime.now(UTC) - timedelta(days=30)
    with MemoryStore(db_path) as store:
        a = store.append_trace("old trace", {"scope": "project:lm"})
        b = store.append_trace("live trace", {"scope": "project:lm"})
        sup = store.create_connection(b.id, a.id, "supersedes")
        rel = store.create_connection(a.id, b.id, "related", weight=0.6)
        store.soft_delete_node(a.id, "superseded")
        ev = store.record_recall_event(query="stale query", scope="project:lm", results=[{"node_id": b.id}])
        _backdate_recall_event(store, ev.id, old)

    mcp = server.create_mcp_server(db_path, mcp_factory=FakeMCP)
    scheduler = mcp.auto_consolidation
    try:
        assert scheduler.wait_decayed_connection_purge_idle(timeout=5.0)
        assert scheduler.wait_recall_telemetry_prune_idle(timeout=5.0)
        assert mcp.memory_store.get_connection(sup.id) is not None
        assert mcp.memory_store.get_connection(rel.id) is None
        assert mcp.memory_store.get_recall_event(ev.id) is None
    finally:
        scheduler.close()
        mcp.memory_store.close()


def test_recall_telemetry_outcome_window_boundary_has_no_spin_loop(tmp_path: Path) -> None:
    """An event in (cutoff - 24h, cutoff) waits until outcome_end expires without spinning."""

    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    boundary_event_time = now - timedelta(days=14, hours=2)  # outcome_end is now - 13d22h
    with MemoryStore(tmp_path / "boundary.sqlite3") as store:
        node = store.append_trace("boundary node", {"scope": "project:lm"})
        ev = store.record_recall_event(
            query="boundary query",
            scope="project:lm",
            results=[
                {"node_id": f"n{i}"} for i in range(4)
            ] + [{"node_id": node.id}],
        )
        _backdate_recall_event(store, ev.id, boundary_event_time)

        # Drain any map observation from the boundary event first, then check steady state.
        store.prune_recall_telemetry(max_age_days=14, now=now)
        second, stmts = _record_sql(
            store.connection,
            lambda: store.prune_recall_telemetry(max_age_days=14, now=now),
        )
        assert sum(second.values()) == 0
        assert not any(_is_write_sql(sql) for sql in stmts)

        delay = store.next_recall_telemetry_prune_delay(max_age_days=14, now=now)
        assert delay is not None and 21 * 3600 < delay <= 22 * 3600 + 60

        # Once outcome_end passes cutoff (23h later), delay becomes 0 and rows delete cleanly.
        later = now + timedelta(hours=23)
        assert store.next_recall_telemetry_prune_delay(max_age_days=14, now=later) == 0.0
        pruned = store.prune_recall_telemetry(max_age_days=14, now=later)
        assert pruned["recall_history_events"] == 1
        assert pruned["recall_events_deleted"] == 1
        assert store.get_recall_event(ev.id) is None


def test_purge_dead_connections_removes_pure_implicit_recall_feedback_only(tmp_path: Path) -> None:
    db_path = tmp_path / "implicit_dead.sqlite3"
    with MemoryStore(db_path) as store:
        a = store.append_trace("live alpha", {"scope": "project:lm"})
        b = store.append_trace("live beta", {"scope": "project:lm"})
        c = store.append_trace("live gamma", {"scope": "project:lm"})
        d = store.append_trace("live delta", {"scope": "project:lm"})
        dec = store.append_trace("decayed node", {"scope": "project:lm"})

        # Pure non-semantic implicit_recall_feedback edges between live nodes -> deleted.
        dead_pure_1 = store.create_connection(
            a.id, b.id, "related", weight=0.4,
            metadata={"basis": "implicit_recall_feedback", "rank": 0, "recall_event_id": "e1", "recall_query": "q"},
        )
        dead_pure_2 = store.create_connection(
            b.id, c.id, "related", weight=0.5,
            metadata={"basis": "implicit_recall_feedback"},
        )
        # JSON unicode escape for implicit_recall_feedback -> also deleted.
        dead_escaped = store.create_connection(c.id, d.id, "related", weight=0.3)
        with store.transaction():
            store.connection.execute(
                r"""UPDATE connections SET metadata = '{"basis":"implicit_recall_feed\u0062ack"}' WHERE id = ?""",
                (dead_escaped.id,),
            )
        # Decayed-endpoint edge to verify disjoint batching across source/target/live-implicit.
        dead_decayed = store.create_connection(dec.id, a.id, "related", weight=0.6)
        store.soft_delete_node(dec.id, "expired")

        # Edges that MUST be strictly preserved!
        keep_content_ref = store.create_connection(
            a.id, c.id, "related", weight=0.9,
            metadata={"basis": "implicit_recall_feedback", "kind": "content_reference", "rule": "R6"},
        )
        keep_derived = store.create_connection(
            a.id, d.id, "related", weight=0.6,
            metadata={"basis": "implicit_recall_feedback", "kind": "derived_from"},
        )
        keep_dup = store.create_connection(
            b.id, d.id, "related", weight=0.9,
            metadata={"basis": "implicit_recall_feedback", "kind": "duplicate_content"},
        )
        keep_other_kind = store.create_connection(
            c.id, a.id, "related", weight=0.5,
            metadata={"basis": "implicit_recall_feedback", "kind": "custom_semantic"},
        )
        keep_with_rule = store.create_connection(
            d.id, a.id, "related", weight=0.7,
            metadata={"basis": "implicit_recall_feedback", "rule": "R4b", "files": ["storage.py"]},
        )
        keep_supersedes = store.create_connection(
            b.id, a.id, "supersedes", weight=1.0,
            metadata={"basis": "implicit_recall_feedback"},
        )
        keep_co_access = store.create_connection(
            d.id, b.id, "related", weight=0.5,
            metadata={"basis": "co_access"},
        )
        keep_malformed = store.create_connection(d.id, c.id, "related", weight=0.5)
        with store.transaction():
            store.connection.execute(
                """UPDATE connections SET metadata = '{"basis":"implicit_recall_feedback"' WHERE id = ?""",
                (keep_malformed.id,),
            )

        assert store.has_decayed_connections() is True
        assert store.count_decayed_connections() == 4

        applied = maintenance.prune_decayed_connections(store, batch_size=2, apply=True)
        assert applied["affected_count"] == 4
        assert applied["batches"] == 2

        remaining = {
            str(r[0]) for r in store.connection.execute("SELECT id FROM connections").fetchall()
        }
        for gone in (dead_pure_1, dead_pure_2, dead_escaped, dead_decayed):
            assert gone.id not in remaining
        for kept in (
            keep_content_ref, keep_derived, keep_dup, keep_other_kind,
            keep_with_rule, keep_supersedes, keep_co_access, keep_malformed,
        ):
            assert kept.id in remaining

        assert store.has_decayed_connections() is False
        assert store.count_decayed_connections() == 0
        purged, stmts = _record_sql(store.connection, lambda: store.purge_decayed_connections())
        assert purged == 0
        assert not any(_is_write_sql(sql) for sql in stmts)


def test_prune_recall_telemetry_cleans_orphan_child_tables_preserving_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_HUB_SUPPRESSION_FACTOR", "0.35")
    monkeypatch.setenv("LM_HUB_MIN_QUERIES", "2")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")

    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    old_1 = now - timedelta(days=30)
    old_2 = now - timedelta(days=25)
    old_3 = now - timedelta(days=20)
    recent = now - timedelta(days=2)
    db_path = tmp_path / "orphan_children.sqlite3"

    from living_memory import irrelevance

    with MemoryStore(db_path) as store:
        live_lifted_used = store.append_trace("lifted by used mark", {"scope": "project:lm"})
        live_lifted_exp = store.append_trace("lifted by explicit credit only", {"scope": "project:lm"})
        live_lifted_g = store.append_trace("lifted by grounded credit only", {"scope": "project:lm"})
        live_hub = store.append_trace("true hub node", {"scope": "project:lm"})
        decayed_node = store.append_trace("decayed irrelevance target", {"scope": "project:lm"})

        # Hub irrelevant marks (2 distinct queries per node).
        ev_h1 = store.record_recall_event(query="q alpha", scope="project:lm")
        ev_h2 = store.record_recall_event(query="q beta", scope="project:lm")
        _backdate_recall_event(store, ev_h1.id, old_1)
        _backdate_recall_event(store, ev_h2.id, old_1)
        for nid in (live_lifted_used.id, live_lifted_exp.id, live_lifted_g.id, live_hub.id):
            store.record_feedback_marks([
                {
                    "recall_event_id": ev_h1.id, "node_id": nid, "mark": "irrelevant",
                    "accepted": True, "via_tool": "memory_recall", "source_id": "s1",
                    "marked_at": _iso(old_1),
                },
                {
                    "recall_event_id": ev_h2.id, "node_id": nid, "mark": "irrelevant",
                    "accepted": True, "via_tool": "memory_recall", "source_id": "s2",
                    "marked_at": _iso(old_1 + timedelta(minutes=1)),
                },
            ])

        # Orphaned used marks for live_lifted_used (3 marks -> keep earliest, delete 2 redundant).
        store.record_feedback_marks([
            {
                "recall_event_id": "gone-ev-1", "node_id": live_lifted_used.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u1",
                "marked_at": _iso(old_1 + timedelta(hours=1)),
            },
            {
                "recall_event_id": "gone-ev-2", "node_id": live_lifted_used.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u2",
                "marked_at": _iso(old_2),
            },
            {
                "recall_event_id": "gone-ev-3", "node_id": live_lifted_used.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u3",
                "marked_at": _iso(old_3),
            },
        ])
        # Recent tail mark so MAX(id) stays above old marks.
        ev_recent = store.record_recall_event(query="recent q", scope="project:lm")
        _backdate_recall_event(store, ev_recent.id, recent)
        store.record_feedback_marks([
            {
                "recall_event_id": ev_recent.id, "node_id": live_lifted_used.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u4",
                "marked_at": _iso(recent),
            },
        ])

        # recall_explicit_credit:
        # - live_lifted_used has an earlier used mark -> orphaned explicit credits all safe to delete.
        # - live_lifted_exp has NO used mark -> older orphan deleted, LATEST orphan MUST be kept!
        # - tail recent row preserves MAX(rowid).
        store.claim_recall_credit("gone-ev-1", live_lifted_used.id, basis="explicit", source_id="m1", credited_at=old_2)
        store.claim_recall_credit("gone-ev-2", live_lifted_used.id, basis="explicit", source_id="m2", credited_at=old_3)
        store.claim_recall_credit("gone-ev-e1", live_lifted_exp.id, basis="explicit", source_id="me1", credited_at=old_2)
        store.claim_recall_credit("gone-ev-e2", live_lifted_exp.id, basis="explicit", source_id="me2", credited_at=old_3)
        store.claim_recall_credit(ev_recent.id, live_lifted_used.id, basis="explicit", source_id="mr", credited_at=recent)

        # recall_credit_ledger:
        # - orphaned lookup rows -> all safe to delete (except MAX(rowid)).
        # - live_lifted_g has NO used mark -> older grounded deleted, LATEST grounded MUST be kept!
        store.claim_recall_credit("gone-ev-l1", live_hub.id, basis="lookup", source_id="lk1", credited_at=old_2)
        store.claim_recall_credit("gone-ev-g1", live_lifted_g.id, basis="grounded", source_id="tg1", credited_at=old_2)
        store.claim_recall_credit("gone-ev-g2", live_lifted_g.id, basis="grounded", source_id="tg2", credited_at=old_3)
        store.claim_recall_credit(ev_recent.id, live_hub.id, basis="lookup", source_id="lkr", credited_at=recent)

        # recall_lookup_events:
        # - earliest row MUST be kept (observability epoch MIN(occurred_at)).
        # - expired row not in map_reads -> deleted.
        # - multi-node batch lookup where one node_id is in recall_map_reads and a sibling
        #   node_id is not -> map_read node kept, sibling node deleted (no column shadowing!).
        # - recent row -> kept.
        lk_epoch = store.record_lookup_event([live_hub.id], occurred_at=old_1)
        lk_expired = store.record_lookup_event([live_hub.id], occurred_at=old_2)
        lk_map_read = store.record_lookup_event([live_hub.id, live_lifted_used.id], occurred_at=old_3)
        lk_recent = store.record_lookup_event([live_hub.id], occurred_at=recent)
        with store.transaction():
            store.connection.execute(
                """
                INSERT INTO recall_map_reads (lookup_id, node_id, event_id, scope, content_fingerprint)
                VALUES (?, ?, ?, 'project:lm', 'fp')
                """,
                (lk_map_read, live_hub.id, ev_recent.id),
            )

        # query_irrelevance:
        # - live anchor + live node + weight > 0 (even very old!) -> MUST be kept!
        # - live anchor + decayed node -> deleted.
        # - decayed anchor + live node -> deleted.
        # - live anchor + live node + weight == 0 + old -> deleted.
        # - live anchor + live node + weight == 0 + recent -> kept.
        live_anchor = store.insert_query_anchor(
            scope="project:lm", fingerprint="fp-live", query="live anchor q",
            embedding=[1.0, 0.0, 0.0],
        )
        decayed_anchor = store.insert_query_anchor(
            scope="project:lm", fingerprint="fp-dec", query="decayed anchor q",
            embedding=[0.0, 1.0, 0.0],
        )
        store.decay_query_anchor(decayed_anchor.id, "expired")
        store.soft_delete_node(decayed_node.id, "expired")

        irrelevance.record_query_irrelevance(store, live_anchor.id, "gone-ev-1", [live_hub.id], now=_iso(old_1))
        irrelevance.record_query_irrelevance(store, live_anchor.id, "gone-ev-1", [decayed_node.id], now=_iso(old_1))
        irrelevance.record_query_irrelevance(store, decayed_anchor.id, "gone-ev-1", [live_hub.id], now=_iso(old_1))
        irrelevance.record_query_irrelevance(store, live_anchor.id, "gone-ev-1", [live_lifted_used.id], now=_iso(old_1))
        irrelevance.cancel_query_irrelevance(store, live_anchor.id, [live_lifted_used.id], now=_iso(old_2))
        irrelevance.record_query_irrelevance(store, live_anchor.id, ev_recent.id, [live_lifted_exp.id], now=_iso(recent))
        irrelevance.cancel_query_irrelevance(store, live_anchor.id, [live_lifted_exp.id], now=_iso(recent))

        # Legacy recall_fingerprints with abort trigger: MUST NEVER be touched!
        store.connection.executescript("""
            CREATE TABLE recall_fingerprints (fingerprint TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
            INSERT INTO recall_fingerprints VALUES ('legacy-fp', '2026-01-01T00:00:00Z');
            CREATE TRIGGER deny_fp_del BEFORE DELETE ON recall_fingerprints
                BEGIN SELECT RAISE(ABORT, 'must not delete recall_fingerprints'); END;
        """)

        hubs_before = hubs.hub_ids(store.connection, min_queries=2)
        demotions_before = hubs.hub_demotions(store)
        assert hubs_before == {live_hub.id: 2}
        assert set(demotions_before) == {live_hub.id}

        # Dry-run summary matches actual apply counts.
        dry = maintenance.prune_recall_telemetry(store, max_age_days=14, now=now, apply=False)
        assert dry["counts"]["recall_feedback_marks"] == 2
        assert dry["counts"]["recall_explicit_credit"] == 3
        assert dry["counts"]["recall_credit_ledger"] == 2
        assert dry["counts"]["recall_lookup_events"] == 2
        assert dry["counts"]["query_irrelevance"] == 3

        applied = maintenance.prune_recall_telemetry(store, max_age_days=14, batch_size=2, now=now, apply=True)
        assert applied["counts"]["recall_feedback_marks"] == 2
        assert applied["counts"]["recall_explicit_credit"] == 3
        assert applied["counts"]["recall_credit_ledger"] == 2
        assert applied["counts"]["recall_lookup_events"] == 2
        assert applied["counts"]["query_irrelevance"] == 3

        # 100% invariant hub suppression verdicts & demotions & lookup observability epoch!
        assert hubs.hub_ids(store.connection, min_queries=2) == hubs_before
        assert hubs.hub_demotions(store) == demotions_before

        # Exact survivors in recall_lookup_events: epoch, map_read(live_hub only), recent.
        kept_lookups = {
            (r[0], r[1]) for r in store.connection.execute("SELECT lookup_event_id, node_id FROM recall_lookup_events")
        }
        assert kept_lookups == {
            (lk_epoch, live_hub.id),
            (lk_map_read, live_hub.id),
            (lk_recent, live_hub.id),
        }

        # Exact survivors in query_irrelevance: old active live pair + recent cancelled pair.
        kept_qi = {
            (r[0], r[1]) for r in store.connection.execute("SELECT anchor_id, node_id FROM query_irrelevance")
        }
        assert kept_qi == {(live_anchor.id, live_hub.id), (live_anchor.id, live_lifted_exp.id)}

        # Legacy recall_fingerprints completely untouched.
        assert store.connection.execute("SELECT COUNT(*) FROM recall_fingerprints").fetchone()[0] == 1

        # Zero spin loop and zero write I/O once clean.
        second, stmts = _record_sql(
            store.connection,
            lambda: store.prune_recall_telemetry(max_age_days=14, now=now),
        )
        assert sum(second.values()) == 0
        assert not any(_is_write_sql(sql) for sql in stmts)
        delay = store.next_recall_telemetry_prune_delay(max_age_days=14, now=now)
        assert delay is not None and delay > 10 * 86400


@pytest.mark.parametrize("variables", [999, 64])
def test_map_observation_batch_respects_sqlite_limit(tmp_path: Path, variables: int) -> None:
    with MemoryStore(tmp_path / "batch.sqlite3") as store:
        conn = store.connection
        with conn:
            conn.executemany(
                "INSERT INTO recall_map_observations(action, event_id) VALUES ('recall', ?)",
                [(str(i),) for i in range(501)],
            )
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, variables)
        prune = partial(store.prune_recall_telemetry, max_age_days=14)
        if variables == 64:
            conn.execute("""
                CREATE TRIGGER fail_late BEFORE DELETE ON recall_map_observations
                WHEN (SELECT COUNT(*) FROM recall_map_observations) = 400
                BEGIN SELECT RAISE(ABORT, 'late failure'); END
            """)
            with pytest.raises(sqlite3.IntegrityError, match="late failure"):
                prune()
            assert not conn.in_transaction
            assert conn.execute("SELECT COUNT(*) FROM recall_map_observations").fetchone()[0] == 501
            conn.execute("DROP TRIGGER fail_late")

        counts, statements = _record_sql(conn, prune)
        assert counts["recall_map_observations"] == 500
        deletes = [q for q in statements if q.lstrip().startswith("DELETE FROM recall_map_observations")]
        if variables == 999:
            assert len(deletes) == 1
        plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + deletes[0])]
        assert sum("USING INTEGER PRIMARY KEY" in line for line in plan) == 1, plan
        assert prune()["recall_map_observations"] == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_map_observation_expiry_in_probe_order(tmp_path: Path, legacy: bool) -> None:
    now = datetime(2026, 12, 29, tzinfo=UTC)
    cutoff = now - timedelta(days=14)
    old = cutoff - timedelta(seconds=1)
    opts = dict(max_age_days=14, now=now)
    with MemoryStore(tmp_path / "expiry.sqlite3") as store:
        conn = store.connection
        with conn:
            if legacy:
                conn.executescript("""
                    DROP INDEX idx_recall_events_id_created;
                    DROP INDEX idx_recall_map_offers_time;
                    DROP TABLE recall_lookup_events;
                """)
            else:
                conn.executemany(
                    "INSERT INTO recall_lookup_events(lookup_event_id, node_id, occurred_at) VALUES (?, ?, ?)",
                    [("edge", "a", _hist_iso(cutoff)), ("mixed", "a", _hist_iso(cutoff)),
                     ("mixed", "b", _hist_iso(cutoff - timedelta(microseconds=1)))],
                )
            conn.executemany(
                "INSERT INTO recall_events(id, query, created_at, feedback_applied_at) VALUES (?, 'q', ?, ?)",
                [(name, _iso(ts), _iso(now)) for name, ts in (("old", old), ("edge", cutoff), ("null", now))],
            )
            conn.executemany(
                "INSERT INTO recall_map_observations(action, event_id, offered_at) VALUES (?, ?, ?)",
                [
                    ("lookup", "gone", None), ("lookup", "mixed", None), ("lookup", "edge", None),
                    ("recall", "old", None), ("recall", "gone", None), ("recall", "edge", None),
                    ("offer", "null", None), ("offer", "edge", _iso(cutoff)), ("offer", "missing", None),
                    ("offer", "old", _iso(old)), ("offer", "gone", _iso(old)), ("other", "gone", _iso(old)),
                ],
            )

        def kept():
            return {(r[0], r[1]) for r in conn.execute("SELECT action, event_id FROM recall_map_observations")}

        summary = store.recall_telemetry_prune_summary(**opts)
        assert summary["counts"]["recall_map_observations"] == (5 if legacy else 7)
        # The old orphan qualifies twice, but owns one position.
        batches = [
            {("offer", "old"), ("offer", "gone")},
            {("offer", "missing")},
            {("recall", "old"), ("recall", "gone")},
        ]
        if not legacy:
            batches.append({("lookup", "gone"), ("lookup", "mixed")})
        for batch in batches:
            before = kept()
            assert store.next_recall_telemetry_prune_delay(**opts) == 0
            assert store.prune_recall_telemetry(limit=len(batch), **opts)["recall_map_observations"] == len(batch)
            assert kept() == before - batch
        counts, statements = _record_sql(conn, lambda: store.prune_recall_telemetry(**opts))
        assert not any(counts.values())
        assert not any(map(_is_write_sql, statements))


def test_map_observations_recheck_only_selected_positions(tmp_path: Path, monkeypatch) -> None:
    now = datetime(2026, 12, 29, tzinfo=UTC)
    path = tmp_path / "race.sqlite3"
    with MemoryStore(path) as store:
        conn = store.connection
        add_event = "INSERT INTO recall_events(id, query, created_at) VALUES (?, 'q', ?)"
        with conn:
            conn.execute(add_event, ("switch", _iso(now)))
            conn.executemany(
                "INSERT INTO recall_map_observations(action, event_id, offered_at) VALUES (?, ?, ?)",
                [
                    ("offer", "switch", _iso(now - timedelta(days=15))),
                    ("offer", "revived", None),
                    ("recall", "revived", None),
                    ("lookup", "found", None),
                ],
            )
        transaction = store.transaction

        def before_write(*, immediate=False):
            if immediate:
                with closing(sqlite3.connect(path)) as writer, writer:
                    writer.execute(add_event, ("revived", _iso(now)))
                    writer.execute("INSERT INTO recall_lookup_events VALUES ('found', 'n', ?, NULL)", (_hist_iso(now),))
                    # The expired offer is now fresh but orphaned.
                    writer.execute("DELETE FROM recall_events WHERE id = 'switch'")
                    writer.execute("UPDATE recall_map_observations SET offered_at = ? WHERE event_id = 'switch'",
                                   (_iso(now),))
                    writer.execute("INSERT INTO recall_map_observations(action, event_id) VALUES ('lookup', 'new')")
            return transaction(immediate=immediate)

        monkeypatch.setattr(store, "transaction", before_write)
        assert store.prune_recall_telemetry(max_age_days=14, now=now)["recall_map_observations"] == 1
        kept = conn.execute("SELECT event_id FROM recall_map_observations ORDER BY position")
        assert [r[0] for r in kept] == ["revived", "revived", "found", "new"]


def test_rejected_mark_expiry_tracks_the_first_unprotected_timestamp(tmp_path: Path) -> None:
    start = datetime(2026, 12, 16, tzinfo=UTC)
    boundary = start + timedelta(days=14)
    with MemoryStore(tmp_path / "marks.sqlite3") as store:
        conn = store.connection
        for node in ("first", "last"):
            store.record_feedback_marks([{
                "node_id": node, "mark": "used", "accepted": False, "marked_at": _iso(start),
            }])

        def check(now, delay, count):
            kw = dict(max_age_days=14, now=now)
            assert store.next_recall_telemetry_prune_delay(**kw) == delay
            assert store.recall_telemetry_prune_summary(**kw)["counts"]["recall_feedback_marks"] == count
            assert store.prune_recall_telemetry(**kw)["recall_feedback_marks"] == count
            assert store.next_recall_telemetry_prune_delay(**kw, check_due=False) == (None if count else delay)

        _, sql = _record_sql(conn, lambda: check(boundary - timedelta(days=1), 86401, 0))
        assert not any(map(_is_write_sql, sql))
        probes = [q for q in sql if "FROM recall_feedback_marks" in q and "accepted = 0" in q]
        assert probes
        for query in probes:
            plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + query)]
            assert any("idx_recall_feedback_marks_rejected_time" in line for line in plan), plan
            assert not any("TEMP B-TREE" in line or "MATERIALIZE" in line for line in plan)
        check(boundary, 1, 0)
        check(boundary + timedelta(seconds=1), 0, 1)
        assert [r[0] for r in conn.execute("SELECT node_id FROM recall_feedback_marks")] == ["last"]
        _, idle = _record_sql(conn, lambda: check(boundary + timedelta(days=1), None, 0))
        assert not any(map(_is_write_sql, idle))


def test_rejected_mark_deadline_competes_with_recall_expiry(tmp_path: Path) -> None:
    now = datetime(2026, 12, 29, tzinfo=UTC)
    with MemoryStore(tmp_path / "earliest.sqlite3") as store:
        store.record_feedback_marks([
            {"node_id": n, "mark": "irrelevant", "marked_at": _hist_iso(now - timedelta(days=12))}
            for n in ("first", "last")
        ])
        event = store.record_recall_event(query="synthetic", scope="global", results=[])
        for age, days in ((13, 1), (10, 2)):
            _backdate_recall_event(store, event.id, now - timedelta(days=age))
            assert store.next_recall_telemetry_prune_delay(max_age_days=14, now=now) == days * 86400
        assert store.prune_recall_telemetry(max_age_days=14, now=now + timedelta(days=2))["recall_feedback_marks"] == 1


def test_rejected_marks_recheck_acceptance_time_and_max_id(tmp_path: Path, monkeypatch) -> None:
    now = datetime(2026, 12, 29, tzinfo=UTC)
    path = tmp_path / "race.sqlite3"
    with MemoryStore(path) as store:
        store.record_feedback_marks([
            {"node_id": n, "mark": "irrelevant", "marked_at": _iso(now - timedelta(days=20))}
            for n in ("expired", "accepted", "fresh", "protected", "tail")
        ])
        transaction = store.transaction

        def before_write(*, immediate=False):
            if immediate:
                with closing(sqlite3.connect(path, isolation_level=None)) as writer:
                    writer.execute("UPDATE recall_feedback_marks SET accepted = 1 WHERE node_id = 'accepted'")
                    writer.execute("UPDATE recall_feedback_marks SET marked_at = ? WHERE node_id = 'fresh'", (_iso(now),))
                    writer.execute("DELETE FROM recall_feedback_marks WHERE node_id = 'tail'")
            return transaction(immediate=immediate)

        monkeypatch.setattr(store, "transaction", before_write)
        assert store.prune_recall_telemetry(max_age_days=14, now=now)["recall_feedback_marks"] == 1
        assert {r[0] for r in store.connection.execute("SELECT node_id FROM recall_feedback_marks")} == {
            "accepted", "fresh", "protected",
        }
        assert store.next_recall_telemetry_prune_delay(max_age_days=14, now=now) == 14 * 86400 + 1


@pytest.mark.parametrize("source", ["startup", "sleeping", "finishing"])
def test_worker_expires_rejections_without_another_request(tmp_path: Path, monkeypatch, source) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_RECALL_TELEMETRY_RETENTION_DAYS", "14")
    start = datetime(2026, 12, 16, tzinfo=UTC)
    elapsed = 0
    monkeypatch.setattr(storage, "_utc_now", lambda: _iso(start + timedelta(seconds=elapsed)))
    monkeypatch.setattr(server, "AutoConsolidationScheduler", partial(
        server.AutoConsolidationScheduler, clock=lambda: elapsed,
    ))
    path = tmp_path / "scheduler.sqlite3"
    if source == "startup":
        with MemoryStore(path) as seed:
            seed.record_feedback_marks([{"mark": "used", "node_id": n} for n in ("first", "last")])

    mcp = server.create_mcp_server(path, mcp_factory=FakeMCP)
    store, scheduler = mcp.memory_store, mcp.auto_consolidation
    task = scheduler._drain_tasks["recall_telemetry"]
    release = Event()
    try:
        if source != "startup":
            if source == "finishing":
                computed = Event()
                step = task.step

                def paused_step():
                    result = step()
                    computed.set()
                    assert release.wait(5)
                    return result

                monkeypatch.setattr(task, "step", paused_step)
            scheduler.request_recall_telemetry_prune()
            if source == "finishing":
                assert computed.wait(5)
            else:
                with scheduler._cond:
                    assert scheduler._cond.wait_for(task.is_idle, timeout=5)
            with pytest.raises(ValueError), store.transaction():
                store.record_feedback_marks([{"mark": "used", "node_id": str(i)} for i in range(2)])
                raise ValueError
            assert task.scheduled_at is None
            for node in ("first", "last"):
                result = mcp.tools["memory_remember"](f"synthetic {node}", used=[node])
                assert result["feedback_marks"]["dropped"] == 1
                if node == "first":
                    assert task.scheduled_at is None
                    elapsed += 86400
            release.set()

        def advance(deadline):
            nonlocal elapsed
            with scheduler._cond:
                assert scheduler._cond.wait_for(task.is_idle, timeout=5)
                assert task.scheduled_at == deadline
                batches = task.batches
                elapsed = deadline
                scheduler._cond.notify_all()
                assert scheduler._cond.wait_for(lambda: task.batches > batches, timeout=5)
                assert task.batches == batches + 1 and task.is_idle()

        advance(14 * 86400 + 1)
        assert task.next_wake_at() is None
        assert [r[0] for r in store.connection.execute("SELECT node_id FROM recall_feedback_marks")] == ["last"]

        if source == "sleeping":
            # An accepted mark exposes the tail but cannot postpone another timer.
            scheduler.schedule_recall_telemetry_prune(3600)
            _, sql = _record_sql(store.connection, lambda: store.record_feedback_marks([
                {"node_id": "accepted", "mark": "used", "accepted": True},
            ]))
            reads = [q for q in sql if q.lstrip().upper().startswith("SELECT")]
            assert len(reads) == 1 and "MIN(marked_at)" in reads[0]
            advance(elapsed + 3600)
            advance(15 * 86400 + 1)
            assert task.next_wake_at() is None
            assert [r[0] for r in store.connection.execute("SELECT node_id FROM recall_feedback_marks")] == ["accepted"]
    finally:
        release.set()
        scheduler.close()
        store.close()


@pytest.mark.parametrize("indexed", [True, False])
def test_orphan_credits_recheck_each_source_before_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool,
) -> None:
    now = datetime(2026, 12, 25, tzinfo=UTC)
    old = now - timedelta(days=30)
    path = tmp_path / "credits.sqlite3"
    with MemoryStore(path) as store:
        conn = store.connection
        if not indexed:
            conn.execute("DROP INDEX idx_recall_feedback_marks_used_node_time")
        store.record_feedback_marks([{
            "node_id": "used", "mark": "used", "accepted": True, "marked_at": _hist_iso(old),
        }])
        for basis in ("explicit", "grounded"):
            for name, node in (("first", "tie"), ("second", "tie"), ("covered", "used")):
                assert store.claim_recall_credit(
                    f"{basis}-{name}", node, basis=basis, source_id=name, credited_at=old,
                )
            if basis == "grounded":
                assert store.claim_recall_credit(
                    "lookup", "tie", basis="lookup", source_id="lookup", credited_at=old + timedelta(days=1),
                )
            # A late insertion with an earlier timestamp still owns the source's MAX(rowid).
            assert store.claim_recall_credit(
                f"{basis}-tail", "tie", basis=basis, source_id="tail", credited_at=old - timedelta(days=1),
            )

        dry = store.recall_telemetry_prune_summary(max_age_days=14, now=now)
        assert dry["counts"]["recall_explicit_credit"] == 2
        assert dry["counts"]["recall_credit_ledger"] == 3
        assert store.next_recall_telemetry_prune_delay(max_age_days=14, now=now) == 0

        transaction = store.transaction

        def delay_use(*, immediate=False):
            if immediate:
                with closing(sqlite3.connect(path, isolation_level=None)) as writer:
                    writer.execute("UPDATE recall_feedback_marks SET marked_at = ?", (_hist_iso(now),))
            return transaction(immediate=immediate)

        monkeypatch.setattr(store, "transaction", delay_use)
        counts = store.prune_recall_telemetry(max_age_days=14, now=now, limit=3)
        assert counts["recall_explicit_credit"] == 1
        assert counts["recall_credit_ledger"] == 2
        for table in ("recall_explicit_credit", "recall_credit_ledger"):
            kept = [row[0] for row in conn.execute(f"SELECT source_id FROM {table} ORDER BY rowid")]
            assert kept == ["second", "covered", "tail"]


def test_auto_vacuum_initialization_incremental_vacuum_and_cli(tmp_path: Path) -> None:
    # 1. Brand-new database initializes with auto_vacuum = INCREMENTAL (2) and WAL.
    fresh_path = tmp_path / "fresh.sqlite3"
    with MemoryStore(fresh_path) as fresh:
        status = fresh.storage_vacuum_status()
        assert status["auto_vacuum"] == 2
        assert status["auto_vacuum_mode"] == "incremental"
        assert str(fresh.connection.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

        # Populate enough rows to allocate multiple pages, then delete to create freelist pages.
        ids = [
            fresh.append_trace(f"payload {i} " + ("x" * 1800), {"scope": "project:lm"}).id
            for i in range(60)
        ]
        with fresh.transaction():
            for nid in ids[:45]:
                fresh.connection.execute("DELETE FROM nodes WHERE id = ?", (nid,))
        before = fresh.storage_vacuum_status()
        assert before["freelist_count"] >= 10
        assert fresh.has_reclaimable_freelist_pages() is True

        # Bounded incremental_vacuum(4) frees 4 pages (not just 1!) per call.
        step = fresh.incremental_vacuum(pages=4)
        assert step["freed_pages"] == 4
        assert step["freelist_after"] == before["freelist_count"] - 4

        # Read-only audit store refuses vacuum mutations.
        with open_read_only_store(fresh_path) as ro:
            dry = maintenance.vacuum_database(ro, apply=False)
            assert dry["mode"] == "dry-run"
            assert dry["reclaimable_pages"] == step["freelist_after"]
            assert dry["needs_full_vacuum_for_incremental"] is False
            with pytest.raises(RuntimeError, match="read-only"):
                ro.incremental_vacuum(pages=4)
            with pytest.raises(RuntimeError, match="read-only"):
                ro.vacuum_store()

        # Drain remaining freelist via maintenance.vacuum_database(..., apply=True).
        drained = maintenance.vacuum_database(fresh, full=False, pages=8, apply=True)
        assert drained["applied"] is True
        assert drained["after"]["freelist_count"] == 0
        assert drained["freed_pages"] == step["freelist_after"]
        assert fresh.has_reclaimable_freelist_pages() is False

        # Clean store performs zero write I/O on incremental_vacuum().
        noop, stmts = _record_sql(fresh.connection, lambda: fresh.incremental_vacuum(pages=8))
        assert noop["freed_pages"] == 0
        assert not any(_is_write_sql(sql) for sql in stmts)

    # 2. Legacy auto_vacuum = 0 database: reopen keeps mode 0; CLI --full --apply migrates & compacts.
    legacy_path = tmp_path / "legacy_av0.sqlite3"
    raw_conn = sqlite3.connect(legacy_path)
    raw_conn.execute("PRAGMA auto_vacuum = NONE")
    raw_conn.execute("CREATE TABLE seed (id INTEGER PRIMARY KEY)")
    raw_conn.commit()
    raw_conn.close()

    with MemoryStore(legacy_path) as legacy:
        assert legacy.storage_vacuum_status()["auto_vacuum"] == 0
        assert legacy.has_reclaimable_freelist_pages() is False
        ids = [
            legacy.append_trace(f"legacy {i} " + ("y" * 1800), {"scope": "project:lm"}).id
            for i in range(40)
        ]
        with legacy.transaction():
            for nid in ids[:30]:
                legacy.connection.execute("DELETE FROM nodes WHERE id = ?", (nid,))
        assert legacy.storage_vacuum_status()["freelist_count"] > 0
        # Incremental vacuum is a safe no-op on auto_vacuum = 0.
        assert legacy.incremental_vacuum(pages=16)["freed_pages"] == 0
        with pytest.raises(ValueError, match="--full --apply"):
            maintenance.vacuum_database(legacy, full=False, apply=True)

    def run_cli(*args: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "living_memory.maintenance", *args],
            capture_output=True, text=True, check=True,
        )
        return json.loads(proc.stdout)

    dry_cli = run_cli("vacuum", str(legacy_path))
    assert dry_cli["mode"] == "dry-run"
    assert dry_cli["needs_full_vacuum_for_incremental"] is True
    assert dry_cli["status"]["auto_vacuum"] == 0

    full_cli = run_cli("vacuum", str(legacy_path), "--full", "--apply")
    assert full_cli["applied"] is True
    assert full_cli["vacuum_mode"] == "full"
    assert full_cli["after"]["auto_vacuum"] == 2
    assert full_cli["after"]["freelist_count"] == 0
    assert full_cli["freed_pages"] > 0


def test_server_background_incremental_vacuum_reclaims_freelist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_RECALL_TELEMETRY_RETENTION_DAYS", "14")
    monkeypatch.setattr(server, "_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES", 4)
    monkeypatch.setattr(server, "_BACKGROUND_INCREMENTAL_VACUUM_PAGES", 4)

    db_path = tmp_path / "server_vac.sqlite3"
    old = datetime.now(UTC) - timedelta(days=30)
    with MemoryStore(db_path) as store:
        assert store.storage_vacuum_status()["auto_vacuum"] == 2
        node = store.append_trace("anchor trace", {"scope": "project:lm"})
        for i in range(40):
            ev = store.record_recall_event(
                query=f"expired query {i} " + ("z" * 1000),
                scope="project:lm",
                results=[{"node_id": node.id, "content": "w" * 500}],
            )
            _backdate_recall_event(store, ev.id, old)

    mcp = server.create_mcp_server(db_path, mcp_factory=FakeMCP)
    scheduler = mcp.auto_consolidation
    try:
        assert scheduler.wait_recall_telemetry_prune_idle(timeout=10.0)
        assert scheduler.wait_incremental_vacuum_idle(timeout=10.0)
        status = mcp.memory_store.storage_vacuum_status()
        assert status["auto_vacuum"] == 2
        assert status["freelist_count"] == 0
        assert scheduler.incremental_vacuum_status()["batches_completed"] >= 1
    finally:
        scheduler.close()
        mcp.memory_store.close()


def test_recall_telemetry_prune_queries_avoid_temp_btree_and_match_fallback_parity(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    old_1 = now - timedelta(days=30)
    old_2 = now - timedelta(days=20)
    recent = now - timedelta(days=1)

    from living_memory import irrelevance

    with MemoryStore(tmp_path / "eqp_parity.sqlite3") as store:
        live = store.append_trace("live trace", {"scope": "project:lm"})
        decayed = store.append_trace("decayed trace", {"scope": "project:lm"})
        store.soft_delete_node(decayed.id, "expired")

        ev_old = store.record_recall_event(query="old q", scope="project:lm", results=[{"node_id": live.id}])
        ev_recent = store.record_recall_event(query="recent q", scope="project:lm", results=[{"node_id": live.id}])
        _backdate_recall_event(store, ev_old.id, old_1)
        _backdate_recall_event(store, ev_recent.id, recent)

        store.record_feedback_marks([
            {
                "recall_event_id": "gone-ev-1", "node_id": live.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u1",
                "marked_at": _iso(old_1),
            },
            {
                "recall_event_id": "gone-ev-2", "node_id": live.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u2",
                "marked_at": _iso(old_2),
            },
            {
                "recall_event_id": ev_recent.id, "node_id": live.id, "mark": "used",
                "accepted": True, "via_tool": "memory_recall", "source_id": "u3",
                "marked_at": _iso(recent),
            },
            {
                "recall_event_id": "", "node_id": live.id, "mark": "used",
                "accepted": False, "reject_reason": "not_delivered", "via_tool": "memory_recall",
                "source_id": "d1", "marked_at": _iso(old_2),
            },
        ])
        store.claim_recall_credit("gone-ev-1", live.id, basis="explicit", source_id="e1", credited_at=old_2)
        store.claim_recall_credit(ev_recent.id, live.id, basis="explicit", source_id="e2", credited_at=recent)
        store.claim_recall_credit("gone-ev-l1", live.id, basis="lookup", source_id="l1", credited_at=old_2)
        store.claim_recall_credit(ev_recent.id, live.id, basis="lookup", source_id="l2", credited_at=recent)

        anchor = store.insert_query_anchor(
            scope="project:lm", fingerprint="fp-1", query="anchor q", embedding=[1.0, 0.0, 0.0],
        )
        irrelevance.record_query_irrelevance(store, anchor.id, "gone-ev-1", [decayed.id], now=_iso(old_1))

        present = store._telemetry_present_tables()
        present_idx = store._telemetry_present_indexes()
        assert {
            "idx_recall_feedback_marks_used_node_time",
            "idx_recall_explicit_credit_node_time",
            "idx_recall_credit_ledger_node_time",
            "idx_recall_events_id_created",
        } <= present_idx

        _, _, cutoff_iso, cutoff_hist, cutoff_hist_event = store._resolve_recall_telemetry_cutoff(14.0, now)
        queries: list[tuple[str, str, tuple]] = [
            (
                "history_events",
                "SELECT recall_event_id FROM recall_history_events WHERE occurred_at < ? LIMIT 10",
                (cutoff_hist_event,),
            ),
            (
                "orphan_used_marks",
                store._redundant_orphan_used_marks_query("id", present_indexes=present_idx, limit_clause=" LIMIT 10"),
                (cutoff_iso,),
            ),
            (
                "dead_qi_zero",
                "SELECT anchor_id, node_id FROM query_irrelevance WHERE weight <= 0.0 AND updated_at < ? LIMIT 10",
                (cutoff_iso,),
            ),
            (
                "dead_qi_endpoints",
                f"SELECT qi.anchor_id, qi.node_id FROM query_irrelevance qi "
                f"WHERE {store._dead_query_irrelevance_endpoint_where(present, 'qi')} LIMIT 10",
                (),
            ),
        ]
        for table, sql in store._safe_orphan_credit_queries(present, present_idx, "r.rid"):
            queries.append((table, f"{sql} LIMIT 10", (cutoff_iso,)))
        for idx, (pred, params) in enumerate(
            store._expired_map_observation_probes(present, present_idx, cutoff_iso, cutoff_hist)
        ):
            queries.append((
                f"map_obs_{idx}",
                f"SELECT o.position FROM recall_map_observations o WHERE {pred} LIMIT 10",
                params,
            ))

        for label, sql, params in queries:
            plan = [row[3] for row in store.connection.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()]
            assert not any("TEMP B-TREE" in line or "MATERIALIZE" in line for line in plan), (
                f"{label} unexpectedly used temp B-tree or materialization: {plan}"
            )

        # Verify 100% parity between indexed path and unmigrated read-only fallback path.
        summary_indexed = store.recall_telemetry_prune_summary(max_age_days=14.0, now=now)
        original_present_indexes = store._telemetry_present_indexes
        store._telemetry_present_indexes = lambda: set()  # type: ignore[method-assign]
        try:
            summary_fallback = store.recall_telemetry_prune_summary(max_age_days=14.0, now=now)
        finally:
            store._telemetry_present_indexes = original_present_indexes  # type: ignore[method-assign]
        assert summary_indexed["counts"] == summary_fallback["counts"]
        assert summary_indexed["total_affected"] > 0


def test_server_telemetry_prune_uses_coarse_idle_floor_immediate_backlog_and_no_double_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert server._BACKGROUND_RECALL_TELEMETRY_PRUNE_MIN_IDLE_SECONDS >= 300.0
    assert server._BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS >= 300.0

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_RECALL_TELEMETRY_RETENTION_DAYS", "14")
    monkeypatch.setattr(server, "_BACKGROUND_RECALL_TELEMETRY_PRUNE_BATCH_LIMIT", 3)
    monkeypatch.setattr(server, "_BACKGROUND_RECALL_TELEMETRY_PRUNE_HANDOFF_SECONDS", 0.002)

    db_path = tmp_path / "coarse_floor.sqlite3"
    now = datetime.now(UTC)
    expired = now - timedelta(days=20)
    almost_due = now - timedelta(days=14) + timedelta(seconds=15)

    with MemoryStore(db_path) as store:
        node = store.append_trace("live trace", {"scope": "project:lm"})
        expired_ids: list[str] = []
        for i in range(5):
            ev = store.record_recall_event(
                query=f"expired backlog {i}", scope="project:lm", results=[{"node_id": node.id}],
            )
            _backdate_recall_event(store, ev.id, expired)
            expired_ids.append(ev.id)
        keep_ev = store.record_recall_event(
            query="almost due event", scope="project:lm", results=[{"node_id": node.id}],
        )
        _backdate_recall_event(store, keep_ev.id, almost_due)

    delay_calls: list[bool] = []
    original_delay = MemoryStore.next_recall_telemetry_prune_delay

    def traced_delay(self, *args, check_due: bool = True, **kwargs):
        delay_calls.append(check_due)
        return original_delay(self, *args, check_due=check_due, **kwargs)

    monkeypatch.setattr(MemoryStore, "next_recall_telemetry_prune_delay", traced_delay)

    mcp = server.create_mcp_server(db_path, mcp_factory=FakeMCP)
    scheduler = mcp.auto_consolidation
    try:
        assert scheduler.wait_recall_telemetry_prune_idle(timeout=5.0)
        # All 5 expired backlog events drained immediately in multiple batches (>=2).
        for eid in expired_ids:
            assert mcp.memory_store.get_recall_event(eid) is None
        assert mcp.memory_store.get_recall_event(keep_ev.id) is not None

        status = scheduler.recall_telemetry_prune_status()
        assert status["batches_completed"] >= 2
        assert status["last_outcome"] == "done"
        assert status["scheduled"] is True

        # Next idle wakeup must respect the coarse idle floor (not 15s / 1s!).
        task = scheduler._drain_tasks["recall_telemetry"]
        assert task.scheduled_at is not None
        remaining_delay = task.scheduled_at - scheduler._clock()
        assert remaining_delay >= server._BACKGROUND_RECALL_TELEMETRY_PRUNE_MIN_IDLE_SECONDS - 5.0

        # When caught up with 0 rows pruned, the background step skips the redundant full due-probe.
        delay_calls.clear()
        assert task.step is not None
        outcome, next_delay = task.step()
        assert outcome == "done"
        assert delay_calls == [False]
        assert next_delay is not None
        assert next_delay >= server._BACKGROUND_RECALL_TELEMETRY_PRUNE_MIN_IDLE_SECONDS
    finally:
        scheduler.close()
        mcp.memory_store.close()
