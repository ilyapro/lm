"""Tests for recall telemetry pruning/compaction, recall_events index consolidation, and decayed connection cleanup."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
import json
import sqlite3
import subprocess
import sys

import pytest

from living_memory import decay, hubs, maintenance, server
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
    outcome_end = _hist_iso(created_at + timedelta(hours=24))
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
            "UPDATE recall_delivery_history SET delivered_at = ?, outcome_end = ? WHERE delivery_event_id = ?",
            (hist_ts, outcome_end, event_id),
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
