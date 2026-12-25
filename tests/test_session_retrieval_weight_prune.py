"""Lifecycle retention and bounded background pruning for ``session:*`` retrieval weights."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from living_memory import maintenance, server
from living_memory.auto_consolidation import AutoConsolidationScheduler
from living_memory.config import MemoryConfig, load_config
from living_memory.health_audit import ReadOnlyAuditStore, open_read_only_store
from living_memory.resources import memory_health, memory_stats
from living_memory.storage import MemoryStore
from storage_schema_compat import assert_schema_upgrade, prepare_pre_ledger_schema, schema_objects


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

        return decorate


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _insert_weight(
    store: MemoryStore,
    scope: str,
    updated_at: datetime | str,
    *,
    bm25: float = 0.99,
    vector: float = 0.01,
    graph: float = 0.0,
) -> None:
    ts = updated_at if isinstance(updated_at, str) else _iso(updated_at)
    with store.transaction():
        store.connection.execute(
            """
            INSERT INTO retrieval_weights (scope, bm25, vector, graph, learning_rate, updated_at)
            VALUES (?, ?, ?, ?, 0.05, ?)
            ON CONFLICT(scope) DO UPDATE SET
                bm25 = excluded.bm25,
                vector = excluded.vector,
                graph = excluded.graph,
                updated_at = excluded.updated_at
            """,
            (scope, bm25, vector, graph, ts),
        )


def _all_weight_scopes(store: MemoryStore) -> set[str]:
    return {
        str(row[0])
        for row in store.connection.execute("SELECT scope FROM retrieval_weights").fetchall()
    }


def _record_sql(conn: sqlite3.Connection, fn):
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        return fn(), statements
    finally:
        conn.set_trace_callback(None)


def _is_write_sql(sql: str) -> bool:
    head = sql.lstrip().upper()
    return head.startswith(("BEGIN IMMEDIATE", "INSERT", "UPDATE", "DELETE", "REPLACE"))


def test_prune_preserves_protected_scopes_nodes_and_active_sessions(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=30)
    boundary = now - timedelta(days=7)
    just_stale = boundary - timedelta(seconds=1)
    fresh = now - timedelta(hours=6)

    with MemoryStore(tmp_path / "prune.sqlite3") as store:
        # Protected base / non-session scopes backdated far past TTL.
        for protected in (
            "default",
            "global",
            "project",
            "session",
            "project:lm",
            "project:ae",
            "SESSION:uppercase",
            "session:",
            "sessions:other",
            "session_extra:abc",
        ):
            _insert_weight(store, protected, old)

        # Active session rows (within window or exact cutoff boundary).
        _insert_weight(store, "session:active-fresh", fresh)
        _insert_weight(store, "session:active-boundary", boundary)

        # Stale session rows that own nodes (live OR decayed) MUST be preserved.
        store.create_node(
            level="trace",
            content="live session trace",
            context={"scope": "session:with-live-node"},
        )
        _insert_weight(store, "session:with-live-node", old)

        decayed = store.create_node(
            level="trace",
            content="decayed session trace",
            context={"scope": "session:with-decayed-node"},
        )
        store.soft_delete_node(decayed.id, reason="expired")
        _insert_weight(store, "session:with-decayed-node", old)

        # Unparseable timestamp fails safe (preserved).
        _insert_weight(store, "session:bad-ts", "not-a-timestamp")

        # Eligible stale node-less session:* rows (including non-Z ISO timestamp).
        _insert_weight(store, "session:stale-1", old)
        _insert_weight(store, "session:stale-2", just_stale)
        _insert_weight(
            store,
            "session:stale-tz",
            (now - timedelta(days=8)).isoformat(timespec="seconds"),
        )

        listed = store.list_stale_session_retrieval_weights(max_age_days=7, now=now)
        assert {item.scope for item in listed} == {
            "session:stale-1",
            "session:stale-2",
            "session:stale-tz",
        }

        deleted = store.prune_stale_session_retrieval_weights(max_age_days=7, now=now)
        assert deleted == 3

        remaining = _all_weight_scopes(store)
        assert "session:stale-1" not in remaining
        assert "session:stale-2" not in remaining
        assert "session:stale-tz" not in remaining
        for preserved in (
            "default",
            "global",
            "project",
            "session",
            "project:lm",
            "project:ae",
            "SESSION:uppercase",
            "session:",
            "sessions:other",
            "session_extra:abc",
            "session:active-fresh",
            "session:active-boundary",
            "session:with-live-node",
            "session:with-decayed-node",
            "session:bad-ts",
        ):
            assert preserved in remaining


def test_batched_drain_idempotency_and_zero_idle_write_io(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=14)

    with MemoryStore(tmp_path / "batch.sqlite3") as store:
        for i in range(12):
            _insert_weight(store, f"session:dead-{i:02d}", old + timedelta(minutes=i))
        store.create_node(
            level="trace",
            content="owned session node",
            context={"scope": "session:occupied"},
        )
        _insert_weight(store, "session:occupied", old)

        assert store.prune_stale_session_retrieval_weights(max_age_days=7, limit=5, now=now) == 5
        assert store.prune_stale_session_retrieval_weights(max_age_days=7, limit=5, now=now) == 5
        assert store.prune_stale_session_retrieval_weights(max_age_days=7, limit=5, now=now) == 2

        # Idempotent and zero write I/O even when an old occupied session:* row remains.
        deleted, statements = _record_sql(
            store.connection,
            lambda: store.prune_stale_session_retrieval_weights(max_age_days=7, limit=5, now=now),
        )
        assert deleted == 0
        assert not any(_is_write_sql(sql) for sql in statements)

        # Next prune delay is None because the only old row is occupied (no spin loop).
        assert store.next_session_retrieval_weight_prune_delay(max_age_days=7, now=now) is None

        # When no session:* rows are expired at all, even nodes is not scanned.
        with store.transaction():
            store.connection.execute("DELETE FROM retrieval_weights WHERE scope = 'session:occupied'")
        _insert_weight(store, "session:fresh", now - timedelta(hours=1))
        deleted2, statements2 = _record_sql(
            store.connection,
            lambda: store.prune_stale_session_retrieval_weights(max_age_days=7, limit=5, now=now),
        )
        assert deleted2 == 0
        assert not any(_is_write_sql(sql) for sql in statements2)
        assert not any("FROM nodes" in sql for sql in statements2)


@pytest.mark.parametrize("peer_action", ["refresh", "insert_live_node", "insert_decayed_node"])
def test_prune_rechecks_at_writer_admission_under_concurrency(
    tmp_path: Path, peer_action: str,
) -> None:
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=14)
    db_path = tmp_path / "concurrent.sqlite3"
    scope = "session:raced"

    with MemoryStore(db_path) as store, MemoryStore(db_path) as peer:
        _insert_weight(store, scope, old)
        original_tx = store.transaction

        def race_before_immediate(*args, **kwargs):
            store.transaction = original_tx
            if peer_action == "refresh":
                _insert_weight(peer, scope, now - timedelta(minutes=5))
            else:
                node = peer.create_node(
                    level="trace", content="concurrent session trace", context={"scope": scope},
                )
                if peer_action == "insert_decayed_node":
                    peer.soft_delete_node(node.id, reason="expired")
            return original_tx(*args, **kwargs)

        store.transaction = race_before_immediate
        deleted = store.prune_stale_session_retrieval_weights(max_age_days=7, now=now)

        assert deleted == 0
        assert scope in _all_weight_scopes(peer)


def test_config_disable_readonly_and_schema_compat(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "[storage]\nsession_retrieval_weight_ttl_days = 0\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.session_retrieval_weight_ttl_days == 0.0

    db_path = tmp_path / "disabled.sqlite3"
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    with MemoryStore(MemoryConfig(db_path=db_path, session_retrieval_weight_ttl_days=0.0)) as store:
        _insert_weight(store, "session:old", now - timedelta(days=30))
        deleted, statements = _record_sql(
            store.connection,
            lambda: store.prune_stale_session_retrieval_weights(now=now),
        )
        assert deleted == 0
        assert statements == []
        assert store.next_session_retrieval_weight_prune_delay(now=now) is None
        assert "session:old" in _all_weight_scopes(store)

    # ReadOnlyAuditStore allows listing/previewing and rejects pruning.
    with open_read_only_store(db_path) as ro:
        assert isinstance(ro, ReadOnlyAuditStore)
        assert [w.scope for w in ro.list_stale_session_retrieval_weights(max_age_days=7, now=now)] == [
            "session:old"
        ]
        with pytest.raises(RuntimeError, match="read-only"):
            ro.prune_stale_session_retrieval_weights(max_age_days=7, now=now)

    # Pre-ledger schema upgrade remains untouched by this feature.
    compat_db = tmp_path / "compat.sqlite3"
    with MemoryStore(compat_db) as store:
        store.create_node(level="trace", content="compat check", context={"scope": "project:lm"})
    before = prepare_pre_ledger_schema(compat_db)
    with MemoryStore(compat_db):
        pass
    assert_schema_upgrade(before, schema_objects(compat_db))


def test_maintenance_cli_dry_run_and_apply(tmp_path: Path) -> None:
    db_path = tmp_path / "maint.sqlite3"
    old = datetime.now(UTC) - timedelta(days=14)
    fresh = datetime.now(UTC) - timedelta(hours=2)

    with MemoryStore(db_path) as store:
        _insert_weight(store, "session:old-a", old)
        _insert_weight(store, "session:old-b", old)
        _insert_weight(store, "session:fresh", fresh)
        store.set_retrieval_weights("project:lm", bm25=0.7, vector=0.3, graph=0.0)

    def _snapshot() -> tuple[str, ...]:
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as conn:
            return tuple(conn.iterdump())

    env = {**os.environ, "PYTHONPATH": str(Path.cwd() / "src")}

    def _run(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "living_memory.maintenance",
                "prune-session-weights",
                "--db",
                str(db_path),
                *extra,
            ],
            cwd=Path.cwd(),
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
        )

    before = _snapshot()
    dry = _run("--dry-run")
    assert dry.returncode == 0, dry.stderr
    dry_payload = json.loads(dry.stdout)
    assert dry_payload["command"] == "prune-session-weights"
    assert dry_payload["mode"] == "dry-run"
    assert dry_payload["applied"] is False
    assert dry_payload["affected_count"] == 2
    assert set(dry_payload["scopes"]) == {"session:old-a", "session:old-b"}
    assert _snapshot() == before

    applied = _run("--apply")
    assert applied.returncode == 0, applied.stderr
    apply_payload = json.loads(applied.stdout)
    assert apply_payload["mode"] == "apply"
    assert apply_payload["applied"] is True
    assert apply_payload["affected_count"] == 2

    # Repeat dry-run / apply reports 0.
    repeat = _run("--apply")
    assert repeat.returncode == 0
    assert json.loads(repeat.stdout)["affected_count"] == 0

    with MemoryStore(db_path) as store:
        scopes = _all_weight_scopes(store)
        assert "session:fresh" in scopes
        assert "project:lm" in scopes
        assert "session" in scopes
        assert "session:old-a" not in scopes
        assert "session:old-b" not in scopes

    # Incompatible DB fails with exit code 2 without modifying the file.
    bad_db = tmp_path / "bad.sqlite3"
    with closing(sqlite3.connect(bad_db)) as conn, conn:
        conn.execute(
            "CREATE TABLE retrieval_weights (scope TEXT, bm25 REAL, vector REAL, "
            "graph REAL, learning_rate REAL, updated_at TEXT)"
        )
    bad_before = bad_db.read_bytes()
    bad_res = subprocess.run(
        [sys.executable, "-m", "living_memory.maintenance", "prune-session-weights", "--db", str(bad_db)],
        cwd=Path.cwd(),
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert bad_res.returncode == 2
    assert "prune-session-weights:" in bad_res.stderr
    assert bad_db.read_bytes() == bad_before


def test_stats_and_health_drop_dead_sessions_and_preserve_real_signals(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    old = now - timedelta(days=20)
    fresh = now - timedelta(hours=4)

    with MemoryStore(tmp_path / "surfaces.sqlite3") as store:
        store.create_node(
            level="trace",
            content="real project memory trace",
            context={"scope": "project:lm"},
            embedding=[1.0, 0.0],
        )
        # Skewed real project scope + active session scope + dead session scopes.
        _insert_weight(store, "project:lm", old, bm25=0.98, vector=0.02, graph=0.0)
        _insert_weight(store, "session:active-skewed", fresh, bm25=0.98, vector=0.02, graph=0.0)
        for i in range(25):
            _insert_weight(store, f"session:dead-{i:02d}", old, bm25=0.98, vector=0.02, graph=0.0)

        stats_before = memory_stats(store)
        health_before = memory_health(store)
        before_risk_scopes = {
            entry["scope"] for entry in health_before["retrieval_skew"]["scopes_at_risk"]
        }
        assert "project:lm" in before_risk_scopes
        assert "session:active-skewed" in before_risk_scopes
        assert "session:dead-00" in before_risk_scopes

        assert store.prune_stale_session_retrieval_weights(max_age_days=7, now=now) == 25

        stats_after = memory_stats(store)
        health_after = memory_health(store)

        # Non-session sections are structurally identical.
        for key in ("counts", "confidence", "promotions", "scopes"):
            assert stats_after[key] == stats_before[key]

        weight_scopes_after = {entry["scope"] for entry in stats_after["retrieval_weights"]}
        assert "project:lm" in weight_scopes_after
        assert "session" in weight_scopes_after
        assert "session:active-skewed" in weight_scopes_after
        assert not any(s.startswith("session:dead-") for s in weight_scopes_after)

        risk_after = health_after["retrieval_skew"]["scopes_at_risk"]
        risk_scopes_after = {entry["scope"] for entry in risk_after}
        assert "project:lm" in risk_scopes_after
        assert "session:active-skewed" in risk_scopes_after
        assert not any(s.startswith("session:dead-") for s in risk_scopes_after)


def test_scheduler_drains_in_batches_then_quiescent_and_retriggers_on_schedule() -> None:
    calls: list[str] = []
    remaining = [3]

    def prune_step():
        calls.append("step")
        if remaining[0] > 1:
            remaining[0] -= 1
            return ("more", None)
        if remaining[0] == 1:
            remaining[0] = 0
            return ("done", 0.05)
        return ("done", None)

    scheduler = AutoConsolidationScheduler(
        lambda scope: {"scope": scope},
        prune_session_weights=prune_step,
        session_weight_handoff_seconds=0.002,
    )
    try:
        assert scheduler.request_session_weight_prune()
        assert scheduler.wait_session_weight_prune_idle(timeout=5)
        assert len(calls) == 3
        status = scheduler.session_weight_prune_status()
        assert status["batches_completed"] == 3
        assert status["last_outcome"] == "done"
        assert status["scheduled"] is True

        # Wait for the single scheduled follow-up check (0.05s) to fire once, then stop.
        deadline = time.monotonic() + 2.0
        while len(calls) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 4
        assert scheduler.wait_session_weight_prune_idle(timeout=2)
        assert scheduler.session_weight_prune_status()["scheduled"] is False

        # Idle check: no further calls occur.
        time.sleep(0.08)
        assert len(calls) == 4
    finally:
        scheduler.close()


def test_server_startup_drain_active_session_learning_and_zero_idle_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_BACKGROUND_ANCHOR_REFRESH": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(server, "_BACKGROUND_SESSION_WEIGHT_PRUNE_BATCH_LIMIT", 4)
    monkeypatch.setattr(server, "_BACKGROUND_SESSION_WEIGHT_PRUNE_HANDOFF_SECONDS", 0.002)

    # 1. Clean DB with zero session:* rows starts no background thread.
    clean_db = tmp_path / "clean.sqlite3"
    mcp_clean = server.create_mcp_server(clean_db, mcp_factory=_FakeMCP)
    try:
        assert mcp_clean.auto_consolidation._thread is None
    finally:
        mcp_clean.auto_consolidation.close()
        mcp_clean.memory_store.close()

    # 2. Seed DB with historical stale backlog + active session + project memory.
    db_path = tmp_path / "server_prune.sqlite3"
    now = datetime.now(UTC)
    old = now - timedelta(days=15)
    with MemoryStore(db_path) as seed:
        seed.create_node(
            level="trace",
            content="alpha project architecture deployment verification checklist",
            context={"scope": "project:lm"},
        )
        for i in range(10):
            _insert_weight(seed, f"session:backlog-{i:02d}", old + timedelta(minutes=i))
        _insert_weight(seed, "session:keep-active", now - timedelta(hours=1))

    # 3. LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS=0 disables startup pruning.
    monkeypatch.setenv("LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS", "0")
    mcp_off = server.create_mcp_server(db_path, mcp_factory=_FakeMCP)
    try:
        assert mcp_off.auto_consolidation._thread is None
        assert "session:backlog-00" in _all_weight_scopes(mcp_off.memory_store)
    finally:
        mcp_off.auto_consolidation.close()
        mcp_off.memory_store.close()
    monkeypatch.delenv("LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS", raising=False)

    # 4. Enabled startup drains backlog in bounded batches on existing worker (no second daemon).
    mcp = server.create_mcp_server(db_path, mcp_factory=_FakeMCP)
    try:
        assert mcp.auto_consolidation.wait_session_weight_prune_idle(timeout=10)
        status = mcp.auto_consolidation.session_weight_prune_status()
        assert status["batches_completed"] >= 3
        assert status["last_outcome"] == "done"
        assert status["scheduled"] is True  # armed for session:keep-active

        scopes = _all_weight_scopes(mcp.memory_store)
        assert not any(s.startswith("session:backlog-") for s in scopes)
        assert "session:keep-active" in scopes
        assert "session" in scopes

        # Zero idle SQL after drain completes.
        with mcp.memory_store.connection:
            pass
        idle_sql: list[str] = []
        mcp.memory_store.connection.set_trace_callback(idle_sql.append)
        try:
            time.sleep(0.08)
        finally:
            mcp.memory_store.connection.set_trace_callback(None)
        assert idle_sql == []

        # Active session learning & direction.md contract preserved:
        # broad recall with ambient session_id records event in session:<id>;
        # explicit feedback updates session:<id> weights, arms future prune,
        # and keeps the active session weights alive within TTL.
        recalled = mcp.tools["memory_recall"](
            "alpha project architecture deployment verification checklist",
            ambient_context={
                "session_id": "live-session-xyz",
                server._TRANSPORT_SESSION_KEY: "transport-live-1",
            },
        )
        assert recalled["count"] >= 1
        node_id = recalled["results"][0]["id"]
        remembered = mcp.tools["memory_remember"](
            "followed alpha project architecture deployment verification checklist",
            context={
                "scope": "project:lm",
                "session_id": "live-session-xyz",
                server._TRANSPORT_SESSION_KEY: "transport-live-1",
            },
            used=[node_id],
        )
        assert remembered["feedback_marks"]["accepted"] == 1
        assert "session:live-session-xyz" in _all_weight_scopes(mcp.memory_store)
        assert mcp.memory_store.session_weight_write_count >= 1

        # Externally inserted stale row is picked up on consolidation maintenance
        # while the active session row stays intact.
        _insert_weight(mcp.memory_store, "session:external-stale", old)
        mcp.tools["memory_consolidate"]()
        assert mcp.auto_consolidation.wait_session_weight_prune_idle(timeout=5)
        assert "session:external-stale" not in _all_weight_scopes(mcp.memory_store)
        assert "session:live-session-xyz" in _all_weight_scopes(mcp.memory_store)
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()


def test_server_arms_prune_after_session_write_and_on_decay_sweep_off_foreground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "1",
        "LM_BACKGROUND_ANCHOR_REFRESH": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)

    db_path = tmp_path / "sweep_and_write.sqlite3"
    with MemoryStore(db_path) as seed:
        seed.create_node(
            level="trace",
            content="beta deployment runbook verification sequence",
            context={"scope": "project:lm"},
        )

    mcp = server.create_mcp_server(db_path, mcp_factory=_FakeMCP)
    try:
        # Initially clean: no background thread started.
        assert mcp.auto_consolidation._thread is None

        # Write a new session:* weight row via explicit feedback -> schedules future prune.
        recalled = mcp.tools["memory_recall"](
            "beta deployment runbook verification sequence",
            ambient_context={
                "session_id": "fresh-session-1",
                server._TRANSPORT_SESSION_KEY: "tx-fresh-1",
            },
        )
        node_id = recalled["results"][0]["id"]
        remembered = mcp.tools["memory_remember"](
            "executed beta deployment runbook verification sequence",
            context={
                "scope": "project:lm",
                "session_id": "fresh-session-1",
                server._TRANSPORT_SESSION_KEY: "tx-fresh-1",
            },
            used=[node_id],
        )
        assert remembered["feedback_marks"]["accepted"] == 1
        assert "session:fresh-session-1" in _all_weight_scopes(mcp.memory_store)
        assert mcp.auto_consolidation.session_weight_prune_status()["scheduled"] is True

        # Insert an externally stale session:* row, backdate last_decay_sweep_at so
        # the next memory_recall runs the periodic decay sweep, and confirm pruning
        # executes on the background worker thread rather than the foreground thread.
        old = datetime.now(UTC) - timedelta(days=14)
        _insert_weight(mcp.memory_store, "session:sweep-stale", old)
        mcp.memory_store.set_kv("last_decay_sweep_at", _iso(datetime.now(UTC) - timedelta(hours=2)))

        prune_threads: list[int] = []
        original_prune = mcp.memory_store.prune_stale_session_retrieval_weights

        def wrapped_prune(*args, **kwargs):
            prune_threads.append(threading.get_ident())
            return original_prune(*args, **kwargs)

        monkeypatch.setattr(mcp.memory_store, "prune_stale_session_retrieval_weights", wrapped_prune)
        fg_thread = threading.get_ident()
        mcp.tools["memory_recall"]("beta deployment runbook verification sequence")

        assert mcp.auto_consolidation.wait_session_weight_prune_idle(timeout=5)
        assert prune_threads and all(tid != fg_thread for tid in prune_threads)
        assert "session:sweep-stale" not in _all_weight_scopes(mcp.memory_store)
        assert "session:fresh-session-1" in _all_weight_scopes(mcp.memory_store)
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()


def test_server_session_weight_prune_uses_coarse_idle_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_BACKGROUND_ANCHOR_REFRESH": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)

    db_path = tmp_path / "session_floor.sqlite3"
    now = datetime.now(UTC)
    almost_due = now - timedelta(days=7) + timedelta(seconds=15)
    with MemoryStore(db_path) as seed:
        _insert_weight(seed, "session:almost-due", almost_due)

    mcp = server.create_mcp_server(db_path, mcp_factory=_FakeMCP)
    try:
        task = mcp.auto_consolidation._drain_tasks["session_weights"]
        assert task.scheduled_at is not None
        remaining = task.scheduled_at - mcp.auto_consolidation._clock()
        assert remaining >= server._BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS - 5.0

        assert task.step is not None
        outcome, next_delay = task.step()
        assert outcome == "done"
        assert next_delay is not None
        assert next_delay >= server._BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()
