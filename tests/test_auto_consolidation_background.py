"""A due consolidation pass runs beside the write path, not inside it.

The red case on the synchronous design: the write that makes a pass due
answers only after the pass, and a recall issued meanwhile waits for it too.
The pass here has an artificial duration so the gap is unambiguous.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
import json
import sqlite3
import threading
import time
from typing import Any
from unittest.mock import Mock

import pytest

from living_memory import consolidation, server
from living_memory.auto_consolidation import PENDING_KV_KEY, AutoConsolidationScheduler
from living_memory.embeddings import LocalEmbeddingModel
from living_memory.retrieval import MemoryRecallService
from living_memory.server import create_mcp_server
from living_memory.storage import (
    CHUNK_EMBEDDING_TABLE,
    CONSOLIDATION_EMBEDDING_TABLE,
    MemoryStore,
)

SCOPE = "project:bg"
PASS_STEPS = 100
PASS_STEP_SECONDS = 0.1  # a 10 s pass, taken in short guarded steps
WRITE_BUDGET_SECONDS = 5.0  # half the pass: headroom for a loaded host
RECALL_BUDGET_SECONDS = 5.0


class FakeMCP:
    def __init__(self, name: str, instructions: str | None = None) -> None:
        self.name = name
        self.instructions = instructions
        self.tools: dict[str, Any] = {}
        self.resources: dict[str, Any] = {}
        self.prompts: dict[str, Any] = {}

    def tool(self, func: Any | None = None, **kwargs: Any) -> Any:
        def decorate(inner: Any) -> Any:
            self.tools[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)

    def resource(self, uri: str, **_kwargs: Any) -> Any:
        def decorate(func: Any) -> Any:
            self.resources[uri] = func
            return func

        return decorate

    def prompt(self, func: Any | None = None, **kwargs: Any) -> Any:
        def decorate(inner: Any) -> Any:
            self.prompts[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)


def _slow_pass(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Stretch every pass by PASS_STEPS guarded steps; return a started flag."""

    started = threading.Event()
    real = consolidation.memory_consolidate

    def slow(store: MemoryStore, **kwargs: Any) -> consolidation.ConsolidationResult:
        step = kwargs.get("guard") or nullcontext
        started.set()
        for _ in range(PASS_STEPS):
            with step():
                time.sleep(PASS_STEP_SECONDS)
        return real(store, **kwargs)

    monkeypatch.setattr(consolidation, "memory_consolidate", slow)
    return started


def test_due_write_returns_before_the_pass_and_recall_is_served_during_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LM_AUTO_CONSOLIDATE_POLICY", raising=False)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    started = _slow_pass(monkeypatch)
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    store = mcp.memory_store
    for index in range(98):
        store.append_trace(
            f"harbor crane maintenance window checklist item {index}",
            {"scope": SCOPE, "agent": "agent-a"},
        )
    # Warm both paths first, so the timings below measure the pass's effect
    # and not one-time loading; the 99th trace is not due.
    assert mcp.tools["memory_remember"](
        "harbor crane maintenance window checklist warm-up item",
        {"scope": SCOPE, "agent": "agent-a"},
    )["auto_consolidation"] is None
    mcp.tools["memory_recall"]("harbor crane checklist", scope=SCOPE)

    began = time.perf_counter()
    response = mcp.tools["memory_remember"](
        "harbor crane maintenance window checklist final item",
        {"scope": SCOPE, "agent": "agent-a"},
    )
    write_seconds = time.perf_counter() - began

    # The hundredth trace made the pass due; the write did not wait for it.
    assert write_seconds < WRITE_BUDGET_SECONDS, write_seconds
    assert response["auto_consolidation"] == {
        "status": "scheduled",
        "scope": SCOPE,
        "coalesced": False,
        "trace_count": 100,
    }
    assert store.get_node(response["node"]["id"]) is not None

    assert started.wait(timeout=5)
    began = time.perf_counter()
    recalled = mcp.tools["memory_recall"]("harbor crane checklist", scope=SCOPE)
    recall_seconds = time.perf_counter() - began
    assert mcp.auto_consolidation.status()["running"] == SCOPE  # still mid-pass
    assert recall_seconds < RECALL_BUDGET_SECONDS, recall_seconds
    assert recalled["results"]

    assert mcp.auto_consolidation.wait_idle(timeout=60)
    finished = mcp.auto_consolidation.last_result(SCOPE)
    assert finished is not None and finished["status"] == "completed"
    assert finished["summary"]["traces_considered"] >= 100
    assert finished["summary"]["concepts_created"]  # the pass really ran
    assert store.get_kv(PENDING_KV_KEY) == "{}"


def test_teach_schedules_the_pass_its_trace_makes_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LM_AUTO_CONSOLIDATE_POLICY", raising=False)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    _slow_pass(monkeypatch)
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    store = mcp.memory_store
    first = None
    for index in range(98):
        node = store.append_trace(
            f"tide gauge calibration note {index}", {"scope": SCOPE, "agent": "agent-a"}
        )
        first = first or node
    mcp.tools["memory_remember"]("tide gauge warm-up note", {"scope": SCOPE, "agent": "a"})

    began = time.perf_counter()
    taught = mcp.tools["memory_teach"](first.id, "tide gauge calibration uses the harbor datum")
    assert time.perf_counter() - began < WRITE_BUDGET_SECONDS
    assert taught["auto_consolidation"]["status"] == "scheduled"
    assert mcp.auto_consolidation.wait_idle(timeout=60)
    assert mcp.auto_consolidation.last_result(SCOPE)["status"] == "completed"


def _gate() -> tuple[threading.Event, threading.Event]:
    return threading.Event(), threading.Event()


def test_requests_during_a_pass_coalesce_into_one_follow_up() -> None:
    entered, release = _gate()
    runs: list[str] = []

    def run_pass(scope: str) -> dict[str, Any]:
        runs.append(scope)
        if len(runs) == 1:
            entered.set()
            assert release.wait(timeout=5)
        return {"scope": scope}

    scheduler = AutoConsolidationScheduler(run_pass)
    first = scheduler.request("project:a")
    assert first["coalesced"] is False
    assert entered.wait(timeout=5)
    later = [scheduler.request("project:a") for _ in range(5)]
    assert all(report["coalesced"] for report in later)
    release.set()
    assert scheduler.wait_idle(timeout=5)
    assert runs == ["project:a", "project:a"]  # the running pass plus one
    assert scheduler.status()["passes_completed"] == 2
    scheduler.close()


def test_one_pass_at_a_time_across_scopes() -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def run_pass(scope: str) -> dict[str, Any]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return {}

    scheduler = AutoConsolidationScheduler(run_pass)
    for scope in ("project:a", "project:b", "project:c", "project:a"):
        scheduler.request(scope)
    assert scheduler.wait_idle(timeout=5)
    assert peak == 1
    scheduler.close()


def test_failed_pass_is_retried_and_stays_pending_across_restart(tmp_path: Path) -> None:
    kv: dict[str, str] = {}
    attempts: list[str] = []

    def failing(scope: str) -> dict[str, Any]:
        attempts.append(scope)
        raise RuntimeError("disk on fire")

    scheduler = AutoConsolidationScheduler(
        failing,
        load_pending=lambda: kv.get(PENDING_KV_KEY),
        save_pending=lambda raw: kv.__setitem__(PENDING_KV_KEY, raw),
        retry_delays=(0.05,),
    )
    scheduler.request("project:a")
    assert scheduler.wait_idle(timeout=5, include_retries=True)
    assert attempts == ["project:a", "project:a"]  # first run + one retry
    last = scheduler.last_result("project:a")
    assert last["status"] == "failed" and "disk on fire" in last["error"]
    # Retries exhausted: the scope is still marked pending for the next start.
    assert "project:a" in json.loads(kv[PENDING_KV_KEY])
    scheduler.close()

    resumed: list[str] = []
    restarted = AutoConsolidationScheduler(
        lambda scope: resumed.append(scope) or {"ok": True},
        load_pending=lambda: kv.get(PENDING_KV_KEY),
        save_pending=lambda raw: kv.__setitem__(PENDING_KV_KEY, raw),
    )
    assert restarted.resume() == ["project:a"]
    assert restarted.wait_idle(timeout=5)
    assert resumed == ["project:a"]
    assert json.loads(kv[PENDING_KV_KEY]) == {}
    restarted.close()


def test_server_start_resumes_a_scope_left_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    db = tmp_path / "memory.sqlite3"
    with MemoryStore(db) as store:
        for index in range(12):
            store.append_trace(
                f"ferry timetable change notice {index}", {"scope": SCOPE, "agent": "a"}
            )
        store.set_kv(PENDING_KV_KEY, json.dumps({SCOPE: "2026-09-29T00:00:00Z"}))

    mcp = create_mcp_server(db, mcp_factory=FakeMCP)
    assert mcp.auto_consolidation.wait_idle(timeout=60)
    assert mcp.auto_consolidation.last_result(SCOPE)["status"] == "completed"
    assert json.loads(mcp.memory_store.get_kv(PENDING_KV_KEY)) == {}


def test_explicit_consolidate_stays_synchronous_and_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    for index in range(12):
        mcp.memory_store.append_trace(
            f"lighthouse lamp replacement schedule {index}", {"scope": SCOPE, "agent": "a"}
        )
    payload = mcp.tools["memory_consolidate"](scope=SCOPE, force=True)
    assert payload["traces_considered"] == 12
    assert payload["concepts_created"]
    assert isinstance(payload["concepts_created"][0], dict)  # full nodes, not ids
    assert mcp.auto_consolidation.status()["passes_completed"] == 0


@pytest.mark.parametrize("tool", ["memory_remember", "memory_teach"])
@pytest.mark.parametrize("next_scope", [SCOPE, "project:other"])
@pytest.mark.parametrize("repeat_failures", [0, 2])
def test_ordinary_write_settles_completed_pass_without_replay(
    tmp_path, monkeypatch, caplog, tool, next_scope, repeat_failures,
):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "fixed")
    path = tmp_path / "memory.sqlite3"
    mcp = create_mcp_server(path, mcp_factory=FakeMCP)
    store, scheduler = mcp.memory_store, mcp.auto_consolidation
    runs, saves = [], []
    parked = threading.Event()
    real_wait, real_save = scheduler._cond.wait, scheduler._save_pending

    def wait(timeout=None):
        if threading.current_thread() is scheduler._thread and runs:
            parked.set()
        return real_wait(timeout)

    def save(raw):
        saves.append(json.loads(raw))
        real_save(raw)

    def pending():
        with sqlite3.connect(path) as reader:
            return json.loads(reader.execute(
                "SELECT value FROM kv WHERE key=?", (PENDING_KV_KEY,),
            ).fetchone()[0])

    def write(scope):
        content = f"Harbor datum calibration observation {store.trace_count()}"
        if tool == "memory_teach":
            result = mcp.tools[tool](original, content, context={"scope": scope})
            node_id = result["corrective_trace"]["id"]
        else:
            result = mcp.tools[tool](content, context={"scope": scope})
            node_id = result["node"]["id"]
        assert not store.connection.in_transaction
        with sqlite3.connect(path) as reader:
            assert reader.execute("SELECT content FROM nodes WHERE id=?", (node_id,)).fetchone() == (content,)
            if tool == "memory_teach":
                assert reader.execute(
                    "SELECT target_id FROM connections WHERE source_id=? AND type='supersedes'",
                    (node_id,),
                ).fetchall() == [(original,)]
        return result

    monkeypatch.setattr(scheduler, "_run_pass", lambda scope: runs.append(scope) or {})
    monkeypatch.setattr(scheduler, "_save_pending", save)
    monkeypatch.setattr(scheduler._cond, "wait", wait)
    try:
        for index in range(99):
            original = store.append_trace(f"Tide gauge measurement {index}", {"scope": SCOPE}).id
        store.connection.execute(f"""CREATE TRIGGER reject_settlement BEFORE INSERT ON kv
            WHEN NEW.key = '{PENDING_KV_KEY}' AND NEW.value = '{{}}'
            BEGIN SELECT RAISE(ABORT, 'settlement save fault'); END""")
        due = write(SCOPE)
        assert due["auto_consolidation"]["trace_count"] == 100
        assert parked.wait(timeout=5)  # the completed worker reached its ordinary wait
        assert runs == [SCOPE] and len(saves) == 2
        assert set(pending()) == {SCOPE}
        state = scheduler.status()
        assert state["running"] is None and state["queued"] == []
        assert state["passes_completed"] == 1 and state["pending_save"] is True
        assert scheduler.last_result(SCOPE)["status"] == "completed"
        assert scheduler._attempts == {}
        assert not scheduler.wait_idle(timeout=0, include_retries=True)
        assert "could not persist pending auto-consolidation scopes" in caplog.text

        for index in range(repeat_failures):
            assert write(next_scope)["auto_consolidation"] is None
            assert len(saves) == 3 + index  # one save per ordinary write, no spin
            assert runs == [SCOPE] and set(pending()) == {SCOPE}
            assert scheduler.status()["pending_save"] is True
            assert not scheduler.wait_idle(timeout=0)
        if repeat_failures:
            assert "could not schedule post-commit auto-consolidation" in caplog.text

        store.connection.execute("DROP TRIGGER reject_settlement")
        start = Mock(wraps=scheduler._ensure_worker)
        monkeypatch.setattr(scheduler, "_ensure_worker", start)
        assert write(next_scope)["auto_consolidation"] is None
        assert scheduler.wait_idle(timeout=5, include_retries=True)
        assert pending() == {} and runs == [SCOPE]
        assert len(saves) == 3 + repeat_failures
        assert scheduler.status()["pending_save"] is False
        assert scheduler.last_result(SCOPE) == state["last"][SCOPE]
        start.assert_not_called()

        # A settled idle write neither reads nor writes pending state.
        load, save = Mock(wraps=scheduler._load_pending), Mock(wraps=scheduler._save_pending)
        monkeypatch.setattr(scheduler, "_load_pending", load)
        monkeypatch.setattr(scheduler, "_save_pending", save)
        assert write(next_scope)["auto_consolidation"] is None
        load.assert_not_called()
        save.assert_not_called()
        start.assert_not_called()
        assert store.trace_count() == 102 + repeat_failures
    finally:
        scheduler.close()
        store.close()

    replayed = []
    with MemoryStore(path) as reopened:
        cold = AutoConsolidationScheduler(
            lambda scope: replayed.append(scope) or {},
            load_pending=lambda: reopened.get_kv(PENDING_KV_KEY),
            save_pending=lambda raw: reopened.set_kv(PENDING_KV_KEY, raw),
        )
        try:
            assert cold.resume() == []
            assert cold.wait_idle(timeout=5, include_retries=True)
            assert replayed == [] and pending() == {}
        finally:
            cold.close()


def _decayed_embedding_counts(store: MemoryStore) -> tuple[int, int]:
    chunks = int(
        store.connection.execute(
            f"""
            SELECT COUNT(*)
            FROM {CHUNK_EMBEDDING_TABLE} c
            JOIN nodes n ON n.id = c.node_id
            WHERE n.decayed = 1
            """
        ).fetchone()[0]
    )
    consolidation_rows = int(
        store.connection.execute(
            f"""
            SELECT COUNT(*)
            FROM {CONSOLIDATION_EMBEDDING_TABLE} e
            JOIN nodes n ON n.id = e.node_id
            WHERE n.decayed = 1
            """
        ).fetchone()[0]
    )
    return chunks, consolidation_rows


def _chunk_revision_snapshot(store: MemoryStore, scope: str) -> tuple[int | None, dict[str, int] | None]:
    return (
        store.pending_chunk_revision(),
        store.chunk_corpus_revisions([scope]),
    )


def test_unified_background_drains_priority_handoff_stalls_schedule_generation_and_errors() -> None:
    """One shared worker runs all three drains with priority, handoff, stalls, schedule, generation & error safety."""

    # 1. Unconfigured drain facades are safe no-ops and start no worker.
    bare = AutoConsolidationScheduler(lambda scope: {"scope": scope})
    try:
        assert bare.request_anchor_drain() is False
        assert bare.request_session_weight_prune() is False
        assert bare.schedule_session_weight_prune(0.01) is False
        assert bare.request_decayed_embedding_purge() is False
        assert bare.wait_anchor_drain_idle(timeout=0.1) is True
        assert bare.wait_session_weight_prune_idle(timeout=0.1) is True
        assert bare.wait_decayed_embedding_purge_idle(timeout=0.1) is True
        assert bare.anchor_drain_status() == {
            "running": False, "needed": False, "batches_completed": 0, "last_outcome": None,
        }
        assert bare.session_weight_prune_status() == {
            "running": False, "needed": False, "scheduled": False, "batches_completed": 0, "last_outcome": None,
        }
        assert bare.decayed_embedding_purge_status() == {
            "running": False, "needed": False, "batches_completed": 0, "last_outcome": None,
        }
        assert bare._thread is None
    finally:
        bare.close()

    # 2. Priority order (consolidate > anchors > session_weights > decayed_embeddings)
    #    with zero handoff, all on a single daemon worker thread.
    gate = threading.Event()
    order: list[str] = []
    worker_tids: set[int] = set()

    def run_pass(scope: str) -> dict[str, Any]:
        worker_tids.add(threading.get_ident())
        order.append(f"consolidate:{scope}")
        return {"scope": scope}

    def drain_anchors() -> str:
        worker_tids.add(threading.get_ident())
        assert gate.wait(timeout=5)
        order.append("anchors")
        return "done"

    def prune_weights() -> tuple[str, float | None]:
        worker_tids.add(threading.get_ident())
        order.append("session_weights")
        return ("done", None)

    def purge_decayed() -> str:
        worker_tids.add(threading.get_ident())
        order.append("decayed_embeddings")
        return "done"

    prio = AutoConsolidationScheduler(
        run_pass,
        drain_anchors=drain_anchors,
        anchor_handoff_seconds=0.0,
        prune_session_weights=prune_weights,
        session_weight_handoff_seconds=0.0,
        purge_decayed_embeddings=purge_decayed,
        decayed_embedding_handoff_seconds=0.0,
    )
    try:
        # Hold the worker inside the first anchor batch while queueing all 3 other items.
        assert prio.request_anchor_drain()
        deadline = time.monotonic() + 5.0
        while not prio.anchor_drain_status()["running"] and time.monotonic() < deadline:
            time.sleep(0.005)
        assert prio.anchor_drain_status()["running"]
        assert prio.request_decayed_embedding_purge()
        assert prio.request_session_weight_prune()
        prio.request("project:prio")
        gate.set()

        assert prio.wait_idle(timeout=5)
        assert prio.wait_anchor_drain_idle(timeout=5)
        assert prio.wait_session_weight_prune_idle(timeout=5)
        assert prio.wait_decayed_embedding_purge_idle(timeout=5)
        assert order == ["anchors", "consolidate:project:prio", "session_weights", "decayed_embeddings"]
        assert len(worker_tids) == 1
    finally:
        gate.set()
        prio.close()

    # 3. Cooperative handoff interleaving (neither active drain starves the other).
    interleave_order: list[str] = []
    anchors_left = [3]
    decayed_left = [3]

    def interleave_anchors() -> str:
        interleave_order.append("anchors")
        anchors_left[0] -= 1
        return "more" if anchors_left[0] > 0 else "done"

    def interleave_decayed() -> str:
        interleave_order.append("decayed")
        decayed_left[0] -= 1
        return "more" if decayed_left[0] > 0 else "done"

    coop = AutoConsolidationScheduler(
        lambda scope: {"scope": scope},
        drain_anchors=interleave_anchors,
        anchor_handoff_seconds=0.02,
        purge_decayed_embeddings=interleave_decayed,
        decayed_embedding_handoff_seconds=0.02,
    )
    try:
        assert coop.request_anchor_drain()
        assert coop.request_decayed_embedding_purge()
        assert coop.wait_anchor_drain_idle(timeout=5)
        assert coop.wait_decayed_embedding_purge_idle(timeout=5)
        # First batch of anchors hands off for 20ms, letting decayed run before anchors batch 2.
        assert interleave_order[0] == "anchors"
        assert "decayed" in interleave_order[:2]
        assert interleave_order.count("anchors") == 3
        assert interleave_order.count("decayed") == 3
    finally:
        coop.close()

    # 4. max_anchor_stalls, delayed schedule, generation race, and exception resilience.
    interleave: list[str] = []
    anchor_results = iter(["stalled", "stalled", "more", "done"])
    weight_calls = [0]
    decayed_entered = threading.Event()
    decayed_release = threading.Event()
    decayed_calls = [0]
    fail_once = [True]

    def step_anchors() -> str:
        outcome = next(anchor_results, "done")
        interleave.append(f"anchors:{outcome}")
        return outcome

    def step_weights() -> tuple[str, float | None]:
        weight_calls[0] += 1
        interleave.append(f"weights:{weight_calls[0]}")
        if weight_calls[0] == 1:
            return ("more", None)
        if weight_calls[0] == 2:
            return ("done", 0.04)
        return ("done", None)

    def step_decayed() -> str:
        decayed_calls[0] += 1
        call = decayed_calls[0]
        interleave.append(f"decayed:{call}")
        if call == 1 and fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("transient purge failure")
        if call == 2:
            decayed_entered.set()
            assert decayed_release.wait(timeout=5)
            return "done"
        return "done"

    sched = AutoConsolidationScheduler(
        lambda scope: {"scope": scope},
        drain_anchors=step_anchors,
        anchor_handoff_seconds=0.005,
        max_anchor_stalls=2,
        prune_session_weights=step_weights,
        session_weight_handoff_seconds=0.005,
        purge_decayed_embeddings=step_decayed,
        decayed_embedding_handoff_seconds=0.005,
    )
    try:
        # Exception in decayed_embeddings stops cleanly without breaking other drains.
        assert sched.request_decayed_embedding_purge()
        assert sched.wait_decayed_embedding_purge_idle(timeout=5)
        assert sched.decayed_embedding_purge_status()["last_outcome"] == "error"
        assert sched.decayed_embedding_purge_status()["needed"] is False

        # Anchor stall limit (2 consecutive stalls stops cleanly, then fresh request recovers).
        assert sched.request_anchor_drain()
        assert sched.wait_anchor_drain_idle(timeout=5)
        st = sched.anchor_drain_status()
        assert st["last_outcome"] == "stalled" and st["needed"] is False and st["batches_completed"] == 0
        assert sched.request_anchor_drain()
        assert sched.wait_anchor_drain_idle(timeout=5)
        st = sched.anchor_drain_status()
        assert st["last_outcome"] == "done" and st["batches_completed"] == 1

        # Generation race: new request while batch 2 is in flight forces batch 3.
        assert sched.request_decayed_embedding_purge()
        assert decayed_entered.wait(timeout=5)
        assert sched.request_decayed_embedding_purge()
        decayed_release.set()
        assert sched.wait_decayed_embedding_purge_idle(timeout=5)
        assert decayed_calls[0] == 3
        dst = sched.decayed_embedding_purge_status()
        assert dst["last_outcome"] == "done" and dst["batches_completed"] == 2

        # Delayed schedule fires once after delay and goes quiescent (0 idle calls).
        assert sched.request_session_weight_prune()
        assert sched.wait_session_weight_prune_idle(timeout=5)
        assert sched.session_weight_prune_status()["scheduled"] is True
        deadline = time.monotonic() + 2.0
        while weight_calls[0] < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert weight_calls[0] == 3
        assert sched.wait_session_weight_prune_idle(timeout=2)
        assert sched.session_weight_prune_status()["scheduled"] is False
        time.sleep(0.06)
        assert weight_calls[0] == 3
    finally:
        decayed_release.set()
        sched.close()


def test_server_startup_drains_historical_decayed_embeddings_off_foreground_with_zero_idle_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Server boot drains pre-existing decayed embeddings off-foreground without touching live revisions or idle I/O."""

    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_BACKGROUND_ANCHOR_REFRESH": "0",
        "LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(server, "_BACKGROUND_DECAYED_EMBEDDING_PURGE_BATCH_LIMIT", 2)
    monkeypatch.setattr(server, "_BACKGROUND_DECAYED_EMBEDDING_PURGE_HANDOFF_SECONDS", 0.005)

    # Clean DB starts no worker thread.
    clean_mcp = create_mcp_server(tmp_path / "clean.sqlite3", mcp_factory=FakeMCP)
    try:
        assert clean_mcp.auto_consolidation._thread is None
        assert clean_mcp.auto_consolidation.decayed_embedding_purge_status()["batches_completed"] == 0
    finally:
        clean_mcp.auto_consolidation.close()
        clean_mcp.memory_store.close()

    # Seed DB with live nodes plus historical decayed nodes retaining chunk and consolidation vectors.
    db_path = tmp_path / "historical_decayed.sqlite3"
    long_body = " ".join(
        f"segment {i} documents harbor crane telemetry verification procedures in detail"
        for i in range(60)
    )
    with MemoryStore(db_path) as seed:
        embedder = LocalEmbeddingModel(backend="hash")
        MemoryRecallService(seed)._share_embedder_with_store()
        live = seed.create_node(
            level="trace",
            content="live harbor crane telemetry verification checklist",
            embedding=embedder.embed("live harbor crane telemetry verification checklist"),
            context={"scope": SCOPE},
        )
        dead_nodes = [
            seed.create_node(
                level="trace",
                content=f"stale historical trace {idx} " + long_body,
                embedding=embedder.embed(f"stale historical trace {idx}"),
                context={"scope": SCOPE},
            )
            for idx in range(3)
        ]
        seed.put_consolidation_embeddings(
            [(node, [0.1, 0.2, 0.3, 0.4]) for node in (live, *dead_nodes)],
            "hash:4",
        )
        # Simulate pre-cleanup historical decayed rows (direct UPDATE without deleting vectors).
        with seed.connection:
            seed.connection.executemany(
                "UPDATE nodes SET decayed = 1, decay_reason = 'historical' WHERE id = ?",
                [(node.id,) for node in dead_nodes],
            )
        initial_dead_chunks, initial_dead_consolidation = _decayed_embedding_counts(seed)
        assert initial_dead_chunks >= 5
        assert initial_dead_consolidation == 3
        revisions_before = _chunk_revision_snapshot(seed, SCOPE)
        live_chunks_before = seed.count_node_chunks(live.id)

    # Verify purge runs off the foreground thread and hands off runtime_lock between batches.
    purge_threads: list[int] = []
    first_batch_done = threading.Event()
    orig_purge = MemoryStore.purge_decayed_embeddings

    def tracked_purge(self: MemoryStore, *, limit: int = 500) -> dict[str, int]:
        purge_threads.append(threading.get_ident())
        result = orig_purge(self, limit=limit)
        if len(purge_threads) == 1:
            first_batch_done.set()
        return result

    monkeypatch.setattr(MemoryStore, "purge_decayed_embeddings", tracked_purge)
    fg_thread = threading.get_ident()
    mcp = create_mcp_server(db_path, mcp_factory=FakeMCP)
    try:
        assert first_batch_done.wait(timeout=5)
        # Foreground lookup and recall succeed promptly alongside active draining.
        lookup = mcp.tools["memory_lookup"](node_id=live.id)
        assert lookup["count"] == 1
        recalled = mcp.tools["memory_recall"]("harbor crane telemetry verification", scope=SCOPE)
        assert recalled["count"] >= 1

        assert mcp.auto_consolidation.wait_decayed_embedding_purge_idle(timeout=10)
        assert purge_threads and all(tid != fg_thread for tid in purge_threads)
        status = mcp.auto_consolidation.decayed_embedding_purge_status()
        assert status["running"] is False
        assert status["needed"] is False
        assert status["last_outcome"] == "done"
        assert status["batches_completed"] >= 3

        assert _decayed_embedding_counts(mcp.memory_store) == (0, 0)
        assert mcp.memory_store.count_node_chunks(live.id) == live_chunks_before
        assert _chunk_revision_snapshot(mcp.memory_store, SCOPE) == revisions_before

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

        # Re-requesting purge on clean corpus performs zero write I/O (observer data_version unchanged).
        with MemoryStore(db_path) as observer:
            observer.connection.execute("SELECT 1 FROM nodes LIMIT 1").fetchall()
            version_before = observer.connection.execute("PRAGMA main.data_version").fetchone()[0]
            assert mcp.auto_consolidation.request_decayed_embedding_purge()
            assert mcp.auto_consolidation.wait_decayed_embedding_purge_idle(timeout=5)
            version_after = observer.connection.execute("PRAGMA main.data_version").fetchone()[0]
            assert version_after == version_before
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()


def test_decay_sweep_triggers_background_decayed_embedding_purge_when_decayed_count_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_maybe_decay_sweep triggers background purge only when decayed_count > 0."""

    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "1",
        "LM_BACKGROUND_ANCHOR_REFRESH": "0",
        "LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS": "0",
        "LM_RECALL_MAP": "0",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(server, "_BACKGROUND_DECAYED_EMBEDDING_PURGE_HANDOFF_SECONDS", 0.002)

    db_path = tmp_path / "sweep_decayed.sqlite3"
    with MemoryStore(db_path) as seed:
        seed.create_node(
            level="trace",
            content="active lighthouse battery replacement checklist",
            context={"scope": SCOPE},
        )

    mcp = create_mcp_server(db_path, mcp_factory=FakeMCP)
    try:
        assert mcp.auto_consolidation._thread is None
        old_sweep_ts = (datetime.now(UTC) - timedelta(hours=2)).isoformat(timespec="seconds").replace("+00:00", "Z")

        # 1. Sweep with decayed_count == 0 must not trigger background purge.
        mcp.memory_store.set_kv("last_decay_sweep_at", old_sweep_ts)
        res = mcp.tools["memory_recall"]("lighthouse battery replacement", scope=SCOPE)
        assert res["auto_decay"] is not None and res["auto_decay"]["decayed_count"] == 0
        assert mcp.auto_consolidation._thread is None

        # 2. Sweep with decayed_count > 0 requests background purge (off foreground) and drains any leftover rows.
        embedder = LocalEmbeddingModel(backend="hash")
        stale = mcp.memory_store.create_node(
            level="trace",
            content="expired superseded telemetry note scheduled for decay",
            embedding=list(embedder.embed("expired superseded telemetry note")),
            context={"scope": SCOPE},
        )
        leftover = mcp.memory_store.create_node(
            level="trace",
            content="leftover historical decayed embedding row to drain after sweep",
            embedding=list(embedder.embed("leftover historical decayed embedding")),
            context={"scope": SCOPE},
        )
        # Age stale trace past trace TTL (> 365 days) and leave leftover marked decayed with chunks intact.
        ancient_ts = (datetime.now(UTC) - timedelta(days=400)).isoformat(timespec="seconds").replace("+00:00", "Z")
        with mcp.memory_store.connection:
            mcp.memory_store.connection.execute(
                "UPDATE nodes SET timestamp = ?, created_at = ?, updated_at = ?, last_accessed = ? WHERE id = ?",
                (ancient_ts, ancient_ts, ancient_ts, ancient_ts, stale.id),
            )
            mcp.memory_store.connection.execute(
                "UPDATE nodes SET decayed = 1, decay_reason = 'historical' WHERE id = ?",
                (leftover.id,),
            )
        assert _decayed_embedding_counts(mcp.memory_store)[0] >= 1

        purge_threads: list[int] = []
        orig_purge = mcp.memory_store.purge_decayed_embeddings

        def wrapped_purge(*args: Any, **kwargs: Any) -> dict[str, int]:
            purge_threads.append(threading.get_ident())
            return orig_purge(*args, **kwargs)

        monkeypatch.setattr(mcp.memory_store, "purge_decayed_embeddings", wrapped_purge)
        mcp.memory_store.set_kv("last_decay_sweep_at", old_sweep_ts)
        fg_thread = threading.get_ident()
        recalled = mcp.tools["memory_recall"]("lighthouse battery replacement", scope=SCOPE)
        assert recalled["auto_decay"] is not None and recalled["auto_decay"]["decayed_count"] >= 1

        assert mcp.auto_consolidation.wait_decayed_embedding_purge_idle(timeout=5)
        assert purge_threads and all(tid != fg_thread for tid in purge_threads)
        assert _decayed_embedding_counts(mcp.memory_store) == (0, 0)
        assert mcp.auto_consolidation.decayed_embedding_purge_status()["last_outcome"] == "done"

        # 3. memory_remember also triggers background purge when its decay sweep decays a node.
        stale2 = mcp.memory_store.create_node(
            level="trace",
            content="second expired telemetry note for remember sweep",
            embedding=list(embedder.embed("second expired telemetry note")),
            context={"scope": SCOPE},
        )
        leftover2 = mcp.memory_store.create_node(
            level="trace",
            content="second leftover historical decayed row for remember sweep",
            embedding=list(embedder.embed("second leftover historical decayed row")),
            context={"scope": SCOPE},
        )
        with mcp.memory_store.connection:
            mcp.memory_store.connection.execute(
                "UPDATE nodes SET timestamp = ?, created_at = ?, updated_at = ?, last_accessed = ? WHERE id = ?",
                (ancient_ts, ancient_ts, ancient_ts, ancient_ts, stale2.id),
            )
            mcp.memory_store.connection.execute(
                "UPDATE nodes SET decayed = 1, decay_reason = 'historical' WHERE id = ?",
                (leftover2.id,),
            )
        mcp.memory_store.set_kv("last_decay_sweep_at", old_sweep_ts)
        remembered = mcp.tools["memory_remember"](
            "fresh lighthouse battery maintenance entry",
            context={"scope": SCOPE},
        )
        assert remembered["auto_decay"] is not None and remembered["auto_decay"]["decayed_count"] >= 1
        assert mcp.auto_consolidation.wait_decayed_embedding_purge_idle(timeout=5)
        assert _decayed_embedding_counts(mcp.memory_store) == (0, 0)
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()
