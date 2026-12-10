"""Background runner for the consolidation pass a write makes due.

The write path only schedules; one worker thread per server runs the passes.
Durable requests are merged before admission and settled after completion.
A later committed write retries failed reads, snapshot saves or startup;
server start resumes durable pending work.

Guarantees:

- One pass per scope at a time. A scope made due while queued joins that pass;
  while running it is coalesced into a single follow-up pass.
- A failed pass loses no writes (the traces were committed before the pass was
  scheduled) and does not leave the scope without a next pass: it is retried
  after a back-off, and the pending mark is persisted, so a pass that never
  finished — failed or killed with the process — is resumed by the next server
  start.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

__all__ = [
    "PENDING_KV_KEY",
    "AutoConsolidationScheduler",
]

PENDING_KV_KEY = "auto_consolidation_pending"
DEFAULT_RETRY_DELAYS: tuple[float, ...] = (30.0, 300.0, 1800.0)

_LOG = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


# A single mark also covers the original scope -> timestamp representation.
_Pending = dict[str, str | list[str]]


def _read_pending(raw: str | None) -> _Pending:
    pending = json.loads(raw) if raw is not None else {}
    if not isinstance(pending, dict) or not all(
        isinstance(value, str)
        or (isinstance(value, list) and value and all(isinstance(mark, str) for mark in value))
        for value in pending.values()
    ):
        raise ValueError("invalid pending auto-consolidation marks")
    return pending


def _marks(value: str | list[str]) -> set[str]:
    return {value} if isinstance(value, str) else set(value)


def _merge_pending(current: _Pending, previous: _Pending, desired: _Pending) -> _Pending:
    """Apply only this scheduler's changes to the marks still in the store."""

    for scope in previous.keys() | desired.keys():
        if previous.get(scope) == desired.get(scope):
            continue
        marks = _marks(current.get(scope, [])) - _marks(previous.get(scope, []))
        marks.update(_marks(desired.get(scope, [])))
        if marks:
            current[scope] = marks.pop() if len(marks) == 1 else sorted(marks)
        else:
            current.pop(scope, None)
    return current


@dataclass(frozen=True)
class _QueuedPass:
    # An accepted pass can retain its backoff while a new request awaits save.
    ready_at: float | None = None
    requested_at: float | None = None


class AutoConsolidationScheduler:
    """Queue of due scopes drained by one daemon worker thread.

    ``run_pass(scope)`` performs the pass and returns its summary dict; it owns
    its own locking. ``load_pending`` / ``save_pending`` persist the set of
    scopes whose pass has not completed yet (a JSON object in the store's kv,
    through the server's lock); either may be ``None`` for an in-memory queue.
    ``persist_guard`` is held around the initial read and every save, snapshot
    included, so pending state cannot be overwritten before it is loaded or
    saves land out of order. Shared stores supply a write transaction around
    the read, merge and save across independent connections.
    """

    def __init__(
        self,
        run_pass: Callable[[str], dict[str, Any]],
        *,
        load_pending: Callable[[], str | None] | None = None,
        save_pending: Callable[[str], None] | None = None,
        persist_guard: Any | None = None,
        pending_transaction: Callable[[], AbstractContextManager[None]] = nullcontext,
        retry_delays: Iterable[float] = DEFAULT_RETRY_DELAYS,
        clock: Callable[[], float] = time.monotonic,
        drain_anchors: Callable[[], str] | None = None,
        anchor_handoff_seconds: float = 0.01,
        max_anchor_stalls: int = 2,
        prune_session_weights: Callable[[], tuple[str, float | None] | str] | None = None,
        session_weight_handoff_seconds: float = 0.01,
    ) -> None:
        self._run_pass = run_pass
        self._load_pending = load_pending
        self._save_pending = save_pending
        self._pending_transaction = pending_transaction
        self._pending_loaded = load_pending is None
        self._persist_guard = persist_guard if persist_guard is not None else threading.RLock()
        self._retry_delays = tuple(float(delay) for delay in retry_delays)
        self._clock = clock
        self._drain_anchors = drain_anchors
        self._anchor_handoff_seconds = max(0.0, float(anchor_handoff_seconds))
        self._max_anchor_stalls = max(1, int(max_anchor_stalls))
        self._prune_session_weights = prune_session_weights
        self._session_weight_handoff_seconds = max(0.0, float(session_weight_handoff_seconds))
        self._cond = threading.Condition()
        # Accepted readiness and unsaved request time; insertion order is FIFO.
        self._queue: dict[str, _QueuedPass] = {}
        # Local desired marks and the last successfully loaded or saved local view.
        self._desired: _Pending = {}
        self._saved: _Pending = {}
        # The current snapshot still needs saving, including completed removals.
        self._pending_dirty = False
        self._attempts: dict[str, int] = {}
        self._running: str | None = None
        self._last: dict[str, dict[str, Any]] = {}
        self._passes_completed = 0
        self._anchor_drain_needed = False
        self._anchor_drain_running = False
        self._anchor_drain_generation = 0
        self._anchor_drain_next_at: float | None = None
        self._anchor_drain_batches = 0
        self._anchor_drain_stalls = 0
        self._anchor_drain_last_outcome: str | None = None
        self._session_weight_prune_needed = False
        self._session_weight_prune_running = False
        self._session_weight_prune_generation = 0
        self._session_weight_prune_next_at: float | None = None
        self._session_weight_prune_scheduled_at: float | None = None
        self._session_weight_prune_batches = 0
        self._session_weight_prune_last_outcome: str | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    # -- write-path side -------------------------------------------------

    def record_request(self, scope: str, mark: str) -> None:
        """Write a request in the caller's knowledge transaction, without admitting it.

        The caller holds the store guard through commit and local admission.
        Replace only marks this instance owns. A peer settling an older mark
        must leave this write pending.
        """
        with self._persist_guard, self._cond:
            if self._load_pending is None or self._save_pending is None:
                raise RuntimeError("recording a transactional request requires a pending store")
            self._load_and_merge_pending()
            current = _read_pending(self._load_pending())
            previous = {scope: self._saved[scope]} if scope in self._saved else {}
            pending = _merge_pending(current, previous, {scope: mark})
            self._save_pending(json.dumps(pending, sort_keys=True))

    def request(
        self, scope: str, *, trace_count: int | None = None, committed_mark: str | None = None,
    ) -> dict[str, Any]:
        """Schedule a pass for ``scope`` and return at once.

        The returned dict is what the write reports: the pass is scheduled,
        not run. ``coalesced`` says the request merged into a pass that was
        already queued or is running (a running pass is followed by exactly
        one more).
        """

        # Requests survive save failure, but only saved requests become ready.
        # The store's guard always precedes the condition.
        with self._persist_guard, self._cond:
            coalesced = self._enqueue(scope, committed_mark or uuid4().hex)
            if committed_mark is not None:
                self._saved[scope] = committed_mark
            if committed_mark is None or self._pending_dirty:
                self._save_and_admit()
            else:
                self._admit_requests()
            worker_started = self._ensure_worker()
            self._cond.notify_all()
        report: dict[str, Any] = {
            "status": "scheduled",
            "scope": scope,
            "coalesced": coalesced,
        }
        if trace_count is not None:
            report["trace_count"] = trace_count
        if not worker_started:
            report["worker_start_pending"] = True
        return report

    def defer_request(self, scope: str) -> None:
        """Keep a committed write's failed mark for the next ordinary save attempt."""
        with self._persist_guard, self._cond:
            self._enqueue(scope, uuid4().hex)
            self._pending_dirty = True

    def _enqueue(self, scope: str, mark: str) -> bool:
        if self._closed:
            raise RuntimeError("auto-consolidation scheduler is closed")
        coalesced = scope in self._queue or self._running == scope
        queued = self._queue.get(scope, _QueuedPass())
        self._queue[scope] = _QueuedPass(
            ready_at=queued.ready_at,
            requested_at=queued.requested_at if queued.requested_at is not None else self._clock(),
        )
        self._desired[scope] = mark
        return coalesced

    def retry_pending(self) -> None:
        """Recover unread pending work, retry saves or restart a missing worker.

        Ordinary writes may call this even when they make no new pass due.
        Only an unsaved due request can override an accepted retry's backoff.
        """

        with self._persist_guard, self._cond:
            if self._closed:
                return
            self._load_and_merge_pending()
            if not self._pending_dirty:
                if not self._queue:
                    return
                if (
                    self._thread is not None and self._thread.is_alive()
                    and all(queued.requested_at is None for queued in self._queue.values())
                ):
                    return
            self._save_and_admit()
            if self._queue:
                self._ensure_worker()
            self._cond.notify_all()

    def resume(self) -> list[str]:
        """Load pending work and retry admission or startup. Return queued scopes."""

        if self._load_pending is None:
            return []
        with self._persist_guard, self._cond:
            if self._closed:
                return []
            try:
                self._load_and_merge_pending()
                scopes = list(self._queue)
                if scopes or self._pending_dirty:
                    self._save_and_admit()
                    if scopes:
                        self._ensure_worker()
                    self._cond.notify_all()
            except Exception:
                _LOG.warning("could not resume pending auto-consolidation scopes", exc_info=True)
                return []
        return scopes

    def request_anchor_drain(self) -> bool:
        """Wake the shared worker to drain pending query anchors until exhausted."""

        if self._drain_anchors is None:
            return False
        with self._cond:
            if self._closed:
                return False
            self._anchor_drain_generation += 1
            self._anchor_drain_needed = True
            self._anchor_drain_stalls = 0
            self._anchor_drain_next_at = None
            started = self._ensure_worker()
            self._cond.notify_all()
            return started

    def request_session_weight_prune(self) -> bool:
        """Wake the shared worker to drain stale ``session:*`` weights in batches."""

        if self._prune_session_weights is None:
            return False
        with self._cond:
            if self._closed:
                return False
            self._session_weight_prune_generation += 1
            self._session_weight_prune_needed = True
            self._session_weight_prune_next_at = None
            self._session_weight_prune_scheduled_at = None
            started = self._ensure_worker()
            self._cond.notify_all()
            return started

    def schedule_session_weight_prune(self, delay_seconds: float) -> bool:
        """Schedule a future background check for stale ``session:*`` weights."""

        if self._prune_session_weights is None:
            return False
        delay = max(0.0, float(delay_seconds))
        if delay <= 0.0:
            return self.request_session_weight_prune()
        with self._cond:
            if self._closed:
                return False
            if self._session_weight_prune_needed:
                return self._ensure_worker()
            target = self._clock() + delay
            if (
                self._session_weight_prune_scheduled_at is None
                or target < self._session_weight_prune_scheduled_at
            ):
                self._session_weight_prune_scheduled_at = target
            started = self._ensure_worker()
            self._cond.notify_all()
            return started

    # -- observation -----------------------------------------------------

    def status(self) -> dict[str, Any]:
        with self._cond:
            return {
                "running": self._running,
                "queued": list(self._queue),
                "passes_completed": self._passes_completed,
                "pending_save": self._pending_dirty,
                "last": {scope: dict(entry) for scope, entry in self._last.items()},
            }

    def anchor_drain_status(self) -> dict[str, Any]:
        with self._cond:
            return {
                "running": self._anchor_drain_running,
                "needed": self._anchor_drain_needed,
                "batches_completed": self._anchor_drain_batches,
                "last_outcome": self._anchor_drain_last_outcome,
            }

    def session_weight_prune_status(self) -> dict[str, Any]:
        with self._cond:
            return {
                "running": self._session_weight_prune_running,
                "needed": self._session_weight_prune_needed,
                "scheduled": self._session_weight_prune_scheduled_at is not None,
                "batches_completed": self._session_weight_prune_batches,
                "last_outcome": self._session_weight_prune_last_outcome,
            }

    def last_result(self, scope: str) -> dict[str, Any] | None:
        with self._cond:
            entry = self._last.get(scope)
            return dict(entry) if entry is not None else None

    def wait_anchor_drain_idle(self, timeout: float | None = None) -> bool:
        """Block until background anchor draining is quiescent."""

        deadline = None if timeout is None else self._clock() + timeout
        with self._cond:
            while True:
                if not self._anchor_drain_running and not self._anchor_drain_needed:
                    return True
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining if remaining is not None else 1.0)

    def wait_session_weight_prune_idle(self, timeout: float | None = None) -> bool:
        """Block until active background ``session:*`` weight draining is quiescent."""

        deadline = None if timeout is None else self._clock() + timeout
        with self._cond:
            while True:
                if not self._session_weight_prune_running and not self._session_weight_prune_needed:
                    return True
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining if remaining is not None else 1.0)

    def wait_idle(self, timeout: float | None = None, *, include_retries: bool = False) -> bool:
        """Block until no pass runs and no request or snapshot awaits work.

        Accepted passes waiting out a retry back-off count as idle unless
        ``include_retries``. Unsaved settlement is never idle; a later write
        retries its save without rerunning the completed pass. Returns False
        on timeout.
        """

        deadline = None if timeout is None else self._clock() + timeout
        with self._cond:
            while True:
                if (
                    self._running is None and not self._pending_dirty
                    and not self._ready_or_waiting(include_retries)
                ):
                    return True
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining if remaining is not None else 1.0)

    def close(self, timeout: float | None = 5.0) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    # -- worker ----------------------------------------------------------

    def _ready_or_waiting(self, include_retries: bool) -> bool:
        if include_retries:
            return bool(self._queue)
        now = self._clock()
        return any(
            queued.requested_at is not None
            or (queued.ready_at is not None and queued.ready_at <= now)
            or scope not in self._attempts
            for scope, queued in self._queue.items()
        )

    def _ensure_worker(self) -> bool:
        if self._closed:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        try:
            thread = threading.Thread(
                target=self._work,
                name="living-memory-auto-consolidation",
                daemon=True,
            )
            thread.start()
        except Exception:
            _LOG.warning("could not start auto-consolidation worker; scopes remain pending", exc_info=True)
            return False
        # Only started threads may be joined by close(). A failed start leaves
        # the queue intact for a later write or resume, without a retry loop.
        self._thread = thread
        return True

    def _next_work(self) -> tuple[str, Any] | None:
        """Return the next ready consolidation, anchor-drain, or session-weight task."""

        with self._cond:
            while not self._closed:
                now = self._clock()
                for scope, queued in self._queue.items():
                    if queued.ready_at is not None and queued.ready_at <= now:
                        # This accepted pass also covers requests made before
                        # it starts, even if their coalesced save failed.
                        del self._queue[scope]
                        self._running = scope
                        return ("consolidate", scope)
                if self._anchor_drain_needed and self._drain_anchors is not None:
                    if self._anchor_drain_next_at is None or self._anchor_drain_next_at <= now:
                        self._anchor_drain_running = True
                        return ("anchors", self._anchor_drain_generation)
                if self._prune_session_weights is not None:
                    if self._session_weight_prune_needed:
                        if (
                            self._session_weight_prune_next_at is None
                            or self._session_weight_prune_next_at <= now
                        ):
                            self._session_weight_prune_running = True
                            return ("session_weights", self._session_weight_prune_generation)
                    elif (
                        self._session_weight_prune_scheduled_at is not None
                        and self._session_weight_prune_scheduled_at <= now
                    ):
                        self._session_weight_prune_scheduled_at = None
                        self._session_weight_prune_needed = True
                        self._session_weight_prune_next_at = None
                        self._session_weight_prune_running = True
                        return ("session_weights", self._session_weight_prune_generation)
                wake_times = [
                    queued.ready_at for queued in self._queue.values() if queued.ready_at is not None
                ]
                if (
                    self._anchor_drain_needed
                    and self._drain_anchors is not None
                    and self._anchor_drain_next_at is not None
                ):
                    wake_times.append(self._anchor_drain_next_at)
                if self._prune_session_weights is not None:
                    if (
                        self._session_weight_prune_needed
                        and self._session_weight_prune_next_at is not None
                    ):
                        wake_times.append(self._session_weight_prune_next_at)
                    elif (
                        not self._session_weight_prune_needed
                        and self._session_weight_prune_scheduled_at is not None
                    ):
                        wake_times.append(self._session_weight_prune_scheduled_at)
                wake = min(wake_times, default=None)
                self._cond.wait(timeout=None if wake is None else max(0.0, wake - now))
            return None

    def _work(self) -> None:
        while True:
            item = self._next_work()
            if item is None:
                return
            kind, payload = item
            if kind == "anchors":
                assert self._drain_anchors is not None
                try:
                    outcome = self._drain_anchors()
                except Exception:
                    if not self._closed:
                        _LOG.warning("background query-anchor refresh failed", exc_info=True)
                    self._finish_anchor_batch("error", payload)
                else:
                    self._finish_anchor_batch(outcome, payload)
                continue
            if kind == "session_weights":
                assert self._prune_session_weights is not None
                try:
                    result = self._prune_session_weights()
                except Exception:
                    if not self._closed:
                        _LOG.warning("background session retrieval-weight prune failed", exc_info=True)
                    self._finish_session_weight_batch("error", None, payload)
                else:
                    if isinstance(result, tuple):
                        outcome, next_delay = result
                    else:
                        outcome, next_delay = result, None
                    self._finish_session_weight_batch(outcome, next_delay, payload)
                continue
            scope = payload
            started = self._clock()
            started_at = _utc_now()
            try:
                summary = self._run_pass(scope)
            except Exception as exc:  # the worker must outlive any one pass
                _LOG.warning("auto-consolidation of %s failed", scope, exc_info=True)
                self._finish_failed(scope, exc, started, started_at)
            else:
                self._finish_ok(scope, summary, started, started_at)

    def _finish_session_weight_batch(
        self, outcome: str, next_delay: float | None, generation: int,
    ) -> None:
        with self._cond:
            self._session_weight_prune_running = False
            self._session_weight_prune_last_outcome = outcome
            if outcome == "more":
                self._session_weight_prune_batches += 1
                self._session_weight_prune_next_at = (
                    self._clock() + self._session_weight_handoff_seconds
                    if self._session_weight_handoff_seconds > 0.0
                    else None
                )
            else:
                if outcome == "done":
                    self._session_weight_prune_batches += 1
                if self._session_weight_prune_generation == generation:
                    self._session_weight_prune_needed = False
                    self._session_weight_prune_next_at = None
                    if next_delay is not None:
                        target = self._clock() + max(0.0, float(next_delay))
                        if (
                            self._session_weight_prune_scheduled_at is None
                            or target < self._session_weight_prune_scheduled_at
                        ):
                            self._session_weight_prune_scheduled_at = target
                else:
                    self._session_weight_prune_next_at = None
            self._cond.notify_all()

    def _finish_anchor_batch(self, outcome: str, generation: int) -> None:
        with self._cond:
            self._anchor_drain_running = False
            self._anchor_drain_last_outcome = outcome
            if outcome == "more":
                self._anchor_drain_batches += 1
                self._anchor_drain_stalls = 0
                self._anchor_drain_next_at = (
                    self._clock() + self._anchor_handoff_seconds
                    if self._anchor_handoff_seconds > 0.0
                    else None
                )
            elif outcome == "stalled":
                self._anchor_drain_stalls += 1
                if (
                    self._anchor_drain_stalls >= self._max_anchor_stalls
                    and self._anchor_drain_generation == generation
                ):
                    self._anchor_drain_needed = False
                    self._anchor_drain_next_at = None
                else:
                    self._anchor_drain_next_at = (
                        self._clock() + self._anchor_handoff_seconds
                        if self._anchor_handoff_seconds > 0.0
                        else None
                    )
            else:
                if self._anchor_drain_generation == generation:
                    self._anchor_drain_needed = False
                self._anchor_drain_next_at = None
            self._cond.notify_all()

    def _finish_ok(
        self, scope: str, summary: dict[str, Any], started: float, started_at: str
    ) -> None:
        with self._cond:
            self._attempts.pop(scope, None)
            self._passes_completed += 1
            self._last[scope] = {
                "status": "completed",
                "started_at": started_at,
                "finished_at": _utc_now(),
                "duration_seconds": round(self._clock() - started, 3),
                "summary": summary,
            }
            persist = False
            if scope not in self._queue:
                # Only a pass that started after the last request settles it.
                persist = self._desired.pop(scope, None) is not None
                if persist:
                    self._pending_dirty = True
        if persist:
            self._persist()
        # Pass completion and durable settlement are separate: a failed save
        # leaves pending work for ordinary recovery, not another pass.
        with self._cond:
            self._running = None
            self._cond.notify_all()

    def _finish_failed(
        self, scope: str, exc: BaseException, started: float, started_at: str
    ) -> None:
        with self._cond:
            self._running = None
            attempt = self._attempts.get(scope, 0) + 1
            self._attempts[scope] = attempt
            retry_in: float | None = None
            queued = self._queue.get(scope, _QueuedPass())
            if queued.ready_at is None and attempt <= len(self._retry_delays):
                retry_in = self._retry_delays[attempt - 1]
                self._queue[scope] = _QueuedPass(
                    ready_at=self._clock() + retry_in,
                    requested_at=queued.requested_at,
                )
            self._last[scope] = {
                "status": "failed",
                "started_at": started_at,
                "finished_at": _utc_now(),
                "duration_seconds": round(self._clock() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "attempt": attempt,
                "retry_in_seconds": retry_in,
            }
            # The persisted mark stays: a restart resumes the scope even when
            # the in-process retries are exhausted.
            self._cond.notify_all()

    def _load_and_merge_pending(self) -> None:
        """Initialize once under guard and condition, retaining unread state on failure."""

        if self._pending_loaded:
            return
        stored = _read_pending(self._load_pending())
        self._saved = stored
        for scope, marks in stored.items():
            self._desired.setdefault(scope, marks)
            self._queue.setdefault(scope, _QueuedPass(requested_at=self._clock()))
        self._pending_loaded = True

    def _save_and_admit(self) -> None:
        """Save and admit requests with both the guard and condition held."""

        self._pending_dirty = True
        self._load_and_merge_pending()
        if self._save_pending is not None:
            with self._pending_transaction():
                pending = self._desired
                if self._load_pending is not None:
                    pending = _merge_pending(
                        _read_pending(self._load_pending()), self._saved, self._desired
                    )
                self._save_pending(json.dumps(pending, sort_keys=True))
            self._saved = self._desired.copy()
        self._pending_dirty = False
        self._admit_requests()

    def _admit_requests(self) -> None:
        for scope, queued in self._queue.items():
            if queued.requested_at is not None:
                # A saved due request overrides backoff and starts a fresh pass.
                ready_at = queued.requested_at
                if queued.ready_at is not None:
                    ready_at = min(ready_at, queued.ready_at)
                self._queue[scope] = _QueuedPass(ready_at=ready_at)
                self._attempts.pop(scope, None)

    def _persist(self) -> None:
        """Save the current pending set and admit any requests it includes.

        Lock order is guard first, then ``_cond``:
        the write path calls in holding the guard already, and the worker
        never holds ``_cond`` while taking the guard.
        """

        with self._persist_guard, self._cond:
            try:
                self._save_and_admit()
            except Exception:
                _LOG.warning(
                    "could not persist pending auto-consolidation scopes", exc_info=True
                )
