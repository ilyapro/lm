"""Recall-event closure reuses the row its UPDATE persisted.

``mark_recall_event_feedback`` writes the three feedback columns itself, so the
UPDATE's ``RETURNING`` row is the authoritative post-write state. The identity
mode must not read ``feedback_trace_id`` back, and the full mode must not call
``get_recall_event`` for a row it just wrote. Both results still have to equal
an independent later read, keep stored results/JSON unchanged, and preserve the
endpoint check, missing-row ``KeyError`` and rollback behavior.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from living_memory.storage import MemoryStore

SCOPE = "project:recall-closure-returning"
REQUESTED_SCOPE = "project:recall-closure-requested"
QUERY = "cobalt certificate renewal"
CONTEXT = {"scope": SCOPE, "agent": "consumer", "task": "closure", "session_id": "closure-session"}
CONTENT = "Cobalt certificate renewal requires preserving the trusted issuer chain."
RECALL_MAP = {
    "clusters": [{"label": "cobalt", "members": ["placeholder"], "width": 2}],
    "more": 3,
}


def _trace_statements(
    store: MemoryStore, action: Callable[[], Any],
) -> tuple[Any, list[str]]:
    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        return action(), statements
    finally:
        store.connection.set_trace_callback(None)


def _update_index(statements: list[str]) -> int:
    return next(
        index
        for index, statement in enumerate(statements)
        if statement.lstrip().startswith("UPDATE recall_events")
    )


def _post_update_selects(statements: list[str]) -> list[str]:
    update_at = _update_index(statements)
    return [
        statement
        for statement in statements[update_at + 1:]
        if statement.lstrip().upper().startswith("SELECT")
    ]


def _seed(store: MemoryStore):
    source = store.append_trace(CONTENT, CONTEXT)
    event = store.record_recall_event(
        query=QUERY,
        scope=SCOPE,
        requested_scope=REQUESTED_SCOPE,
        resolved_scopes=[SCOPE, REQUESTED_SCOPE],
        ambient_context={
            **CONTEXT,
            "context_data": "z" * 4096,
            "nested": {"preserved": [1, 2, {"three": True}]},
        },
        depth="deep",
        max_results=7,
        results=[
            {
                "node_id": source.id,
                "bm25_score": 1.0,
                "vector_score": 0.25,
                "delivery": {"kind": "full"},
                "extra": {"preserved": [1, 2, 3]},
            },
        ],
        recall_map=RECALL_MAP,
    )
    return source, event


def _event_row(store: MemoryStore, event_id: str) -> dict[str, Any]:
    row = store.connection.execute(
        "SELECT * FROM recall_events WHERE id = ?", (event_id,),
    ).fetchone()
    assert row is not None
    return dict(row)


def _assert_only_feedback_columns_changed(
    before: dict[str, Any], after: dict[str, Any],
) -> None:
    feedback = {"feedback_applied", "feedback_trace_id", "feedback_applied_at"}
    assert {key: after[key] for key in before if key not in feedback} == {
        key: before[key] for key in before if key not in feedback
    }
    assert before["feedback_applied"] == 0 and after["feedback_applied"] == 1
    assert before["feedback_trace_id"] is None and after["feedback_trace_id"]
    assert before["feedback_applied_at"] is None and after["feedback_applied_at"]


def test_trace_id_only_reuses_the_update_row_without_readback(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        source, event = _seed(store)
        before = _event_row(store, event.id)

        result, statements = _trace_statements(
            store,
            lambda: store.mark_recall_event_feedback(
                event.id, source.id, trace_id_only=True,
            ),
        )

        update_at = _update_index(statements)
        assert _post_update_selects(statements) == []
        assert "RETURNING" in statements[update_at]
        assert "feedback_trace_id" in statements[update_at]
        closed = store.get_recall_event(event.id)
        assert closed is not None
        assert result == closed.feedback_trace_id == source.id
        _assert_only_feedback_columns_changed(before, _event_row(store, event.id))


def test_default_mode_decodes_the_update_row_without_readback(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        source, event = _seed(store)
        before = _event_row(store, event.id)

        result, statements = _trace_statements(
            store,
            lambda: store.mark_recall_event_feedback(event.id, source.id),
        )

        update_at = _update_index(statements)
        assert _post_update_selects(statements) == []
        assert "RETURNING" in statements[update_at]
        assert result == store.get_recall_event(event.id)
        assert result == replace(
            event,
            feedback_applied=True,
            feedback_trace_id=source.id,
            feedback_applied_at=result.feedback_applied_at,
        )
        assert result.results == event.results
        assert result.resolved_scopes == [SCOPE, REQUESTED_SCOPE]
        assert result.ambient_context["nested"] == {"preserved": [1, 2, {"three": True}]}
        _assert_only_feedback_columns_changed(before, _event_row(store, event.id))


@pytest.mark.parametrize("trace_id_only", [False, True])
def test_missing_trace_or_event_keeps_its_key_error_and_state(
    tmp_path: Path, trace_id_only: bool,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        source, event = _seed(store)
        before = list(store.connection.iterdump())

        _, statements = _trace_statements(
            store,
            lambda: _expect_key_error(
                store, event.id, "absent-trace", "absent-trace", trace_id_only,
            ),
        )
        assert not [s for s in statements if s.lstrip().startswith("UPDATE recall_events")]
        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before

        _, statements = _trace_statements(
            store,
            lambda: _expect_key_error(
                store, "absent-event", source.id, "absent-event", trace_id_only,
            ),
        )
        assert [s for s in statements if s.lstrip().startswith("UPDATE recall_events")]
        assert _post_update_selects(statements) == []
        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before


def _expect_key_error(
    store: MemoryStore, event_id: str, trace_id: str, missing: str,
    trace_id_only: bool,
) -> None:
    with pytest.raises(KeyError) as error:
        store.mark_recall_event_feedback(
            event_id, trace_id, trace_id_only=trace_id_only,
        )
    assert error.value.args == (missing,)


@pytest.mark.parametrize("trace_id_only", [False, True])
def test_projection_failure_rolls_back_the_closure(
    tmp_path: Path, trace_id_only: bool,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        source, event = _seed(store)
        before = list(store.connection.iterdump())

        def authorize(action: int, table: str | None, column: str | None, *_: Any) -> int:
            if (
                action == sqlite3.SQLITE_READ
                and table == "recall_events"
                and column == "feedback_trace_id"
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.connection.set_authorizer(authorize)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="recall_events.feedback_trace_id"):
                with store.transaction():
                    store.mark_recall_event_feedback(
                        event.id, source.id, trace_id_only=trace_id_only,
                    )
        finally:
            store.connection.set_authorizer(None)

        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before
        result = store.mark_recall_event_feedback(
            event.id, source.id, trace_id_only=trace_id_only,
        )
        closed = store.get_recall_event(event.id)
        assert closed is not None
        assert (result if trace_id_only else result.feedback_trace_id) == closed.feedback_trace_id


@pytest.mark.parametrize("trace_id_only", [False, True])
def test_trigger_modified_row_keeps_its_saved_attribution(
    tmp_path: Path, trace_id_only: bool,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        source, event = _seed(store)
        saved = store.append_trace("Persisted closure attribution.", CONTEXT,
                                   node_id="saved-attribution")
        # An AFTER trigger replaces the attribution after UPDATE's RETURNING
        # row is evaluated. The returned value must remain the saved one.
        store.connection.execute("""CREATE TRIGGER stored_attribution
            AFTER UPDATE OF feedback_applied_at ON recall_events
            BEGIN UPDATE recall_events SET feedback_trace_id = 'saved-attribution'
                WHERE id = NEW.id; END""")

        result = store.mark_recall_event_feedback(
            event.id, source.id, trace_id_only=trace_id_only,
        )

        closed = store.get_recall_event(event.id)
        assert closed is not None
        assert closed.feedback_trace_id == saved.id
        assert (result if trace_id_only else result.feedback_trace_id) == saved.id
