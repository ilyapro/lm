"""``set_retrieval_weights`` returns the row its UPSERT persisted.

The UPSERT already produces the stored values. A post-commit readback adds one
SELECT per credited lookup result, so the RETURNING row must equal an
independent read in both insert and conflict-update form, and the write path
must not issue a SELECT of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from living_memory.storage import MemoryStore


def _trace_statements(store: MemoryStore, action: Callable[[], Any]) -> tuple[Any, list[str]]:
    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        return action(), statements
    finally:
        store.connection.set_trace_callback(None)


def _assert_no_select(statements: list[str]) -> None:
    assert not [
        statement
        for statement in statements
        if statement.lstrip().upper().startswith("SELECT")
    ]


def test_set_retrieval_weights_insert_returns_the_persisted_row_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        inserted, statements = _trace_statements(
            store,
            lambda: store.set_retrieval_weights(
                "project:insert", bm25=0.5, vector=0.3, graph=0.2, learning_rate=0.17
            ),
        )
        _assert_no_select(statements)
        assert sum("INSERT INTO retrieval_weights" in sql for sql in statements) == 1
        assert inserted == store.get_retrieval_weights("project:insert")


def test_set_retrieval_weights_conflict_update_returns_the_persisted_row_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        store.set_retrieval_weights(
            "project:update", bm25=0.4, vector=0.4, graph=0.2, learning_rate=0.17
        )
        updated, statements = _trace_statements(
            store,
            lambda: store.set_retrieval_weights(
                "project:update", bm25=0.7, vector=0.2, graph=0.1, learning_rate=0.23
            ),
        )
        _assert_no_select(statements)
        assert sum("INSERT INTO retrieval_weights" in sql for sql in statements) == 1
        assert updated == store.get_retrieval_weights("project:update")
        assert (
            updated.bm25, updated.vector, updated.graph, updated.learning_rate
        ) == pytest.approx((0.7, 0.2, 0.1, 0.23))
