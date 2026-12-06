"""Query-anchor writers return the row their write persisted.

Each INSERT/UPDATE already produces the stored row. A post-write readback adds
one SELECT per anchor insert, reinforcement, decay and credited lookup edge, so
the RETURNING row must equal an independent read in every form, including
timestamps, vectors and counters, and the write path must not issue a SELECT of
its own.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from living_memory.storage import MemoryStore

SCOPE = "project:anchor-writes"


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


def _warm_schema_probe(store: MemoryStore) -> None:
    """Cache the v7 table probe so only the writer's own SQL is traced."""

    assert store.get_query_anchor("missing") is None


def _assert_single_write(statements: list[str], marker: str) -> None:
    """One logical write; triggers may repeat its text in the trace callback."""

    assert len({statement.strip() for statement in statements if marker in statement}) == 1


def _insert_anchor(
    store: MemoryStore, *, anchor_id: str = "anchor", embedding: tuple[float, ...] = (0.5, -0.25)
):
    return store.insert_query_anchor(
        scope=SCOPE,
        query="how to deploy",
        fingerprint="deploy-fingerprint",
        embedding=list(embedding),
        now="2026-12-06T00:00:00Z",
        usefulness_score=0.2,
        anchor_id=anchor_id,
    )


def _edge_rows(store: MemoryStore, anchor_id: str, target_id: str):
    return store.list_query_anchor_edges(anchor_id=anchor_id, target_id=target_id)


def test_insert_query_anchor_returns_the_persisted_row_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _warm_schema_probe(store)
        inserted, statements = _trace_statements(
            store,
            lambda: store.insert_query_anchor(
                scope=SCOPE,
                query="how to deploy",
                fingerprint="deploy-fingerprint",
                embedding=[0.5, -0.25, 0.125],
                now="2026-12-06T00:00:00Z",
                usefulness_score=0.4,
                anchor_id="anchor-insert",
            ),
        )
        _assert_no_select(statements)
        _assert_single_write(statements, "INSERT INTO query_anchors")

        persisted = store.get_query_anchor("anchor-insert")
        assert inserted == persisted
        assert inserted.embedding == (0.5, -0.25, 0.125)
        assert inserted.dimensions == 3
        assert inserted.reinforcement_count == 0
        assert inserted.usefulness_score == pytest.approx(0.4)
        assert inserted.created_at == inserted.updated_at == "2026-12-06T00:00:00Z"


def test_reinforce_query_anchor_returns_the_persisted_row_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        anchor = _insert_anchor(store)
        store.decay_query_anchor(anchor.id, "retired", now="2026-12-06T00:30:00Z")
        _warm_schema_probe(store)

        reinforced, statements = _trace_statements(
            store,
            lambda: store.reinforce_query_anchor(
                anchor.id, now="2026-12-06T01:00:00Z", usefulness_delta=0.15
            ),
        )
        _assert_no_select(statements)
        _assert_single_write(statements, "UPDATE query_anchors")

        persisted = store.get_query_anchor(anchor.id)
        assert reinforced == persisted
        assert reinforced.reinforcement_count == 1
        assert reinforced.usefulness_score == pytest.approx(0.35)
        assert reinforced.decayed is False
        assert reinforced.decay_reason is None
        assert reinforced.updated_at == reinforced.last_matched_at == "2026-12-06T01:00:00Z"
        assert reinforced.embedding == anchor.embedding
        assert reinforced.first_seen == anchor.first_seen


def test_decay_query_anchor_returns_the_persisted_row_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        anchor = _insert_anchor(store)
        _warm_schema_probe(store)

        decayed, statements = _trace_statements(
            store,
            lambda: store.decay_query_anchor(
                anchor.id, "inactive", now="2026-12-06T02:00:00Z"
            ),
        )
        _assert_no_select(statements)
        _assert_single_write(statements, "UPDATE query_anchors")

        persisted = store.get_query_anchor(anchor.id)
        assert decayed == persisted
        assert decayed.decayed is True
        assert decayed.decay_reason == "inactive"
        assert decayed.updated_at == "2026-12-06T02:00:00Z"
        assert decayed.last_matched_at == anchor.last_matched_at
        assert decayed.embedding == anchor.embedding


def test_reinforce_and_decay_of_a_missing_anchor_return_none_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _warm_schema_probe(store)

        reinforced, reinforced_statements = _trace_statements(
            store,
            lambda: store.reinforce_query_anchor("missing", now="2026-12-06T03:00:00Z"),
        )
        _assert_no_select(reinforced_statements)
        assert reinforced is None

        decayed, decayed_statements = _trace_statements(
            store,
            lambda: store.decay_query_anchor(
                "missing", "inactive", now="2026-12-06T03:00:00Z"
            ),
        )
        _assert_no_select(decayed_statements)
        assert decayed is None


def test_edge_insert_returns_the_persisted_row_without_select(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        anchor = _insert_anchor(store)
        target = store.append_trace("anchor target", {"scope": SCOPE})
        _warm_schema_probe(store)

        edge, statements = _trace_statements(
            store,
            lambda: store.upsert_query_anchor_edge(
                anchor.id, target.id, weight=0.4, now="2026-12-06T04:00:00Z"
            ),
        )
        _assert_no_select(statements)
        _assert_single_write(statements, "INSERT INTO query_anchor_edges")

        persisted = _edge_rows(store, anchor.id, target.id)
        assert persisted == [edge]
        assert edge.hits == 1
        assert edge.weight == pytest.approx(0.4)
        assert edge.created_at == edge.updated_at == "2026-12-06T04:00:00Z"


def test_edge_conflict_update_returns_the_persisted_row_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        anchor = _insert_anchor(store)
        target = store.append_trace("anchor target", {"scope": SCOPE})
        store.upsert_query_anchor_edge(
            anchor.id, target.id, weight=0.4, now="2026-12-06T04:00:00Z"
        )
        _warm_schema_probe(store)

        edge, statements = _trace_statements(
            store,
            lambda: store.upsert_query_anchor_edge(
                anchor.id, target.id, weight=0.9, now="2026-12-06T05:00:00Z"
            ),
        )
        _assert_no_select(statements)
        _assert_single_write(statements, "INSERT INTO query_anchor_edges")

        persisted = _edge_rows(store, anchor.id, target.id)
        assert persisted == [edge]
        assert edge.hits == 2
        assert edge.weight == pytest.approx(1.0)
        assert edge.created_at == "2026-12-06T04:00:00Z"
        assert edge.updated_at == "2026-12-06T05:00:00Z"
