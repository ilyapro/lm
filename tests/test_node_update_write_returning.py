"""Node updates return the row their UPDATE persisted.

``update_node`` reads the caller's row once to validate and merge the change;
the UPDATE's own ``RETURNING *`` row is the authoritative post-write state.
A second full ``SELECT * FROM nodes WHERE id = ?`` readback costs one statement
per feedback/provenance update and must not exist. The returned Node must still
equal an independent later read for content, reconciled scope, JSON, statistics
and embedding/chunk state, and the error paths keep their old behavior.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from living_memory import storage
from living_memory.chunking import TextChunk, chunk_text
from living_memory.storage import MemoryStore

SCOPE = "project:update-returning"
LONG_CONTENT = " ".join(
    f"paragraph {index} describes a distinct step of the routing runbook "
    f"with enough words to fill out the token window properly"
    for index in range(60)
)


def _trace_statements(store: MemoryStore, action: Callable[[], Any]) -> tuple[Any, list[str]]:
    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        return action(), statements
    finally:
        store.connection.set_trace_callback(None)


def _full_identity_reads(statements: list[str]) -> list[str]:
    return [
        statement
        for statement in statements
        if statement.lstrip().startswith("SELECT * FROM nodes WHERE id =")
    ]


def _assert_update_returned_its_row(statements: list[str]) -> None:
    """Exactly the pre-update validation read, then no full post-write read."""

    assert len(_full_identity_reads(statements)) == 1
    update_at = next(
        index
        for index, statement in enumerate(statements)
        if statement.lstrip().startswith("UPDATE nodes SET")
    )
    assert "RETURNING *" in statements[update_at]
    assert not _full_identity_reads(statements[update_at + 1:])


def _create_node(store: MemoryStore, content: str = "cobalt routing ownership"):
    return store.create_node(
        level="concept",
        content=content,
        embedding=[1.0, 0.0],
        context={"scope": SCOPE, "agent": "author", "task": "amber"},
        provenance={"source_traces": ["source"], "corrections": [{"old": "before"}],
                    "strategy": "initial"},
        stats={"unique_agents": 2, "confidence": 0.8},
    )


def test_stats_update_returns_the_persisted_row_without_post_write_select(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = _create_node(store)
        store.get_node(node.id)  # warm schema probes before tracing

        updated, statements = _trace_statements(
            store,
            lambda: store.update_node(
                node.id, stats={"usefulness_score": 0.4, "access_count": 3},
            ),
        )

        _assert_update_returned_its_row(statements)
        assert updated == store.get_node(node.id)
        assert updated.usefulness_score == 0.4
        assert updated.access_count == 3
        assert updated.updated_at == "2030-01-01T00:00:00Z"


def test_content_provenance_and_reconciled_scope_return_the_persisted_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = _create_node(store)
        # The stored context names a different scope than the scope column;
        # the update reconciles the column, as it did before RETURNING.
        reconciled = {"scope": "project:reconciled", "agent": "author",
                      "task": "amber", "value": 1}
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET context = ? WHERE id = ?",
                (json.dumps(reconciled, sort_keys=True, separators=(",", ":")), node.id),
            )

        updated, statements = _trace_statements(
            store,
            lambda: store.update_node(
                node.id,
                content="violet garden ownership",
                provenance={"strategy": "revised", "value": True},
                stats={"usefulness_score": -0.25},
            ),
        )

        _assert_update_returned_its_row(statements)
        assert updated == store.get_node(node.id)
        assert updated.content == "violet garden ownership"
        assert updated.scope == "project:reconciled"
        assert updated.context == {**reconciled, "timestamp": node.timestamp}
        assert updated.usefulness_score == -0.25
        assert updated.provenance["strategy"] == "revised"
        assert updated.provenance["value"] is True
        assert updated.source_traces == ["source"]
        assert updated.corrections == [{"old": "before"}]


def test_prepared_chunks_and_representative_vector_return_the_persisted_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = _create_node(store, content="short old content")
        pairs = [
            (window, [float(window.chunk_index), 0.5, 0.25, 0.75])
            for window in chunk_text(LONG_CONTENT)
        ]
        assert len(pairs) > 1

        updated, statements = _trace_statements(
            store,
            lambda: store.update_node(
                node.id,
                content=LONG_CONTENT,
                representative_embedding=[0.125, 0.375],
                prepared_chunks=pairs,
            ),
        )

        _assert_update_returned_its_row(statements)
        assert updated == store.get_node(node.id)
        assert updated.content == LONG_CONTENT
        assert updated.embedding == [0.125, 0.375]
        chunks = store.list_node_chunks(node.id)
        fingerprint = storage._content_fingerprint(LONG_CONTENT)
        assert [
            (chunk.chunk_index, chunk.token_start, chunk.token_end,
             chunk.char_start, chunk.char_end, chunk.embedding)
            for chunk in chunks
        ] == [
            (window.chunk_index, window.token_start, window.token_end,
             window.char_start, window.char_end, vector)
            for window, vector in pairs
        ]
        assert {chunk.content_fingerprint for chunk in chunks} == {fingerprint}
        assert store.node_chunks_are_current(node.id)


def test_missing_and_append_only_errors_keep_validation_without_write(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        trace = store.append_trace("original trace content", {"scope": SCOPE})
        before = store.get_node(trace.id)
        assert before is not None

        statements: list[str] = []
        store.connection.set_trace_callback(statements.append)
        try:
            with pytest.raises(ValueError, match="append-only"):
                store.update_node(trace.id, content="replacement")
        finally:
            store.connection.set_trace_callback(None)
        assert len(_full_identity_reads(statements)) == 1
        assert not [s for s in statements if s.lstrip().startswith("UPDATE nodes SET")]
        assert store.get_node(trace.id) == before

        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            with pytest.raises(KeyError):
                store.update_node("missing")
        finally:
            store.connection.set_trace_callback(None)
        assert len(_full_identity_reads(statements)) == 1
        assert not [s for s in statements if s.lstrip().startswith("UPDATE nodes SET")]


def test_failed_prepared_chunks_roll_back_the_update(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = _create_node(store)
        before = store.get_node(node.id)
        chunks = store.list_node_chunks(node.id)
        misplaced = [(TextChunk("violet", 1, 0, 1, 0, 6), [1.0, 0.0])]

        with pytest.raises(ValueError, match="dense and ordered"):
            store.update_node(node.id, content="violet garden", prepared_chunks=misplaced)

        assert store.get_node(node.id) == before
        assert store.list_node_chunks(node.id) == chunks


def test_update_after_embedding_column_drop_returns_the_persisted_row(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = _create_node(store)
        assert store.drop_node_embedding_column() is True

        updated, statements = _trace_statements(
            store, lambda: store.update_node(node.id, stats={"usefulness_score": 0.6}),
        )

        _assert_update_returned_its_row(statements)
        assert updated == store.get_node(node.id)
        assert updated.usefulness_score == 0.6
        assert updated.embedding is None


def test_soft_delete_returns_its_own_row_across_a_second_commit(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as peer:
        node = _create_node(store)
        transaction = store.transaction
        committed = []

        @contextmanager
        def interleave():
            with transaction():
                yield
            committed.append(peer.get_node(node.id))
            peer.soft_delete_node(node.id, "second")

        monkeypatch.setattr(store, "transaction", interleave)
        deleted, statements = _trace_statements(store, lambda: store.soft_delete_node(node.id, "first"))

        assert not _full_identity_reads(statements)
        assert committed == [deleted]
        assert deleted.decayed and deleted.decay_reason == "first"
        assert peer.get_node(node.id).decay_reason == "second"


def test_soft_delete_rolls_back_failed_decode_inside_outer_write(tmp_path, monkeypatch):
    decode = storage._node_from_row

    def reject_retired(row):
        if row["decayed"]:
            raise ValueError("invalid retired row")
        return decode(row)

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        with store.transaction(immediate=True):
            node = _create_node(store)
            chunks = store.list_node_chunks(node.id)
            assert chunks
            with pytest.raises(KeyError, match="missing"):
                store.soft_delete_node("missing")
            monkeypatch.setattr(storage, "_node_from_row", reject_retired)
            with pytest.raises(ValueError, match="invalid retired row"):
                store.soft_delete_node(node.id)
            assert store.get_node(node.id) == node
            assert store.list_node_chunks(node.id) == chunks
        assert store.get_node(node.id) == node
