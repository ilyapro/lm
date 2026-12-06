"""Node inserts return the row their INSERT persisted.

``_insert_node`` already writes the complete row, so its own ``RETURNING *``
row is the authoritative post-write state. ``create_node`` and the rejected
alternative path must not issue another full ``SELECT * FROM nodes WHERE id =
?`` readback for a row they just inserted; the returned Node must still equal
an independent later read. Required chunk/edge failures keep their rollback
and derived-only indexing failures keep their ``deferred`` report.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from living_memory import storage
from living_memory.chunking import TextChunk, chunk_text
from living_memory.storage import MemoryStore

SCOPE = "project:create-returning"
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


def _create_node(store: MemoryStore, content: str = "cobalt routing ownership"):
    return store.create_node(
        level="concept",
        content=content,
        context={"scope": SCOPE, "agent": "author", "task": "amber"},
        provenance={"source_traces": ["source"], "corrections": [{"old": "before"}],
                    "strategy": "initial"},
        stats={"unique_agents": 2, "confidence": 0.8},
    )


def test_create_node_returns_the_inserted_row_without_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, statements = _trace_statements(store, lambda: _create_node(store))

        assert _full_identity_reads(statements) == []
        assert node == store.get_node(node.id)
        assert node.level == "concept"
        assert node.scope == SCOPE
        assert node.agent == "author"
        assert node.task == "amber"
        assert node.context["timestamp"] == node.timestamp
        assert node.confidence == 0.8
        assert node.unique_agents == 2
        assert node.provenance["strategy"] == "initial"
        assert node.source_traces == ["source"]
        assert node.corrections == [{"old": "before"}]
        assert node.created_at == node.updated_at == "2030-01-01T00:00:00Z"


def test_append_trace_returns_the_inserted_row_without_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, statements = _trace_statements(
            store,
            lambda: store.append_trace(
                "cobalt routing ownership",
                {"scope": SCOPE, "agent": "author", "task": "amber"},
                feedback={
                    "confidence": 0.9, "unique_agents": 2,
                    "usefulness_score": 0.3, "access_count": 4,
                    "last_accessed": "2029-12-31T00:00:00Z",
                    "temporal_hint": "release",
                },
            ),
        )

        assert _full_identity_reads(statements) == []
        assert node == store.get_node(node.id)
        assert node.access_count == 4
        assert node.usefulness_score == 0.3
        assert node.last_accessed == "2029-12-31T00:00:00Z"
        assert node.temporal_hint == "release"


def test_rejected_alternatives_use_their_insert_rows_without_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    approaches = [
        ("hand-write goal files", "misses the canonical marker"),
        ("restart the dashboard", "not authorized"),
    ]
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        (primary, rejected), statements = _trace_statements(
            store,
            lambda: store.append_trace_with_rejected_alternatives(
                "Used /api/goals/create after /api/switch",
                {"scope": SCOPE, "agent": "author", "task": "add goal"},
                feedback={"confidence": 0.8, "unique_agents": 2, "usefulness_score": 0.4},
                alternatives_considered=[
                    {"approach": approach, "rejected_because": reason}
                    for approach, reason in approaches
                ],
            ),
        )

        assert _full_identity_reads(statements) == []
        assert primary == store.get_node(primary.id)
        assert [node.id for node in rejected] == [
            row["id"] for row in store.connection.execute(
                "SELECT id FROM nodes WHERE level = 'trace' AND id <> ? ORDER BY rowid",
                (primary.id,),
            )
        ]
        for alternative, (approach, reason) in zip(rejected, approaches, strict=True):
            assert alternative == store.get_node(alternative.id)
            assert alternative.context["is_rejected_alternative"] is True
            assert alternative.context["rejected_for"] == primary.id
            assert alternative.context["approach"] == approach
            assert alternative.content == (
                f"Rejected alternative: {approach}\nRejected because: {reason}"
            )
            assert alternative.confidence <= primary.confidence * 0.5

        edges = store.connection.execute(
            "SELECT source_id, target_id, type FROM connections "
            "WHERE target_id = ? AND type = 'contradicts' ORDER BY rowid",
            (primary.id,),
        ).fetchall()
        assert [(str(row["source_id"]), str(row["target_id"]), row["type"]) for row in edges] == [
            (node.id, primary.id, "contradicts") for node in rejected
        ]


def test_duplicate_rejected_alternatives_still_expose_the_retired_row(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _primary, rejected = store.append_trace_with_rejected_alternatives(
            "Decision with one repeated alternative",
            {"scope": SCOPE},
            alternatives_considered=[
                {"approach": "same approach", "rejected_because": "same reason"},
                {"approach": "same approach", "rejected_because": "same reason"},
            ],
        )

        assert len(rejected) == 2
        assert rejected[0] == store.get_node(rejected[0].id)
        assert rejected[1] == store.get_node(rejected[1].id)
        assert store.get_node(rejected[0].id).decayed is True
        assert store.get_node(rejected[0].id).decay_reason == "duplicate_content"
        assert rejected[1].decayed is False
        assert [
            (str(row["source_id"]), str(row["target_id"]))
            for row in store.connection.execute(
                "SELECT source_id, target_id FROM connections "
                "WHERE type = 'related' AND target_id = ?",
                (rejected[0].id,),
            )
        ] == [(rejected[1].id, rejected[0].id)]


def test_prepared_chunks_and_representative_vector_return_the_inserted_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        pairs = [
            (window, [float(window.chunk_index), 0.5, 0.25, 0.75])
            for window in chunk_text(LONG_CONTENT)
        ]
        assert len(pairs) > 1

        node, statements = _trace_statements(
            store,
            lambda: store.create_node(
                level="concept",
                content=LONG_CONTENT,
                context={"scope": SCOPE},
                representative_embedding=[0.125, 0.375],
                prepared_chunks=pairs,
            ),
        )

        assert _full_identity_reads(statements) == []
        assert node == store.get_node(node.id)
        assert node.embedding == [0.125, 0.375]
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


def test_exact_copy_insert_retires_the_peer_and_returns_the_new_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        first = _create_node(store)
        second, statements = _trace_statements(store, lambda: _create_node(store))

        # The only identity read left belongs to duplicate bookkeeping
        # (_duplicate_nodes), not to a create_node readback of its insert.
        assert len(_full_identity_reads(statements)) == 1
        assert second == store.get_node(second.id)
        assert second.decayed is False
        retired = store.get_node(first.id)
        assert retired is not None
        assert retired.decayed is True
        assert retired.decay_reason == "duplicate_content"
        edge = store.connection.execute(
            "SELECT source_id, target_id, metadata FROM connections "
            "WHERE source_id = ? AND target_id = ? AND type = 'related'",
            (second.id, first.id),
        ).fetchone()
        assert edge is not None
        assert json.loads(edge["metadata"]) == {
            "kind": "duplicate_content",
            "fingerprint": storage._content_fingerprint(second.content),
        }


def test_failed_prepared_chunks_roll_back_the_insert(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        misplaced = [(TextChunk("violet", 1, 0, 1, 0, 6), [1.0, 0.0])]

        with pytest.raises(ValueError, match="dense and ordered"):
            store.create_node(
                level="concept", content="violet garden", prepared_chunks=misplaced,
            )

        assert store.connection.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 0
        assert store.connection.execute(
            "SELECT COUNT(*) FROM node_chunk_embeddings"
        ).fetchone()[0] == 0


def test_failed_alternative_edge_rolls_back_the_whole_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        def reject_edge(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("edge write failed")

        monkeypatch.setattr(store, "_insert_connection", reject_edge)

        with pytest.raises(RuntimeError, match="edge write failed"):
            store.append_trace_with_rejected_alternatives(
                "Decision with alternatives",
                {"scope": SCOPE},
                alternatives_considered=[
                    {"approach": "first", "rejected_because": "wrong"},
                    {"approach": "second", "rejected_because": "also wrong"},
                ],
            )

        assert store.trace_count() == 0
        assert store.connection.execute("SELECT COUNT(*) FROM connections").fetchone()[0] == 0


def test_create_node_after_embedding_column_drop_returns_the_inserted_row(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        store.create_node(level="concept", content="first", embedding=[1.0, 0.0],
                          context={"scope": SCOPE})
        assert store.drop_node_embedding_column() is True

        node, statements = _trace_statements(
            store,
            lambda: store.create_node(
                level="concept", content="second", embedding=[1.0, 0.0],
                context={"scope": SCOPE},
            ),
        )

        assert _full_identity_reads(statements) == []
        assert node == store.get_node(node.id)
        assert node.embedding is None
