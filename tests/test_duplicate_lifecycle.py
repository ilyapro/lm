"""Exact content and source identity share one active copy per scope and level.

Older copies remain queryable and linked by technical ``related`` edges.
Duplicate bookkeeping carries no semantic correction authority.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from living_memory.retrieval import memory_recall
from living_memory.storage import MemoryStore, duplicate_replacements


def _fingerprint(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_same_scope_and_source_identical_content_retires_older_copy(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        first = store.append_trace(
            "bootstrap chunk hello",
            {"scope": "project:demo", "agent": "a"},
        )
        second = store.append_trace(
            "bootstrap chunk hello",
            {"scope": "project:demo", "agent": "a"},
        )

        refetched_first = store.get_node(first.id)
        refetched_second = store.get_node(second.id)
        assert refetched_first is not None
        assert refetched_second is not None
        assert refetched_first.decayed is True
        assert refetched_first.decay_reason == "duplicate_content"
        assert refetched_second.decayed is False

        active = store.list_nodes(level="trace", scope="project:demo")
        assert [n.id for n in active] == [second.id]


def test_related_connection_has_duplicate_metadata(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        first = store.append_trace(
            "duplicate edge content",
            {"scope": "project:demo"},
        )
        second = store.append_trace(
            "duplicate edge content",
            {"scope": "project:demo"},
        )

        edges = store.list_connections(source_id=second.id, relation_type="related")
        assert len(edges) == 1
        edge = edges[0]
        assert edge.target_id == first.id
        assert edge.metadata.get("kind") == "duplicate_content"
        assert edge.metadata.get("fingerprint") == _fingerprint(
            "duplicate edge content"
        )
        assert store.list_connections(relation_type="supersedes") == []
        assert store.list_supersedes_pairs([first.id]) == []
        assert [node.id for node in store.list_duplicate_replacements(first.id)] == [second.id]


def test_cross_scope_identical_content_is_not_deduped(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        a = store.append_trace(
            "shared content across scopes",
            {"scope": "project:alpha"},
        )
        b = store.append_trace(
            "shared content across scopes",
            {"scope": "project:beta"},
        )

        assert store.get_node(a.id).decayed is False
        assert store.get_node(b.id).decayed is False
        assert store.list_connections(source_id=b.id) == []


def test_cross_level_identical_content_is_not_deduped(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        trace = store.append_trace(
            "level-overlap content",
            {"scope": "project:demo"},
        )
        concept = store.create_node(
            level="concept",
            content="level-overlap content",
            context={"scope": "project:demo"},
            stats={"confidence": 0.9, "unique_agents": 2},
        )

        assert store.get_node(trace.id).decayed is False
        assert store.get_node(concept.id).decayed is False
        edges = store.list_connections(source_id=concept.id)
        assert edges == []


def test_dedup_handles_file_chunk_shaped_content(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        header = json.dumps(
            {
                "path": "src/foo.py",
                "kind": "code",
                "language": "python",
                "sha256": "deadbeef" * 8,
                "chunk": "1/2",
                "lines": "1-40",
            },
            sort_keys=True,
        )
        body = "```python\ndef foo():\n    return 42\n```"
        content = f"[file-chunk] {header}\n{body}"

        first = store.append_trace(content, {"scope": "project:ae"})
        second = store.append_trace(content, {"scope": "project:ae"})

        assert store.get_node(first.id).decayed is True
        assert store.get_node(second.id).decayed is False
        edges = store.list_connections(source_id=second.id, relation_type="related")
        assert [e.target_id for e in edges] == [first.id]


def test_dedup_handles_file_summary_shaped_content(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        header = json.dumps(
            {
                "path": "src/bar.py",
                "language": "python",
                "sha256": "feedface" * 8,
                "summary": "module entry",
            },
            sort_keys=True,
        )
        content = f"[file-summary] {header}"

        first = store.append_trace(content, {"scope": "project:ae"})
        second = store.append_trace(content, {"scope": "project:ae"})

        assert store.get_node(first.id).decayed is True
        assert store.get_node(second.id).decayed is False


def test_dedup_handles_project_overview_shaped_content(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        payload = json.dumps(
            {"files": 12, "languages": {"python": 8, "markdown": 4}},
            sort_keys=True,
        )
        content = f"[project-overview] {payload}"

        first = store.append_trace(content, {"scope": "project:ae"})
        second = store.append_trace(content, {"scope": "project:ae"})

        active = store.list_nodes(level="trace", scope="project:ae")
        assert [n.id for n in active] == [second.id]
        assert store.get_node(first.id).decayed is True


def test_n_repeated_inserts_yield_one_active_n_minus_one_decayed(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        nodes = [
            store.append_trace(
                "repeated bootstrap content",
                {"scope": "project:demo", "agent": "same-source"},
            )
            for _ in range(10)
        ]

        active = store.list_nodes(
            level="trace", scope="project:demo", include_decayed=False
        )
        assert [n.id for n in active] == [nodes[-1].id]

        for older in nodes[:-1]:
            refetched = store.get_node(older.id)
            assert refetched.decayed is True
            assert refetched.decay_reason == "duplicate_content"

        # Each new copy links to the previous active copy.
        edge_count = store.connection.execute(
            "SELECT COUNT(*) AS c FROM connections WHERE type = 'related'"
        ).fetchone()["c"]
        assert int(edge_count) == 9
        assert store.list_connections(relation_type="supersedes") == []


def test_dedup_preserves_original_content_in_store(tmp_path: Path) -> None:
    """Retired copies remain queryable with their original content."""

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        original = store.append_trace(
            "history-preservation payload",
            {"scope": "project:demo", "agent": "a"},
        )
        replacement = store.append_trace(
            "history-preservation payload",
            {"scope": "project:demo", "agent": "a"},
        )

        # Raw id-based fetch still returns the row with its original content.
        old = store.get_node(original.id)
        assert old is not None
        assert old.content == "history-preservation payload"
        assert old.decayed is True

        # include_decayed=True surfaces both rows (full history).
        history = store.list_nodes(
            level="trace", scope="project:demo", include_decayed=True
        )
        assert {n.id for n in history} == {original.id, replacement.id}

        # The technical relation records the copy's replacement.
        edges = store.list_connections(
            source_id=replacement.id, relation_type="related"
        )
        assert [e.target_id for e in edges] == [original.id]


def test_dedup_excludes_already_decayed_traces(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        original = store.append_trace(
            "decayed-by-hand content",
            {"scope": "project:demo"},
        )
        store.soft_delete_node(original.id, "manual")

        replacement = store.append_trace(
            "decayed-by-hand content",
            {"scope": "project:demo"},
        )

        # Manual decay is preserved and creates no duplicate relationship.
        old = store.get_node(original.id)
        assert old.decayed is True
        assert old.decay_reason == "manual"
        edges = store.list_connections(
            source_id=replacement.id
        )
        assert edges == []
        assert store.get_node(replacement.id).decayed is False


def test_memory_recall_returns_only_active_traces_after_dedup(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        for _ in range(5):
            store.append_trace(
                "lighthouse bootstrap fixture",
                {"scope": "project:demo", "agent": "agent-a"},
            )

        results = memory_recall(
            store,
            "lighthouse bootstrap fixture",
            scope="project:demo",
            max_results=10,
        )
        # Recall surfaces the active copy without a semantic correction flag.
        assert len(results) == 1
        assert results[0].superseded is False


@pytest.mark.parametrize(
    ("left_context", "right_context", "left_provenance", "right_provenance"),
    [
        ({"agent": "a"}, {"agent": "b"}, {}, {}),
        ({"source": "public manual A"}, {"source": "public manual B"}, {}, {}),
        ({}, {}, {"source": "public manual A"}, {"source": "public manual B"}),
        ({}, {}, {"source_traces": ["source-a"]}, {"source_traces": ["source-b"]}),
    ],
)
def test_equal_content_preserves_different_sources(
    tmp_path, left_context, right_context, left_provenance, right_provenance
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        first = store.create_node(
            level="trace", content="Restart only after approval.",
            context={"scope": "project:demo", **left_context}, provenance=left_provenance,
        )
        second = store.create_node(
            level="trace", content="Restart only after approval.",
            context={"scope": "project:demo", **right_context}, provenance=right_provenance,
        )

        assert {node.id for node in store.list_nodes()} == {first.id, second.id}
        assert store.list_connections() == []
        assert store.list_duplicate_replacements(first.id) == []


def test_repeat_ignores_timestamp_and_recall_bookkeeping(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        first = store.create_node(
            level="trace", content="Restart only after approval.",
            context={"scope": "project:demo", "timestamp": "2026-01-01T00:00:00Z"},
            provenance={"source": "public manual", "prior_recalls": ["recall-a"]},
        )
        second = store.create_node(
            level="trace", content="Restart only after approval.",
            context={"scope": "project:demo", "timestamp": "2026-01-02T00:00:00Z"},
            provenance={"source": "public manual", "prior_recalls": ["recall-b"]},
        )

        assert store.get_node(first.id).decayed is True
        assert [node.id for node in store.list_nodes()] == [second.id]
        assert [node.id for node in store.list_duplicate_replacements(first.id)] == [second.id]


@pytest.mark.parametrize("relation_type", ["related", "supersedes"])
@pytest.mark.parametrize("difference", [None, "content", "scope", "level", "source", "decayed"])
def test_duplicate_replacement_requires_current_exact_identity(
    tmp_path, relation_type, difference
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        original = store.create_node(
            level="trace", content="Restart is allowed.",
            context={"scope": "project:demo", "source": "public manual A"},
        )
        store.soft_delete_node(original.id, "duplicate_content")
        replacement = store.create_node(
            level="schema" if difference == "level" else "trace",
            content="Restart is forbidden." if difference == "content" else original.content,
            context={
                "scope": "project:other" if difference == "scope" else "project:demo",
                "source": "public manual B" if difference == "source" else "public manual A",
            },
        )
        if difference == "decayed":
            store.soft_delete_node(replacement.id, "manual")
        store.create_connection(
            replacement.id, original.id, relation_type,
            metadata={"kind": "duplicate_content", "basis": "procedure_key",
                      "collapsed_by": "lm_collapse_copies.py"},
        )

        expected = [replacement.id] if difference is None else []
        assert [node.id for node in store.list_duplicate_replacements(original.id)] == expected
        assert store.list_supersedes_pairs([original.id, replacement.id]) == []
        assert store.get_node(original.id).content == "Restart is allowed."


def test_duplicate_metadata_errors_stay_local_across_index_creation(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store:
        original = store.append_trace("Public source", {})
        copy = store.append_trace(original.content, {})
        other = store.append_trace("Independent source", {})
        edge = store.create_connection(copy.id, other.id, "related")
        store.connection.execute("DROP INDEX idx_connections_duplicate_target")
        store.connection.execute("UPDATE connections SET metadata = 'broken' WHERE id = ?", (edge.id,))
        store.connection.commit()

    def check_reader() -> None:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            assert [n.id for n in duplicate_replacements(db, original.id)] == [copy.id]
            assert duplicate_replacements(db, copy.id) == []
            with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
                duplicate_replacements(db, other.id)

    check_reader()
    with MemoryStore(path) as store:
        check_reader()
        store.connection.execute("UPDATE connections SET metadata = '{}' WHERE id = ?", (edge.id,))
        assert store.list_duplicate_replacements(other.id) == []
        store.connection.execute("UPDATE connections SET metadata = '[' WHERE id = ?", (edge.id,))
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            store.list_duplicate_replacements(other.id)


def test_feedback_copy_reconciliation_decode_failure_rolls_back(tmp_path: Path) -> None:
    """The shared peer reconciliation is required work in the caller's write."""

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        malformed = store.append_trace(
            "decoded before identity",
            {"scope": "project:demo", "slot": "malformed"},
        )
        candidate = store.append_trace(
            "decoded before identity",
            {"scope": "project:demo", "slot": "candidate"},
        )
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET provenance = '[]' WHERE id = ?", (malformed.id,),
            )
        before = list(store.connection.iterdump())
        with pytest.raises(TypeError, match="list indices"):
            with store.transaction():
                store._retire_exact_copy_peers(store.get_node(candidate.id))
        assert list(store.connection.iterdump()) == before
        assert not store.connection.in_transaction
