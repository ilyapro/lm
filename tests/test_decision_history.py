from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from living_memory.models import REJECTED_ALTERNATIVE_KIND
from living_memory.prompts import retrieval_context_prompt
from living_memory.retrieval import _parse_depth, memory_connect, memory_recall
from living_memory.scope import resolve_scope
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore, RejectedAlternative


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

        if func is None:
            return decorate
        return decorate(func)

    def resource(self, uri: str, **_kwargs: Any) -> Any:
        def decorate(func: Any) -> Any:
            self.resources[uri] = func
            return func

        return decorate

    def prompt(self, func: Any | None = None, **kwargs: Any) -> Any:
        def decorate(inner: Any) -> Any:
            self.prompts[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        if func is None:
            return decorate
        return decorate(func)


def test_memory_remember_returns_rejected_alternative_ids_only_when_supplied(tmp_path: Path) -> None:
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)

    baseline = mcp.tools["memory_remember"](
        "Used /api/goals/create after /api/switch",
        {"scope": "project:ae", "task": "add goal"},
    )
    assert "rejected_alternatives" not in baseline

    remembered = mcp.tools["memory_remember"](
        "Used /api/goals/create after /api/switch",
        {"scope": "project:ae", "task": "add goal"},
        alternatives_considered=[
            {
                "approach": "hand-write files under projects/<name>/state/goals/",
                "rejected_because": "misses canonical marker; goals_list() ignores",
            },
            {
                "approach": "use goal_create_from_ticket without JIRA env",
                "rejected_because": "requires JIRA_BASE_URL+JIRA_API_TOKEN, not set",
            },
        ],
    )

    stored = mcp.memory_store.get_node(remembered["node"]["id"])
    assert stored.content == "Used /api/goals/create after /api/switch"
    assert len(remembered["rejected_alternatives"]) == 2
    assert all(remembered["rejected_alternatives"])


def test_rejected_alternatives_create_contradicts_edges_and_negative_trace_metadata(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        primary, rejected = store.append_trace_with_rejected_alternatives(
            "Used /api/goals/create after /api/switch",
            {"scope": "project:ae", "task": "add goal", "agent": "codex"},
            feedback={"confidence": 0.8, "unique_agents": 2, "usefulness_score": 0.4},
            alternatives_considered=[
                {
                    "approach": "hand-write files under projects/<name>/state/goals/",
                    "rejected_because": "misses canonical marker; goals_list() ignores",
                },
                {
                    "approach": "use goal_create_from_ticket without JIRA env",
                    "rejected_because": "requires JIRA_BASE_URL+JIRA_API_TOKEN, not set",
                },
            ],
        )

        assert len(rejected) == 2
        for alternative in rejected:
            assert alternative.scope == primary.scope
            assert alternative.task == primary.task
            assert alternative.context["is_rejected_alternative"] is True
            assert alternative.confidence <= primary.confidence * 0.5

        rows = store.connection.execute(
            """
            SELECT *
            FROM connections
            WHERE target_id = ? AND type = 'contradicts'
            """,
            (primary.id,),
        ).fetchall()

        assert len(rows) == 2
        assert {str(row["source_id"]) for row in rows} == {node.id for node in rejected}
        for row in rows:
            metadata = json.loads(row["metadata"])
            assert metadata["kind"] == REJECTED_ALTERNATIVE_KIND
            assert metadata["reason"].strip()


def test_rejected_alternative_ingest_rejects_invalid_batch_without_partial_trace(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        with pytest.raises(ValueError, match="rejected_because"):
            store.append_trace_with_rejected_alternatives(
                "Used /api/goals/create after /api/switch",
                {"scope": "project:ae", "task": "add goal"},
                alternatives_considered=[
                    {
                        "approach": "hand-write files under projects/<name>/state/goals/",
                        "rejected_because": "",
                    }
                ],
            )

        assert store.trace_count() == 0


def test_decision_depth_returns_primary_and_rejected_alternatives_only_for_decision_mode(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        primary, rejected = store.append_trace_with_rejected_alternatives(
            "Used /api/goals/create after /api/switch",
            {"scope": "project:ae", "task": "add goal"},
            alternatives_considered=[
                {
                    "approach": "hand-write files under projects/<name>/state/goals/",
                    "rejected_because": "misses canonical marker; goals_list() ignores",
                }
            ],
        )

        shallow_ids = {
            result.node.id
            for result in memory_recall(
                store,
                "Used /api/goals/create after /api/switch",
                scope="project:ae",
                depth="shallow",
                max_results=10,
            )
        }
        numeric_ids = {
            result.node.id
            for result in memory_recall(
                store,
                "Used /api/goals/create after /api/switch",
                scope="project:ae",
                depth=1,
                max_results=10,
            )
        }
        decision_ids = {
            result.node.id
            for result in memory_recall(
                store,
                "Used /api/goals/create after /api/switch",
                scope="project:ae",
                depth="decision",
                max_results=10,
            )
        }
        counterfactual_ids = {
            result.node.id
            for result in memory_recall(
                store,
                "hand-write goals files",
                scope="project:ae",
                depth="decision",
                max_results=10,
            )
        }

        assert rejected[0].id not in shallow_ids
        assert rejected[0].id not in numeric_ids
        assert {primary.id, rejected[0].id}.issubset(decision_ids)
        assert {primary.id, rejected[0].id}.issubset(counterfactual_ids)
        assert _parse_depth("decision", "test query") == (1, False)


def test_causal_recall_does_not_traverse_rejected_alternative_contradictions(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        cause = store.append_trace("Missing migration caused deploy incident", {"scope": "project:ae"})
        effect, rejected = store.append_trace_with_rejected_alternatives(
            "Deploy incident happened during release",
            {"scope": "project:ae"},
            alternatives_considered=[
                {
                    "approach": "skip migration guard during release",
                    "rejected_because": "would miss the actual root cause",
                }
            ],
        )
        memory_connect(store, cause.id, effect.id, "caused")

        results = memory_recall(
            store,
            "why did deploy incident happen",
            scope="project:ae",
            depth="causal",
            max_results=10,
        )
        ids = {result.node.id for result in results}

        assert cause.id in ids
        assert effect.id in ids
        assert rejected[0].id not in ids


def test_retrieval_context_prompt_includes_decision_history_only_when_present(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        store.append_trace("Alpha deploy rollback requires migration dry run", {"scope": "project:alpha"})
        plain = retrieval_context_prompt(
            store,
            task="deploy rollback migration",
            scope="project:alpha",
            max_concepts=3,
        )
        assert "Alternatives rejected:" not in plain

        primary, _rejected = store.append_trace_with_rejected_alternatives(
            "Used /api/goals/create after /api/switch",
            {"scope": "project:ae", "task": "add goal"},
            alternatives_considered=[
                {
                    "approach": "hand-write files under projects/<name>/state/goals/",
                    "rejected_because": "misses canonical marker; goals_list() ignores",
                },
                {
                    "approach": "use goal_create_from_ticket without JIRA env",
                    "rejected_because": "requires JIRA_BASE_URL+JIRA_API_TOKEN, not set",
                },
            ],
        )

        block = retrieval_context_prompt(
            store,
            task="hand-write goals files",
            scope="project:ae",
            max_concepts=3,
        )

        assert primary.id in block
        assert "Alternatives rejected: 2" in block
        assert "misses canonical marker" in block
        assert "requires JIRA_BASE_URL+JIRA_API_TOKEN" in block


def test_rejected_alternative_ingest_accepts_guessed_key_names(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _, rejected = store.append_trace_with_rejected_alternatives(
            "Used /api/goals/create after /api/switch",
            {"scope": "project:ae", "task": "add goal"},
            alternatives_considered=[
                {"option": "restart the dashboard", "rejected": "not authorized"},
                {"alternative": "fire the loop by hand", "reason": "eats the trigger"},
            ],
        )

        assert [node.content for node in rejected] == [
            "Rejected alternative: restart the dashboard\nRejected because: not authorized",
            "Rejected alternative: fire the loop by hand\nRejected because: eats the trigger",
        ]


def test_rejected_alternative_error_names_the_expected_keys(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        with pytest.raises(ValueError, match=r"approach must be non-empty.*got keys \['idea', 'rejected_because'\]"):
            store.append_trace_with_rejected_alternatives(
                "Used /api/goals/create after /api/switch",
                {"scope": "project:ae", "task": "add goal"},
                alternatives_considered=[{"idea": "restart", "rejected_because": "no"}],
            )
        assert store.trace_count() == 0


def test_batched_reasons_keep_edge_order_and_source_marker_semantics(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        primary, sources = store.append_trace_with_rejected_alternatives(
            "First decision", {}, alternatives_considered=[
                {"approach": str(index), "rejected_because": f"Reason {index}"} for index in range(4)
            ],
        )
        other = store.append_trace("Second decision", {})
        store.connect_nodes(sources[1].id, other.id, "contradicts", metadata={
            "kind": REJECTED_ALTERNATIVE_KIND, "reason": ["shared"],
        })
        db = store.connection
        db.execute("UPDATE connections SET created_at = '2000-01-01' WHERE target_id = ?", (primary.id,))
        db.execute("UPDATE connections SET weight = 0.5 WHERE source_id = ?", (sources[0].id,))
        db.executemany("UPDATE nodes SET context = ? WHERE id = ?", [
            ('{"is_rejected_alternative":false,"is_rejected_alternative":true}', sources[1].id),
            ('{"is_rejected_alternative":[]}', sources[2].id),
            ('{"is_rejected_alternative":"false"}', sources[3].id),
        ])
        statements = []
        db.set_trace_callback(statements.append)

        def forbid_source_body(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == "nodes" and column in {"content", "embedding"}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(forbid_source_body)
        assert store.rejected_alternative_reasons([other.id, primary.id, other.id], resolve_scope()) == {
            primary.id: [RejectedAlternative(sources[i].id, str(i), f"Reason {i}") for i in (1, 3, 0)],
            other.id: [RejectedAlternative(sources[1].id, None, "['shared']")],
        }
        assert len(statements) == 2


def test_decision_reasons_decode_required_metadata_and_context(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        primary, (source,) = store.append_trace_with_rejected_alternatives(
            "Decision", {}, alternatives_considered=[{"approach": "option", "reason": "reason"}],
        )
        db = store.connection
        db.execute("UPDATE connections SET weight = 'invalid' WHERE source_id = ?", (source.id,))
        with pytest.raises(ValueError, match="invalid"):
            store.rejected_alternative_reasons([primary.id], resolve_scope())
        db.execute("UPDATE connections SET weight = 1 WHERE source_id = ?", (source.id,))
        db.execute("UPDATE nodes SET context = '[]' WHERE id = ?", (source.id,))
        with pytest.raises(AttributeError):
            store.rejected_alternative_reasons([primary.id], resolve_scope())
        db.execute("UPDATE connections SET metadata = ? WHERE source_id = ?", (
            json.dumps({"kind": REJECTED_ALTERNATIVE_KIND, "reason": "  "}), source.id,
        ))
        assert store.rejected_alternative_reasons([primary.id], resolve_scope()) == {}
        db.execute("UPDATE connections SET metadata = '{' WHERE source_id = ?", (source.id,))
        with pytest.raises(json.JSONDecodeError):
            store.rejected_alternative_reasons([primary.id], resolve_scope())


@pytest.mark.parametrize("approach", [None, "  ", 42, ["guess"]])
def test_unusable_approach_keeps_only_the_confirmed_reason(approach):
    with MemoryStore(":memory:") as store:
        primary, (source,) = store.append_trace_with_rejected_alternatives(
            "Decision", {}, alternatives_considered=[{"approach": "Original", "reason": "Old reason"}],
        )
        edge, = store.list_connections(source_id=source.id)
        store.update_connection(edge.id, metadata={
            "kind": REJECTED_ALTERNATIVE_KIND, "reason": " Current reason ", "approach": approach,
        })
        assert store.rejected_alternative_reasons([primary.id], resolve_scope()) == {
            primary.id: [RejectedAlternative(source.id, None, "Current reason")],
        }
