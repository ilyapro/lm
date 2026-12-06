"""Retrieval feedback reuses the node snapshot its transaction already read.

``apply_retrieval_feedback`` reads the node to compute the usefulness increment,
then updates only that node's stats. Inside the caller's authoritative
transaction those two statements share one snapshot, so the update does not
need a second full identity read. Outside a transaction a competing writer can
commit between them, and the update must keep its own read. Content and raw
JSON changes still need the raw row; only stats callers may reuse a snapshot.

The tests use a real in-process MCP server on disposable databases. The
baseline arm forces the old re-read path, so response and persisted state are
compared against the behavior this change replaces, not against a description.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from living_memory import feedback, storage
from living_memory.models import Node
from living_memory.storage import MemoryStore
from living_memory.server import create_mcp_server
from test_mcp_server import FakeMCP

SCOPE = "project:feedback-snapshot"
INTERVENING_SCOPE = "project:feedback-intervening"
ANCHOR = "cobalt ledger"
SOURCE = (
    "cobalt ledger rollover requires the signed issuer chain, a cold spare key "
    "and a written rollback checkpoint"
)
CONSUMER = f"{ANCHOR}: confirmed that {SOURCE} and closed the item"
AMBIENT = {"agent": "consumer", "task": "close", "session_id": "consume-session"}
TRIGGER = """
CREATE TRIGGER stats_update_side_effect
AFTER UPDATE OF usefulness_score ON nodes
BEGIN
    UPDATE nodes SET access_count = access_count + 7 WHERE id = NEW.id;
END
"""

_ULID = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}")
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")


@pytest.fixture(autouse=True)
def _deterministic_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")


_UPDATE_NODE = MemoryStore.update_node


def _reread_update(
    store: MemoryStore, node_id: str, *, _existing: Node | None = None, **kwargs: Any,
) -> Node:
    """The baseline path: ignore the caller's snapshot and read again."""

    return _UPDATE_NODE(store, node_id, **kwargs)


@contextmanager
def _baseline_arm(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with monkeypatch.context() as patch:
        patch.setattr(MemoryStore, "update_node", _reread_update)
        yield


def _normalized_dump(store: MemoryStore) -> list[str]:
    """Iterdump with random ids tokenized and timestamps erased.

    Both arms insert rows in the same order, so first appearance maps every
    random id to the same token in each arm; only persisted content remains.
    """

    ids: dict[str, str] = {}
    tokens = iter(f"<id:{index}>" for index in range(1, 10_000))

    def tokenize(match: re.Match[str]) -> str:
        value = match.group(0)
        if value not in ids:
            ids[value] = next(tokens)
        return ids[value]

    return [_TIMESTAMP.sub("<ts>", _ULID.sub(tokenize, line))
            for line in store.connection.iterdump()]


def _normalized_response(value: Any, ids: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _normalized_response(item, ids) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalized_response(item, ids) for item in value]
    if isinstance(value, str):
        return ids.get(value) or _TIMESTAMP.sub("<ts>", value)
    return value


def _trace(store: MemoryStore, action: Callable[[], Any]) -> tuple[Any, list[str]]:
    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        return action(), [" ".join(statement.split()) for statement in statements]
    finally:
        store.connection.set_trace_callback(None)


def _source_reads_before_usefulness(
    statements: list[str], source_id: str,
) -> tuple[list[str], int, str]:
    source_read = f"SELECT * FROM nodes WHERE id = '{source_id}'"
    update_at = next(
        index
        for index, statement in enumerate(statements)
        if statement.startswith("UPDATE nodes SET") and "usefulness_score" in statement
    )
    return (
        [statement for statement in statements[:update_at] if statement == source_read],
        update_at,
        source_read,
    )


def _consume(
    db_path: Path,
) -> dict[str, Any]:
    mcp = create_mcp_server(db_path, mcp_factory=FakeMCP)
    store: MemoryStore = mcp.memory_store
    source = mcp.tools["memory_remember"](
        SOURCE,
        {"scope": SCOPE, "agent": "seeder", "session_id": "seed-session"},
        feedback={"unique_agents": 2, "confidence": 0.8},
    )["node"]
    recalled = mcp.tools["memory_recall"](
        ANCHOR,
        scope=SCOPE,
        max_results=1,
        depth=0,
        ambient_context={"scope": SCOPE, **AMBIENT},
    )
    assert [result["id"] for result in recalled["results"]] == [source["id"]]
    event_id = recalled["recall_event_id"]
    weights_before = store.get_retrieval_weights(SCOPE)

    response, statements = _trace(
        store,
        lambda: mcp.tools["memory_remember"](
            CONSUMER, {"scope": SCOPE, **AMBIENT},
        ),
    )
    consumer_id = response["node"]["id"]
    reads, update_at, source_read = _source_reads_before_usefulness(
        statements, source["id"],
    )
    return {
        "store": store,
        "source_id": source["id"],
        "consumer_id": consumer_id,
        "event_id": event_id,
        "weights_before": weights_before,
        "response": response,
        "statements": statements,
        "source_reads_before_update": reads,
        "source_read": source_read,
        "update_at": update_at,
    }


def _close(result: dict[str, Any]) -> None:
    result["store"].close()


def test_grounded_feedback_reuses_the_transactional_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _consume(tmp_path / "candidate.sqlite3")
    with _baseline_arm(monkeypatch):
        baseline = _consume(tmp_path / "baseline.sqlite3")
    try:
        candidate_store: MemoryStore = candidate["store"]
        baseline_store: MemoryStore = baseline["store"]
        source_id = candidate["source_id"]
        consumer_id = candidate["consumer_id"]
        event_id = candidate["event_id"]

        # Baseline proves the fixture really exercises the duplicate read;
        # the candidate keeps exactly the caller's read before the update.
        assert len(candidate["source_reads_before_update"]) == 1
        assert len(baseline["source_reads_before_update"]) == 2
        update_at = candidate["update_at"]
        assert candidate["statements"][update_at].endswith("RETURNING *")
        assert not [
            statement
            for statement in candidate["statements"][update_at + 1:]
            if statement == candidate["source_read"]
        ]
        candidate_selects = sum(
            1 for statement in candidate["statements"]
            if statement.startswith("SELECT")
        )
        baseline_selects = sum(
            1 for statement in baseline["statements"]
            if statement.startswith("SELECT")
        )
        assert len(candidate["statements"]) == len(baseline["statements"]) - 1
        assert candidate_selects == baseline_selects - 1

        # Response and every persisted table, including chunks, provenance,
        # weights, anchors, ledger and events, equal the re-read baseline.
        assert candidate["response"]["implicit_feedback"]["feedback_applied"] is True
        assert _normalized_response(candidate["response"], {
            source_id: "<source>", consumer_id: "<consumer>", event_id: "<event>",
        }) == _normalized_response(baseline["response"], {
            baseline["source_id"]: "<source>",
            baseline["consumer_id"]: "<consumer>",
            baseline["event_id"]: "<event>",
        })
        assert _normalized_dump(candidate_store) == _normalized_dump(baseline_store)

        # The independent state the goal names, read after the transaction.
        source = candidate_store.get_node(source_id)
        assert source is not None
        assert source.usefulness_score > 0.0
        assert source.scope == SCOPE
        assert source.confidence == 0.8
        consumer = candidate_store.get_node(consumer_id)
        assert consumer is not None
        assert [entry["id"] for entry in consumer.provenance["prior_recalls"]] == [event_id]
        assert consumer.provenance["prior_recalls"][0]["result_ids"] == [source_id]
        assert consumer.source_traces == [source_id]
        closed = candidate_store.get_recall_event(event_id)
        assert closed is not None
        assert closed.feedback_applied is True
        assert closed.feedback_trace_id == consumer_id
        assert candidate_store.credited_node_ids(event_id) == {source_id}
        weights = candidate_store.get_retrieval_weights(SCOPE)
        assert weights == baseline_store.get_retrieval_weights(SCOPE)
        assert weights != candidate["weights_before"]
        anchors = candidate_store.list_query_anchors(scope=SCOPE)
        assert len(anchors) == 1
        edges = candidate_store.list_query_anchor_edges(anchor_id=anchors[0].id)
        assert [(edge.target_id, edge.hits) for edge in edges] == [(source_id, 1)]
        assert edges[0].weight > 0.0
    finally:
        _close(candidate)
        _close(baseline)


def test_outside_a_transaction_an_intervening_write_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = store.create_node(
            level="trace",
            node_id="source",
            content="mauve impeller inspection history",
            context={"scope": "project:feedback-original", "agent": "author"},
            stats={"unique_agents": 2, "confidence": 0.8},
        )
        original_get_node = store.get_node
        advanced = False

        def read_then_compete(node_id: str) -> Node | None:
            nonlocal advanced
            snapshot = original_get_node(node_id)
            if node_id == node.id and not advanced:
                advanced = True
                # A competing writer commits after the caller's read and
                # before the update opens its own read.
                with store.transaction():
                    store.connection.execute(
                        "UPDATE nodes SET usefulness_score = 0.5, context = ? WHERE id = ?",
                        (json.dumps({"scope": INTERVENING_SCOPE, "agent": "other"}), node.id),
                    )
            return snapshot

        monkeypatch.setattr(store, "get_node", read_then_compete)
        prepared_scopes = {"project:feedback-original": None, INTERVENING_SCOPE: None}
        update, statements = _trace(
            store,
            lambda: feedback.apply_retrieval_feedback(
                store,
                SimpleNamespace(node_id=node.id, bm25_score=1.0),
                prepared_scopes=prepared_scopes,
            ),
        )
        current = original_get_node(node.id)
        assert not store.connection.in_transaction

        assert advanced
        assert current is not None
        # The update kept its own read: it merges the competing scope/context
        # reconciliation, exactly as the pre-change path did. The caller's
        # already-computed absolute usefulness increment is still written;
        # the re-read protects the merge, not the decided statistic.
        assert current.scope == INTERVENING_SCOPE
        assert update.node == current
        assert list(prepared_scopes) == [INTERVENING_SCOPE]
        source_reads = [
            statement for statement in statements
            if statement == "SELECT * FROM nodes WHERE id = 'source'"
        ]
        assert len(source_reads) == 2


def test_snapshot_is_rejected_for_content_or_json_changes(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = store.create_node(
            level="trace",
            content="before",
            context={"scope": SCOPE},
        )
        with store.transaction():
            with pytest.raises(ValueError, match="stats-only"):
                store.update_node(node.id, content="after", _existing=node)
            with pytest.raises(ValueError, match="stats-only"):
                store.update_node(node.id, provenance={"value": 1}, _existing=node)
        assert store.get_node(node.id) == node


def test_snapshot_update_rolls_back_with_its_transaction(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = store.create_node(
            level="trace",
            node_id="source",
            content="ochre gasket replacement evidence",
            context={"scope": SCOPE, "agent": "author"},
            stats={"unique_agents": 2, "confidence": 0.8},
        )
        before = list(store.connection.iterdump())
        with pytest.raises(RuntimeError, match="abort"):
            with store.transaction():
                feedback.apply_retrieval_feedback(
                    store, SimpleNamespace(node_id=node.id, bm25_score=1.0),
                )
                raise RuntimeError("abort")
        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before


RAW_CONTEXTS = [
    '{"scope":"project:new","timestamp":"","agent":null,"task":["t",false]}',
    '{"scope":"project:new","task":123456789012345678901234567890}',
    '{"scope":"first","scope":"project:new","timestamp":null,"task":false}',
    json.dumps({"scope\x00extra": "unused", "scope": "project:new", "timestamp": 0}),
]


@pytest.mark.parametrize("raw", RAW_CONTEXTS)
def test_stats_snapshot_reconciles_raw_json_like_the_reread_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str,
) -> None:
    outcomes = []
    for arm in ("snapshot", "reread"):
        path = tmp_path / f"{arm}.sqlite3"
        with MemoryStore(path) as store:
            store.create_node(
                level="trace",
                node_id="source",
                content="raw context reconciliation sample",
                context={"scope": "global", "agent": "initial"},
            )
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET context=?, confidence=0.9, access_count=600 "
                    "WHERE id='source'",
                    (raw,),
                )
                prepared_scopes = {"global": None, "project:new": None}
                if arm == "reread":
                    with _baseline_arm(monkeypatch):
                        update = feedback.apply_retrieval_feedback(
                            store,
                            SimpleNamespace(node_id="source", bm25_score=1.0),
                            prepared_scopes=prepared_scopes,
                        )
                else:
                    update = feedback.apply_retrieval_feedback(
                        store,
                        SimpleNamespace(node_id="source", bm25_score=1.0),
                        prepared_scopes=prepared_scopes,
                    )
            current = store.get_node("source")
            assert current is not None
            outcomes.append({
                "dump": _normalized_dump(store),
                "node": current,
                "returned": update.node,
                "weights": update.weights,
                "scopes": prepared_scopes,
            })

    assert outcomes[0] == outcomes[1]
    outcome = outcomes[0]
    assert outcome["node"].scope == "project:new"
    assert outcome["node"].confidence == 0.5
    assert outcome["node"].access_count == 600
    assert outcome["node"].usefulness_score > 0.0
    assert outcome["returned"] == outcome["node"]
    assert list(outcome["scopes"]) == ["project:new"]


def test_after_trigger_equals_the_reread_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes = []
    for arm in ("snapshot", "reread"):
        path = tmp_path / f"{arm}.sqlite3"
        with MemoryStore(path) as store:
            node = store.create_node(
                level="trace",
                node_id="source",
                content="vermillion coupling torque evidence",
                context={"scope": SCOPE, "agent": "author"},
                stats={"unique_agents": 2, "confidence": 0.8},
            )
            store.connection.execute(TRIGGER)
            if arm == "reread":
                with _baseline_arm(monkeypatch):
                    update = feedback.apply_retrieval_feedback(
                        store, SimpleNamespace(node_id=node.id, bm25_score=1.0),
                    )
            else:
                update = feedback.apply_retrieval_feedback(
                    store, SimpleNamespace(node_id=node.id, bm25_score=1.0),
                )
            current = store.get_node(node.id)
            assert current is not None
            outcomes.append({
                "dump": _normalized_dump(store),
                "returned": update.node,
                "persisted": current,
            })

    assert outcomes[0] == outcomes[1]
    returned = outcomes[0]["returned"]
    persisted = outcomes[0]["persisted"]
    assert returned is not None
    # The trigger runs after RETURNING forms the row: both arms return the
    # same pre-trigger stats, and both persist the same post-trigger state.
    assert persisted.access_count == returned.access_count + 7
    assert persisted.usefulness_score == returned.usefulness_score
