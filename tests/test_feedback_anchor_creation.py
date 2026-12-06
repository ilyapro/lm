"""Feedback reuses the transaction's authoritative query-anchor absence.

``_apply_query_feedback`` rereads the exact anchor identity after preparation,
then hands an existing row to ``upsert_anchor``.  When that reread finds no row
inside the caller's authoritative transaction, a second probe of the same
``UNIQUE(scope, fingerprint)`` key cannot observe anything new: the transaction
snapshot is already fixed (and the ordinary write path already holds the writer
lock).  The creating upsert therefore inserts directly from that absence fact.

Outside a transaction the probe remains: another writer can commit an anchor
between the caller's read and the upsert.  A supplied row for another identity
and every default ``resolved=None`` caller keep their normal probe.  The
required reads across the unlocked preparation boundary, the authoritative
revalidation itself and the implicit confirmation's separate revalidation stay.

The SQL regression runs a real in-process MCP server on disposable databases.
Its baseline arm drops the absence hint, which reproduces the pre-change probe
inside the same checked-out source, so response and every persisted table are
compared against the behavior this change replaces.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import living_memory.feedback as feedback_module
import living_memory.query_anchors as query_anchors
from living_memory import feedback, storage
from living_memory.models import RecallEventHeader
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore, recall_fingerprint
from test_lookup import FakeMCP

SCOPE = "project:feedback-anchor-creation"
QUERY = "cobalt ledger"
SOURCE = (
    "cobalt ledger rollover requires the signed issuer chain, a cold spare key "
    "and a written rollback checkpoint"
)
CONSUMER = f"{QUERY}: confirmed that {SOURCE} and closed the item"
AMBIENT = {"agent": "consumer", "task": "close", "session_id": "consume-session"}
TRANSPORT = "feedback-anchor-creation-transport"

_ULID = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}")
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")


@pytest.fixture(autouse=True)
def _deterministic_server(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LM_RETRIEVAL_TUNING_POLICY",
        "LM_RECALL_CREDIT_POLICY",
        "LM_LOOKUP_CREDIT_POLICY",
        "LM_EXPLICIT_FEEDBACK_POLICY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")
    import living_memory.server as server_module

    monkeypatch.setattr(server_module, "_transport_session_id", lambda: TRANSPORT)


_REAL_UPSERT = query_anchors.upsert_anchor


def _reread_upsert(*args: Any, **kwargs: Any) -> Any:
    """The pre-change creating path: always probe the unique key again."""

    kwargs.pop("absent", None)
    return _REAL_UPSERT(*args, **kwargs)


@contextmanager
def _reread_arm(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with monkeypatch.context() as patch:
        patch.setattr(feedback_module, "upsert_anchor", _reread_upsert)
        yield


def _anchor_identity_selects(statements: list[str]) -> tuple[list[str], list[str]]:
    """Feedback's full exact-identity reads and preparation's presence probes."""

    full = [
        statement for statement in statements
        if statement.startswith("SELECT * FROM query_anchors")
        and "WHERE scope =" in statement and "fingerprint =" in statement
    ]
    presence = [
        statement for statement in statements
        if statement.startswith("SELECT 1 FROM query_anchors")
        and "WHERE scope =" in statement and "fingerprint =" in statement
    ]
    return full, presence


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


def _insert_indexes(statements: list[str]) -> list[int]:
    """First trace position of each distinct adjacently repeated INSERT."""

    indexes = [
        index for index, statement in enumerate(statements)
        if statement.startswith("INSERT INTO query_anchors")
    ]
    return [
        index for position, index in enumerate(indexes)
        if position == 0 or statements[index] != statements[indexes[position - 1]]
    ]


def _consume(
    db_path: Path, *, used: bool = False,
) -> dict[str, Any]:
    """Seed one delivery, then trace the consuming ``memory_remember``."""

    mcp = create_mcp_server(db_path, mcp_factory=FakeMCP)
    store: MemoryStore = mcp.memory_store
    source = mcp.tools["memory_remember"](
        SOURCE,
        {"scope": SCOPE, "agent": "seeder", "session_id": "seed-session"},
        feedback={"unique_agents": 2, "confidence": 0.8},
    )["node"]
    recalled = mcp.tools["memory_recall"](
        QUERY,
        scope=SCOPE,
        max_results=1,
        depth=0,
        ambient_context={"scope": SCOPE, **AMBIENT},
    )
    assert [result["id"] for result in recalled["results"]] == [source["id"]]
    event_id = recalled["recall_event_id"]
    weights_before = store.get_retrieval_weights(SCOPE)

    kwargs: dict[str, Any] = {"used": [source["id"]]} if used else {}
    response, statements = _trace(
        store,
        lambda: mcp.tools["memory_remember"](
            CONSUMER, {"scope": SCOPE, **AMBIENT}, **kwargs,
        ),
    )
    consumer_id = response["node"]["id"]
    full, presence = _anchor_identity_selects(statements)
    return {
        "store": store,
        "source_id": source["id"],
        "consumer_id": consumer_id,
        "event_id": event_id,
        "weights_before": weights_before,
        "response": response,
        "statements": statements,
        "full_anchor_reads": full,
        "presence_probes": presence,
        "insert_indexes": _insert_indexes(statements),
    }


def _close(result: dict[str, Any]) -> None:
    result["store"].close()


def _roles(result: dict[str, Any]) -> dict[str, str]:
    return {
        result["source_id"]: "<source>",
        result["consumer_id"]: "<consumer>",
        result["event_id"]: "<event>",
    }


def test_fresh_implicit_creation_reads_anchor_identity_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _consume(tmp_path / "candidate.sqlite3")
    with _reread_arm(monkeypatch):
        baseline = _consume(tmp_path / "baseline.sqlite3")
    try:
        candidate_store: MemoryStore = candidate["store"]
        baseline_store: MemoryStore = baseline["store"]
        source_id = candidate["source_id"]

        # Baseline proves the fixture exercises the duplicate: two identical
        # full identity reads before the creating INSERT.  The candidate keeps
        # the authoritative reread and drops the upsert's repeated probe.
        candidate_full = candidate["full_anchor_reads"]
        baseline_full = baseline["full_anchor_reads"]
        assert len(candidate["presence_probes"]) == len(baseline["presence_probes"]) >= 1
        assert len(candidate_full) == 1
        assert len(baseline_full) == 2
        assert baseline_full[0] == baseline_full[1] == candidate_full[0]
        insert_at = candidate["insert_indexes"][0]
        assert candidate["statements"].index(candidate_full[0]) < insert_at
        assert len(baseline["insert_indexes"]) == 1
        assert baseline["statements"].index(baseline_full[1]) < baseline["insert_indexes"][0]

        # Exactly the second identical SELECT is gone; nothing else moves.
        candidate_selects = sum(
            1 for statement in candidate["statements"] if statement.startswith("SELECT")
        )
        baseline_selects = sum(
            1 for statement in baseline["statements"] if statement.startswith("SELECT")
        )
        assert len(candidate["statements"]) == len(baseline["statements"]) - 1
        assert candidate_selects == baseline_selects - 1

        # Response and every persisted table, including nodes/provenance,
        # anchors, edges, recall events, ledger and weights, match.
        assert candidate["response"]["implicit_feedback"]["feedback_applied"] is True
        assert _normalized_response(
            candidate["response"], _roles(candidate)
        ) == _normalized_response(baseline["response"], _roles(baseline))
        assert _normalized_dump(candidate_store) == _normalized_dump(baseline_store)

        # The named persisted state, read after the transaction.
        anchor, = candidate_store.list_query_anchors(scope=SCOPE)
        baseline_anchor, = baseline_store.list_query_anchors(scope=SCOPE)
        assert anchor.id != baseline_anchor.id
        assert anchor == candidate_store.get_query_anchor(anchor.id)
        assert (anchor.query, anchor.scope) == (QUERY, SCOPE)
        assert anchor.fingerprint == recall_fingerprint(QUERY, SCOPE)
        assert anchor.reinforcement_count == 0
        assert anchor.embedding == baseline_anchor.embedding
        edge, = candidate_store.list_query_anchor_edges(anchor_id=anchor.id)
        assert (edge.target_id, edge.hits) == (source_id, 1)
        assert edge.weight > 0.0

        consumer = candidate_store.get_node(candidate["consumer_id"])
        assert consumer is not None
        assert [entry["id"] for entry in consumer.provenance["prior_recalls"]] == [
            candidate["event_id"]
        ]
        assert consumer.provenance["prior_recalls"][0]["result_ids"] == [source_id]
        assert consumer.source_traces == [source_id]
        closed = candidate_store.get_recall_event(candidate["event_id"])
        assert closed is not None
        assert closed.feedback_applied is True
        assert closed.feedback_trace_id == candidate["consumer_id"]
        assert candidate_store.credited_node_ids(candidate["event_id"]) == {source_id}

        weights = candidate_store.get_retrieval_weights(SCOPE)
        assert weights == baseline_store.get_retrieval_weights(SCOPE)
        assert weights != candidate["weights_before"]
    finally:
        _close(candidate)
        _close(baseline)


def test_fresh_used_and_grounded_creation_drops_only_the_creating_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh explicit creation plus later confirmation keeps both phases' reads.

    The used mark creates the anchor; the implicit grounded confirmation then
    revalidates the now-existing identity in a separate feedback application.
    Only the creating upsert's second absence probe is redundant.
    """

    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    candidate = _consume(tmp_path / "candidate.sqlite3", used=True)
    with _reread_arm(monkeypatch):
        baseline = _consume(tmp_path / "baseline.sqlite3", used=True)
    try:
        candidate_store: MemoryStore = candidate["store"]
        baseline_store: MemoryStore = baseline["store"]
        source_id = candidate["source_id"]

        candidate_full = candidate["full_anchor_reads"]
        baseline_full = baseline["full_anchor_reads"]
        assert len(candidate["presence_probes"]) == len(baseline["presence_probes"]) >= 1
        assert len(candidate_full) == 2
        assert len(baseline_full) == 3
        candidate_insert = candidate["insert_indexes"][0]
        baseline_insert = baseline["insert_indexes"][0]
        candidate_before = [
            statement for statement in candidate["statements"][:candidate_insert]
            if statement in candidate_full
        ]
        baseline_before = [
            statement for statement in baseline["statements"][:baseline_insert]
            if statement in baseline_full
        ]
        assert len(candidate_before) == 1
        assert len(baseline_before) == 2
        # The post-insert read is the implicit confirmation's separate
        # revalidation of an identity that now exists; it must stay.
        assert candidate_full[1] in candidate["statements"][candidate_insert:]
        assert baseline_full[2] in baseline["statements"][baseline_insert:]
        assert candidate_full[0] == baseline_full[0] == baseline_full[1]

        candidate_selects = sum(
            1 for statement in candidate["statements"] if statement.startswith("SELECT")
        )
        baseline_selects = sum(
            1 for statement in baseline["statements"] if statement.startswith("SELECT")
        )
        assert len(candidate["statements"]) == len(baseline["statements"]) - 1
        assert candidate_selects == baseline_selects - 1

        assert candidate["response"]["feedback_marks"] == {
            "accepted": 1, "dropped": 0, "by_reason": {},
        }
        assert _normalized_response(
            candidate["response"], _roles(candidate)
        ) == _normalized_response(baseline["response"], _roles(baseline))
        assert _normalized_dump(candidate_store) == _normalized_dump(baseline_store)

        anchor, = candidate_store.list_query_anchors(scope=SCOPE)
        baseline_anchor, = baseline_store.list_query_anchors(scope=SCOPE)
        assert anchor.id != baseline_anchor.id
        assert anchor.reinforcement_count == 0
        edge, = candidate_store.list_query_anchor_edges(anchor_id=anchor.id)
        assert (edge.target_id, edge.hits) == (source_id, 1)
        assert candidate_store.credited_node_ids(candidate["event_id"]) == {source_id}
        assert candidate_store.list_query_anchors(scope=SCOPE) == [anchor]
        assert candidate_store.get_retrieval_weights(SCOPE) == (
            baseline_store.get_retrieval_weights(SCOPE)
        )
    finally:
        _close(candidate)
        _close(baseline)


def test_absence_hint_is_scoped_to_the_authoritative_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The creating path asserts absence only when its caller owns a transaction."""

    mcp = create_mcp_server(tmp_path / "hint.sqlite3", mcp_factory=FakeMCP)
    store: MemoryStore = mcp.memory_store
    try:
        target = store.create_node(
            level="trace", content="vermilion coupling torque evidence",
            context={"scope": SCOPE},
        )
        calls: list[dict[str, Any]] = []

        def record(*args: Any, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return _REAL_UPSERT(*args, **kwargs)

        monkeypatch.setattr(feedback_module, "upsert_anchor", record)
        first = RecallEventHeader(id="outside", query=QUERY, scope=SCOPE)
        second_query = "second cobalt identity"
        second = RecallEventHeader(id="inside", query=second_query, scope=SCOPE)
        second_key = (SCOPE, recall_fingerprint(second_query, SCOPE))

        feedback._apply_query_feedback(
            store,
            [(first, (target.id,), ())],
            preparation={(SCOPE, recall_fingerprint(QUERY, SCOPE)): [1.0, 0.0]},
        )
        assert not store.connection.in_transaction
        assert calls[-1]["resolved"] is None
        assert calls[-1]["absent"] is False

        with store.transaction():
            feedback._apply_query_feedback(
                store, [(second, (target.id,), ())],
                preparation={second_key: [0.0, 1.0]},
            )
        assert calls[-1]["resolved"] is None
        assert calls[-1]["absent"] is True
        assert len(store.list_query_anchors(scope=SCOPE)) == 2
    finally:
        store.close()


def test_outside_a_transaction_a_competing_anchor_is_reinforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retained probe sees an anchor committed after the caller's read.

    Passing the absence hint outside a transaction would turn this into a
    unique conflict and lose the edge.  The upsert's own probe must resolve the
    newly visible row instead.
    """

    db = tmp_path / "fallback.sqlite3"
    with MemoryStore(db) as store, MemoryStore(db) as competitor:
        target = store.create_node(
            level="trace", node_id="target",
            content="ochre gasket replacement evidence", context={"scope": SCOPE},
        )
        event = RecallEventHeader(id="event", query=QUERY, scope=SCOPE)
        key = (SCOPE, recall_fingerprint(QUERY, SCOPE))
        real_find = store.find_query_anchor
        inserted: list[Any] = []

        def read_then_compete(scope: str, fingerprint: str) -> Any:
            row = real_find(scope, fingerprint)
            if not inserted:
                inserted.append(
                    competitor.insert_query_anchor(
                        scope=scope, query=QUERY, fingerprint=fingerprint,
                        embedding=[0.5, 0.5],
                    )
                )
            return row

        monkeypatch.setattr(store, "find_query_anchor", read_then_compete)
        statements: list[str] = []
        store.connection.set_trace_callback(statements.append)
        try:
            anchor_ids = feedback._apply_query_feedback(
                store, [(event, (target.id,), ())], preparation={key: [0.5, 0.5]},
            )
        finally:
            store.connection.set_trace_callback(None)

        assert not store.connection.in_transaction
        assert len(inserted) == 1
        anchor = competitor.get_query_anchor(inserted[0].id)
        assert anchor is not None
        assert anchor.reinforcement_count == 1
        assert anchor_ids == [anchor.id]
        edge, = competitor.list_query_anchor_edges(anchor_id=anchor.id)
        assert (edge.target_id, edge.hits) == (target.id, 1)
        full, _presence = _anchor_identity_selects([" ".join(sql.split()) for sql in statements])
        assert len(full) == 2, "the caller's read and the upsert's retained probe"
        assert not [
            sql for sql in statements if sql.lstrip().startswith("INSERT INTO query_anchors")
        ]


def test_foreign_resolved_identity_still_probes_and_exact_row_stays_reused(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "resolved.sqlite3") as store:
        target = store.create_node(
            level="trace", content="resolved identity target",
            context={"scope": SCOPE},
        )
        stored = query_anchors.upsert_anchor(
            store, QUERY, SCOPE, [1.0, 0.0],
        ).anchor
        other = query_anchors.upsert_anchor(
            store, "another question", SCOPE, [0.0, 1.0],
        ).anchor

        reused, statements = _trace(
            store,
            lambda: query_anchors.upsert_anchor(
                store, QUERY, SCOPE, [0.0, 1.0], [target.id],
                resolved=stored, absent=True,
            ),
        )
        full, _presence = _anchor_identity_selects(statements)
        assert full == []
        assert reused.anchor.id == stored.id
        assert reused.created is False and reused.reinforced is True
        assert reused.anchor.embedding == (1.0, 0.0)

        foreign, statements = _trace(
            store,
            lambda: query_anchors.upsert_anchor(
                store, QUERY, SCOPE, [0.0, 1.0], [target.id],
                resolved=other, absent=True,
            ),
        )
        full, _presence = _anchor_identity_selects(statements)
        assert len(full) == 1, "a foreign row cannot assert this identity"
        assert foreign.anchor.id == stored.id
        assert foreign.created is False and foreign.reinforced is True
        assert store.get_query_anchor(other.id).reinforcement_count == 0
        edge, = store.list_query_anchor_edges(anchor_id=stored.id)
        assert (edge.target_id, edge.hits) == (target.id, 2)


def test_default_resolved_none_callers_keep_their_probe(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "default.sqlite3") as store:
        target = store.create_node(
            level="trace", content="default caller target", context={"scope": SCOPE},
        )
        created, statements = _trace(
            store,
            lambda: query_anchors.upsert_anchor(
                store, QUERY, SCOPE, [1.0, 0.0], [target.id],
            ),
        )
        full, _presence = _anchor_identity_selects(statements)
        assert len(full) == 1
        assert created.created is True and created.reinforced is False
        assert len(_insert_indexes(statements)) == 1

        reused, statements = _trace(
            store,
            lambda: query_anchors.upsert_anchor(
                store, QUERY, SCOPE, [0.0, 1.0], [target.id],
            ),
        )
        full, _presence = _anchor_identity_selects(statements)
        assert len(full) == 1
        assert reused.created is False and reused.reinforced is True
        assert reused.anchor.id == created.anchor.id
        assert not _insert_indexes(statements)


def test_unique_conflict_stays_visible_on_the_shortcut(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "unique.sqlite3") as store:
        target = store.create_node(
            level="trace", content="unique conflict target", context={"scope": SCOPE},
        )
        stored = query_anchors.upsert_anchor(
            store, QUERY, SCOPE, [1.0, 0.0],
        ).anchor

        with pytest.raises(sqlite3.IntegrityError):
            query_anchors.upsert_anchor(
                store, QUERY, SCOPE, [0.0, 1.0], [target.id], absent=True,
            )

        current = store.get_query_anchor(stored.id)
        assert current is not None and current.reinforcement_count == 0
        assert len(store.list_query_anchors(scope=SCOPE)) == 1
        assert store.list_query_anchor_edges(anchor_id=stored.id) == []


def test_unique_conflict_remains_an_optional_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A stale absence fact cannot bypass the unique key or escape feedback.

    The first authoritative read is forced to miss an existing row.  The direct
    insert still raises the unique conflict; feedback logs that optional write
    failure, writes no duplicate and keeps the stored anchor untouched.
    """

    with MemoryStore(tmp_path / "conflict.sqlite3") as store:
        target = store.create_node(
            level="trace", node_id="target",
            content="optional conflict target", context={"scope": SCOPE},
        )
        stored = query_anchors.upsert_anchor(
            store, QUERY, SCOPE, [1.0, 0.0],
        ).anchor
        real_find = store.find_query_anchor
        reads: list[tuple[str, str]] = []

        def first_miss(scope: str, fingerprint: str) -> Any:
            reads.append((scope, fingerprint))
            if len(reads) == 1:
                return None
            return real_find(scope, fingerprint)

        monkeypatch.setattr(store, "find_query_anchor", first_miss)
        event = RecallEventHeader(id="event", query=QUERY, scope=SCOPE)
        with caplog.at_level(logging.WARNING, logger="living_memory.feedback"):
            with store.transaction():
                anchor_ids = feedback._apply_query_feedback(
                    store, [(event, (target.id,), ())],
                    preparation={(SCOPE, recall_fingerprint(QUERY, SCOPE)): [0.5, 0.5]},
                )

        assert anchor_ids == []
        assert "query anchor write failed" in caplog.text
        current = store.get_query_anchor(stored.id)
        assert current is not None and current.reinforcement_count == 0
        assert len(store.list_query_anchors(scope=SCOPE)) == 1
        assert store.list_query_anchor_edges(anchor_id=stored.id) == []


def test_created_anchor_rolls_back_with_its_transaction(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "rollback.sqlite3") as store:
        target = store.create_node(
            level="trace", node_id="target",
            content="rollback creation target", context={"scope": SCOPE},
        )
        event = RecallEventHeader(id="event", query=QUERY, scope=SCOPE)
        before = list(store.connection.iterdump())
        with pytest.raises(RuntimeError, match="abort"):
            with store.transaction():
                feedback._apply_query_feedback(
                    store, [(event, (target.id,), ())],
                    preparation={(SCOPE, recall_fingerprint(QUERY, SCOPE)): [0.5, 0.5]},
                )
                raise RuntimeError("abort")
        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before
        assert store.list_query_anchors(scope=SCOPE) == []
