"""A same-session ``memory_lookup`` of a delivered node earns numeric credit.

Reading alone does not confirm the node's relevance to the delivering query.

Grounding credits a delivered result when the closing trace quotes it. Fetching
a node delivered on the same transport is another usage signal. This module
pins how that fetch becomes credit and how it is kept from double-counting:

* **Same assignment as a grounded result.** The looked-up node's usefulness
  moves by exactly what a grounded closure of the same delivery would move
  it, the event scope's retrieval weights move by the same per-channel
  shares, and one anchor edge points at the looked-up node only.
* **Nothing else moves.** A node the event did not deliver, a node delivered
  on another transport, a lookup with no transport identity, and a delivery
  older than the window all credit nothing — while the lookup event itself is
  still recorded, because the record and the credit are separate acts.
* **Once per (event, node), whichever signal is first.** The recall credit
  ledger holds one row per credited pair; a grounded closure after a lookup
  finds the row taken and reinforces nothing (linkage stays exhaustive), and a
  lookup after a grounded closure finds the same.
* **Reversible and derived.** ``LM_LOOKUP_CREDIT_POLICY=off`` keeps the record
  and skips the credit; an unknown value is the default. A failed credit is
  logged and the lookup returns as if nothing had been attempted.
* **Additive schema.** Opening a database without the ledgers creates them,
  with ``schema_version`` still 8, exact node/event rows, and unchanged unrelated
  DDL outside the precisely checked task-index and pending-index migration.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
import logging
import sqlite3

import pytest

from storage_schema_compat import (
    assert_schema_upgrade,
    memory_rows,
    prepare_pre_ledger_schema,
    schema_objects,
    schema_version,
)

import living_memory.feedback as feedback_module
import living_memory.server as server_module
from living_memory.feedback import (
    DEFAULT_LOOKUP_CREDIT_POLICY,
    DEFAULT_LOOKUP_CREDIT_WINDOW_SECONDS,
    LOOKUP_CREDIT_POLICIES,
    _lookup_credit_policy,
    _lookup_credit_window,
    apply_lookup_credit,
)
from living_memory.query_anchors import ANCHOR_EDGE_WEIGHT
from living_memory.server import create_mcp_server
from living_memory.storage import (
    RECALL_CREDIT_LEDGER_TABLE,
    RECALL_LOOKUP_EVENT_TABLE,
    MemoryStore,
    QueryAnchor,
    recall_fingerprint,
)

SCOPE = "project:lookup-credit"
QUERY = "kappa ledger"
AMBIENT = {"agent": "agent-a", "task": "credit-task", "session_id": "credit-session"}
TRANSPORT = "agent-connection"
OTHER_TRANSPORT = "other-connection"

#: Eight delivered results sharing only the two-token query, so a trace that
#: quotes one node's distinctive vocabulary grounds that node and nothing
#: else. Lifted from tests/test_grounded_credit_assignment.py on purpose: the
#: lookup credit is required to equal the grounded credit on this fixture.
BODIES = [
    "alembic migration checksum drift blocked the staging rollout entirely",
    "toolbar palette swatches moved into the ColorDock component last week",
    "cert-manager wildcard certificate renewal needs a dns01 solver token",
    "redis eviction storm traced to a runaway zset with unbounded members",
    "grafana dashboard panel queries broke after the datasource uid rename",
    "kafka consumer lag alert fires when the rebalance protocol thrashes",
    "terraform state lock stuck behind an abandoned dynamodb lease record",
    "webpack chunk splitting regressed the vendor bundle size by a third",
]
USED_INDEX = 3
USED_BODY = BODIES[USED_INDEX]
CONSUMING_TRACE = f"{QUERY} follow-up: confirmed that {USED_BODY} and closed it out"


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

        return decorate if func is None else decorate(func)

    def resource(self, uri: str, **_kwargs: Any) -> Any:
        def decorate(func: Any) -> Any:
            self.resources[uri] = func
            return func

        return decorate

    def prompt(self, func: Any | None = None, **kwargs: Any) -> Any:
        def decorate(inner: Any) -> Any:
            self.prompts[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)


@pytest.fixture(autouse=True)
def _hash_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    for name in (
        "LM_RETRIEVAL_TUNING_POLICY",
        "LM_RECALL_CREDIT_POLICY",
        "LM_LOOKUP_CREDIT_POLICY",
        "LM_LOOKUP_CREDIT_WINDOW_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _stamp(monkeypatch: pytest.MonkeyPatch, transport: str | None) -> None:
    """Make every tool call look like it arrived on ``transport``."""

    monkeypatch.setattr(server_module, "_transport_session_id", lambda: transport)


def _seed(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str | None = TRANSPORT
) -> tuple[Any, MemoryStore, list[str], str]:
    """Eight seeded nodes, one recall on ``transport`` delivering all eight."""

    _stamp(monkeypatch, transport)
    mcp = create_mcp_server(db_path, mcp_factory=FakeMCP)
    store: MemoryStore = mcp.memory_store
    node_ids = [
        mcp.tools["memory_remember"](
            f"{QUERY} {body}",
            {"scope": SCOPE, "agent": "seeder", "session_id": "seed-session"},
        )["node"]["id"]
        for body in BODIES
    ]
    recalled = mcp.tools["memory_recall"](
        QUERY,
        scope=SCOPE,
        max_results=len(BODIES),
        depth=0,
        ambient_context=dict(AMBIENT),
    )
    delivered = [result["id"] for result in recalled["results"]]
    assert sorted(delivered) == sorted(node_ids), "the event must deliver all eight"
    event = store.get_recall_event(recalled["recall_event_id"])
    assert event is not None
    assert event.transport_session_id == transport
    return mcp, store, node_ids, event.id


def _consume(mcp: Any, content: str = CONSUMING_TRACE) -> dict[str, Any]:
    return mcp.tools["memory_remember"](content, {"scope": SCOPE, **AMBIENT})


def _usefulness(store: MemoryStore, node_ids: list[str]) -> list[float]:
    return [store.get_node(node_id).usefulness_score for node_id in node_ids]


def _anchors(store: MemoryStore, scope: str | None = None) -> list[QueryAnchor]:
    return store.list_query_anchors(scope=scope, include_decayed=True)


def _edges(store: MemoryStore, anchor_id: str) -> dict[str, tuple[float, int]]:
    return {
        edge.target_id: (edge.weight, edge.hits)
        for edge in store.list_query_anchor_edges(anchor_id=anchor_id)
    }


def _ledger(store: MemoryStore) -> list[tuple[str, str, str, str]]:
    return [
        (str(row[0]), str(row[1]), str(row[2]), str(row[3]))
        for row in store.connection.execute(
            f"""
            SELECT recall_event_id, node_id, basis, source_id
            FROM {RECALL_CREDIT_LEDGER_TABLE}
            ORDER BY recall_event_id, node_id
            """
        )
    ]


def _lookup_events(store: MemoryStore) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in store.connection.execute(
            f"""
            SELECT lookup_event_id, node_id, occurred_at, transport_session_id
            FROM {RECALL_LOOKUP_EVENT_TABLE}
            ORDER BY occurred_at, node_id
            """
        )
    ]


def _weights(store: MemoryStore, scope: str = SCOPE) -> tuple[float, float, float]:
    weights = store.get_retrieval_weights(scope)
    return (weights.bm25, weights.vector, weights.graph)


def _snapshot(store: MemoryStore, node_ids: list[str]) -> dict[str, Any]:
    """Everything a credit may move: usefulness, weights, anchors, ledger."""

    return {
        "usefulness": _usefulness(store, node_ids),
        "weights": _weights(store),
        "anchors": [
            (anchor.id, anchor.reinforcement_count, _edges(store, anchor.id))
            for anchor in _anchors(store)
        ],
        "ledger": _ledger(store),
    }


def _rewind_event(store: MemoryStore, event_id: str, *, hours: float) -> None:
    """Set ``recall_events.created_at`` back by ``hours``, in the column's own
    second-precision ``...Z`` format."""

    instant = datetime.now(UTC) - timedelta(hours=hours)
    store.connection.execute(
        "UPDATE recall_events SET created_at = ? WHERE id = ?",
        (instant.strftime("%Y-%m-%dT%H:%M:%SZ"), event_id),
    )
    store.connection.commit()


# ---------------------------------------------------------------------------
# The headline: one lookup, one credit, to the looked-up node only
# ---------------------------------------------------------------------------


def test_lookup_of_a_delivered_node_credits_it_like_a_grounded_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, event_id = _seed(tmp_path / "headline.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    before = _snapshot(store, node_ids)
    assert before["anchors"] == [] and before["ledger"] == []

    fetched = mcp.tools["memory_lookup"](node_id=used)

    # The response contract is untouched.
    assert "error" not in fetched
    assert [entry["id"] for entry in fetched["results"]] == [used]
    assert fetched["missing"] == []

    after = _snapshot(store, node_ids)
    moved = [
        index
        for index, (new, old) in enumerate(
            zip(after["usefulness"], before["usefulness"], strict=True)
        )
        if new != old
    ]
    assert moved == [USED_INDEX], "only the looked-up node may move"
    assert after["usefulness"][USED_INDEX] > before["usefulness"][USED_INDEX]
    assert after["weights"] != before["weights"], "the event scope's weights learned"

    # One anchor for the event's query, in the event's scope, with one edge.
    anchors = _anchors(store)
    assert len(anchors) == 1
    assert anchors[0].query == QUERY
    assert anchors[0].scope == SCOPE
    assert _edges(store, anchors[0].id) == {used: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1)}
    assert store.count_query_anchor_edges() == 1

    # The ledger: one row, basis lookup, sourced from the recorded lookup event.
    events = _lookup_events(store)
    assert [event["node_id"] for event in events] == [used]
    assert events[0]["transport_session_id"] == TRANSPORT
    assert _ledger(store) == [(event_id, used, "lookup", events[0]["lookup_event_id"])]


def test_lookup_of_three_delivered_nodes_writes_three_edges_without_readbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One lookup, three newly credited nodes, three edge UPSERTs and no readback.

    The response, usefulness, weights, one anchor with three edges and the
    ledger are the same contract as the single-node headline; only the SQL
    operation count moves: each edge write returns its own row instead of
    rereading it.
    """

    mcp, store, node_ids, event_id = _seed(tmp_path / "lookup-writes.sqlite3", monkeypatch)
    looked_up = node_ids[:3]
    before = _snapshot(store, node_ids)
    assert before["anchors"] == [] and before["ledger"] == []

    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        fetched = mcp.tools["memory_lookup"](node_ids=looked_up)
    finally:
        store.connection.set_trace_callback(None)

    assert "error" not in fetched
    assert [entry["id"] for entry in fetched["results"]] == looked_up
    assert fetched["missing"] == []

    after = _snapshot(store, node_ids)
    moved = [
        index
        for index, (new, old) in enumerate(
            zip(after["usefulness"], before["usefulness"], strict=True)
        )
        if new != old
    ]
    assert moved == list(range(3)), "only the looked-up nodes may move"
    assert after["weights"] != before["weights"], "the event scope's weights learned"

    anchors = _anchors(store)
    assert len(anchors) == 1
    assert anchors[0].query == QUERY
    assert anchors[0].scope == SCOPE
    assert _edges(store, anchors[0].id) == {
        node_id: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1) for node_id in looked_up
    }
    assert store.count_query_anchor_edges() == 3

    events = {event["node_id"]: event for event in _lookup_events(store)}
    assert set(events) == set(looked_up)
    assert _ledger(store) == [
        (event_id, node_id, "lookup", events[node_id]["lookup_event_id"])
        for node_id in sorted(looked_up)
    ]

    assert sum("INSERT INTO query_anchor_edges" in sql for sql in statements) == 3
    assert not [sql for sql in statements if "FROM query_anchor_edges" in sql]


def _anchor_identity_selects(statements: list[str]) -> tuple[list[str], list[str]]:
    """Feedback's full exact-identity reads and preparation's presence probes."""

    full = [
        sql for sql in statements
        if sql.lstrip().startswith("SELECT * FROM query_anchors")
        and "WHERE scope =" in sql and "fingerprint =" in sql
    ]
    presence = [
        sql for sql in statements
        if sql.lstrip().startswith("SELECT 1 FROM query_anchors")
        and "WHERE scope =" in sql and "fingerprint =" in sql
    ]
    return full, presence


def test_existing_anchor_lookup_resolves_its_identity_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second lookup with an existing anchor reads the identity once.

    Preparation keeps its payload-free presence probe, and feedback keeps its
    authoritative revalidation; the reinforcing upsert reuses that row instead
    of probing the same ``(scope, fingerprint)`` again. The response, ledger,
    credit and anchor state must be what an independent connection reads.
    """

    db = tmp_path / "existing-anchor.sqlite3"
    mcp, store, node_ids, event_id = _seed(db, monkeypatch)
    first = mcp.tools["memory_lookup"](node_id=node_ids[0])
    assert "error" not in first
    anchor, = _anchors(store)
    assert anchor.reinforcement_count == 0
    looked_up = node_ids[1:4]
    before = _snapshot(store, node_ids)

    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        fetched = mcp.tools["memory_lookup"](node_ids=looked_up)
    finally:
        store.connection.set_trace_callback(None)

    full, presence = _anchor_identity_selects(statements)
    assert len(presence) == 1, "preparation keeps its exact-identity presence probe"
    assert len(full) == 1, "the authoritative read is reused by the reinforcing upsert"

    assert "error" not in fetched
    assert [entry["id"] for entry in fetched["results"]] == looked_up
    assert fetched["missing"] == []

    after = _snapshot(store, node_ids)
    moved = [
        index
        for index, (new, old) in enumerate(
            zip(after["usefulness"], before["usefulness"], strict=True)
        )
        if new != old
    ]
    assert moved == [1, 2, 3], "only the credited targets may move"
    assert after["weights"] != before["weights"], "the event scope's weights learned"
    assert {row[1] for row in after["ledger"]} == {node_ids[0], *looked_up}
    assert len(after["ledger"]) == 4
    expected_edges = {
        node_id: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1)
        for node_id in [node_ids[0], *looked_up]
    }
    assert after["anchors"] == [(anchor.id, 1, expected_edges)]

    with MemoryStore(db) as independent:
        assert [independent.get_node(node_id).content for node_id in looked_up] == [
            entry["content"] for entry in fetched["results"]
        ]
        reread = independent.find_query_anchor(SCOPE, recall_fingerprint(QUERY, SCOPE))
        assert reread is not None
        assert (
            reread.id, reread.reinforcement_count, _edges(independent, reread.id)
        ) == after["anchors"][0]
        assert reread.query == anchor.query == QUERY
        assert reread.embedding == anchor.embedding
        assert independent.credited_node_ids(event_id) == {node_ids[0], *looked_up}
        assert _ledger(independent) == after["ledger"]


def test_first_anchor_lookup_keeps_the_creation_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No anchor yet: feedback and the creating upsert both probe and then insert.

    The reuse is limited to an already-resolved existing anchor, so the first
    lookup still stores the query, its prepared vector, and no reinforcement.
    """

    mcp, store, node_ids, event_id = _seed(tmp_path / "first-anchor.sqlite3", monkeypatch)
    looked_up = node_ids[:2]

    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        fetched = mcp.tools["memory_lookup"](node_ids=looked_up)
    finally:
        store.connection.set_trace_callback(None)

    full, presence = _anchor_identity_selects(statements)
    assert len(presence) == 1
    assert len(full) == 2, "a missing anchor is probed by feedback and by the creating upsert"
    assert not [
        sql for sql in statements if sql.lstrip().startswith("UPDATE query_anchors")
    ], "the creation path must not reinforce"

    assert "error" not in fetched
    assert [entry["id"] for entry in fetched["results"]] == looked_up
    anchor, = _anchors(store)
    assert anchor.query == QUERY and anchor.scope == SCOPE
    assert anchor.reinforcement_count == 0
    assert _edges(store, anchor.id) == {
        node_id: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1) for node_id in looked_up
    }
    assert store.credited_node_ids(event_id) == set(looked_up)


def test_lookup_credit_equals_grounded_credit_for_the_same_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same fixture, two signals, identical credit.

    Arm A credits the used node through a lookup; arm B through the grounded
    closure the credit-assignment work ships. Both start from the same
    seeded state, so the feedback call — the event's recorded per-channel
    scores for that result, ``useful=True``, ``signal`` at the delivered
    rank, the event's scope — and the usefulness increment must come out
    equal. (The resulting weights are compared as signals, not as stored
    values: the closure's linkage edges give the scope graph evidence before
    the credit lands, which lifts the graph-weight floor — an artifact of
    ordering, not of the credit.)
    """

    calls: list[tuple[int, str, tuple[float, float, float], bool, float, str]] = []
    original = feedback_module.apply_retrieval_feedback

    def recording(store: MemoryStore, result: Any, **kwargs: Any) -> Any:
        calls.append(
            (
                id(store),
                str(result.node_id),
                (result.bm25_score, result.vector_score, result.graph_score),
                bool(kwargs["useful"]),
                float(kwargs["signal"]),
                str(kwargs["scope"]),
            )
        )
        return original(store, result, **kwargs)

    monkeypatch.setattr(feedback_module, "apply_retrieval_feedback", recording)
    mcp_a, store_a, ids_a, _event_a = _seed(tmp_path / "lookup.sqlite3", monkeypatch)
    mcp_b, store_b, ids_b, _event_b = _seed(tmp_path / "grounded.sqlite3", monkeypatch)
    base_a = _usefulness(store_a, ids_a)
    base_b = _usefulness(store_b, ids_b)
    assert base_a == base_b and _weights(store_a) == _weights(store_b)
    assert calls == [], "seeding credits nothing"

    mcp_a.tools["memory_lookup"](node_id=ids_a[USED_INDEX])
    consumed = _consume(mcp_b)
    assert consumed["implicit_feedback"]["feedback_applied"] is True

    def credited(store: MemoryStore, ids: list[str]) -> list[tuple[int, Any, bool, float, str]]:
        return [
            (ids.index(node_id), scores, useful, signal, scope)
            for owner, node_id, scores, useful, signal, scope in calls
            if owner == id(store)
        ]

    lookup_calls = credited(store_a, ids_a)
    grounded_calls = credited(store_b, ids_b)
    rank = store_a.get_recall_event(_event_a).result_ids.index(ids_a[USED_INDEX])
    assert lookup_calls == [
        (USED_INDEX, lookup_calls[0][1], True, pytest.approx(max(0.2, 1.0 / (rank + 1))), SCOPE)
    ]
    assert lookup_calls == grounded_calls

    delta_a = [new - old for new, old in zip(_usefulness(store_a, ids_a), base_a, strict=True)]
    delta_b = [new - old for new, old in zip(_usefulness(store_b, ids_b), base_b, strict=True)]
    assert delta_a[USED_INDEX] > 0
    assert delta_a == pytest.approx(delta_b)
    edges_a = {ids_a.index(k): v for k, v in _edges(store_a, _anchors(store_a)[0].id).items()}
    edges_b = {ids_b.index(k): v for k, v in _edges(store_b, _anchors(store_b)[0].id).items()}
    assert edges_a == edges_b == {USED_INDEX: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1)}
    assert [row[1:3] for row in _ledger(store_a)] == [(ids_a[USED_INDEX], "lookup")]
    assert [row[1:3] for row in _ledger(store_b)] == [(ids_b[USED_INDEX], "grounded")]


def test_one_lookup_of_several_delivered_ids_credits_each_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, event_id = _seed(tmp_path / "several.sqlite3", monkeypatch)
    first, second = node_ids[0], node_ids[5]
    before = _usefulness(store, node_ids)

    fetched = mcp.tools["memory_lookup"](
        node_ids=[first, "01NOPEnotarealnodeid000000", second, first]
    )
    assert [entry["id"] for entry in fetched["results"]] == [first, second]
    assert fetched["missing"] == ["01NOPEnotarealnodeid000000"]

    after = _usefulness(store, node_ids)
    moved = {index for index, (a, b) in enumerate(zip(after, before, strict=True)) if a != b}
    assert moved == {0, 5}
    lookup_id = _lookup_events(store)[0]["lookup_event_id"]
    assert _ledger(store) == sorted(
        [(event_id, first, "lookup", lookup_id), (event_id, second, "lookup", lookup_id)]
    )
    anchors = _anchors(store)
    assert len(anchors) == 1, "one event, one anchor, however many of its results were fetched"
    assert set(_edges(store, anchors[0].id)) == {first, second}

    # The same ids again: the ledger holds, nothing moves a second time.
    mcp.tools["memory_lookup"](node_ids=[first, second])
    assert _usefulness(store, node_ids) == after
    assert len(_ledger(store)) == 2
    assert _edges(store, anchors[0].id) == {
        first: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1),
        second: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1),
    }


def test_lookup_credits_the_newest_delivery_of_the_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, first_event = _seed(tmp_path / "newest.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    second_event = mcp.tools["memory_recall"](
        QUERY, scope=SCOPE, max_results=len(BODIES), depth=0, ambient_context=dict(AMBIENT)
    )["recall_event_id"]
    assert second_event != first_event

    mcp.tools["memory_lookup"](node_id=used)

    assert [row[0] for row in _ledger(store)] == [second_event]
    assert store.credited_node_ids(second_event) == {used}
    assert store.credited_node_ids(first_event) == set()


# ---------------------------------------------------------------------------
# What must never earn credit
# ---------------------------------------------------------------------------


def _assert_recorded_but_uncredited(
    store: MemoryStore,
    node_ids: list[str],
    before: dict[str, Any],
    *,
    lookups: int,
    transport: str | None,
) -> None:
    assert _snapshot(store, node_ids) == before
    events = _lookup_events(store)
    assert len({event["lookup_event_id"] for event in events}) == lookups
    assert {event["transport_session_id"] for event in events} == {transport}


def test_lookup_of_an_undelivered_node_credits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, _event_id = _seed(tmp_path / "undelivered.sqlite3", monkeypatch)
    # Written straight to the store: no recall delivered it, and nothing on
    # the server path ran that could close the pending event.
    stranger = store.append_trace(f"{QUERY} {USED_BODY} restated elsewhere", {"scope": SCOPE})
    watched = [*node_ids, stranger.id]
    before = _snapshot(store, watched)

    fetched = mcp.tools["memory_lookup"](node_id=stranger.id)

    assert [entry["id"] for entry in fetched["results"]] == [stranger.id]
    _assert_recorded_but_uncredited(store, watched, before, lookups=1, transport=TRANSPORT)


def test_lookup_of_a_node_delivered_on_another_transport_credits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, _event_id = _seed(tmp_path / "other-transport.sqlite3", monkeypatch)
    before = _snapshot(store, node_ids)

    _stamp(monkeypatch, OTHER_TRANSPORT)
    mcp.tools["memory_lookup"](node_id=node_ids[USED_INDEX])

    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=OTHER_TRANSPORT)


def test_lookup_without_transport_identity_credits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, _event_id = _seed(tmp_path / "unstamped.sqlite3", monkeypatch)
    before = _snapshot(store, node_ids)

    _stamp(monkeypatch, None)
    mcp.tools["memory_lookup"](node_id=node_ids[USED_INDEX])

    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=None)


def test_delivery_on_an_unstamped_recall_credits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No transport on the *recall* side means no join either."""

    mcp, store, node_ids, _event_id = _seed(tmp_path / "unstamped-recall.sqlite3", monkeypatch, None)
    before = _snapshot(store, node_ids)

    _stamp(monkeypatch, TRANSPORT)
    mcp.tools["memory_lookup"](node_id=node_ids[USED_INDEX])

    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=TRANSPORT)


def test_lookup_after_the_window_credits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, event_id = _seed(tmp_path / "window.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    before = _snapshot(store, node_ids)

    _rewind_event(store, event_id, hours=25)
    mcp.tools["memory_lookup"](node_id=used)
    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=TRANSPORT)

    # Positive control on the same rows: inside the window, the same lookup
    # credits, so the miss above was the window and not something else.
    _rewind_event(store, event_id, hours=23)
    mcp.tools["memory_lookup"](node_id=used)
    assert _usefulness(store, node_ids)[USED_INDEX] > before["usefulness"][USED_INDEX]
    assert [row[:3] for row in _ledger(store)] == [(event_id, used, "lookup")]


def test_window_is_env_tunable_and_falls_back_on_garbage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _lookup_credit_window() == timedelta(seconds=DEFAULT_LOOKUP_CREDIT_WINDOW_SECONDS)
    monkeypatch.setenv("LM_LOOKUP_CREDIT_WINDOW_SECONDS", "3600")
    assert _lookup_credit_window() == timedelta(hours=1)
    for garbage in ("soon", "-5", "0", "1.5", ""):
        monkeypatch.setenv("LM_LOOKUP_CREDIT_WINDOW_SECONDS", garbage)
        assert _lookup_credit_window() == timedelta(seconds=DEFAULT_LOOKUP_CREDIT_WINDOW_SECONDS)

    mcp, store, node_ids, event_id = _seed(tmp_path / "short-window.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    before = _snapshot(store, node_ids)
    _rewind_event(store, event_id, hours=2)

    monkeypatch.setenv("LM_LOOKUP_CREDIT_WINDOW_SECONDS", "3600")
    mcp.tools["memory_lookup"](node_id=used)
    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=TRANSPORT)

    monkeypatch.setenv("LM_LOOKUP_CREDIT_WINDOW_SECONDS", "soon")
    mcp.tools["memory_lookup"](node_id=used)
    assert _usefulness(store, node_ids)[USED_INDEX] > before["usefulness"][USED_INDEX]


def test_a_delivery_after_the_lookup_is_not_a_delivery_it_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Order matters: the event must precede the fetch, at second precision."""

    mcp, store, node_ids, event_id = _seed(tmp_path / "future.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    before = _snapshot(store, node_ids)

    _rewind_event(store, event_id, hours=-1)
    mcp.tools["memory_lookup"](node_id=used)
    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=TRANSPORT)


# ---------------------------------------------------------------------------
# Once per (event, node), whichever signal comes first
# ---------------------------------------------------------------------------


def test_grounded_closure_after_a_lookup_does_not_credit_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, event_id = _seed(tmp_path / "lookup-then-close.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]

    mcp.tools["memory_lookup"](node_id=used)
    after_lookup = _snapshot(store, node_ids)
    lookup_id = _lookup_events(store)[0]["lookup_event_id"]
    assert after_lookup["ledger"] == [(event_id, used, "lookup", lookup_id)]
    assert len(after_lookup["anchors"]) == 1

    consumed = _consume(mcp)
    trace_id = consumed["node"]["id"]

    # The closure records the complete delivery history without related edges.
    assert consumed["implicit_feedback"]["recall_event_ids"] == [event_id]
    trace = store.get_node(trace_id)
    assert set(trace.provenance["recalled_nodes"]) == set(node_ids)
    assert set(trace.source_traces) == set(node_ids)
    assert [entry["id"] for entry in trace.provenance["prior_recalls"]] == [event_id]
    related = {
        connection.target_id
        for connection in store.list_connections(source_id=trace_id, relation_type="related")
    }
    assert related == set()
    assert store.get_recall_event(event_id).feedback_trace_id == trace_id

    # But the one node it grounded was already credited by the lookup: no
    # second usefulness move, no second weight update, no second anchor edge
    # and no second ledger row. The closure reinforced nothing at all.
    assert consumed["implicit_feedback"]["feedback_applied"] is False
    assert _snapshot(store, node_ids) == after_lookup
    assert _edges(store, _anchors(store)[0].id) == {used: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1)}

    # A later lookup is still a read of the same credited pair.
    mcp.tools["memory_lookup"](node_id=used)
    assert _snapshot(store, node_ids) == after_lookup
    assert len(_lookup_events(store)) == 2


def test_lookup_after_a_grounded_closure_credits_only_what_the_closure_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, store, node_ids, event_id = _seed(tmp_path / "close-then-lookup.sqlite3", monkeypatch)
    used, unused = node_ids[USED_INDEX], node_ids[0]

    consumed = _consume(mcp)
    trace_id = consumed["node"]["id"]
    assert consumed["implicit_feedback"]["feedback_applied"] is True
    after_closure = _snapshot(store, node_ids)
    assert after_closure["ledger"] == [(event_id, used, "grounded", trace_id)]
    anchor = _anchors(store)[0]

    # The grounded node again: its credit is spent, the lookup is recorded.
    mcp.tools["memory_lookup"](node_id=used)
    assert _snapshot(store, node_ids) == after_closure
    assert len(_lookup_events(store)) == 1

    # A delivered node the trace did not quote: the lookup is the first usage
    # signal for it, and it earns the credit the closure could not give it —
    # the union the whole feature exists for.
    mcp.tools["memory_lookup"](node_id=unused)
    assert _usefulness(store, node_ids)[0] > after_closure["usefulness"][0]
    assert _usefulness(store, node_ids)[USED_INDEX] == after_closure["usefulness"][USED_INDEX]
    lookup_id = [event for event in _lookup_events(store) if event["node_id"] == unused][0][
        "lookup_event_id"
    ]
    assert _ledger(store) == sorted(
        [(event_id, used, "grounded", trace_id), (event_id, unused, "lookup", lookup_id)]
    )
    anchors = _anchors(store)
    assert [a.id for a in anchors] == [anchor.id], "same question, same anchor"
    assert anchors[0].reinforcement_count == anchor.reinforcement_count + 1
    assert _edges(store, anchor.id) == {
        used: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1),
        unused: (pytest.approx(ANCHOR_EDGE_WEIGHT), 1),
    }


def test_grounded_negative_does_not_blame_a_looked_up_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ledger says the node was used; the closure must not call it unused."""

    monkeypatch.setenv("LM_RECALL_CREDIT_POLICY", "grounded_negative")
    mcp, store, node_ids, _event_id = _seed(tmp_path / "negative.sqlite3", monkeypatch)
    looked_up = 0
    mcp.tools["memory_lookup"](node_id=node_ids[looked_up])
    after_lookup = _usefulness(store, node_ids)

    _consume(mcp)

    after = _usefulness(store, node_ids)
    assert after[looked_up] == after_lookup[looked_up], "looked-up: neither blamed nor re-credited"
    assert after[USED_INDEX] > after_lookup[USED_INDEX]
    for index, (new, old) in enumerate(zip(after, after_lookup, strict=True)):
        if index not in (looked_up, USED_INDEX):
            assert new < old, f"ungrounded result {index} should be penalized"


# ---------------------------------------------------------------------------
# The env switch
# ---------------------------------------------------------------------------


def test_policy_off_records_the_lookup_and_credits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "off")
    mcp, store, node_ids, event_id = _seed(tmp_path / "off.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    before = _snapshot(store, node_ids)

    fetched = mcp.tools["memory_lookup"](node_id=used)
    assert [entry["id"] for entry in fetched["results"]] == [used]
    _assert_recorded_but_uncredited(store, node_ids, before, lookups=1, transport=TRANSPORT)

    # An unknown value is the default, never a silent off.
    monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "nonsense")
    mcp.tools["memory_lookup"](node_id=used)
    assert _usefulness(store, node_ids)[USED_INDEX] > before["usefulness"][USED_INDEX]
    assert [row[:3] for row in _ledger(store)] == [(event_id, used, "lookup")]
    assert len({event["lookup_event_id"] for event in _lookup_events(store)}) == 2


def test_lookup_policy_surface_is_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    assert LOOKUP_CREDIT_POLICIES == ("delivered", "off")
    assert DEFAULT_LOOKUP_CREDIT_POLICY == "delivered"
    assert _lookup_credit_policy() == "delivered"
    for policy in LOOKUP_CREDIT_POLICIES:
        monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", policy.upper())
        assert _lookup_credit_policy() == policy
    monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "nonsense")
    assert _lookup_credit_policy() == DEFAULT_LOOKUP_CREDIT_POLICY


def test_apply_lookup_credit_reads_nothing_when_off_or_unstamped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with MemoryStore(tmp_path / "noread.sqlite3") as store:
        statements: list[str] = []
        store.connection.set_trace_callback(statements.append)
        try:
            monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "off")
            outcome = apply_lookup_credit(store, "LOOKUP", ["X"], TRANSPORT, datetime.now(UTC))
            assert (outcome.lookup_event_id, outcome.credited, outcome.anchor_ids) == ("LOOKUP", [], [])
            monkeypatch.delenv("LM_LOOKUP_CREDIT_POLICY")
            for transport in (None, ""):
                outcome = apply_lookup_credit(store, "LOOKUP", ["X"], transport, datetime.now(UTC))
                assert outcome.credited == []
            outcome = apply_lookup_credit(store, "LOOKUP", ["", "  "], TRANSPORT, datetime.now(UTC))
            assert outcome.credited == []
        finally:
            store.connection.set_trace_callback(None)
        assert statements == []


# ---------------------------------------------------------------------------
# Derived: a failed credit never fails the lookup
# ---------------------------------------------------------------------------


def test_failed_credit_leaves_the_lookup_and_its_record_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    mcp, store, node_ids, event_id = _seed(tmp_path / "failure.sqlite3", monkeypatch)
    used = node_ids[USED_INDEX]
    before = _usefulness(store, node_ids)

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("retrieval weights are on fire")

    monkeypatch.setattr(feedback_module, "apply_retrieval_feedback", boom)
    with caplog.at_level(logging.WARNING, logger="living_memory.feedback"):
        fetched = mcp.tools["memory_lookup"](node_id=used)

    assert "error" not in fetched
    assert [entry["id"] for entry in fetched["results"]] == [used]
    events = _lookup_events(store)
    assert [event["node_id"] for event in events] == [used]
    assert _usefulness(store, node_ids) == before
    assert _anchors(store) == []
    assert any("lookup credit failed" in record.message for record in caplog.records)
    assert _ledger(store) == []


# ---------------------------------------------------------------------------
# The ledger itself
# ---------------------------------------------------------------------------


def test_claim_is_first_writer_wins_and_reads_back(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "ledger.sqlite3") as store:
        assert store.credited_node_ids("E1") == set()
        assert store.claim_recall_credit("E1", "N1", basis="lookup", source_id="L1") is True
        assert store.claim_recall_credit("E1", "N1", basis="grounded", source_id="T1") is False
        assert store.claim_recall_credit("E1", "N2", basis="grounded", source_id="T1") is True
        assert store.claim_recall_credit("E2", "N1", basis="lookup", source_id="L2") is True
        assert store.credited_node_ids("E1") == {"N1", "N2"}
        assert store.credited_node_ids("E2") == {"N1"}
        assert _ledger(store) == [
            ("E1", "N1", "lookup", "L1"),
            ("E1", "N2", "grounded", "T1"),
            ("E2", "N1", "lookup", "L2"),
        ]
        with pytest.raises(ValueError, match="basis"):
            store.claim_recall_credit("E1", "N3", basis="attested", source_id="A1")
        with pytest.raises(ValueError, match="instant"):
            store.claim_recall_credit(
                "E1", "N3", basis="lookup", source_id="L1", credited_at="not a time"
            )
        assert store.credited_node_ids("E1") == {"N1", "N2"}

        # Committed, not merely staged: a second connection sees the rows.
        other = sqlite3.connect(tmp_path / "ledger.sqlite3")
        try:
            assert other.execute(f"SELECT COUNT(*) FROM {RECALL_CREDIT_LEDGER_TABLE}").fetchone()[0] == 3
        finally:
            other.close()


# ---------------------------------------------------------------------------
# Additive ledger schema alongside the explicit derived task-index migration
# ---------------------------------------------------------------------------

def test_reopening_pre_ledger_schema_creates_credit_once_across_bases(tmp_path: Path) -> None:
    db = tmp_path / "existing.sqlite3"
    with MemoryStore(db) as store:
        node = store.append_trace("ledger fixture trace body", {"scope": SCOPE, **AMBIENT})
        event = store.record_recall_event(
            query="ledger fixture",
            scope=SCOPE,
            ambient_context=dict(AMBIENT),
            results=[{"node_id": node.id, "rank": 0, "bm25_score": 1.0, "vector_score": 0.5}],
        )
        rows = memory_rows(store.connection)
    before = prepare_pre_ledger_schema(db)

    with MemoryStore(db) as reopened:
        assert memory_rows(reopened.connection) == rows
        assert [n.id for n, _ in reopened.search_content('"credit-task"')] == [node.id]
        assert [n.id for n, _ in reopened.search_content("body")] == [node.id]
        # Usable at once: the whole migration was the open.
        assert reopened.claim_recall_credit(event.id, node.id, basis="grounded", source_id="T") is True
        assert reopened.claim_recall_credit(event.id, node.id, basis="lookup", source_id="L") is False
        assert reopened.credited_node_ids(event.id) == {node.id}
        credit_rows = [tuple(row) for row in reopened.connection.execute(
            f"SELECT * FROM {RECALL_CREDIT_LEDGER_TABLE}"
        )]
        assert len(credit_rows) == 1

    after = schema_objects(db)
    assert_schema_upgrade(before, after)
    assert schema_version(db) == "8"

    with MemoryStore(db) as again:
        assert memory_rows(again.connection) == rows
        assert again.credited_node_ids(event.id) == {node.id}
        assert again.claim_recall_credit(event.id, node.id, basis="lookup", source_id="L2") is False
        assert [tuple(row) for row in again.connection.execute(
            f"SELECT * FROM {RECALL_CREDIT_LEDGER_TABLE}"
        )] == credit_rows
        assert [n.id for n, _ in again.search_content('"credit-task"')] == [node.id]
        assert [n.id for n, _ in again.search_content("body")] == [node.id]
    assert schema_objects(db) == after
    assert schema_version(db) == "8"
