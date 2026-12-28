"""SQL trace and semantic regressions for inline recall history delivery writes."""

from __future__ import annotations

import asyncio
from collections import Counter
import json
from pathlib import Path
import sqlite3

from fastmcp import Client
import pytest

import living_memory.storage as storage_mod
from living_memory.server import create_mcp_server
from living_memory.storage import (
    RECALL_DELIVERY_HISTORY_STATE_TABLE,
    RECALL_DELIVERY_HISTORY_TABLE,
    RECALL_HISTORY_EVENT_TABLE,
    RECALL_HISTORY_RESULT_TABLE,
    MemoryStore,
)


def _trace_history_sql(store: MemoryStore) -> Counter[str]:
    counts: Counter[str] = Counter()

    def trace(sql: str) -> None:
        norm = " ".join(sql.split())
        upper = norm.upper()
        if (
            upper.startswith("SELECT ")
            and norm.partition(" FROM ")[2].startswith(f"{RECALL_HISTORY_EVENT_TABLE} ")
            and "recall_event_id = '" in norm
        ):
            counts["select_history_event_by_id"] += 1
        elif (
            f"UPDATE {RECALL_DELIVERY_HISTORY_TABLE} SET transport_matched =" in norm
            and "fallback_consumed =" in norm
        ):
            counts["update_delivery_outcomes"] += 1
        elif (
            f"DELETE FROM {RECALL_HISTORY_RESULT_TABLE} WHERE recall_event_id =" in norm
        ):
            counts["delete_history_results"] += 1
        elif (
            f"DELETE FROM {RECALL_DELIVERY_HISTORY_TABLE} WHERE delivery_event_id =" in norm
        ):
            counts["delete_delivery_history"] += 1
        elif f"INSERT INTO {RECALL_DELIVERY_HISTORY_TABLE} (" in norm:
            counts["insert_delivery_history"] += 1

    store.connection.set_trace_callback(trace)
    return counts


def _organic_tail(*tail_ids: str) -> list[dict[str, str]]:
    return [{"node_id": f"HEAD-{idx}"} for idx in range(3)] + [
        {"node_id": nid} for nid in tail_ids
    ]


def _delivery_rows(store: MemoryStore, event_id: str | None = None) -> list[tuple]:
    where = "WHERE delivery_event_id = ?" if event_id is not None else ""
    params = (event_id,) if event_id is not None else ()
    return [
        tuple(row)
        for row in store.connection.execute(
            f"""
            SELECT node_id, delivered_at, outcome_end,
                   transport_session_id, scope, task,
                   transport_matched, transport_consumed,
                   fallback_consumed, lookup_consumed
            FROM {RECALL_DELIVERY_HISTORY_TABLE}
            {where}
            ORDER BY delivered_at, node_id
            """,
            params,
        )
    ]


def test_fresh_recall_inlines_delivery_outcomes_without_reread_update_or_empty_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with MemoryStore(tmp_path / "fresh.sqlite3") as store:
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T00:00:00.000000Z")
        counts = _trace_history_sql(store)
        _, ev1 = store.record_recall(
            query="first",
            scope="project:inline",
            results=_organic_tail("N-A", "N-B", "N-C"),
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 0
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_history_results"] == 0
        assert counts["delete_delivery_history"] == 0
        assert counts["insert_delivery_history"] == 3
        assert _delivery_rows(store, ev1) == [
            ("N-A", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, None),
            ("N-B", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, None),
            ("N-C", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, None),
        ]

        # Fresh recall with inline recall_map and same transport consumes N-A on ev1.
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T01:00:00.000000Z")
        counts = _trace_history_sql(store)
        _, ev2 = store.record_recall(
            query="second",
            scope="project:inline",
            results=_organic_tail("N-A", "N-D"),
            recall_map={"clusters": [{"medoid": {"node_id": "N-MAP"}}]},
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 0
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_history_results"] == 0
        assert counts["delete_delivery_history"] == 0
        assert counts["insert_delivery_history"] == 3
        assert _delivery_rows(store, ev1) == [
            ("N-A", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 1, 1, 1, None),
            ("N-B", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, None),
            ("N-C", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, None),
        ]
        assert _delivery_rows(store, ev2) == [
            ("N-A", "2026-06-01T01:00:00.000000Z", "2026-06-02T01:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, None),
            ("N-D", "2026-06-01T01:00:00.000000Z", "2026-06-02T01:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, None),
            ("N-MAP", "2026-06-01T01:00:00.000000Z", "2026-06-02T01:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, None),
        ]

        # Once a lookup exists, new observable deliveries start with lookup_consumed = 0.
        store.record_lookup_event(["N-MAP"], occurred_at="2026-06-01T02:00:00Z")
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T03:00:00.000000Z")
        counts = _trace_history_sql(store)
        _, ev3 = store.record_recall(
            query="third",
            scope="project:inline",
            results=_organic_tail("N-E"),
            ambient_context={"transport_session_id": "T2", "task": "task-2"},
            log_access=False,
            event_id_only=True,
        )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 0
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_history_results"] == 0
        assert counts["delete_delivery_history"] == 0
        assert counts["insert_delivery_history"] == 1
        assert _delivery_rows(store, ev3) == [
            ("N-E", "2026-06-01T03:00:00.000000Z", "2026-06-02T03:00:00.000000Z", "T2", "project:inline", "task-2", 0, 0, 0, 0),
        ]


def test_late_attach_recall_map_reads_event_once_and_inlines_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with MemoryStore(tmp_path / "late_attach.sqlite3") as store:
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T00:00:00.000000Z")
        _, ev_tail = store.record_recall(
            query="tail",
            scope="project:inline",
            results=_organic_tail("N-A"),
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T00:10:00.000000Z")
        _, ev_head = store.record_recall(
            query="head-only",
            scope="project:inline",
            results=[{"node_id": "HEAD-0"}],
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T01:00:00.000000Z")
        store.record_recall(
            query="consumer",
            scope="project:inline",
            results=[{"node_id": "N-MEDOID"}],
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )

        # Late attach on event with existing deliveries deletes once, reads event once, 0 updates.
        counts = _trace_history_sql(store)
        store.attach_recall_map(
            ev_tail,
            {"clusters": [{"medoid": {"node_id": "N-MEDOID"}}, {"medoid": {"node_id": "N-MISS"}}]},
        )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 1
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_delivery_history"] == 1
        assert counts["insert_delivery_history"] == 3
        assert _delivery_rows(store, ev_tail) == [
            ("N-A", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, None),
            ("N-MEDOID", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 1, 1, 1, None),
            ("N-MISS", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, None),
        ]

        # Late attach on head-only recall (0 existing deliveries) skips DELETE too.
        counts = _trace_history_sql(store)
        store.attach_recall_map(
            ev_head,
            {"clusters": [{"medoid": {"node_id": "N-MEDOID"}}]},
        )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 1
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_delivery_history"] == 0
        assert counts["insert_delivery_history"] == 1
        assert _delivery_rows(store, ev_head) == [
            ("N-MEDOID", "2026-06-01T00:10:00.000000Z", "2026-06-02T00:10:00.000000Z", "T1", "project:inline", "task-1", 1, 1, 1, None),
        ]

        # Clearing the map on head-only recall removes the previously inserted delivery row.
        counts = _trace_history_sql(store)
        store.attach_recall_map(ev_head, None)
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 1
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_delivery_history"] == 1
        assert counts["insert_delivery_history"] == 0
        assert _delivery_rows(store, ev_head) == []


def test_on_conflict_out_of_order_backfill_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "lifecycle.sqlite3"
    with MemoryStore(db) as store:
        # Record a later consumer and lookup first to test out-of-order / backfill.
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-05T02:00:00.000000Z")
        _, ev_later = store.record_recall(
            query="later",
            scope="project:inline",
            results=_organic_tail("N-CONSUMED"),
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )
        store.record_lookup_event(["N-LOOKED"], occurred_at="2026-06-05T03:00:00Z")

        # Out-of-order earlier event (occurred_at < later consumer and < lookup).
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-05T01:00:00.000000Z")
        counts = _trace_history_sql(store)
        _, ev_early = store.record_recall(
            query="earlier",
            scope="project:inline",
            results=_organic_tail("N-CONSUMED", "N-LOOKED", "N-NEITHER"),
            ambient_context={"transport_session_id": "T1", "task": "task-1"},
            log_access=False,
            event_id_only=True,
        )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 0
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_history_results"] == 0
        assert counts["delete_delivery_history"] == 0
        assert counts["insert_delivery_history"] == 3
        assert _delivery_rows(store, ev_early) == [
            ("N-CONSUMED", "2026-06-05T01:00:00.000000Z", "2026-06-06T01:00:00.000000Z", "T1", "project:inline", "task-1", 1, 1, 1, 0),
            ("N-LOOKED", "2026-06-05T01:00:00.000000Z", "2026-06-06T01:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, 1),
            ("N-NEITHER", "2026-06-05T01:00:00.000000Z", "2026-06-06T01:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, 0),
        ]

        # Window closed entirely before first lookup (2026-06-01..02 < 2026-06-05) stays NULL.
        monkeypatch.setattr(storage_mod, "_utc_now", lambda: "2026-06-01T00:00:00.000000Z")
        _, ev_old = store.record_recall(
            query="pre-epoch",
            scope="project:inline",
            results=_organic_tail("N-OLD"),
            ambient_context={"transport_session_id": "T-OLD", "task": "task-old"},
            log_access=False,
            event_id_only=True,
        )
        assert _delivery_rows(store, ev_old) == [
            ("N-OLD", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T-OLD", "project:inline", "task-old", 0, 0, 0, None),
        ]

        # ON CONFLICT overwrite on ev_early updates event row, replaces result/delivery rows,
        # skips redundant event rereads and outcome UPDATEs.
        counts = _trace_history_sql(store)
        with store.transaction():
            store._record_recall_history_event(
                event_id=ev_early,
                occurred_at="2026-06-05T01:30:00.000000Z",
                transport_session_id="T1",
                scope="project:inline",
                task="task-1",
                result_ids=["HEAD-0", "HEAD-1", "HEAD-2", "N-CONSUMED", "N-NEW"],
                recall_map={"clusters": [{"medoid": {"node_id": "N-LOOKED"}}]},
            )
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 0
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_history_results"] == 1
        assert counts["delete_delivery_history"] == 1
        assert counts["insert_delivery_history"] == 3
        assert _delivery_rows(store, ev_early) == [
            ("N-CONSUMED", "2026-06-05T01:30:00.000000Z", "2026-06-06T01:30:00.000000Z", "T1", "project:inline", "task-1", 1, 1, 1, 0),
            ("N-LOOKED", "2026-06-05T01:30:00.000000Z", "2026-06-06T01:30:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, 1),
            ("N-NEW", "2026-06-05T01:30:00.000000Z", "2026-06-06T01:30:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, 0),
        ]
        result_nodes = [
            row[0]
            for row in store.connection.execute(
                f"SELECT node_id FROM {RECALL_HISTORY_RESULT_TABLE} WHERE recall_event_id = ? ORDER BY node_id",
                (ev_early,),
            )
        ]
        assert result_nodes == ["HEAD-0", "HEAD-1", "HEAD-2", "N-CONSUMED", "N-NEW"]

        # Full rebuild from recall_events performs 0 event rereads, 0 outcome UPDATEs, 0 per-event DELETEs.
        for table in (
            RECALL_DELIVERY_HISTORY_TABLE,
            RECALL_HISTORY_RESULT_TABLE,
            RECALL_HISTORY_EVENT_TABLE,
            RECALL_DELIVERY_HISTORY_STATE_TABLE,
        ):
            store.connection.execute(f"DELETE FROM {table}")
        store.connection.commit()

        counts = _trace_history_sql(store)
        with store.transaction():
            store._backfill_recall_delivery_history()
        store.connection.set_trace_callback(None)

        assert counts["select_history_event_by_id"] == 0
        assert counts["update_delivery_outcomes"] == 0
        assert counts["delete_history_results"] == 0
        assert counts["delete_delivery_history"] == 0
        assert _delivery_rows(store, ev_old) == [
            ("N-OLD", "2026-06-01T00:00:00.000000Z", "2026-06-02T00:00:00.000000Z", "T-OLD", "project:inline", "task-old", 0, 0, 0, None),
        ]
        assert _delivery_rows(store, ev_early) == [
            ("N-CONSUMED", "2026-06-05T01:00:00.000000Z", "2026-06-06T01:00:00.000000Z", "T1", "project:inline", "task-1", 1, 1, 1, 0),
            ("N-LOOKED", "2026-06-05T01:00:00.000000Z", "2026-06-06T01:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, 1),
            ("N-NEITHER", "2026-06-05T01:00:00.000000Z", "2026-06-06T01:00:00.000000Z", "T1", "project:inline", "task-1", 1, 0, 0, 0),
        ]
        assert _delivery_rows(store, ev_later) == [
            ("N-CONSUMED", "2026-06-05T02:00:00.000000Z", "2026-06-06T02:00:00.000000Z", "T1", "project:inline", "task-1", 0, 0, 0, 0),
        ]


def test_map_attachment_uses_current_results_when_selection_changed(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "changed.sqlite3") as store:
        selection = storage_mod.RecallSelection()
        _, event_id = store.record_recall(
            query="tail", scope="project:inline", results=_organic_tail("original"),
            selection=selection, event_id_only=True,
        )
        store.connection.execute("UPDATE recall_events SET results = replace(results, 'original', 'changed')")
        store.attach_recall_map(event_id, {"clusters": []}, selection=selection)
        assert [row[0] for row in _delivery_rows(store)] == ["changed"]
        store.connection.execute("UPDATE recall_events SET results = '{}'")
        store.attach_recall_map(event_id, None, selection=selection)
        assert store.connection.execute(
            f"SELECT unavailable_reason FROM {RECALL_DELIVERY_HISTORY_STATE_TABLE}"
        ).fetchone()[0] == "malformed_legacy_results"


@pytest.fixture
def inline_server(tmp_path, monkeypatch):
    monkeypatch.setenv("LM_RECALL_MAP", "1")
    server = create_mcp_server(tmp_path / "mcp.sqlite3")
    store = server.memory_store
    try:
        topics = (
            ("alpha", "telemetry orbital sensor drift calibration matrix"),
            ("beta", "consensus quorum lease election fencing epoch"),
            ("gamma", "pipeline wal checkpoint snapshot compaction batch"),
            ("delta", "scheduler retry backoff circuit breaker timeout"),
        )
        with store.transaction():
            for i in range(28):
                topic_key, words = topics[i % len(topics)]
                store.create_node(
                    level="trace",
                    node_id=f"NODE-{i:02d}",
                    content=f"{topic_key} shared protocol {words} item{i} variant{i}",
                    context={"scope": "project:mcp-inline", "task": "mcp-task"},
                )
        yield server
    finally:
        server.auto_consolidation.close()
        store.close()


@pytest.mark.parametrize("field,value", [("node_id", "changed"), ("score", -1)])
def test_fastmcp_keeps_peer_selection_and_attributes_current_tail(inline_server, monkeypatch, field, value):
    store = inline_server.memory_store
    attach = store.attach_recall_map
    original = []
    replaced = []

    def replace_before_map(event_id, *args, **kwargs):
        with sqlite3.connect(store.db_path, timeout=0) as peer:
            raw, = peer.execute("SELECT results FROM recall_events WHERE id=?", (event_id,)).fetchone()
            original.extend(json.loads(raw))
            replaced.extend(json.loads(raw))
            replaced[3][field] = value
            replaced[3].pop("delivery", None)
            peer.execute("UPDATE recall_events SET results=? WHERE id=?", (json.dumps(replaced), event_id))
        attach(event_id, *args, **kwargs)

    monkeypatch.setattr(store, "attach_recall_map", replace_before_map)

    async def recall():
        async with Client(inline_server) as client:
            return (await client.call_tool("memory_recall", {
                "query": "alpha shared protocol telemetry", "scope": "project:mcp-inline", "max_results": 6,
            })).data

    response = asyncio.run(recall())
    event_id = response["recall_event_id"]
    assert store.get_recall_event(event_id).results == replaced
    assert [r["node_id"] for r in original] == [r["id"] for r in response["results"]]
    assert [r["delivery"]["kind"] for r in original] == [r["delivery"] for r in response["results"]]
    expected = {r["node_id"] for r in replaced[3:]}
    expected.update(c["medoid"]["node_id"] for c in response["recall_map"]["clusters"])
    assert {row[0] for row in _delivery_rows(store, event_id)} == expected


def test_fastmcp_keeps_each_events_receipts_for_the_next_recall(tmp_path, monkeypatch):
    monkeypatch.setenv("LM_RECALL_MAP", "0")
    monkeypatch.setenv("LM_DELIVERY_SESSION_DEDUP", "1")
    server = create_mcp_server(tmp_path / "receipts.sqlite3")
    store = server.memory_store
    args = {"query": "cobalt routing approval", "depth": 0, "max_results": 2}

    async def scenario():
        async with Client(server) as client:
            first = (await client.call_tool("memory_recall", args)).data
            assert {r["id"]: r["delivery"] for r in first["results"]} == {"A": "full", "B": "full"}
            event = store.get_recall_event(first["recall_event_id"])
            only_a = store.record_recall_event(
                query=event.query, scope=event.scope, ambient_context=event.ambient_context,
                results=[r for r in event.results if r["node_id"] == "A"],
            )
            assert only_a.result_ids == ["A"]
            assert store.recall_delivery_history(event.transport_session_id) == only_a.results + event.results
            second = (await client.call_tool("memory_recall", args)).data
            assert {r["id"]: r["delivery"] for r in second["results"]} == {
                "A": "session_duplicate", "B": "session_duplicate",
            }
            assert store.get_recall_event(event.id).results == event.results
            assert store.get_recall_event(only_a.id).results == only_a.results

    try:
        for node_id in ("A", "B"):
            store.create_node(node_id=node_id, content=f"Cobalt routing approval {node_id}", level="trace")
        asyncio.run(scenario())
    finally:
        server.auto_consolidation.close()
        store.close()


@pytest.mark.parametrize("with_lookup", [False, True])
@pytest.mark.parametrize("limit", [2, 6])
def test_fastmcp_memory_recall_eliminates_rereads_and_outcome_updates(
    inline_server, monkeypatch: pytest.MonkeyPatch, with_lookup: bool, limit: int,
) -> None:
    store = inline_server.memory_store
    if with_lookup:
        store.record_lookup_event(["NODE-04"], transport_session_id="ext")

    counts = _trace_history_sql(store)
    monkeypatch.setattr(storage_mod, "_decode_recall_results", lambda value: pytest.fail(
        "map attachment decoded the selection just written"
    ))

    async def _call() -> list[dict]:
        out = []
        async with Client(inline_server) as client:
            for q in ("alpha shared protocol telemetry", "beta shared protocol consensus"):
                resp = await client.call_tool(
                    "memory_recall",
                    {
                        "query": q,
                        "scope": "project:mcp-inline",
                        "max_results": limit,
                        "view": "knowledge",
                        "ambient_context": {"session_id": "mcp-s", "task": "mcp-task"},
                    },
                )
                out.append(dict(resp.data))
        return out

    responses = asyncio.run(_call())
    store.connection.set_trace_callback(None)

    assert all(r["count"] == limit for r in responses)
    assert counts["select_history_event_by_id"] == len(responses)
    assert counts["update_delivery_outcomes"] == 0
    assert counts["delete_history_results"] == 0
    assert counts["insert_delivery_history"] > 0
    for response in responses:
        expected = {item["id"] for item in response["results"][3:]}
        expected.update(c["medoid"]["node_id"] for c in response["recall_map"]["clusters"])
        rows = _delivery_rows(store, response["recall_event_id"])
        assert {row[0] for row in rows} == expected

    lookups = {
        row[0]
        for row in store.connection.execute(
            f"SELECT lookup_consumed FROM {RECALL_DELIVERY_HISTORY_TABLE}"
        )
    }
    if with_lookup:
        assert None not in lookups
    else:
        assert lookups == {None}
