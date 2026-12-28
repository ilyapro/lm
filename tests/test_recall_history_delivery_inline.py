"""Recall receipts and map offers through the native MCP client."""

from __future__ import annotations

import asyncio
import json
import sqlite3

from fastmcp import Client
import pytest

from living_memory.server import create_mcp_server


@pytest.fixture
def inline_server(tmp_path, monkeypatch):
    monkeypatch.setenv("LM_RECALL_MAP", "1")
    monkeypatch.setenv("LM_RECALL_TELEMETRY_RETENTION_DAYS", "0")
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
def test_map_attachment_preserves_peer_selection(inline_server, monkeypatch, field, value):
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
    recorded, = store.recent_recall_map_history()
    assert recorded["id"] == event_id
    assert recorded["recall_map"]["clusters"] == response["recall_map"]["clusters"]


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


def test_recall_map_and_lookup_use_event_evidence(inline_server):
    store = inline_server.memory_store
    sql = []

    async def scenario():
        async with Client(inline_server) as client:
            response = (await client.call_tool("memory_recall", {
                "query": "alpha shared protocol telemetry", "scope": "project:mcp-inline", "max_results": 6,
            })).data
            assert response["count"] == 6
            medoid = response["recall_map"]["clusters"][0]["medoid"]["node_id"]
            tail = response["results"][-1]["id"]
            lookup = (await client.call_tool("memory_lookup", {
                "node_ids": [medoid, tail, "missing", tail], "map_event_id": response["recall_event_id"],
            })).data
            assert lookup["missing"] == ["missing"]
            assert next(r for r in lookup["results"] if r["id"] == medoid)["feedback_ref"]

    store.connection.set_trace_callback(sql.append)
    try:
        asyncio.run(scenario())
    finally:
        store.connection.set_trace_callback(None)
    assert not any("recall_delivery_history" in stmt or "recall_history_result_nodes" in stmt for stmt in sql)
    assert [row[0] for row in store.connection.execute(
        "SELECT action FROM recall_map_observations ORDER BY position"
    )] == ["recall", "offer", "lookup"]
