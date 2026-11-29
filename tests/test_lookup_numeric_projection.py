"""Lookup credit consumes numeric facts while preserving ordinary feedback effects."""

import asyncio
import json
from types import SimpleNamespace

from fastmcp import Client
import pytest

from living_memory import feedback, storage
from living_memory.storage import MemoryStore
from test_lookup_projection import runtime


def test_numeric_lookup_projects_only_consumed_fields(runtime, monkeypatch):
    mcp, guard = runtime
    store = mcp.memory_store
    large = "x" * 65536
    node = store.create_node(
        level="trace", content="Cerulean ceramic impeller",
        context={"scope": "project:projection", "procedure": large, "agent": [1, True]},
        provenance={"sample": large},
    )
    original = feedback.apply_retrieval_feedback
    rows = []

    def numeric(*args, **kwargs):
        assert guard._is_owned() and store.connection.in_transaction
        factory = store.connection.row_factory

        def observe(cursor, values):
            rows.append([column[0] for column in cursor.description])
            assert all(large not in value for value in values if isinstance(value, str))
            return factory(cursor, values)

        store.connection.row_factory = observe
        try:
            return original(*args, **kwargs)
        finally:
            store.connection.row_factory = factory

    monkeypatch.setattr(feedback, "apply_retrieval_feedback", numeric)
    monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "delivered")

    async def run():
        async with Client(mcp) as client:
            recall = (await client.call_tool("memory_recall", {
                "query": node.content, "scope": node.scope, "max_results": 1, "depth": 0,
            })).data
            for _ in range(2):
                fetched = (await client.call_tool("memory_lookup", {"node_id": node.id})).data
                assert fetched["results"][0]["content"] == node.content
            assert store.credited_node_ids(recall["recall_event_id"]) == {node.id}

    asyncio.run(run())
    assert rows
    bodies = {"content", "context", "provenance", "embedding", "corrections", "source_traces"}
    assert bodies.isdisjoint(set().union(*rows))


@pytest.mark.parametrize("raw", [
    '{"scope":"project:new","timestamp":"","agent":null,"task":["t",false]}',
    '{"scope":"project:new","task":123456789012345678901234567890}',
    '{"scope":"first","scope":"project:new","timestamp":null,"task":false}',
    json.dumps({"scope\x00extra": "unused", "scope": "project:new", "timestamp": 0}),
])
def test_numeric_projection_reconciles_like_direct_feedback(tmp_path, monkeypatch, raw):
    monkeypatch.setattr(storage, "_utc_now", lambda: "2020-01-01T00:00:00Z")
    states = []
    for include_node in (True, False):
        with MemoryStore(tmp_path / f"{include_node}.sqlite3") as store:
            node = store.create_node(level="trace", node_id="source", content="sample",
                                     context={"scope": "global", "agent": "initial"})
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET context=?, confidence=0.9, access_count=600 WHERE id=?",
                    (raw, node.id),
                )
                scopes = {"global": None, "project:new": None}
                update = feedback.apply_retrieval_feedback(
                    store, SimpleNamespace(node_id=node.id, bm25_score=1),
                    include_node=include_node, prepared_scopes=scopes,
                )
            current = store.get_node(node.id)
            assert update.node == (current if include_node else None)
            assert current.scope == "project:new" and current.confidence == 0.5
            assert current.access_count == 600 and current.usefulness_score > 0
            assert set(scopes) == {"project:new"}
            states.append((current, update.weights, scopes))
    assert states[0] == states[1]
