import asyncio
import json

from fastmcp import Client
import pytest

from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore


@pytest.mark.parametrize(("field", "text", "other"), [
    ("task_pattern", "alpha", {"task_pattern\0suffix": "alpha"}),
    ("procedure_id", '["alpha"]', {"procedure_id": ["alpha"]}),
    ("lesson_kind", '{"x":1}', {"lesson_kind": {"x": 1}}),
])
def test_exact_context_page(tmp_path, monkeypatch, field, text, other):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    mcp = create_mcp_server(tmp_path / "memory.sqlite3")
    store = mcp.memory_store
    scope = "project:lookup"
    timestamp = "2026-01-01T00:00:00Z"
    try:
        with store.transaction():
            ids = [
                store.append_trace(str(i), {
                    "scope": scope, "timestamp": timestamp, field: text,
                }).id for i in range(1001)
            ]
            # A historical object can have an extended key before the exact one.
            historical = store.append_trace("historical", {"scope": scope})
            context = {field + "\0suffix": "different", field: text, "scope": scope}
            store.connection.execute(
                "UPDATE nodes SET context = ? WHERE id = ?", (json.dumps(context), historical.id),
            )
            store.append_trace("newer false match", {"scope": scope, **other})
            shadowed = store.append_trace("overwritten match", {"scope": scope})
            raw = json.dumps({field: text, "scope": scope})[:-1] + f',"{field}":null}}'
            store.connection.execute(
                "UPDATE nodes SET context = ? WHERE id = ?", (raw, shadowed.id),
            )

        async def lookup():
            async with Client(mcp) as client:
                return (await client.call_tool("memory_lookup", {"scope": scope, field: text})).data

        page = asyncio.run(lookup())
        assert page["count"] == 1000
        assert [node["id"] for node in page["results"]] == [
            historical.id, *sorted(ids, reverse=True)[:999],
        ]
    finally:
        mcp.auto_consolidation.close()
        store.close()


def test_context_filters_follow_full_reader_before_limit(tmp_path):
    scope = "project:lookup"
    filters = {
        "procedure_id": "obsolete", "task_pattern": "blue", "lesson_kind": "fix",
        "task": "a\0b", "scope": scope,
    }
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        with store.transaction():
            store.append_trace("original", filters)
            for i, members in enumerate([
                r'"procedure_\u0069d":"current","task_pattern":"red"',
                r'"task_pattern":"red","task_pattern":"bl\u0075e","task_pattern\u0000":"red"',
                r'"lesson_kind":false', r'"task":"a"', r'"scope":42',
                r'"task_pattern":["blue"]', r'"procedure_id":{"procedure_id":"obsolete"}',
            ]):
                node = store.append_trace(str(i), {"scope": scope})
                raw = json.dumps(filters)[:-1] + "," + members + "}"
                store.connection.execute(
                    "UPDATE nodes SET context = ? WHERE id = ?", (raw, node.id),
                )

        nodes = store.list_nodes(scope=scope, limit=-1)
        for query in [filters, {"procedure_id": "current", "task_pattern": "red"},
                      *({key: value} for key, value in filters.items())]:
            expected = [
                node.id for node in nodes
                if all(node.context.get(key) == value for key, value in query.items())
            ]
            for limit in (1, 1000):
                page = store.list_nodes_by_context(scope=scope, context_filters=query, limit=limit)
                assert [node.id for node in page] == expected[:limit]
