"""Exact knowledge reads project only selected sources under the read guard."""

import asyncio
import json
import sys
import threading

from fastmcp import Client
from fastmcp.exceptions import ToolError
import pytest

from living_memory import server, storage
from living_memory.delivery import knowledge_node
from living_memory.resources import node_to_dict
from test_lookup import _lookup_events


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    guard = threading.RLock()
    monkeypatch.setattr(server, "RLock", lambda: guard)
    mcp = server.create_mcp_server(tmp_path / "memory.sqlite3")
    try:
        yield mcp, guard
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()


def test_native_paired_projection_work_and_full_view(runtime, monkeypatch):
    mcp, guard = runtime
    store = mcp.memory_store
    content = "Exact current knowledge remains available.\n  Исходник\t"
    small = store.append_trace(content, {"scope": "project:probe", "task": "selected-task"})
    large = store.append_trace(content, {
        **small.context, "procedure": "p" * (2 * 1024 * 1024),
    })
    store.update_node(large.id, provenance={"analysis_history": "h" * (2 * 1024 * 1024)})
    original_loads = storage._json_loads
    original_node = storage._node_from_row
    observations = []

    async def scenario():
        async with Client(mcp) as client:
            for node_id, selectors in [
                (small.id, {}), (large.id, {}),
                (large.id, {"context_key": "task"}), (large.id, {"view": "full"}),
            ]:
                reads, nodes = [], []

                def counted(value, default):
                    assert guard._is_owned()
                    reads.append(len((value or "").encode()))
                    return original_loads(value, default)

                def materialized(row, **kwargs):
                    nodes.append(row["id"])
                    return original_node(row, **kwargs)

                with monkeypatch.context() as capture:
                    capture.setattr(storage, "_json_loads", counted)
                    capture.setattr(storage, "_node_from_row", materialized)
                    response = (await client.call_tool("memory_lookup", {
                        "node_id": node_id, **selectors,
                    })).data
                assert response["results"][0]["content"] == content
                observations.append((response["results"][0], sum(reads), nodes))

    asyncio.run(scenario())
    small_result, small_bytes, small_nodes = observations[0]
    large_result, large_bytes, large_nodes = observations[1]
    selected, selected_bytes, selected_nodes = observations[2]
    full, full_bytes, full_nodes = observations[3]
    assert large_result == {**small_result, "id": large.id}
    assert selected == {**large_result, "context": {"task": "selected-task"}}
    assert full == node_to_dict(store.get_node(large.id)) | {
        "superseded": False, "superseded_by": [],
    }
    assert small_bytes == large_bytes == 0
    assert selected_bytes == small_bytes + len(json.dumps("selected-task"))
    assert full_bytes > 4 * 1024 * 1024
    assert small_nodes == large_nodes == selected_nodes == []
    assert full_nodes == [large.id]
    assert len(_lookup_events(store)) == 4


@pytest.mark.parametrize("key", [
    "task", "a.b[0]", 'a".b', "a\\", 'a\\".b', "a\\u0022.b", "ключ😀", "line\n\x00",
])
def test_context_key_preserves_literal_names_and_json_values(runtime, key):
    mcp, _ = runtime
    store = mcp.memory_store
    values = [None, True, False, 0, 10**40, 1.125, "", "значение", [True, None, 10**40], {"x": False}]
    node = store.append_trace("A literal context field.", {"scope": "project:probe"})

    async def scenario():
        async with Client(mcp) as client:
            for value in values:
                store.update_node(node.id, context={"scope": node.scope, key: value})
                response = (await client.call_tool("memory_lookup", {
                    "node_id": node.id, "context_key": key,
                })).data
                selected = response["results"][0]["context"]
                assert selected == {key: value}
                assert type(selected[key]) is type(value)
            missing = (await client.call_tool("memory_lookup", {
                "node_id": node.id, "context_key": "missing",
            })).data
            assert missing["results"][0]["context"] == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("nul_first", [False, True])
def test_context_key_distinguishes_nul_from_prefix(runtime, nul_first):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.append_trace("Exact field selection.", {"scope": "project:probe"})
    prefix, extended = "alpha", "alpha\x00beta"
    store.update_node(node.id, context={prefix: "short", "scope": node.scope})
    assert store.get_node_knowledge([node.id], context_key=extended)[node.id]["context"] == {}

    async def scenario():
        async with Client(mcp) as client:
            for value in [None, False, 0, 10**40, 1.125, "text", [True, None], {"n": 10**40}]:
                fields = [(prefix, "short"), (extended, value)]
                if nul_first:
                    fields.reverse()
                # The normal writer sorts keys. Exercise both stored orders.
                context = dict(fields, scope=node.scope)
                with store.transaction():
                    store.connection.execute(
                        "UPDATE nodes SET context = ? WHERE id = ?", (json.dumps(context), node.id),
                    )
                full = store.get_node(node.id).context
                assert list(full.items()) == list(context.items())
                for key in [prefix, extended, "alpha\x00absent"]:
                    response = (await client.call_tool("memory_lookup", {
                        "node_id": node.id, "context_key": key,
                    })).data
                    selected = response["results"][0]["context"]
                    assert selected == ({key: full[key]} if key in full else {})
                    if key in full:
                        assert type(selected[key]) is type(full[key])

    asyncio.run(scenario())


def test_lookup_uses_last_value_for_matching_decoded_names(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    # Distinct Python keys serialize to the same surrogate pair in sorted order.
    written = store.create_node(
        level="trace", content="Unicode names", context={"😀": "last", "\ud83d\ude00": "first"},
    )
    stored = store.create_node(level="trace", content="Escaped names")
    with store.transaction():
        store.connection.execute(
            "UPDATE nodes SET context = ?, provenance = ? WHERE id = ?",
            (r'{"task":1,"t\u0061sk":null}',
             r'{"supersedes":"first","super\u0073edes":[false,123456789012345678901]}', stored.id),
        )
    store.create_connection(written.id, stored.id, "supersedes")

    async def scenario():
        async with Client(mcp) as client:
            for node, key, value in [(written, "😀", "last"), (stored, "task", None)]:
                full = (await client.call_tool("memory_lookup", {
                    "node_id": node.id, "view": "full",
                })).data
                brief = (await client.call_tool("memory_lookup", {
                    "node_id": node.id, "context_key": key,
                })).data
                source, = full["results"]
                assert source["context"][key] == value
                assert brief == full | {"results": [knowledge_node(source) | {
                    "context": {key: value}, "superseded": source["superseded"],
                    "superseded_by": source["superseded_by"],
                }]}

    asyncio.run(scenario())
    assert len(_lookup_events(store)) == 4


@pytest.mark.skipif(storage.sqlite3.sqlite_version_info < (3, 45), reason="SQLite JSONB")
def test_lookup_reads_jsonb_members_without_reencoding(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.create_node(level="trace", content="Binary fields")
    with store.transaction():
        store.connection.execute(
            "UPDATE nodes SET context = jsonb(?), provenance = jsonb(?) WHERE id = ?",
            ("{task: false}", '{"supersedes":[true, null],"digest_version":false}', node.id),
        )
    store.connection.create_function("jsonb", 1, None)
    fields = store.get_node_knowledge([node.id], context_key="task")[node.id]
    assert fields["context"]["task"] is False
    assert fields["provenance"] == {"supersedes": [True, None], "digest_version": False, "corrections": []}
    assert fields["provenance"]["digest_version"] is False


def test_lookup_supersedes_matches_full_provenance(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    alias = "supersedes\x00foo"
    cases = [
        {alias: "alias"},
        {"supersedes": None},
        {"supersedes": False},
        {"supersedes": [10**40, True], alias: "alias"},
        {alias: "alias", "supersedes": {"id": "actual"}},
        {alias: "alias", "supersedes": None},
    ]
    ids = []
    for index, fields in enumerate(cases):
        node = store.create_node(level="trace", content=f"Note {index}", provenance=fields)
        ids.append(node.id)
        # The writer sorts keys. Also exercise stored alias-first objects.
        if list(fields) != sorted(fields):
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET provenance = ? WHERE id = ?", (json.dumps(fields), node.id),
                )
    store.create_connection(ids[3], ids[1], "supersedes")
    store.soft_delete_node(ids[4], "expired")

    async def scenario():
        async with Client(mcp) as client:
            full = (await client.call_tool("memory_lookup", {"node_ids": ids, "view": "full"})).data
            brief = (await client.call_tool("memory_lookup", {"node_ids": ids})).data
            assert [item["id"] for item in brief["results"]] == ids
            for source, item in zip(full["results"], brief["results"], strict=True):
                assert item == knowledge_node(source) | {
                    "superseded": source["superseded"], "superseded_by": source["superseded_by"],
                }
            assert brief["results"][0]["superseded"] is False
            assert brief["results"][1]["superseded_by"] == [ids[3]]
            assert brief["results"][4]["decayed"] is True

    asyncio.run(scenario())
    assert len(_lookup_events(store)) == 2 * len(ids)


def test_knowledge_projects_only_stored_validity(runtime, monkeypatch):
    mcp, _ = runtime
    store = mcp.memory_store
    coverage = {f"{i:026}": "2026-01-01T00:00:00Z" for i in range(512)}
    corrections = [{"reason": "stored"}]
    node = store.create_node(
        level="concept", content="Harbor observations",
        provenance={"source_coverage": coverage, "source_traces": list(coverage), "offsets": list(range(13000)),
                    "corrections": corrections, "supersedes": [False, 10**40, None]},
    )
    expected = knowledge_node(store.get_node(node.id))["provenance"]
    original = storage._json_loads

    def decode(value, default):
        assert "source_coverage" not in (value or "")
        return original(value, default)

    monkeypatch.setattr(storage, "_json_loads", decode)
    for recall in (False, True):
        fields = store.get_node_knowledge([node.id], for_recall=recall)[node.id]
        assert fields["provenance"] == expected


def test_knowledge_members_match_full_reader(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.create_node(level="concept", content="Stored version",
                             provenance={"corrections": [{"reason": "stored"}]})
    for raw in [
        r'{"digest_version\u0000tail":"alias"}',
        r'{"digest_version":"first","dig\u0065st_version":null,"supersedes":false}',
        r'{"digest_version\u0000tail":"alias","digest_version":"a\u0000b"}',
        r'{"digest_version":true,"digest_version\u0000tail":0}',
        r'{"digest_version":false,"supersedes":1,"supersedes":null}',
        r'{"dig\u0065st_version":{"value":[true,false,null,1.25]}}',
        r'{"digest_version":123456789012345678901234567890}',
        b'{"digest_version":["first"],"digest_version":[true,null]}',
        '{"digest_version":[NaN,Infinity,-Infinity]}',
        b'{"digest_version":"legacy"}',
        '{"digest_version":"legacy"}'.encode("utf-16"),
    ]:
        with store.transaction():
            store.connection.execute("UPDATE nodes SET provenance = ? WHERE id = ?", (raw, node.id))
        expected = knowledge_node(store.get_node(node.id))["provenance"]
        for recall in (False, True):
            actual = store.get_node_knowledge([node.id], for_recall=recall)[node.id]["provenance"]
            assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_recall_provenance_matches_full_reader(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.create_node(level="trace", content="Stored validity",
                             provenance={"corrections": [{"reason": "stored"}]})
    for raw in [
        "", r'{"supersedes\u0000extra":true}', r'{"super\u0073edes":null}',
        r'{"supersedes":0,"super\u0073edes":false,"corrections":[]}',
        r'{"supersedes\u0000extra":"alias","supersedes":"a\u0000b"}',
        '{"unused":NaN,"supersedes":true}', b'{"supersedes":[true, null]}',
    ]:
        with store.transaction():
            store.connection.execute("UPDATE nodes SET provenance = ? WHERE id = ?", (raw, node.id))
        expected = knowledge_node(store.get_node(node.id))["provenance"]
        actual = store.get_node_knowledge([node.id], for_recall=True)[node.id]["provenance"]
        assert actual == expected
        assert type(actual.get("supersedes")) is type(expected.get("supersedes"))


def test_strict_reads_check_unselected_integers_and_nesting(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.create_node(level="trace", content="Stored history")
    cases = ["[" * depth + "]" * depth for depth in (600, 2000, 10000)]
    if limit := sys.get_int_max_str_digits():
        cases.extend(["9" * limit, "9" * (limit + 1), "1" + "0" * limit + ".0"])
    for value in cases:
        raw = '{"unused":"⚓","other":' + value + ',"digest_version":false}'
        with store.transaction():
            store.connection.execute("UPDATE nodes SET provenance=? WHERE id=?", (raw, node.id))
        for recall in (True, False):
            try:
                json.loads(raw)
            except (ValueError, RecursionError) as error:
                with pytest.raises(type(error)):
                    store.get_node_knowledge([node.id], for_recall=recall, history=recall)
            else:
                result = store.get_node_knowledge([node.id], for_recall=recall, history=recall)
                assert result[node.id]["provenance"]["digest_version"] is False


@pytest.mark.parametrize("column", ["provenance", "context", "corrections", "source_traces", "embedding"])
def test_strict_reads_reject_invalid_utf8_in_unselected_text(runtime, column):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.create_node(level="trace", content="Unreadable history")
    with store.transaction():
        store.connection.execute(
            f"UPDATE nodes SET {column}=CAST(? AS TEXT) WHERE id=?",
            (b'{"unused":"' + b"x" * 65536 + b'\xff"}', node.id),
        )
    with pytest.raises(storage.sqlite3.OperationalError):
        store.get_node_knowledge([node.id], history=False)
    if column in ("provenance", "corrections"):
        with pytest.raises(storage.sqlite3.OperationalError):
            store.get_node_knowledge([node.id], for_recall=True)


def test_projection_uses_stored_corrections_and_shared_shaping(runtime):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.append_trace("Original precise content.", {"scope": "project:probe"})
    corrections = [{"id": "correction", "reason": "r" * 2000, "detail": {"accepted": True}}]
    store.update_node(node.id, provenance={
        "corrections": [{"wrong": "not authoritative"}],
        "supersedes": ["earlier"], "history": "unselected",
    })
    with store.transaction():
        store.connection.execute(
            "UPDATE nodes SET corrections = ? WHERE id = ?", (json.dumps(corrections), node.id),
        )
    expected = knowledge_node(node_to_dict(store.get_node(node.id))) | {
        "superseded": False, "superseded_by": [],
    }
    assert knowledge_node(store.get_node(node.id)) == knowledge_node(
        store.get_node_knowledge([node.id])[node.id]
    )

    async def scenario():
        async with Client(mcp) as client:
            response = (await client.call_tool("memory_lookup", {"node_id": node.id})).data
            assert response["results"] == [expected]

    asyncio.run(scenario())


@pytest.mark.parametrize("column,selectors,selected", [
    ("context", {}, False), ("context", {"context_key": "task"}, True),
    ("embedding", {}, False), ("source_traces", {}, False),
    ("corrections", {}, True), ("provenance", {}, True),
])
def test_only_selected_source_errors_fail_the_read(runtime, column, selectors, selected):
    mcp, _ = runtime
    store = mcp.memory_store
    node = store.append_trace("Selected source errors stay honest.", {"scope": "project:probe"})
    # Disposable rows only. All selected source failures precede usage recording.
    if column == "context":
        # Context has JSON expression indexes, so simulate an unavailable
        # column without constructing a row its indexes would reject.
        def authorize(action, table, name, *_args):
            if action == storage.sqlite3.SQLITE_READ and table == "nodes" and name == column:
                return storage.sqlite3.SQLITE_DENY
            return storage.sqlite3.SQLITE_OK
        store.connection.set_authorizer(authorize)
    else:
        with store.transaction():
            store.connection.execute(f"UPDATE nodes SET {column} = ? WHERE id = ?", ("{invalid", node.id))

    async def scenario():
        async with Client(mcp) as client:
            if selected:
                with pytest.raises(ToolError, match="malformed JSON|Expecting|prohibited"):
                    await client.call_tool("memory_lookup", {"node_id": node.id, **selectors})
                assert _lookup_events(store) == []
            else:
                response = (await client.call_tool("memory_lookup", {"node_id": node.id})).data
                assert response["results"][0]["content"] == node.content
                assert len(_lookup_events(store)) == 1
            with pytest.raises(ToolError, match="Expecting|prohibited"):
                await client.call_tool("memory_lookup", {"node_id": node.id, "view": "full"})

    try:
        asyncio.run(scenario())
    finally:
        store.connection.set_authorizer(None)


def test_storage_projection_batches_without_full_columns(tmp_path):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = store.append_trace("Batch source.", {"scope": "project:probe"})
        ids = [f"absent-{index}" for index in range(1200)] + [node.id, node.id]
        columns = []

        def authorize(action, table, column, *_args):
            if action == storage.sqlite3.SQLITE_READ and table == "nodes":
                columns.append(column)
            return storage.sqlite3.SQLITE_OK

        store.connection.set_authorizer(authorize)
        try:
            result = store.get_node_knowledge(ids)
        finally:
            store.connection.set_authorizer(None)
        assert list(result) == [node.id]
        assert set(columns) == {
            "id", "level", "content", "scope", "decayed", "decay_reason", "corrections", "provenance",
        }


def test_full_output_reads_keep_raw_vector_provenance_without_decoding(runtime, monkeypatch):
    from living_memory.embeddings import EncodedVector

    mcp, _ = runtime
    store = mcp.memory_store
    vector = EncodedVector([0.125, -0.0, -9.3e-24], "probe")
    node = store.create_node(level="concept", content="Numeric vector.", context={
        "scope": "project:probe", "task_pattern": "vector",
    }, representative_embedding=vector)
    raw = store.connection.execute("SELECT embedding FROM nodes WHERE id=?", (node.id,)).fetchone()[0]
    original_loads = storage._json_loads

    async def scenario():
        async with Client(mcp) as client:
            async def check(expect_space):
                full = store.get_nodes([node.id])[node.id]
                assert ("embedding_space" in full.provenance) == expect_space
                expected = node_to_dict(full) | {"superseded": False, "superseded_by": []}

                def counted(value, default):
                    assert value != raw
                    return original_loads(value, default)

                with monkeypatch.context() as capture:
                    capture.setattr(storage, "_json_loads", counted)
                    exact = await client.call_tool("memory_lookup", {"node_id": node.id, "view": "full"})
                    filtered = await client.call_tool("memory_lookup", {
                        "task_pattern": "vector", "scope": "project:probe", "level": "concept",
                    })
                    resource = await client.read_resource("memory://project/probe/concepts")
                    assert exact.data["results"] == filtered.data["results"] == [expected]
                    assert json.loads(resource[0].text)["concepts"] == [expected]
                return full.embedding

            assert await check(True) == vector
            # Same coordinates, different source bytes invalidate the fingerprint.
            with store.transaction():
                store.connection.execute("UPDATE nodes SET embedding=replace(embedding,'0.125','0.1250')")
            assert await check(False) == vector
            assert store.drop_node_embedding_column()
            assert await check(False) is None

    asyncio.run(scenario())


def test_native_version_parity_and_failed_recall_preserves_credit(runtime, monkeypatch):
    mcp, _ = runtime
    store = mcp.memory_store
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_DELIVERY_SESSION_DEDUP", "0")
    node = store.create_node(level="concept", content="Cobalt lamp pier gate signal.")
    args = {"query": node.content, "depth": 0, "ambient_context": {"session_id": "pier"}}

    def write(raw):
        with store.transaction():
            store.connection.execute("UPDATE nodes SET provenance=? WHERE id=?", (raw, node.id))

    async def scenario():
        async with Client(mcp) as client:
            for raw in [
                r'{"digest_version\u0000tail":"alias"}',
                r'{"digest_version":"old","dig\u0065st_version":null}',
                b'{"digest_version":[true,1,null]}',
            ]:
                write(raw)
                full = knowledge_node(store.get_node(node.id))
                brief = (await client.call_tool("memory_lookup", {"node_id": node.id})).data
                recall = (await client.call_tool("memory_recall", args)).data
                assert brief["results"] == [full | {"superseded": False, "superseded_by": []}]
                assert recall["results"][0]["provenance"] == full["provenance"]
            marked = args | {"used": [node.id]}
            for raw in ("[]", '{"digest_version":"ok"}\x00bad', b'{"unused":'):
                write(raw)
                before = list(store.connection.iterdump())
                with pytest.raises(ToolError):
                    await client.call_tool("memory_recall", marked)
                assert list(store.connection.iterdump()) == before
            write("{}")
            assert (await client.call_tool("memory_recall", marked)).data["feedback_marks"]["accepted"] == 1

    asyncio.run(scenario())
