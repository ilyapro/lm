"""Current-call provenance through ordinary MCP tools on disposable stores."""

import asyncio
import hashlib

import pytest
from fastmcp import Client

from living_memory.irrelevance import list_query_irrelevance
from living_memory.server import create_mcp_server


SCOPE = "project:attribution"
TEXT = "cobalt routing uses stable endpoint ownership"


@pytest.fixture
def mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_RECALL_CREDIT_POLICY", "grounded")
    instance = create_mcp_server(tmp_path / "memory.sqlite3")
    yield instance
    instance.auto_consolidation.close()
    instance.memory_store.close()


async def call(client, tool, **arguments):
    result = await client.call_tool(tool, arguments)
    assert not result.is_error
    return result.data


@pytest.mark.parametrize("tool", ["memory_remember", "memory_teach"])
@pytest.mark.parametrize("current_recall", [False, True])
def test_only_current_delivery_contributes_provenance_credit_and_anchors(mcp, tool, current_recall):
    store = mcp.memory_store
    original_context = {
        "scope": SCOPE, "agent": "shared", "task": "source-task",
        "session_id": "source-session", "session": "source-session",
        "transport_session_id": "source-connection", "step_order": 2,
        "task_pattern": "endpoint-ownership", "step_description": "outdated step",
    }
    original = store.append_trace(TEXT, original_context)

    async def scenario():
        async with Client(mcp) as client:
            own = None
            if current_recall:
                recalled = await call(client, "memory_recall", query=TEXT, scope=SCOPE,
                                      ambient_context={"agent": "shared"}, max_results=1)
                assert [result["id"] for result in recalled["results"]] == [original.id]
                own = recalled["recall_event_id"]

            # Same words and agent, but no evidence of delivery to this call.
            strangers = [store.record_recall_event(
                query=TEXT, scope=SCOPE, ambient_context=context,
                results=[{"node_id": original.id, "bm25_score": 1.0}],
            ) for context in (
                {}, {"agent": "shared"}, original_context,
                {"agent": "shared", "transport_session_id": "foreign-connection"},
            )]
            store.connection.execute(
                "UPDATE recall_events SET created_at = '2000-01-01T00:00:00Z' WHERE id = ?",
                (strangers[0].id,),
            )
            store.connection.commit()
            before = [store.get_recall_event(event.id) for event in strangers]
            arguments = {"context": {"scope": SCOPE, "agent": "shared"}}
            if tool == "memory_remember":
                arguments["content"] = TEXT + " after verification"
            else:
                arguments.update(trace_id=original.id, correction=TEXT + " after verification")
            result = await call(client, tool, **arguments)
            return own, before, result

    own, strangers, result = asyncio.run(scenario())
    trace_id = result["node" if tool == "memory_remember" else "corrective_trace"]["id"]
    trace = store.get_node(trace_id)
    expected = [own] if own else []
    assert result["implicit_feedback"]["recall_event_ids"] == expected
    assert [item["id"] for item in trace.provenance.get("prior_recalls", [])] == expected
    assert trace.provenance.get("recalled_nodes", []) == ([original.id] if own else [])
    assert trace.source_traces == ([original.id] if own else [])
    assert all(store.get_recall_event(event.id) == event for event in strangers)
    assert all(not store.credited_node_ids(event.id) for event in strangers)
    if own:
        assert store.get_recall_event(own).feedback_trace_id == trace_id
    credited = bool(own and tool == "memory_remember")
    assert store.connection.execute("SELECT COUNT(*) FROM recall_credit_ledger").fetchone()[0] == int(credited)
    anchors = store.list_query_anchors(scope=SCOPE)
    assert len(anchors) == int(credited)
    if credited:
        assert store.credited_node_ids(own) == {original.id}
        assert anchors[0].reinforcement_count == 0
        edge, = store.list_query_anchor_edges(anchor_id=anchors[0].id)
        assert (edge.target_id, edge.hits) == (original.id, 1)
    if tool == "memory_teach":
        assert not any(trace.context.get(key) for key in ("session", "session_id", "task"))
        assert trace.context["transport_session_id"] != "source-connection"
        assert trace.context["task_pattern"] == "endpoint-ownership"
        assert trace.context["step_order"] == 2
        assert "step_description" not in trace.context
        assert store.get_node(original.id).usefulness_score <= -0.25
        assert result["supersedes"]["type"] == "supersedes"
    elif not own:
        assert store.get_node(original.id).usefulness_score == original.usefulness_score


@pytest.mark.parametrize("identity", [{"task": "current-work"}, {"session_id": "current-session"}])
def test_explicit_work_continues_after_real_client_reconnect(mcp, identity):
    store = mcp.memory_store
    original = store.append_trace(TEXT, {"scope": SCOPE})

    async def scenario():
        async with Client(mcp) as client:
            recalled = await call(client, "memory_recall", query=TEXT, scope=SCOPE,
                                  ambient_context={**identity, "agent": "first"})
        async with Client(mcp) as client:
            result = await call(client, "memory_remember", content=TEXT,
                                context={"scope": SCOPE, **identity, "agent": "second"})
        return recalled, result

    recalled, result = asyncio.run(scenario())
    event = store.get_recall_event(recalled["recall_event_id"])
    trace = store.get_node(result["node"]["id"])
    assert event.transport_session_id != trace.context["transport_session_id"]
    assert event.feedback_trace_id == trace.id
    assert trace.provenance["recalled_nodes"] == [original.id]
    assert store.credited_node_ids(event.id) == {original.id}


@pytest.mark.parametrize("tool", ["memory_remember", "memory_teach"])
def test_explicit_irrelevance_survives_without_implicit_work_match(mcp, tool):
    store = mcp.memory_store
    original = store.append_trace(TEXT, {"scope": SCOPE})

    async def scenario():
        async with Client(mcp) as client:
            recalled = await call(client, "memory_recall", query=TEXT, scope=SCOPE,
                                  ambient_context={"task": "recall-task"})
            arguments = {"context": {"scope": SCOPE, "task": "different-task"},
                         "irrelevant": [original.id]}
            if tool == "memory_remember":
                arguments["content"] = "verified an independent endpoint convention"
            else:
                arguments.update(trace_id=original.id, correction="endpoint ownership is assigned per cluster")
            result = await call(client, tool, **arguments)
        return recalled, result

    recalled, result = asyncio.run(scenario())
    event = store.get_recall_event(recalled["recall_event_id"])
    assert not event.feedback_applied
    assert result["implicit_feedback"]["recall_event_ids"] == []
    assert result["feedback_marks"] == {"accepted": 1, "dropped": 0, "by_reason": {}}
    assert store.irrelevant_marked_node_ids(event.id) == {original.id}
    assert not store.credited_node_ids(event.id)
    rejection, = list_query_irrelevance(store)
    assert rejection["last_event_id"] == event.id
    assert rejection["node_id"] == original.id
    assert rejection["weight"] > 0


@pytest.mark.parametrize(("identity", "change", "same_source"), [
    ({"session_id": "caller-a"}, {}, True),
    ({}, {}, False),
    ({"session_id": " "}, {}, False),
    ({"session_id": 42}, {}, False),
    ({"session_id": "caller-a"}, {"session_id": "caller-b"}, False),
    ({"session_id": "caller-a"}, {"agent": "another-agent"}, False),
    ({"session_id": "caller-a"}, {"task": "another-task"}, False),
    ({"session_id": "caller-a"}, {"condition": "after approval"}, False),
])
def test_exact_copy_history_after_reconnect(mcp, identity, change, same_source):
    context = {"scope": SCOPE, "agent": "agent", "task": "task", **identity}

    async def write(client, fields):
        result = await call(client, "memory_remember", content=TEXT, context=fields)
        return result["node"]["id"]

    async def scenario():
        async with Client(mcp) as first:
            a = await write(first, context)
            b = await write(first, context)
        async with Client(mcp) as second:
            c = await write(second, {**context, **change})
            recalled = await call(second, "memory_recall", query=TEXT, scope=SCOPE)
            expected = {c} if same_source else {b, c}
            assert {entry["id"] for entry in recalled["results"]} == expected
            assert all(entry["delivery"] == "full" for entry in recalled["results"])
            lookup = await call(second, "memory_lookup", node_ids=[a, b, c])
            assert {entry["id"]: entry["content"] for entry in lookup["results"]} == {
                a: TEXT, b: TEXT, c: TEXT,
            }
        nodes = [mcp.memory_store.get_node(i) for i in (a, b, c)]
        assert [n.decayed for n in nodes] == [True, same_source, False]
        t1, t2, t3 = [n.context["transport_session_id"] for n in nodes]
        assert t1 == t2 and t2 != t3
        edges = mcp.memory_store.list_connections(relation_type="related")
        copies = {(e.source_id, e.target_id) for e in edges
                  if e.metadata.get("kind") == "duplicate_content"}
        assert copies == ({(b, a), (c, b)} if same_source else {(b, a)})

    asyncio.run(scenario())


SOURCE = "Orchid calibration source requires the sealed gauge"
FACT = "Zephyr release requires the signed amber manifest"
REPEAT_CONTEXT = {
    "scope": SCOPE, "agent": "fixture", "task": "repeat-write",
    "session_id": "repeat-write-session",
}


@pytest.fixture
def feedback_mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_DELIVERY_SESSION_DEDUP", "0")
    monkeypatch.setenv("LM_RECALL_MAP", "0")
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "off")
    monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "off")
    # "all" credits every delivered source, so each event's ledger stays observable.
    monkeypatch.setenv("LM_RECALL_CREDIT_POLICY", "all")
    instance = create_mcp_server(tmp_path / "memory.sqlite3")
    yield instance
    instance.auto_consolidation.close()
    instance.memory_store.close()


def test_feedback_finalized_identity_retires_the_earlier_copy(feedback_mcp):
    """A repeat write becomes an exact copy only after recall provenance lands."""

    store = feedback_mcp.memory_store
    source = store.append_trace(SOURCE, REPEAT_CONTEXT)

    async def scenario():
        async with Client(feedback_mcp) as client:
            writes = []
            for _ in range(2):
                recalled = await call(
                    client, "memory_recall", query=SOURCE, scope=SCOPE,
                    ambient_context=REPEAT_CONTEXT, depth=0, max_results=1,
                )
                assert [entry["id"] for entry in recalled["results"]] == [source.id]
                written = await call(
                    client, "memory_remember", content=FACT, context=REPEAT_CONTEXT,
                )
                assert written["implicit_feedback"]["recall_event_ids"] == [
                    recalled["recall_event_id"]
                ]
                writes.append((recalled, written))
            ids = [written["node"]["id"] for _, written in writes]
            delivered = await call(
                client, "memory_recall", query=FACT, scope=SCOPE,
                ambient_context=REPEAT_CONTEXT, depth=0, max_results=10,
            )
            lookup = await call(client, "memory_lookup", node_ids=ids)
        return writes, delivered, lookup

    writes, delivered, lookup = asyncio.run(scenario())
    (first_recall, first_write), (second_recall, second_write) = writes
    first_id = first_write["node"]["id"]
    second_id = second_write["node"]["id"]
    first = store.get_node(first_id)
    second = store.get_node(second_id)

    assert (first.decayed, first.decay_reason) == (True, "duplicate_content")
    assert second.decayed is False
    edges = store.list_connections(source_id=second_id, relation_type="related")
    assert [(edge.target_id, edge.metadata) for edge in edges] == [(
        first_id,
        {"kind": "duplicate_content", "fingerprint": hashlib.sha256(FACT.encode()).hexdigest()},
    )]
    assert [node.id for node in store.list_duplicate_replacements(first_id)] == [second_id]

    matching = [entry for entry in delivered["results"] if entry["id"] in {first_id, second_id}]
    assert [(entry["id"], entry["delivery"]) for entry in matching] == [(second_id, "full")]
    assert {entry["id"]: entry["content"] for entry in lookup["results"]} == {
        first_id: FACT, second_id: FACT,
    }

    for (recalled, _), node in ((writes[0], first), (writes[1], second)):
        event = store.get_recall_event(recalled["recall_event_id"])
        assert event.feedback_applied is True
        assert event.feedback_trace_id == node.id
        assert [entry["id"] for entry in node.provenance["prior_recalls"]] == [event.id]
        assert node.source_traces == [source.id]
        assert node.provenance["recalled_nodes"] == [source.id]
        assert store.credited_node_ids(event.id) == {source.id}
    assert first_recall["recall_event_id"] != second_recall["recall_event_id"]


def test_feedback_keeps_different_source_copies_active(feedback_mcp):
    store = feedback_mcp.memory_store
    source = store.append_trace(SOURCE, REPEAT_CONTEXT)
    other_context = {**REPEAT_CONTEXT, "agent": "independent"}

    async def scenario():
        async with Client(feedback_mcp) as client:
            for context in (REPEAT_CONTEXT, other_context):
                recalled = await call(
                    client, "memory_recall", query=SOURCE, scope=SCOPE,
                    ambient_context=context, depth=0, max_results=1,
                )
                assert [entry["id"] for entry in recalled["results"]] == [source.id]
                written = await call(
                    client, "memory_remember", content=FACT, context=context,
                )
                assert written["implicit_feedback"]["recall_event_ids"] == [
                    recalled["recall_event_id"]
                ]
            delivered = await call(
                client, "memory_recall", query=FACT, scope=SCOPE,
                ambient_context=REPEAT_CONTEXT, depth=0, max_results=10,
            )
            return delivered

    delivered = asyncio.run(scenario())
    matching = [entry for entry in delivered["results"] if entry["content"] == FACT]
    assert len(matching) == 2
    assert [entry["delivery"] for entry in matching] == ["full", "full"]
    assert all(not store.get_node(entry["id"]).decayed for entry in matching)
    copies = [
        edge for edge in store.list_connections(relation_type="related")
        if edge.metadata.get("kind") == "duplicate_content"
    ]
    assert copies == []


def test_feedback_duplicate_failure_rolls_back_the_required_write(feedback_mcp):
    store = feedback_mcp.memory_store
    source = store.append_trace(SOURCE, REPEAT_CONTEXT)

    async def scenario():
        async with Client(feedback_mcp) as client:
            first_recall = await call(
                client, "memory_recall", query=SOURCE, scope=SCOPE,
                ambient_context=REPEAT_CONTEXT, depth=0, max_results=1,
            )
            first = await call(
                client, "memory_remember", content=FACT, context=REPEAT_CONTEXT,
            )
            pending_recall = await call(
                client, "memory_recall", query=SOURCE, scope=SCOPE,
                ambient_context=REPEAT_CONTEXT, depth=0, max_results=1,
            )
            store.connection.execute(
                """CREATE TRIGGER reject_feedback_duplicate AFTER INSERT ON connections
                WHEN json_extract(NEW.metadata, '$.kind') = 'duplicate_content'
                BEGIN SELECT RAISE(ABORT, 'feedback duplicate fault'); END"""
            )
            before = list(store.connection.iterdump())
            failed = await client.call_tool(
                "memory_remember", {"content": FACT, "context": REPEAT_CONTEXT},
                raise_on_error=False,
            )
            after = list(store.connection.iterdump())
            event_after_failure = store.get_recall_event(pending_recall["recall_event_id"])
            copies_after_failure = [
                node.id for node in store.list_nodes(level="trace", scope=SCOPE)
                if node.content == FACT
            ]
            first_decayed_after_failure = store.get_node(first["node"]["id"]).decayed
            store.connection.execute("DROP TRIGGER reject_feedback_duplicate")
            retried = await call(
                client, "memory_remember", content=FACT, context=REPEAT_CONTEXT,
            )
            return (first_recall, first, pending_recall, failed, before, after,
                    event_after_failure, copies_after_failure,
                    first_decayed_after_failure, retried)

    (first_recall, first, pending_recall, failed, before, after,
     event_after_failure, copies_after_failure,
     first_decayed_after_failure, retried) = asyncio.run(scenario())
    assert failed.is_error is True
    assert after == before
    assert not store.connection.in_transaction
    assert event_after_failure.feedback_applied is False
    assert event_after_failure.feedback_trace_id is None
    assert copies_after_failure == [first["node"]["id"]]
    assert first_decayed_after_failure is False

    first_id = first["node"]["id"]
    second_id = retried["node"]["id"]
    assert retried["implicit_feedback"]["recall_event_ids"] == [pending_recall["recall_event_id"]]
    assert retried["implicit_feedback"]["recall_event_ids"] != [
        first_recall["recall_event_id"]
    ]
    assert store.get_node(first_id).decay_reason == "duplicate_content"
    assert store.get_node(second_id).decayed is False
    assert store.get_recall_event(pending_recall["recall_event_id"]).feedback_trace_id == second_id


@pytest.mark.parametrize("writer", ["remember", "decision", "teach"])
def test_one_final_comparison_keeps_plain_and_recalled_sources(feedback_mcp, monkeypatch, writer):
    from living_memory import query_anchors

    store = feedback_mcp.memory_store
    compare = store._retire_exact_copy_peers
    seen = []

    def observe(candidate):
        node = store.get_node(candidate) if isinstance(candidate, str) else candidate
        if node.content == FACT:
            assert store.connection.in_transaction
            seen.append((node.id, node.source_traces))
        return compare(candidate)

    monkeypatch.setattr(store, "_retire_exact_copy_peers", observe)

    async def scenario():
        async with Client(feedback_mcp) as client:
            source = (await call(client, "memory_remember", content=SOURCE, context=REPEAT_CONTEXT))["node"]["id"]
            original = store.append_trace("An obsolete rule", REPEAT_CONTEXT)

            async def write(**marks):
                if writer == "teach":
                    result = await call(client, "memory_teach", trace_id=original.id, correction=FACT,
                                        context=REPEAT_CONTEXT, **marks)
                    return result["corrective_trace"]["id"]
                if writer == "decision":
                    marks["alternatives_considered"] = [{"approach": "Skip", "reason": "Unsafe"}]
                result = await call(client, "memory_remember", content=FACT, context=REPEAT_CONTEXT, **marks)
                return result["node"]["id"]

            plain = await write()
            anchor = query_anchors.upsert_anchor(store, "manifest", SCOPE, [1.0, 0.0], [plain]).anchor
            writes = []
            for _ in range(2):
                recalled = await call(client, "memory_recall", query=SOURCE, scope=SCOPE,
                                      ambient_context=REPEAT_CONTEXT, depth=0, max_results=1)
                assert [item["id"] for item in recalled["results"]] == [source]
                writes.append(await write(used=[source]))
            prior, current = writes
            assert seen == [(plain, []), (prior, [source]), (current, [source])]
            assert [store.get_node(key).decayed for key in (plain, prior, current)] == [False, True, False]
            assert [store.count_node_chunks(key) for key in (plain, prior, current)] == [1, 0, 1]
            assert [e.target_id for e in store.list_query_anchor_edges(anchor_id=anchor.id)] == [plain]
            assert store.list_duplicate_replacements(plain) == []
            assert [n.id for n in store.list_duplicate_replacements(prior)] == [current]
            delivered = await call(client, "memory_recall", query=FACT, scope=SCOPE, depth=0, max_results=10)
            assert {item["id"] for item in delivered["results"] if item["content"] == FACT} == {plain, current}
            lookup = await call(client, "memory_lookup", node_ids=[plain, prior, current, original.id])
            history = {item["id"]: item for item in lookup["results"]}
            assert history[prior]["decayed"] and not history[plain]["decayed"]
            if writer == "teach":
                assert set(history[original.id]["superseded_by"]) == {plain, prior, current}

    asyncio.run(scenario())


def test_decision_repeats_keep_each_reason_with_its_owner(feedback_mcp):
    store = feedback_mcp.memory_store
    task = "Ship the build on Friday"

    async def scenario():
        async with Client(feedback_mcp) as client:
            async def write(day=None, reason="office closed", **kwargs):
                options = {"alternatives_considered": [{"approach": day, "reason": reason}]} if day else {}
                return await client.call_tool("memory_remember", {
                    "content": task, "context": REPEAT_CONTEXT, **options,
                }, **kwargs)

            def pair(response):
                return response.data["node"]["id"], response.data["rejected_alternatives"][0]

            old, rejected = pair(await write("Monday"))
            store.connection.execute(f"""CREATE TRIGGER reject_copy BEFORE UPDATE OF decayed ON nodes
                WHEN NEW.id = '{rejected}' AND NEW.decayed = 1
                BEGIN SELECT RAISE(ABORT, 'alternative retirement fault'); END""")
            before = list(store.connection.iterdump())
            failure = await write("Monday", raise_on_error=False)
            assert failure.is_error and "alternative retirement fault" in failure.content[0].text
            assert list(store.connection.iterdump()) == before
            assert not store.connection.in_transaction
            store.connection.execute("DROP TRIGGER reject_copy")
            monday, latest = pair(await write("Monday"))
            tuesday, _ = pair(await write("Tuesday"))
            plain = (await write()).data["node"]["id"]
            for prior, current in ((old, monday), (rejected, latest)):
                assert [n.id for n in store.list_duplicate_replacements(prior)] == [current]
                assert store.count_node_chunks(prior) == 0
                assert store.count_node_chunks(current) == 1
            prompt = await client.get_prompt("memory://prompt/retrieval_context", {"task": task, "scope": SCOPE})
            block = prompt.messages[0].content.text.split("decision_history:")[1]
            assert block.count("Alternatives rejected: 1") == 2
            assert plain not in block and old not in block
            for key, day in ((monday, "Monday"), (tuesday, "Tuesday")):
                assert block.count(day) == 1
                assert day in block.split("id=" + key)[1].split("id=")[0]
            recalled = await call(client, "memory_recall", query="Monday", scope=SCOPE, depth="decision")
            assert [item["id"] for item in recalled["results"] if "Monday" in item["content"]] == [latest]
            recall = await call(client, "memory_recall", query=task, scope=SCOPE, depth=0)
            assert {item["id"] for item in recall["results"] if item["content"] == task} == {monday, tuesday, plain}
            lookup = await call(client, "memory_lookup", node_ids=[old, rejected, monday, latest], view="full")
            nodes = {item["id"]: item for item in lookup["results"]}
            assert nodes[rejected]["context"]["rejected_for"] == old
            assert nodes[latest]["context"]["rejected_for"] == monday

    asyncio.run(scenario())
