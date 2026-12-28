"""Accepted trace writes set cadence; active traces supply consolidation material."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from living_memory.auto_consolidation import PENDING_KV_KEY
from living_memory.decay import apply_decay
from living_memory.server import _auto_consolidation_due, create_mcp_server
from living_memory.storage import MemoryStore
from test_lookup import FakeMCP


SCOPE = "project:cadence"
CONTEXT = {"scope": SCOPE, "agent": "fixture", "transport_session_id": "cadence-fixture"}
TOPIC = "Harbor crane maintenance requires one recorded calibration check item"


@pytest.fixture
def mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "fixed")
    monkeypatch.delenv("LM_CONSOLIDATE_MERGE_FLOOR", raising=False)
    instance = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    yield instance
    instance.auto_consolidation.close()
    instance.memory_store.close()


def seed(store, count, topic=TOPIC):
    return [store.append_trace(f"{topic} {index}", CONTEXT) for index in range(count)]


def remember(mcp, content):
    result = mcp.tools["memory_remember"](content, CONTEXT)
    assert mcp.auto_consolidation.wait_idle(timeout=30)
    return result


@pytest.mark.parametrize("policy,floor,topic_sizes,promoted_sizes", [
    (None, None, [50, 50], [50, 50]),
    (None, "fixed", [50, 50], []),
    ("adaptive", None, [10], [10]),
])
def test_scheduled_pass_applies_merge_floor(mcp, monkeypatch, policy, floor, topic_sizes, promoted_sizes):
    if policy is None:
        monkeypatch.delenv("LM_AUTO_CONSOLIDATE_POLICY", raising=False)
    else:
        monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", policy)
    if floor is not None:
        monkeypatch.setenv("LM_CONSOLIDATE_MERGE_FLOOR", floor)
    store = mcp.memory_store
    topics = [TOPIC, "Tokenizer vocabulary warmup blocks worker restart"][:len(topic_sizes)]
    for index, (topic, size) in enumerate(zip(topics, topic_sizes)):
        seed(store, size - 2 if index == len(topics) - 1 else size, topic)

    assert remember(mcp, f"{topics[-1]} penultimate")["auto_consolidation"] is None
    assert mcp.auto_consolidation.status()["passes_completed"] == 0
    response = remember(mcp, f"{topics[-1]} boundary")
    assert response["auto_consolidation"] == {
        "status": "scheduled", "scope": SCOPE, "coalesced": False,
        "trace_count": sum(topic_sizes),
    }
    assert mcp.auto_consolidation.status()["passes_completed"] == 1
    finished = mcp.auto_consolidation.last_result(SCOPE)
    assert finished["status"] == "completed"
    summary = finished["summary"]
    assert summary["traces_considered"] == sum(topic_sizes)
    assert summary["concepts_updated"] == []
    concepts = store.list_nodes(level="concept", scope=SCOPE)
    assert {node.id for node in concepts} == set(summary["concepts_created"])
    assert sorted(len(node.source_traces) for node in concepts) == promoted_sizes
    if concepts:
        assert set().union(*(node.source_traces for node in concepts)) == {
            node.id for node in store.list_nodes(level="trace", scope=SCOPE)
        }
        assert any(response["node"]["id"] in node.source_traces for node in concepts)


@pytest.mark.parametrize("policy,size,interval", [
    ("fixed", 100, 100), ("fixed", 101, 100),
    ("adaptive", 5, 5), ("adaptive", 6, 5),
])
def test_replacements_wait_for_next_write_interval(mcp, monkeypatch, policy, size, interval):
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", policy)
    store = mcp.memory_store
    original = seed(store, size)[0]
    for _ in range(3):
        assert remember(mcp, original.content)["auto_consolidation"] is None
    assert mcp.auto_consolidation.status()["passes_completed"] == 0
    assert store.trace_count(include_decayed=False) == size
    assert store.get_node(original.id).decayed

    boundary = (size // interval + 1) * interval
    latest = None
    for count in range(size + 4, boundary + interval + 1):
        # Both new content and supported same-content replacements advance it.
        content = original.content if count % 2 else f"{TOPIC} new {count}"
        latest = remember(mcp, content)
        assert bool(latest["auto_consolidation"]) == (count % interval == 0)
    assert mcp.auto_consolidation.status()["passes_completed"] == 2
    summary = mcp.auto_consolidation.last_result(SCOPE)["summary"]
    materialized = summary["concepts_created"] + summary["concepts_updated"]
    assert len(materialized) == 1
    concept = store.get_node(materialized[0])
    active = store.list_nodes(level="trace", scope=SCOPE, limit=1000)
    assert set(concept.source_traces) == {node.id for node in active}
    assert original.id not in concept.source_traces
    assert latest["node"]["id"] in concept.source_traces


@pytest.mark.parametrize("policy,interval", [("fixed", 100), ("adaptive", 5)])
@pytest.mark.parametrize("retire", ["forget", "decay"])
def test_retiring_traces_cannot_rearm_a_completed_interval(mcp, monkeypatch, policy, interval, retire):
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", policy)
    store = mcp.memory_store
    seeded = seed(store, interval - 1)
    assert remember(mcp, f"{TOPIC} first boundary")["auto_consolidation"]
    assert mcp.auto_consolidation.status()["passes_completed"] == 1
    if retire == "forget":
        mcp.tools["memory_forget"](seeded[0].id)
    else:
        result = apply_decay(
            store, scope=SCOPE, now=datetime.now(UTC) + timedelta(days=181),
            ttl_days=180, ttl_anchor="created", max_expired=1,
            include_superseded=False, decay_concept_covered=True,
        )
        assert len(result.expired) == 1
    assert store.trace_count() == interval
    assert store.trace_count(include_decayed=False) == interval - 1
    assert remember(mcp, f"{TOPIC} after retirement")["auto_consolidation"] is None
    assert store.trace_count(include_decayed=False) == interval
    assert mcp.auto_consolidation.status()["passes_completed"] == 1


@pytest.mark.parametrize("floor,concept_count", [("adaptive", 1), ("fixed", 0)])
def test_merge_floor_uses_active_material_at_a_write_boundary(mcp, monkeypatch, floor, concept_count):
    monkeypatch.setenv("LM_CONSOLIDATE_MERGE_FLOOR", floor)
    store = mcp.memory_store
    seeded = seed(store, 99)
    for node in seeded[12:]:
        store.soft_delete_node(node.id)
    response = remember(mcp, f"{TOPIC} first boundary")
    assert response["auto_consolidation"]["trace_count"] == 13
    summary = mcp.auto_consolidation.last_result(SCOPE)["summary"]
    assert summary["traces_considered"] == 13
    assert len(summary["concepts_created"]) == concept_count
    if concept_count:
        concept = store.get_node(summary["concepts_created"][0])
        assert set(concept.source_traces) == {node.id for node in seeded[:12]} | {response["node"]["id"]}


def test_adaptive_step_follows_writes_after_population_shrinks(mcp, monkeypatch):
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "adaptive")
    store = mcp.memory_store
    seeded = seed(store, 99)
    for node in seeded[5:]:
        store.soft_delete_node(node.id)
    scheduled = []
    for count in range(100, 126):
        result = remember(mcp, seeded[0].content)
        if result["auto_consolidation"]:
            scheduled.append(count)
    assert scheduled == [100, 125]
    assert store.trace_count(include_decayed=False) == 5
    assert mcp.auto_consolidation.status()["passes_completed"] == 2
    assert mcp.auto_consolidation.last_result(SCOPE)["summary"]["concepts_updated"]


@pytest.mark.parametrize("policy,seed_count", [("fixed", 99), ("adaptive", 4)])
def test_alternatives_crossing_an_interval_schedule_one_pass(mcp, monkeypatch, policy, seed_count):
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", policy)
    store = mcp.memory_store
    seed(store, seed_count)
    result = mcp.tools["memory_remember"](
        f"{TOPIC} boundary", CONTEXT,
        alternatives_considered=[
            {"approach": "Skip the check", "rejected_because": "Calibration must be recorded"},
            {"approach": "Use an old reading", "rejected_because": "The crane configuration changed"},
        ],
    )
    assert result["auto_consolidation"]["status"] == "scheduled"
    assert len(result["rejected_alternatives"]) == 2
    assert store.trace_count() == seed_count + 3
    assert mcp.auto_consolidation.wait_idle(timeout=30)
    assert mcp.auto_consolidation.status()["passes_completed"] == 1
    assert mcp.auto_consolidation.last_result(SCOPE)["summary"]["concepts_created"]


@pytest.mark.parametrize("analyzed", [False, True])
def test_reopen_indexes_retained_writes_without_new_progress_state(tmp_path, monkeypatch, analyzed):
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "fixed")
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store:
        for _ in range(499):
            store.append_trace(TOPIC, CONTEXT)
        # Exercise opening a database with the existing active-only indexes.
        store.connection.execute("DROP INDEX idx_nodes_trace_scope")
    with MemoryStore(path) as store:
        boundary = store.append_trace(TOPIC, CONTEXT)
        later = store.append_trace(TOPIC, CONTEXT)
        if analyzed:
            store.connection.execute("ANALYZE nodes")
        statements = []
        store.connection.set_trace_callback(statements.append)
        assert _auto_consolidation_due(store, SCOPE, boundary.id) == 1
        store.connection.set_trace_callback(None)
        plan = [row[3] for row in store.connection.execute("EXPLAIN QUERY PLAN " + statements[0])]
        assert "USING COVERING INDEX idx_nodes_trace_scope" in plan[0], plan
        if not analyzed:
            assert "SEARCH nodes" in plan[0], plan
        assert _auto_consolidation_due(store, "project:other", boundary.id) is None
        assert _auto_consolidation_due(store, SCOPE, later.id) is None


@pytest.mark.parametrize("policy,interval", [("fixed", 100), ("adaptive", 5)])
def test_teach_replacements_share_the_remember_interval(mcp, monkeypatch, policy, interval):
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", policy)
    store = mcp.memory_store
    seeded = seed(store, interval - 1)
    original = seeded[1]
    corrections = []
    for count in range(interval, 2 * interval + 1):
        taught = mcp.tools["memory_teach"](original.id, seeded[0].content, context=CONTEXT)
        corrections.append(taught["corrective_trace"]["id"])
        assert bool(taught["auto_consolidation"]) == (count % interval == 0)
        assert mcp.auto_consolidation.wait_idle(timeout=30)
        assert store.list_connections(
            source_id=corrections[-1], target_id=original.id, relation_type="supersedes",
        )
    assert mcp.auto_consolidation.status()["passes_completed"] == 2
    summary = mcp.auto_consolidation.last_result(SCOPE)["summary"]
    assert summary["concepts_updated"]
    concept = store.get_node(summary["concepts_updated"][0])
    assert corrections[-1] in concept.source_traces
    assert not set(corrections[:-1]) & set(concept.source_traces)
    assert original.id not in concept.source_traces
    assert store.get_node(original.id).corrections[-1]["new"] == seeded[0].content


@pytest.mark.parametrize("tool", ["memory_remember", "memory_teach"])
def test_off_preserves_pending_until_enabled_restart(tmp_path, monkeypatch, tool):
    from fastmcp import Client

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    path = tmp_path / "isolated.sqlite3"
    pending = '{ "project:cadence": "previous-request" }'
    with MemoryStore(path) as store:
        original = seed(store, 99)[0]
        store.set_kv(PENDING_KV_KEY, pending)

    mcp = create_mcp_server(path)
    store = mcp.memory_store

    async def scenario():
        async with Client(mcp) as client:
            args = {"context": CONTEXT}
            if tool == "memory_remember":
                args["content"] = f"{TOPIC} boundary"
            else:
                args.update(trace_id=original.id, correction=f"{TOPIC} corrected")
            result = await client.call_tool(tool, args)
            assert result.data["auto_consolidation"] is None
            assert store.trace_count() == 100
            assert mcp.auto_consolidation.wait_idle(timeout=30)
            assert mcp.auto_consolidation.status()["passes_completed"] == 0
            assert store.get_kv(PENDING_KV_KEY) == pending
            assert not store.list_nodes(scope=SCOPE, level="concept")
            manual = await client.call_tool("memory_consolidate", {"scope": SCOPE})
            assert manual.data["concepts_created"]
            assert store.get_kv(PENDING_KV_KEY) == pending

    try:
        asyncio.run(scenario())
    finally:
        mcp.auto_consolidation.close()
        store.close()

    monkeypatch.delenv("LM_AUTO_CONSOLIDATE_POLICY")
    resumed = create_mcp_server(path)
    try:
        assert resumed.auto_consolidation.wait_idle(timeout=30)
        assert resumed.auto_consolidation.last_result(SCOPE)["status"] == "completed"
        assert resumed.auto_consolidation.status()["passes_completed"] == 1
        assert resumed.memory_store.get_kv(PENDING_KV_KEY) == "{}"
    finally:
        resumed.auto_consolidation.close()
        resumed.memory_store.close()


def test_fastmcp_write_tools_keep_cadence_and_correction_links(tmp_path, monkeypatch):
    from fastmcp import Client

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "fixed")
    monkeypatch.delenv("LM_CONSOLIDATE_MERGE_FLOOR", raising=False)
    mcp = create_mcp_server(tmp_path / "transport.sqlite3")
    store = mcp.memory_store
    seeded = seed(store, 99)

    async def scenario():
        async with Client(mcp) as client:
            response = await client.call_tool("memory_remember", {
                "content": seeded[0].content, "context": CONTEXT,
            })
            assert response.structured_content["auto_consolidation"]["trace_count"] == 99
            assert mcp.auto_consolidation.wait_idle(timeout=30)
            assert mcp.auto_consolidation.last_result(SCOPE)["summary"]["concepts_created"]
            for _ in range(3):
                response = await client.call_tool("memory_teach", {
                    "trace_id": seeded[1].id, "correction": seeded[0].content, "context": CONTEXT,
                })
                taught = response.structured_content
                assert taught["auto_consolidation"] is None
                trace_id = taught["corrective_trace"]["id"]
                lookup = await client.call_tool("memory_lookup", {"node_id": trace_id})
                node = lookup.structured_content["results"][0]
                assert node["content"] == seeded[0].content and not node["decayed"]
                assert store.list_connections(
                    source_id=trace_id, target_id=seeded[1].id, relation_type="supersedes",
                )
            assert store.trace_count() == 103
            assert mcp.auto_consolidation.status()["passes_completed"] == 1

    try:
        asyncio.run(scenario())
    finally:
        mcp.auto_consolidation.close()
        store.close()


@pytest.mark.parametrize("initial,first,second,alternatives,first_due", [
    (4, "remember", "remember", 0, True),
    (3, "remember", "remember", 0, False),
    (4, "teach", "remember", 0, True),
    (3, "teach", "teach", 0, False),
    (2, "remember", "teach", 2, True),
])
def test_fastmcp_cadence_follows_committing_writer(
    tmp_path, monkeypatch, initial, first, second, alternatives, first_due,
):
    from threading import Event

    from fastmcp import Client
    from living_memory import server

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "adaptive")
    path = tmp_path / "writers.sqlite3"
    earlier, later = create_mcp_server(path), create_mcp_server(path)
    source = seed(earlier.memory_store, initial)[0]
    committed, resume = Event(), Event()
    schedule = server._schedule_auto_consolidation

    def pause_earlier(scheduler, *args, **kwargs):
        if scheduler is earlier.auto_consolidation:
            store = earlier.memory_store
            assert not store.connection.in_transaction
            committed.set()
            assert resume.wait(30)
        return schedule(scheduler, *args, **kwargs)

    monkeypatch.setattr(server, "_schedule_auto_consolidation", pause_earlier)

    async def write(instance, kind, label, count=0):
        args = {"context": CONTEXT}
        if kind == "teach":
            args.update(trace_id=source.id, correction=label)
        else:
            args["content"] = label
            if count:
                args["alternatives_considered"] = [
                    {"approach": f"alternative {i}", "rejected_because": "fixture"}
                    for i in range(count)
                ]
        async with Client(instance) as client:
            result = await client.call_tool(f"memory_{kind}", args)
            return result.structured_content

    async def scenario():
        pending = asyncio.create_task(asyncio.to_thread(
            asyncio.run, write(earlier, first, "earlier", alternatives),
        ))
        try:
            assert await asyncio.to_thread(committed.wait, 30)
            assert later.memory_store.trace_count() == initial + alternatives + 1
            other = await write(later, second, "later")
            assert later.auto_consolidation.wait_idle(timeout=30)
        finally:
            resume.set()
            own = await pending
        assert earlier.auto_consolidation.wait_idle(timeout=30)
        assert bool(own["auto_consolidation"]) == first_due
        assert bool(other["auto_consolidation"]) != first_due
        assert earlier.auto_consolidation.status()["passes_completed"] == int(first_due)
        assert later.auto_consolidation.status()["passes_completed"] == int(not first_due)
        assert later.memory_store.trace_count() == initial + alternatives + 2

    try:
        asyncio.run(scenario())
    finally:
        for instance in (earlier, later):
            instance.auto_consolidation.close()
            instance.memory_store.close()


@pytest.mark.parametrize("kind", ["remember", "teach"])
def test_failed_fastmcp_write_leaves_boundary_for_next_writer(tmp_path, monkeypatch, kind):
    from fastmcp import Client

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "adaptive")
    instance = create_mcp_server(tmp_path / "rollback.sqlite3")
    store = instance.memory_store
    source = seed(store, 4)[0]
    store.connection.execute("""
        CREATE TRIGGER reject_edge BEFORE INSERT ON connections
        BEGIN SELECT RAISE(ABORT, 'injected edge rejection'); END
    """)

    async def scenario():
        async with Client(instance) as client:
            args = {"context": CONTEXT}
            if kind == "remember":
                args.update(content="failed", alternatives_considered=[
                    {"approach": "alternative", "rejected_because": "fixture"},
                ])
            else:
                args.update(trace_id=source.id, correction="failed")
            result = await client.call_tool(f"memory_{kind}", args, raise_on_error=False)
            assert result.is_error
            assert "injected edge rejection" in result.content[0].text
            assert store.trace_count() == 4
            assert instance.auto_consolidation.wait_idle(timeout=30)
            assert instance.auto_consolidation.status()["passes_completed"] == 0
            store.connection.execute("DROP TRIGGER reject_edge")
            result = await client.call_tool("memory_remember", {"content": "fifth", "context": CONTEXT})
            assert result.structured_content["auto_consolidation"]["trace_count"] == 5
            assert instance.auto_consolidation.wait_idle(timeout=30)
            assert instance.auto_consolidation.status()["passes_completed"] == 1

    try:
        asyncio.run(scenario())
    finally:
        instance.auto_consolidation.close()
        store.close()
