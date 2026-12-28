"""Teach, its provenance and accompanying marks have one durable outcome."""

import asyncio
import inspect
import json
import os
import sqlite3
import sys

import pytest

import living_memory.server as server
from test_lookup import FakeMCP


CONTEXT = {"scope": "project:teach-atomicity", "agent": "fixture", "session_id": "fixture"}
CONTENTS = [
    "Harbor calibration needs scheduled crane maintenance procedure",
    "Harbor calibration crane inspection includes dock sensor procedure",
]
CORRECTION = "Harbor calibration requires a fresh approved crane maintenance reading"
FAULTS = {
    "correction": f"""BEFORE INSERT ON nodes WHEN NEW.content='{CORRECTION}'
        BEGIN SELECT RAISE(ABORT, 'required teach fault'); END""",
    "provenance": """AFTER UPDATE OF provenance ON nodes
        WHEN json_array_length(NEW.provenance, '$.prior_recalls') > 0
        BEGIN SELECT RAISE(ABORT, 'required teach fault'); END""",
    "closure": """BEFORE UPDATE OF feedback_applied_at ON recall_events
        WHEN NEW.feedback_applied_at IS NOT NULL
        BEGIN SELECT RAISE(ABORT, 'required teach fault'); END""",
}


def snapshot(path):
    with sqlite3.connect(path) as connection:
        return list(connection.iterdump())


@pytest.fixture(params=["audit", "credit"])
def mcp(tmp_path, monkeypatch, request):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", request.param)
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "fixed")
    monkeypatch.setattr(server, "_transport_session_id", lambda: "fixture-transport")
    instance = server.create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    yield instance
    instance.auto_consolidation.close()
    instance.memory_store.close()


def seed(mcp):
    ids = [mcp.memory_store.append_trace(content, CONTEXT).id for content in CONTENTS]
    recall = mcp.tools["memory_recall"](
        "Harbor calibration crane procedure", scope=CONTEXT["scope"],
        ambient_context=CONTEXT, max_results=2, depth=0,
    )
    assert {item["id"] for item in recall["results"]} == set(ids)
    return ids, recall["recall_event_id"]


def teach(mcp, ids):
    return mcp.tools["memory_teach"](
        ids[0], CORRECTION, context=CONTEXT, used=ids[:1], irrelevant=ids[1:],
    )


def assert_outcome(mcp, ids, event_id, result):
    store = mcp.memory_store
    trace = store.get_node(result["corrective_trace"]["id"])
    assert store.trace_count() == 3
    assert trace.content == CORRECTION
    assert trace.context["agent"] == CONTEXT["agent"]
    assert trace.context["session_id"] == CONTEXT["session_id"]
    assert trace.context["transport_session_id"] == "fixture-transport"
    assert set(trace.provenance["recalled_nodes"]) == set(ids)
    assert [event["id"] for event in trace.provenance["prior_recalls"]] == [event_id]
    assert store.get_recall_event(event_id).feedback_trace_id == trace.id
    original = store.get_node(ids[0])
    assert original.corrections[-1]["new"] == CORRECTION
    assert original.confidence <= 0.25
    assert original.usefulness_score <= -0.25
    assert [(edge.source_id, edge.target_id) for edge in store.list_connections(
        relation_type="supersedes"
    )] == [(trace.id, ids[0])]
    assert {edge.target_id for edge in store.list_connections(
        source_id=trace.id, relation_type="related"
    )} == set()
    assert result["feedback_marks"] == {"accepted": 2, "dropped": 0, "by_reason": {}}
    assert {tuple(row) for row in store.connection.execute(
        "SELECT node_id, mark, accepted, source_id, transport_session_id, agent "
        "FROM recall_feedback_marks"
    )} == {
        (ids[0], "used", 1, trace.id, "fixture-transport", CONTEXT["agent"]),
        (ids[1], "irrelevant", 1, trace.id, "fixture-transport", CONTEXT["agent"]),
    }


def test_one_commit_is_visible_before_scheduling(mcp, monkeypatch):
    ids, event_id = seed(mcp)
    store = mcp.memory_store
    statements, scheduled = [], []

    def schedule(*args, **kwargs):
        store.connection.set_trace_callback(None)
        assert not store.connection.in_transaction
        with sqlite3.connect(store.db_path) as reader:
            marks = reader.execute("SELECT source_id FROM recall_feedback_marks").fetchall()
            assert len(marks) == 2 and marks[0] == marks[1] and marks[0][0]
            assert reader.execute(
                "SELECT content FROM nodes WHERE id=?", marks[0]
            ).fetchone() == (CORRECTION,)
        scheduled.append(True)

    monkeypatch.setattr(server, "_schedule_auto_consolidation", schedule)
    store.connection.set_trace_callback(
        lambda statement: statements.append((statement, store.connection.total_changes))
    )
    result = teach(mcp, ids)
    assert_outcome(mcp, ids, event_id, result)
    assert scheduled == [True]
    depth = commits = 0
    changes_before = store.connection.total_changes
    for statement, changes in statements:
        if statement.startswith("SAVEPOINT "):
            if depth == 0:
                changes_before = changes
            depth += 1
        elif statement.startswith("RELEASE "):
            depth -= 1
            # Preparation can release read-only delivery snapshots.
            commits += depth == 0 and changes != changes_before
        assert not statement.startswith(("COMMIT", "END TRANSACTION"))
    assert depth == 0
    assert commits == 1


@pytest.mark.parametrize("decayed", [False, True])
@pytest.mark.parametrize("marks", [None, "used_empty", "irrelevant_empty", "populated"])
def test_teach_guard_preserves_explicit_presence_without_loading_body(mcp, monkeypatch, decayed, marks):
    store = mcp.memory_store
    original = store.append_trace(CONTENTS[0], CONTEXT, node_id="1")
    if decayed:
        store.soft_delete_node(original.id)
    get_node, get_endpoints = store.get_node, store.get_node_endpoints
    guard_reads, body_readers = [], []

    def read_node(node_id):
        caller = inspect.currentframe().f_back.f_code
        assert not (caller.co_filename == server.__file__ and caller.co_name == "memory_teach")
        body_readers.append(caller.co_name)
        return get_node(node_id)

    def read_endpoints(node_ids):
        caller = inspect.currentframe().f_back.f_code
        if caller.co_filename == server.__file__ and caller.co_name == "memory_teach":
            assert store.connection.in_transaction
            guard_reads.append(node_ids)
        return get_endpoints(node_ids)

    monkeypatch.setattr(store, "get_node", read_node)
    monkeypatch.setattr(store, "get_node_endpoints", read_endpoints)
    arguments = {
        None: {}, "used_empty": {"used": []}, "irrelevant_empty": {"irrelevant": []},
        "populated": {"used": [original.id]},
    }[marks]
    result = mcp.tools["memory_teach"](1, CORRECTION, context=CONTEXT, **arguments)
    assert guard_reads == ([] if marks is None else [[1]])
    assert ("feedback_marks" in result) == (marks is not None)
    assert "prepare_teach" not in body_readers
    assert body_readers.count("memory_teach") == 1
    assert result["original"]["id"] == original.id
    assert store.get_node(original.id).decayed == decayed
    assert store.get_node(result["corrective_trace"]["id"]).content == CORRECTION
    assert not store.connection.in_transaction


@pytest.mark.parametrize("stage", FAULTS)
def test_required_failure_rolls_back_marks_and_retry_succeeds(mcp, monkeypatch, stage):
    ids, event_id = seed(mcp)
    store = mcp.memory_store
    scheduled = []
    monkeypatch.setattr(server, "_schedule_auto_consolidation", lambda *a, **kw: scheduled.append(True))
    store.connection.execute(f"CREATE TRIGGER reject_teach {FAULTS[stage]}")
    before = snapshot(store.db_path)
    with pytest.raises(sqlite3.IntegrityError, match="required teach fault"):
        teach(mcp, ids)
    assert not store.connection.in_transaction
    assert scheduled == []
    assert snapshot(store.db_path) == before
    store.connection.execute("DROP TRIGGER reject_teach")
    assert_outcome(mcp, ids, event_id, teach(mcp, ids))
    assert scheduled == [True]


@pytest.mark.parametrize("stage", ["guard", "closure"])
@pytest.mark.parametrize("column", ["id", "decayed"])
def test_required_endpoint_error_rolls_back_teach(mcp, monkeypatch, stage, column):
    ids, event_id = seed(mcp)
    store = mcp.memory_store
    before = snapshot(store.db_path)
    get_endpoints = store.get_node_endpoints

    def read_endpoints(node_ids):
        caller = inspect.currentframe().f_back.f_code
        selected = (caller.co_filename == server.__file__ and caller.co_name == "memory_teach"
                    if stage == "guard" else caller.co_name == "mark_recall_event_feedback")
        if not selected:
            return get_endpoints(node_ids)
        assert store.connection.in_transaction

        def authorize(action, table, name, *_):
            return (sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ
                    and table == "nodes" and name == column else sqlite3.SQLITE_OK)

        store.connection.set_authorizer(authorize)
        try:
            return get_endpoints(node_ids)
        finally:
            store.connection.set_authorizer(None)

    with monkeypatch.context() as fault:
        fault.setattr(store, "get_node_endpoints", read_endpoints)
        with pytest.raises(sqlite3.DatabaseError, match=f"nodes.{column}"):
            teach(mcp, ids)
    assert not store.connection.in_transaction
    assert snapshot(store.db_path) == before
    assert_outcome(mcp, ids, event_id, teach(mcp, ids))


@pytest.mark.parametrize("stage", ["marks", "credit"])
def test_optional_feedback_failure_keeps_correction(mcp, stage):
    ids, event_id = seed(mcp)
    store = mcp.memory_store
    faults = {
        "marks": "BEFORE INSERT ON recall_feedback_marks",
        "credit": "BEFORE INSERT ON recall_explicit_credit",
    }
    store.connection.execute(f"""CREATE TRIGGER reject_optional {faults[stage]}
        BEGIN SELECT RAISE(ABORT, 'optional teach fault'); END""")
    result = teach(mcp, ids)
    trace_id = result["corrective_trace"]["id"]
    assert not store.connection.in_transaction
    with sqlite3.connect(store.db_path) as reader:
        assert reader.execute("SELECT content FROM nodes WHERE id=?", (trace_id,)).fetchone() == (CORRECTION,)
        assert reader.execute("SELECT feedback_trace_id FROM recall_events WHERE id=?", (event_id,)).fetchone() == (trace_id,)
        assert reader.execute("SELECT source_id, target_id FROM connections WHERE type='supersedes'").fetchall() == [(trace_id, ids[0])]
        marks = reader.execute("SELECT source_id FROM recall_feedback_marks").fetchall()
    assert marks == ([] if stage == "marks" else [(trace_id,), (trace_id,)])


def test_teach_inserts_marks_with_their_corrective_source(mcp):
    ids, _ = seed(mcp)
    store = mcp.memory_store
    updates = []

    def authorize(action, table, column, *_):
        if action == sqlite3.SQLITE_UPDATE and table == "recall_feedback_marks" and column == "source_id":
            updates.append(column)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    store.connection.set_authorizer(authorize)
    try:
        result = mcp.tools["memory_teach"](
            ids[0], CORRECTION, context=CONTEXT, used=[ids[0], "missing"], irrelevant=ids[1:],
        )
    finally:
        store.connection.set_authorizer(None)
    trace_id = result["corrective_trace"]["id"]
    with sqlite3.connect(store.db_path) as reader:
        assert reader.execute("SELECT content FROM nodes WHERE id=?", (trace_id,)).fetchone() == (CORRECTION,)
        assert reader.execute(
            "SELECT node_id, mark, accepted, source_id FROM recall_feedback_marks ORDER BY id"
        ).fetchall() == [
            (ids[0], "used", 1, trace_id),
            ("missing", "used", 0, trace_id),
            (ids[1], "irrelevant", 1, trace_id),
        ]
    assert not updates


@pytest.mark.parametrize("invalid", ["missing", "empty", "confidence"])
def test_invalid_arguments_leave_no_marks(mcp, invalid):
    ids, _ = seed(mcp)
    store = mcp.memory_store
    before = snapshot(store.db_path)
    with pytest.raises((KeyError, ValueError)):
        mcp.tools["memory_teach"](
            "missing" if invalid == "missing" else ids[0],
            " " if invalid == "empty" else CORRECTION,
            confidence="invalid" if invalid == "confidence" else None,
            context=CONTEXT, used=ids[:1], irrelevant=ids[1:],
        )
    assert snapshot(store.db_path) == before


def test_stdio_failure_retry_and_transport_attribution(tmp_path):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    path = tmp_path / "stdio.sqlite3"
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "living_memory.server", "--db", str(path), "--transport", "stdio"],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
            "LM_EXPLICIT_FEEDBACK_POLICY": "credit",
            "LM_AUTO_CONSOLIDATE_POLICY": "fixed",
        },
    )

    async def scenario():
        async with Client(transport) as client:
            ids = []
            for content in CONTENTS:
                result = await client.call_tool("memory_remember", {"content": content, "context": CONTEXT})
                ids.append(result.structured_content["node"]["id"])
            recalled = await client.call_tool("memory_recall", {
                "query": "Harbor calibration crane procedure", "scope": CONTEXT["scope"],
                "ambient_context": CONTEXT, "max_results": 2, "depth": 0,
            })
            recall = recalled.structured_content
            assert {item["id"] for item in recall["results"]} == set(ids)
            with sqlite3.connect(path) as connection:
                connection.execute(f"CREATE TRIGGER reject_teach {FAULTS['closure']}")
            before = snapshot(path)
            arguments = {
                "trace_id": ids[0], "correction": CORRECTION, "context": CONTEXT,
                "used": ids[:1], "irrelevant": ids[1:],
            }
            failed = await client.call_tool("memory_teach", arguments, raise_on_error=False)
            assert failed.is_error
            assert snapshot(path) == before
            with sqlite3.connect(path) as connection:
                connection.execute("DROP TRIGGER reject_teach")
            taught = await client.call_tool("memory_teach", arguments)
            result = taught.structured_content
            assert result["feedback_marks"]["accepted"] == 2
            return ids, recall["recall_event_id"], result["corrective_trace"]["id"]

    ids, event_id, trace_id = asyncio.run(scenario())
    # The subprocess has exited; read the durable correction on a new connection.
    with sqlite3.connect(path) as connection:
        stamp, closed_by = connection.execute(
            "SELECT transport_session_id, feedback_trace_id FROM recall_events WHERE id=?", (event_id,)
        ).fetchone()
        assert stamp and closed_by == trace_id
        assert connection.execute(
            "SELECT source_id, transport_session_id FROM recall_feedback_marks"
        ).fetchall() == [(trace_id, stamp), (trace_id, stamp)]
        content, stored_context = connection.execute(
            "SELECT content, context FROM nodes WHERE id=?", (trace_id,)
        ).fetchone()
        assert content == CORRECTION
        context = json.loads(stored_context)
        assert context["transport_session_id"] == stamp
        assert context["agent"] == CONTEXT["agent"]
        assert connection.execute(
            "SELECT source_id, target_id FROM connections WHERE type='supersedes'"
        ).fetchall() == [(trace_id, ids[0])]
        corrections = json.loads(connection.execute(
            "SELECT corrections FROM nodes WHERE id=?", (ids[0],)
        ).fetchone()[0])
        assert corrections[-1]["new"] == CORRECTION
