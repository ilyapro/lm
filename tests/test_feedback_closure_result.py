"""Closure consumers read saved attribution without decoding the event again."""

from dataclasses import replace
import sqlite3

import pytest

from living_memory import server, storage
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.storage import MemoryStore
from test_lookup import FakeMCP


CONTEXT = {"scope": "project:closure-result", "session_id": "closure-session", "agent": "fixture"}
CONTENT = "Cobalt certificate renewal requires preserving the trusted issuer chain."


@pytest.fixture
def mcp(tmp_path, monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_RETRIEVAL_TUNING_POLICY": "fixed",
        "LM_RECALL_CREDIT_POLICY": "grounded",
        "LM_EXPLICIT_FEEDBACK_POLICY": "credit",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(server, "_transport_session_id", lambda: "fixture-transport")
    instance = server.create_mcp_server(
        tmp_path / "memory.sqlite3", mcp_factory=FakeMCP, expose_attest=True,
    )
    try:
        yield instance
    finally:
        instance.auto_consolidation.close()
        instance.memory_store.close()


def seed(mcp, context_size=131072):
    store = mcp.memory_store
    source = store.append_trace(CONTENT, CONTEXT)
    event = store.record_recall_event(
        query="cobalt certificate renewal", scope=CONTEXT["scope"],
        ambient_context={**CONTEXT, "context_data": "z" * context_size},
        results=[{"node_id": source.id, "bm25_score": 1.0,
                  "delivery": {"kind": "full"}, "extra": {"preserved": [1, 2, 3]}}],
    )
    return source, event


def consume(mcp, route, source, event):
    if route == "remember":
        result = mcp.tools["memory_remember"](CONTENT + " Verified.", CONTEXT, used=[source.id])
        return result["node"]["id"], result
    if route == "teach":
        result = mcp.tools["memory_teach"](
            source.id, CONTENT + " Verified.", context=CONTEXT, used=[source.id],
        )
        return result["corrective_trace"]["id"], result
    result = mcp.tools["memory_attest"](event.id, [CONTENT], trace_id=source.id)
    return source.id, result


def closure_rows(store, monkeypatch):
    rows = []

    def observe(cursor, values):
        row = sqlite3.Row(cursor, values)
        if "feedback_trace_id" in row.keys():
            rows.append((row.keys(), values))
        return row

    monkeypatch.setattr(store.connection, "row_factory", observe)
    return rows


@pytest.mark.parametrize("context_size", [0, 131072])
@pytest.mark.parametrize("route", ["remember", "teach", "attest"])
def test_actual_consumers_preserve_payload_without_full_closure_readback(
    mcp, monkeypatch, route, context_size,
):
    store = mcp.memory_store
    source, event = seed(mcp, context_size)
    original_close = store.mark_recall_event_feedback
    original_decode = storage._recall_event_from_row
    closure_calls, decoded = [], []

    def decode(row):
        assert not closure_calls
        decoded.append(original_decode(row))
        return decoded[-1]

    def close(event_id, trace_id, **kwargs):
        assert decoded and all(read == event for read in decoded)
        closure_calls.append((event_id, trace_id, kwargs))
        with monkeypatch.context() as observe:
            rows = closure_rows(store, observe)
            result = original_close(event_id, trace_id, **kwargs)
        assert rows == [(["feedback_trace_id"], (trace_id,))]
        assert result == trace_id
        return result

    with monkeypatch.context() as observe:
        observe.setattr(store, "mark_recall_event_feedback", close)
        observe.setattr(storage, "_recall_event_from_row", decode)
        trace_id, result = consume(mcp, route, source, event)
    assert closure_calls == [(event.id, trace_id, {"trace_id_only": True})]
    closed = store.get_recall_event(event.id)
    assert closed.feedback_applied_at
    assert closed == replace(event, feedback_applied=True, feedback_trace_id=trace_id,
                             feedback_applied_at=closed.feedback_applied_at)
    assert not store.connection.in_transaction
    if route == "attest":
        assert result["feedback_trace_id"] == trace_id
        assert result["closed"] and result["closed_by_attestation"] and result["credited"]
        ledger, = store.list_recall_attestations(recall_event_id=event.id)
        assert ledger.feedback_trace_id == trace_id
        committed = list(store.connection.iterdump())
        assert consume(mcp, route, source, event)[1] == dict(result, replay=True)
        assert list(store.connection.iterdump()) == committed
    else:
        trace = store.get_node(trace_id)
        assert trace.provenance["prior_recalls"][0]["id"] == event.id
        assert trace.provenance["recalled_nodes"] == [source.id]
        assert trace.source_traces == [source.id]
        assert result["feedback_marks"]["accepted"] == 1
        assert store.credited_node_ids(event.id) == {source.id}


def test_attestation_uses_saved_attribution_in_completion_and_replay(mcp):
    store = mcp.memory_store
    source, event = seed(mcp)
    saved = store.append_trace("Persisted closure attribution.", CONTEXT, node_id="saved-attribution")
    # A synthetic storage transform distinguishes readback from an input echo.
    store.connection.execute("""CREATE TRIGGER stored_attribution
        AFTER UPDATE OF feedback_applied_at ON recall_events
        BEGIN UPDATE recall_events SET feedback_trace_id = 'saved-attribution'
            WHERE id = NEW.id; END""")
    _, result = consume(mcp, "attest", source, event)
    assert result["feedback_trace_id"] == saved.id != source.id
    assert store.get_recall_event(event.id).feedback_trace_id == saved.id
    ledger, = store.list_recall_attestations(recall_event_id=event.id)
    assert ledger.feedback_trace_id == saved.id
    assert consume(mcp, "attest", source, event)[1] == dict(result, replay=True)


@pytest.mark.parametrize("context_size", [0, 131072])
@pytest.mark.parametrize("trace_id_only", [False, True])
def test_closure_returns_only_requested_columns_with_sqlite_affinity(
    monkeypatch, trace_id_only, context_size,
):
    with MemoryStore(":memory:") as store:
        trace = store.append_trace("Consumer", node_id="1")
        event = store.record_recall_event(
            query="query", scope=CONTEXT["scope"], ambient_context={"data": "z" * context_size},
        )
        monkeypatch.setattr(storage, "_utc_now", lambda: 1234567890)
        with monkeypatch.context() as observe:
            rows = closure_rows(store, observe)
            result = store.mark_recall_event_feedback(event.id, 1, trace_id_only=trace_id_only)
        saved = store.connection.execute(
            "SELECT * FROM recall_events WHERE id = ?", (event.id,),
        ).fetchone()
        assert saved["feedback_trace_id"] == trace.id == "1"
        assert saved["feedback_applied_at"] == "1234567890"
        if trace_id_only:
            assert rows == [(["feedback_trace_id"], (trace.id,))]
            assert result == trace.id
        else:
            assert rows == [(saved.keys(), tuple(saved))]
            assert result == store.get_recall_event(event.id)


@pytest.mark.parametrize("trace_id_only", [False, True])
def test_readonly_override_rejects_closure_on_writable_borrowed_connection(trace_id_only):
    with MemoryStore(":memory:") as store:
        trace = store.append_trace("Consumer")
        event = store.record_recall_event(query="query", scope=CONTEXT["scope"])
        before = list(store.connection.iterdump())
        with pytest.raises(RuntimeError, match="read-only"):
            ReadOnlyAuditStore.from_store(store).mark_recall_event_feedback(
                event.id, trace.id, trace_id_only=trace_id_only,
            )
        assert list(store.connection.iterdump()) == before


@pytest.mark.parametrize("route", ["remember", "teach", "attest"])
def test_required_projection_failure_rolls_back_actual_consumer(mcp, monkeypatch, route):
    store = mcp.memory_store
    source, event = seed(mcp)
    before = list(store.connection.iterdump())
    original = store.mark_recall_event_feedback

    def close(*args, **kwargs):
        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == "recall_events" and column == "feedback_trace_id":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.connection.set_authorizer(authorize)
        try:
            return original(*args, **kwargs)
        finally:
            store.connection.set_authorizer(None)

    with monkeypatch.context() as fault:
        fault.setattr(store, "mark_recall_event_feedback", close)
        with pytest.raises(sqlite3.DatabaseError, match="recall_events.feedback_trace_id"):
            consume(mcp, route, source, event)
    assert not store.connection.in_transaction
    assert list(store.connection.iterdump()) == before
    trace_id, _ = consume(mcp, route, source, event)
    assert store.get_recall_event(event.id).feedback_trace_id == trace_id
