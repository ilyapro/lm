"""Learning follows the source of each delivery, including across lookup snapshots."""

import asyncio
import hashlib

import pytest
from fastmcp import Client

from living_memory import feedback, grounding
from living_memory.attestation import attest_recall_usage
from living_memory.irrelevance import list_query_irrelevance
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore
from test_explicit_feedback import (
    AMBIENT, BODIES, QUERY, SCOPE, TRANSPORT, UNRELATED_TRACE, _clean_env, _marks, _recall, _remember, _weights,
)
from test_explicit_feedback_version import carry, runtime
from test_feedback_source_facts import CONTENT, CONTEXT, sources
from test_lookup_credit import _edges, _lookup_events, _snapshot


MOVED = "project:moved"


@pytest.mark.parametrize("field", ["content", "scope"])
@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("change", ["before", "after", "aba", "none"])
def test_lookup_requires_read_delivery_and_writer_to_agree(runtime, monkeypatch, field, view, change):
    mcp, store, full, snippet, event = runtime
    initial = {"content": full.content} if field == "content" else {"context": {"scope": SCOPE}}
    updated = {"content": BODIES[0]} if field == "content" else {"context": {"scope": MOVED}}
    with MemoryStore(store.db_path) as writer:
        if change in ("before", "aba"):
            writer.update_node(full.id, **updated)
        record = store.record_lookup_event

        def audit(*args, **kwargs):
            if change in ("after", "aba"):
                writer.update_node(full.id, **(initial if change == "aba" else updated))
            return record(*args, **kwargs)

        monkeypatch.setattr(store, "record_lookup_event", audit)
        ids = [full.id, "missing", snippet.id]
        reply = mcp.tools["memory_lookup"](node_ids=ids, view=view, scope=MOVED)
    assert reply["missing"] == ["missing"]
    changed_read = change in ("before", "aba")
    assert [r["content"] for r in reply["results"]] == [
        BODIES[0] if field == "content" and changed_read else full.content, snippet.content,
    ]
    assert [r["id"] for r in reply["scope_mismatches"]] == (
        [snippet.id] if field == "scope" and changed_read else [full.id, snippet.id]
    )
    assert sorted(row["node_id"] for row in _lookup_events(store)) == sorted(ids)
    expected = {snippet.id, full.id} if change == "none" else {snippet.id}
    assert store.credited_node_ids(event) == expected
    assert (store.get_node(full.id).usefulness_score > 0) == (change == "none")
    anchor, = store.list_query_anchors()
    assert set(_edges(store, anchor.id)) == expected


@pytest.mark.parametrize("update", [{"content": BODIES[0]}, {"context": {"scope": MOVED}}])
@pytest.mark.parametrize("mixed", [False, True])
def test_lookup_rechecks_optional_targets_after_numeric_commit(runtime, monkeypatch, mixed, update):
    mcp, store, full, snippet, event = runtime
    ids = [full.id, snippet.id] if mixed else [full.id]
    apply = feedback._apply_query_feedback

    def interleave(*args, **kwargs):
        with MemoryStore(store.db_path) as writer:
            writer.update_node(full.id, **update)
        return apply(*args, **kwargs)

    monkeypatch.setattr(feedback, "_apply_query_feedback", interleave)
    mcp.tools["memory_lookup"](node_ids=ids)
    assert store.credited_node_ids(event) == set(ids)
    if mixed:
        anchor, = store.list_query_anchors()
        assert set(_edges(store, anchor.id)) == {snippet.id}
    else:
        assert not store.list_query_anchors()


def test_lookup_version_failure_keeps_response_audit_and_other_pair(runtime, monkeypatch):
    mcp, store, full, snippet, event = runtime
    changed = store.changed_node_sources

    def fail_one(versions):
        if full.id in versions:
            raise RuntimeError("unavailable fingerprint")
        return changed(versions)

    monkeypatch.setattr(store, "changed_node_sources", fail_one)
    reply = mcp.tools["memory_lookup"](node_ids=[full.id, snippet.id])
    assert [r["content"] for r in reply["results"]] == [full.content, snippet.content]
    assert len(_lookup_events(store)) == 2
    assert store.credited_node_ids(event) == {snippet.id}


@pytest.mark.parametrize("policy", ["grounded", "grounded_negative", "all"])
def test_changed_sources_close_without_learning_even_with_used(runtime, monkeypatch, policy):
    mcp, store, full, snippet, event = runtime
    monkeypatch.setenv("LM_RECALL_CREDIT_POLICY", policy)
    store.update_node(full.id, content=BODIES[3])
    store.update_node(snippet.id, content=snippet.content + " changed outside excerpt")
    ids = [full.id, snippet.id]
    before = _snapshot(store, ids)
    weights = _weights(store)
    response = _remember(mcp, BODIES[3], used=[full.id])
    assert response["feedback_marks"]["by_reason"] == {"content_changed": 1}
    trace = store.get_node(response["node"]["id"])
    closed = store.get_recall_event(event)
    assert closed.feedback_trace_id == trace.id
    assert trace.provenance["prior_recalls"][0]["result_ids"] == closed.result_ids
    assert _snapshot(store, ids) == before and _weights(store) == weights


@pytest.mark.parametrize("update", [{"content": BODIES[3]}, {"context": {"scope": MOVED}}])
@pytest.mark.parametrize("route", ["remember", "attest"])
def test_changed_source_cannot_confirm_prior_lookup_or_cancel_negative(runtime, route, update):
    mcp, store, full, _, event = runtime
    mcp.tools["memory_lookup"](node_id=full.id)
    assert store.credited_node_ids(event) == {full.id}
    _recall(mcp)
    carry(mcp, irrelevant=[full.id])
    evidence = store.update_node(full.id, **update).content.removeprefix(QUERY).strip()
    negative, = list_query_irrelevance(store)
    assert negative["weight"] > 0
    before = _snapshot(store, [full.id])
    if route == "remember":
        _remember(mcp, evidence)
    else:
        assert not attest_recall_usage(store, event, [evidence])["credited"]
    assert _snapshot(store, [full.id]) == before
    assert list_query_irrelevance(store) == [negative]


def test_fresh_delivery_and_recorded_attestation_remain_independent(runtime):
    mcp, store, full, _, event = runtime
    first = attest_recall_usage(store, event, ["paper receipts"])
    assert first["grounded_node_ids"] == [full.id]
    new = QUERY + " " + BODIES[3]
    store.update_node(full.id, content=new)
    before = _snapshot(store, [full.id])
    assert attest_recall_usage(store, event, ["paper receipts"]) == dict(first, replay=True)
    closing = store.append_trace(UNRELATED_TRACE, {"scope": SCOPE})
    receipt = attest_recall_usage(store, event, [BODIES[3]], trace_id=closing.id)
    assert not receipt["credited"] and receipt["closed_by_attestation"]
    assert full.id not in [r["node_id"] for r in receipt["results"]]
    assert _snapshot(store, [full.id]) == before
    fresh = _recall(mcp)["recall_event_id"]
    _remember(mcp, BODIES[3])
    assert not store.credited_node_ids(event)
    assert store.credited_node_ids(fresh) == {full.id}


@pytest.mark.parametrize("route", ["remember", "attest"])
@pytest.mark.parametrize("support", [True, False])
def test_only_matching_occurrences_contribute_to_idf_and_rank(sources, route, support, monkeypatch):
    mcp, (a, b, c, _) = sources
    store = mcp.memory_store
    tokenize = grounding.token_set

    def check_corpus(text):
        assert text != a.content
        return tokenize(text)

    monkeypatch.setattr(grounding, "token_set", check_corpus)
    # b alone falls below threshold. Adding c lifts it to 0.25, adding a
    # as well drops it below threshold. The version of each rank matters.
    stale = {"content_sha256": "a" * 64}
    current = {"content_sha256": hashlib.sha256(b.content.encode()).hexdigest().upper()}
    results = [
        {"node_id": a.id, "delivery": stale},
        {"node_id": b.id, "delivery": stale},
        {"node_id": "missing"},
        {"node_id": b.id, "delivery": current, "bm25_score": 1.0},
        {"node_id": c.id, "delivery": {"delivered_sha256": "b" * 64} if support else stale},
        {"node_id": b.id, "delivery": current},
    ]
    event = store.record_recall_event(query=QUERY, scope=CONTEXT["scope"],
                                      ambient_context=CONTEXT, results=results)
    if route == "remember":
        reply = mcp.tools["memory_remember"](CONTENT, CONTEXT)
        trace = store.get_node(reply["node"]["id"])
        assert trace.source_traces == [a.id, b.id, c.id]
        assert trace.provenance["prior_recalls"][0]["result_ids"] == [a.id, b.id, b.id, c.id, b.id]
        assert store.credited_node_ids(event.id) == ({b.id} if support else set())
    else:
        receipt = attest_recall_usage(store, event.id, [CONTENT])
        assert [r["rank"] for r in receipt["results"]] == ([3, 4, 5] if support else [3, 5])
        assert receipt["grounded_node_ids"] == ([b.id] if support else [])
    assert store.get_node(b.id).usefulness_score == pytest.approx(0.025 if support else 0)
    if support:
        anchor, = store.list_query_anchors()
        assert set(_edges(store, anchor.id)) == {b.id}
    else:
        assert not store.list_query_anchors()


def test_legacy_delivery_still_checks_lookup_response_against_writer(runtime, monkeypatch):
    mcp, store, full, snippet, _ = runtime
    event = store.record_recall_event(
        query=QUERY, scope=SCOPE, ambient_context={"transport_session_id": TRANSPORT},
        results=[{"node_id": node.id, "delivery": {"content_sha256": "invalid"}}
                 for node in (full, snippet)],
    )
    store.update_node(snippet.id, content=BODIES[1])
    record = store.record_lookup_event

    def audit(*args, **kwargs):
        store.update_node(full.id, content=BODIES[0])
        return record(*args, **kwargs)

    monkeypatch.setattr(store, "record_lookup_event", audit)
    mcp.tools["memory_lookup"](node_ids=[full.id, snippet.id])
    assert store.credited_node_ids(event.id) == {snippet.id}


def test_pending_events_validate_same_id_separately(runtime):
    mcp, store, full, _, old = runtime
    store.update_node(full.id, content=QUERY + " " + BODIES[3])
    fresh = _recall(mcp)["recall_event_id"]
    reply = _remember(mcp, BODIES[3])
    trace = store.get_node(reply["node"]["id"])
    assert [row["id"] for row in trace.provenance["prior_recalls"]] == [fresh, old]
    assert not store.credited_node_ids(old)
    assert store.credited_node_ids(fresh) == {full.id}
    anchor, = store.list_query_anchors()
    assert _edges(store, anchor.id)[full.id][1] == 1


def test_lookup_does_not_fall_back_to_older_matching_delivery(runtime):
    mcp, store, full, _, _ = runtime
    store.update_node(full.id, content=QUERY + " replacement")
    current = _recall(mcp)
    assert full.id in [entry["id"] for entry in current["results"]]
    store.update_node(full.id, content=full.content)
    before = _snapshot(store, [full.id]), _weights(store)
    assert mcp.tools["memory_lookup"](node_id=full.id)["results"][0]["content"] == full.content
    assert (_snapshot(store, [full.id]), _weights(store)) == before
    assert len(_lookup_events(store)) == 1


@pytest.mark.parametrize("kind", ["session_duplicate", "twin_duplicate", "below_threshold"])
@pytest.mark.parametrize("route", ["used", "lookup", "remember", "attest"])
@pytest.mark.parametrize("changed", [False, True])
def test_feedback_on_selected_references(tmp_path, monkeypatch, kind, route, changed):
    withheld = kind == "below_threshold"
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "9" if withheld else "off")
    monkeypatch.setenv("LM_DELIVERY_SESSION_DEDUP", "1")
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    mcp = create_mcp_server(tmp_path / "references.sqlite3", expose_attest=True)
    store = mcp.memory_store
    source = QUERY + " " + BODIES[0]
    params = {"query": QUERY, "scope": SCOPE, "depth": 0, "ambient_context": AMBIENT}

    async def scenario(client):
        if kind == "session_duplicate":
            first = (await client.call_tool("memory_recall", params)).data
            assert first["results"][0]["delivery"] == "full"
        response = (await client.call_tool("memory_recall", params)).data
        event = response["recall_event_id"]
        entry, = [r for r in response["results"] if r["delivery"] == kind]
        target = entry["id"]
        current = BODIES[3] if changed else source
        if changed:
            store.update_node(target, content=current)

        eligible = not changed and (not withheld or route in ("used", "lookup"))
        if route == "used":
            answer = (await client.call_tool("memory_recall", {
                **params, "query": "", "used": [target],
            })).data
            assert answer["feedback_marks"]["by_reason"] == ({"content_changed": 1} if changed else {})
            assert _marks(store)[0]["recall_event_id"] == event
        elif route == "lookup":
            answer = (await client.call_tool("memory_lookup", {"node_id": target})).data
            assert answer["results"][0]["content"] == current
        elif route == "remember":
            answer = (await client.call_tool("memory_remember", {
                "content": "Confirmed " + current, "context": {"scope": SCOPE, **AMBIENT},
            })).data
            assert event in answer["implicit_feedback"]["recall_event_ids"]
        else:
            answer = (await client.call_tool("memory_attest", {
                "recall_event_id": event, "evidence": [current],
            })).data
            assert (target in answer["grounded_node_ids"]) == eligible

        if route != "attest":
            assert (target in store.credited_node_ids(event)) == eligible
        assert (store.get_node(target).usefulness_score > 0) == eligible

    async def run():
        async with Client(mcp) as client:
            await scenario(client)

    try:
        store.create_node(level="concept", content=source, context={"scope": SCOPE})
        if kind == "twin_duplicate":
            store.create_node(level="schema", content=source, context={"scope": SCOPE})
        asyncio.run(run())
    finally:
        mcp.auto_consolidation.close()
        store.close()


@pytest.mark.parametrize("route", ["remember", "attest"])
@pytest.mark.parametrize("during", [False, True])
def test_scope_move_before_grading_or_during_preparation(runtime, monkeypatch, route, during):
    mcp, store, full, snippet, event = runtime
    calls = []

    def move():
        with MemoryStore(store.db_path) as writer:
            for node in (full, snippet):
                writer.update_node(node.id, context={"scope": MOVED})

    def encode(texts):
        calls.extend(texts)
        move()
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(feedback, "_anchor_embedder", lambda store: encode)
    monkeypatch.setenv("LM_RECALL_CREDIT_POLICY", "grounded_negative")
    if not during:
        move()
    before = _snapshot(store, [full.id, snippet.id]), _weights(store)
    if route == "remember":
        reply = _remember(mcp, full.content)
        assert store.get_recall_event(event).feedback_trace_id == reply["node"]["id"]
    else:
        receipt = attest_recall_usage(store, event, [full.content])
        assert not receipt["credited"] and not receipt["results"]
    assert calls == ([QUERY] if during else [])
    assert (_snapshot(store, [full.id, snippet.id]), _weights(store)) == before


@pytest.mark.parametrize("route", ["used", "irrelevant", "lookup", "remember", "attest"])
def test_broad_delivery_binds_each_result_to_its_own_scope(runtime, route):
    mcp, store, full, snippet, old = runtime
    for node in (full, snippet):
        store.update_node(node.id, context={"scope": MOVED})
    reply = mcp.tools["memory_recall"](QUERY, ambient_context=AMBIENT)
    event = store.get_recall_event(reply["recall_event_id"])
    assert event.scope not in (MOVED, SCOPE)
    assert {r["scope"] for r in event.results} == {MOVED}
    # The first delivery matches full again. Only the newest can authorize marks and lookup.
    store.update_node(full.id, context={"scope": SCOPE})
    ids = [full.id, snippet.id]
    if route == "lookup":
        reply = mcp.tools["memory_lookup"](node_ids=ids, scope=SCOPE)
        assert reply["scope_mismatches"] == [{"id": snippet.id, "scope": MOVED}]
    elif route == "remember":
        _remember(mcp, "settlement records", context={"scope": "project:destination", **AMBIENT})
    elif route == "attest":
        verdict = attest_recall_usage(store, event.id, ["paper receipts", "settlement records"])
        assert verdict["grounded_node_ids"] == [snippet.id]
    else:
        result = carry(mcp, **{route: ids})
        assert result["feedback_marks"] == {"accepted": 1, "dropped": 1, "by_reason": {"scope_changed": 1}}
        rejected, accepted = _marks(store)
        assert rejected["recall_event_id"] == accepted["recall_event_id"] == event.id
        assert rejected["rank"] == event.result_ids.index(full.id)
    anchor, = store.list_query_anchors(scope=event.scope)
    if route == "irrelevant":
        assert [row["node_id"] for row in list_query_irrelevance(store)] == [snippet.id]
        assert not _edges(store, anchor.id)
    else:
        assert set(_edges(store, anchor.id)) == {snippet.id}
    if route != "remember":
        assert not store.credited_node_ids(old)
        assert store.get_node(full.id).usefulness_score == 0
    assert store.credited_node_ids(event.id) == ({snippet.id} if route in ("used", "lookup", "remember") else set())


@pytest.mark.parametrize("route", ["used", "lookup", "remember", "attest"])
def test_legacy_scope_is_independent_of_missing_digest(runtime, route):
    mcp, store, full, snippet, _ = runtime
    event = store.record_recall_event(
        query=QUERY, scope=SCOPE, ambient_context={"transport_session_id": TRANSPORT},
        results=[{"node_id": full.id, "scope": MOVED}, {"node_id": snippet.id, "scope": None}],
    )
    ids = [full.id, snippet.id]
    if route == "used":
        assert carry(mcp, used=ids)["feedback_marks"]["by_reason"] == {"scope_changed": 1}
    elif route == "lookup":
        mcp.tools["memory_lookup"](node_ids=ids)
    elif route == "remember":
        _remember(mcp, "paper receipts and settlement records")
    else:
        verdict = attest_recall_usage(store, event.id, ["paper receipts", "settlement records"])
        assert verdict["grounded_node_ids"] == [snippet.id]
        return
    assert store.credited_node_ids(event.id) == {snippet.id}
