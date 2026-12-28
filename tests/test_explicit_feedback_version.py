"""Explicit feedback belongs to the source version of the selected result."""

import pytest

from living_memory import server
from living_memory.irrelevance import list_query_irrelevance
from living_memory.storage import MemoryStore
from test_explicit_feedback import (
    AMBIENT, OTHER_TRANSPORT, QUERY, SCOPE, TRANSPORT, UNRELATED_TRACE, FakeMCP,
    _clean_env, _explicit, _marks, _recall, _remember, _stamp, _usefulness, _weights,
)


@pytest.fixture
def runtime(tmp_path, monkeypatch, _clean_env):
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    _stamp(monkeypatch, TRANSPORT)
    mcp = server.create_mcp_server(tmp_path / "feedback.sqlite3", mcp_factory=FakeMCP)
    store = mcp.memory_store
    full, snippet = [
        store.create_node(level="concept", content=QUERY + text, context={"scope": SCOPE})
        for text in (" paper receipts", " settlement records" * 200)
    ]
    shown = _recall(mcp)
    assert {item["id"]: item["delivery"] for item in shown["results"]} == {
        full.id: "full", snippet.id: "snippet",
    }
    yield mcp, store, full, snippet, shown["recall_event_id"]
    mcp.auto_consolidation.close()
    store.close()


def carry(mcp, **marks):
    response = mcp.tools["memory_recall"]("", scope=SCOPE, ambient_context=AMBIENT, **marks)
    assert response["results"] == []
    return response


@pytest.mark.parametrize("carrier", ["recall", "remember", "teach"])
@pytest.mark.parametrize("policy", ["audit", "credit"])
@pytest.mark.parametrize("reason", ["content_changed", "scope_changed"])
def test_changed_sources_keep_delivery_and_rank_without_learning(runtime, monkeypatch, carrier, policy, reason):
    mcp, store, full, snippet, event_id = runtime
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", policy)
    ids = [full.id, snippet.id]
    prior = store.get_recall_event(event_id)
    # A stale positive must not even cancel an existing query negative.
    carry(mcp, irrelevant=[full.id])
    if reason == "scope_changed":
        for node_id in ids:
            store.update_node(node_id, context={"scope": "project:moved"})
    else:
        store.update_node(full.id, content="aircraft maintenance")
        store.update_node(snippet.id, content=snippet.content + " new ending")
    _stamp(monkeypatch, OTHER_TRANSPORT)
    marks = dict(used=[full.id, full.id], irrelevant=[snippet.id])
    before = _usefulness(store, ids), _weights(store), list_query_irrelevance(store)
    if carrier == "recall":
        source = _recall(mcp, **marks)
        source_id = source["recall_event_id"]
    elif carrier == "remember":
        source = _remember(mcp, UNRELATED_TRACE, **marks)
        source_id = source["node"]["id"]
    else:
        target = store.append_trace("change this fact", {"scope": SCOPE})
        source = mcp.tools["memory_teach"](
            target.id, UNRELATED_TRACE, context={"scope": SCOPE, **AMBIENT}, **marks,
        )
        source_id = source["corrective_trace"]["id"]
        correction, = store.list_connections(source_id=source_id, relation_type="supersedes")
        assert correction.target_id == target.id
    assert source["feedback_marks"] == {
        "accepted": 0, "dropped": 3, "by_reason": {reason: 2, "duplicate": 1},
    }
    positive, duplicate, negative = _marks(store)[-3:]
    assert duplicate["reject_reason"] == "duplicate"
    for row, node_id in zip((positive, negative), ids, strict=True):
        assert (row["accepted"], row["reject_reason"]) == (0, reason)
        assert (row["recall_event_id"], row["rank"]) == (event_id, prior.result_ids.index(node_id))
        assert (row["source_id"], row["via_tool"]) == (source_id, f"memory_{carrier}")
    assert store.credited_node_ids(event_id) == set()
    assert (_usefulness(store, ids), _weights(store), list_query_irrelevance(store)) == before
    for anchor in store.list_query_anchors(scope=SCOPE):
        assert not store.list_query_anchor_edges(anchor_id=anchor.id)


@pytest.mark.parametrize("field", ["scope", "content"])
def test_second_writer_after_resolution_cannot_redirect_marks(runtime, monkeypatch, field):
    mcp, store, full, _, first = runtime
    if field == "scope":
        store.update_node(full.id, context={"scope": "global"})
    else:
        store.update_node(full.id, content=QUERY + " replacement")
    second = _recall(mcp)["recall_event_id"]
    apply = server.apply_explicit_marks

    def change_then_apply(*args, **kwargs):
        mark, = kwargs["resolved"]
        assert mark.accepted and mark.event.id == second
        with MemoryStore(store.db_path) as writer:
            writer.update_node(full.id, content=full.content, context={"scope": SCOPE})
        return apply(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(server, "apply_explicit_marks", change_then_apply)
        result = carry(mcp, used=[full.id])
    assert result["feedback_marks"]["by_reason"] == {f"{field}_changed": 1}
    assert _marks(store)[0]["recall_event_id"] == second
    assert _explicit(store) == [] and store.list_query_anchors(scope=SCOPE) == []
    assert _usefulness(store, [full.id]) == [0]

    store.update_node(full.id, content=QUERY + " new edition")
    shown = _recall(mcp)
    assert any(r["id"] == full.id and r["content"] == QUERY + " new edition" for r in shown["results"])
    fresh = shown["recall_event_id"]
    assert fresh not in (first, second)
    for _ in range(2):
        assert carry(mcp, used=[full.id])["feedback_marks"]["accepted"] == 1
    assert [row[:2] for row in _explicit(store)] == [(fresh, full.id)]
    assert _usefulness(store, [full.id])[0] > 0


def test_excerpt_uses_source_digest_and_mixed_batch_keeps_current_mark(runtime):
    mcp, store, full, snippet, event_id = runtime
    receipt = next(r["delivery"] for r in store.get_recall_event(event_id).results
                   if r["node_id"] == snippet.id)
    assert receipt["content_sha256"] != receipt["delivered_sha256"]
    store.update_node(full.id, content="replacement")
    response = carry(mcp, used=[snippet.id], irrelevant=[full.id])
    assert response["feedback_marks"] == {
        "accepted": 1, "dropped": 1, "by_reason": {"content_changed": 1},
    }
    assert [row[:2] for row in _explicit(store)] == [(event_id, snippet.id)]
    assert not list_query_irrelevance(store)
    anchor, = store.list_query_anchors(scope=SCOPE)
    edge, = store.list_query_anchor_edges(anchor_id=anchor.id)
    assert edge.target_id == snippet.id


@pytest.mark.parametrize("receipt", [
    {}, {"delivery": "full"}, {"delivery": {"kind": "session_duplicate"}},
    {"delivery": {"kind": "snippet", "delivered_sha256": "a" * 64}},
    {"delivery": {"kind": "full", "content_sha256": "invalid"}},
])
def test_no_source_proof_keeps_newest_delivery(runtime, receipt):
    mcp, store, full, _, _ = runtime
    event = store.record_recall_event(
        query=QUERY, scope=SCOPE, ambient_context={"transport_session_id": TRANSPORT},
        results=[{"node_id": full.id, **receipt}],
    )
    store.update_node(full.id, content="new content")
    assert carry(mcp, used=[full.id])["feedback_marks"]["accepted"] == 1
    assert [row[:2] for row in _explicit(store)] == [(event.id, full.id)]


def test_unavailable_version_read_keeps_carrier_without_credit(runtime, monkeypatch):
    mcp, store, full, snippet, event_id = runtime

    def fail(versions):
        raise RuntimeError("unavailable source fingerprints")

    monkeypatch.setattr(store, "changed_node_sources", fail)
    result = _remember(mcp, UNRELATED_TRACE, used=[full.id], irrelevant=[snippet.id])
    assert store.get_node(result["node"]["id"]).content == UNRELATED_TRACE
    assert result["feedback_marks"] == {
        "accepted": 0, "dropped": 2, "by_reason": {"unconfirmed": 2},
    }
    assert [(r["accepted"], r["reject_reason"], r["recall_event_id"]) for r in _marks(store)] == [
        (0, "unconfirmed", event_id), (0, "unconfirmed", event_id),
    ]
    assert not _explicit(store) and not store.list_query_anchors(scope=SCOPE)
