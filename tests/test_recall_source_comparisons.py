"""Recall compares full sources only when exact scope/content can coincide."""

import asyncio
from contextlib import contextmanager
from dataclasses import replace
import json
import sys

from fastmcp import Client
import pytest

from living_memory.delivery import DeliveryHistory, recall_delivery_records, select_recall_bodies, shape_recall_results
from living_memory.models import Node, content_identity
from living_memory.retrieval import MemoryRecallService, RecallResult
from living_memory.score_gate import QueryRelevance
from living_memory.server import _select_distinct_results, create_mcp_server
from test_lookup import FakeMCP


def row(node_id, content="Shared fact.", **kwargs):
    return RecallResult(Node(id=node_id, level="trace", content=content, **kwargs), 1.0)


def shape(rows, view="knowledge", history=None):
    return shape_recall_results(
        rows, view=view, delivery_history=history or DeliveryHistory(), session_dedup=True,
        snippet_max_chars=1000, context_value_max_chars=160,
    )


@contextmanager
def identity_work():
    # Observe the native function and serializer regardless of imported aliases.
    work = {"ids": [], "bytes": 0}
    previous = sys.getprofile()

    def profile(frame, event, value):
        if event == "call" and frame.f_code is content_identity.__code__:
            work["ids"].append(frame.f_locals["node"].id)
        if (event == "return" and frame.f_code is json.dumps.__code__
                and frame.f_back.f_code is content_identity.__code__):
            work["bytes"] += len(value.encode())

    sys.setprofile(profile)
    try:
        yield work
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize("view", ["knowledge", "full"])
def test_unique_scope_content_never_serializes_sources(view):
    rows = [row("a"), row("b", scope="project:other"), row("c", "Shared fact. "),
            row("d", "shared fact."), row("e", "Different fact.")]
    for result in rows:
        result.node.context = {"procedure": "x" * 8192}
        result.node.provenance = {"unrelated": "y" * 8192}
    with identity_work() as work:
        selected, residual = _select_distinct_results(rows[:4], rows[4:], 4, DeliveryHistory())
        shaped = shape(selected, view)
    assert selected == rows[:4] and residual == rows[4:]
    assert work == {"ids": [], "bytes": 0}
    assert [entry["delivery"] for entry in shaped] == ["full"] * 4


def test_selection_only_compares_consumed_collisions_in_its_bounded_pool():
    a, b, c, twin_c, twin_a = [row(i, text) for i, text in
                              [("a", "A"), ("b", "B"), ("c", "C"), ("cc", "C"), ("aa", "A")]]
    with identity_work() as work:
        selected, residual = _select_distinct_results([a, b], [c, twin_c, twin_a], 2, DeliveryHistory())
    assert selected == [a, b] and residual == [c, twin_c, twin_a]
    assert work == {"ids": [], "bytes": 0}


@pytest.mark.parametrize("contents, limit, selected_indices, residual_indices", [
    ("AAAB", 3, [0, 1, 3], [2]),
    ("AABBACC", 5, [0, 1, 2, 3, 5], [4, 6]),
    ("AAAAAAB", 3, [0, 1, 2], [3, 4, 5, 6]),
    ("AAABABC", 3, [0, 1, 3], [2, 4, 5, 6]),
])
def test_selection_keeps_available_replacements_and_ranked_fillers(
    contents, limit, selected_indices, residual_indices,
):
    rows = [row(str(index), content) for index, content in enumerate(contents)]
    selected, residual = _select_distinct_results(rows[:limit], rows[limit:], limit, DeliveryHistory())
    assert selected == [rows[index] for index in selected_indices]
    assert residual == [rows[index] for index in residual_indices]


@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("distinction", [
    "context", "provenance", "sources", "corrections", "unknown_derivation",
    "derivation_sources", "derivation_group", "bookkeeping", "level", "known_derivation",
    "scope", "meaning", "restriction", "reconnect",
])
def test_collisions_keep_complete_source_equality(view, gate, distinction):
    first, second, later = row("first"), row("second"), row("later", "Later fact.")
    first, second, later = [replace(result, lexical_score=1.0) for result in (first, second, later)]
    if distinction == "reconnect":
        first.node.context = {"session_id": "caller", "transport_session_id": "one"}
        second.node.context = {"session_id": "caller", "transport_session_id": "two"}
    elif distinction == "context":
        second.node.context = {"procedure": "independent"}
    elif distinction == "scope":
        second.node.scope = "project:other"
    elif distinction in ("meaning", "restriction"):
        first.node.content = "Deployment is allowed."
        second.node.content = ("Deployment is forbidden." if distinction == "meaning"
                               else "Deployment is allowed only after approval.")
    elif distinction == "provenance":
        second.node.provenance = {"unrelated": "independent"}
    elif distinction == "sources":
        second.node.source_traces = ["source-b"]
    elif distinction == "corrections":
        second.node.corrections = [{"correction": "replacement"}]
    elif "derivation" in distinction:
        for result in (first, second):
            result.node.level = "concept"
            result.node.provenance = {"strategy": "token-jaccard"}
            result.node.source_traces = [] if distinction == "unknown_derivation" else ["source-a"]
        if distinction == "derivation_sources":
            second.node.source_traces = ["source-b"]
        elif distinction == "derivation_group":
            second.node.context = {"task_pattern": "other group"}
    elif distinction == "bookkeeping":
        second.node.context = {"timestamp": "later", "scope": "ignored-context-scope"}
        second.node.provenance = {"prior_recalls": ["event"], "source_traces": ["ignored"],
                                  "corrections": ["ignored"]}
    else:
        second.node.level = "concept"
    twins = distinction in ("bookkeeping", "level", "known_derivation", "reconnect")
    with identity_work() as selection_work:
        selected, residual = _select_distinct_results(
            [first, second], [later], 2, DeliveryHistory(),
            relevance=QueryRelevance([first, second, later], threshold=0.35) if gate else None,
        )
    compared = [] if distinction in ("scope", "meaning", "restriction") else ["first", "second"]
    assert selection_work["ids"] == compared
    assert selected == ([first, later] if twins else [first, second])
    assert residual == ([second] if twins else [later])
    with identity_work() as shaping_work:
        shaped = shape([first, second, later], view)
    assert shaping_work["ids"] == compared
    assert [entry["delivery"] for entry in shaped] == ["full", "twin_duplicate" if twins else "full", "full"]
    if twins:
        assert shaped[1]["content_ref"]["duplicate_of"] == first.node.id


@pytest.mark.parametrize("view", ["knowledge", "full"])
def test_withheld_and_empty_content_cannot_create_a_collision_or_bearer(view):
    withheld = replace(row("withheld"), withheld="below_threshold")
    visible, twin = row("visible"), row("twin")
    empty = [row("empty-a", ""), row("empty-b", "")]
    with identity_work() as work:
        shaped = shape([withheld, visible, *empty], view)
    assert work == {"ids": [], "bytes": 0}
    assert [entry["delivery"] for entry in shaped] == ["below_threshold", "full", "full", "full"]
    with identity_work() as work:
        shaped = shape([withheld, visible, twin], view)
    assert work["ids"] == ["visible", "twin"]
    assert shaped[-1]["content_ref"]["duplicate_of"] == "visible"


@pytest.mark.parametrize("gate", [False, True])
def test_session_repeat_keeps_its_slot_and_delivery_uses_the_first_bearer(gate):
    first, twin, later = row("first"), row("twin"), row("later", "Later fact.")
    first, twin, later = [replace(result, lexical_score=1.0) for result in (first, twin, later)]
    records = recall_delivery_records([twin], shape([twin]))
    history = DeliveryHistory([{"node_id": key, "delivery": value} for key, value in records.items()])
    selected, residual = _select_distinct_results(
        [first, twin], [later], 2, history,
        relevance=QueryRelevance([first, twin, later], threshold=0.35) if gate else None,
    )
    assert selected == [first, twin] and residual == [later]
    shaped = shape(selected, history=history)
    assert [entry["delivery"] for entry in shaped] == ["full", "twin_duplicate"]
    assert shaped[1]["content_ref"]["duplicate_of"] == "first"


def test_partial_replacement_keeps_a_later_intentional_session_repeat():
    first, filler, twin, repeated = [row(name) for name in ("first", "filler", "twin", "repeated")]
    later = row("later", "Later fact.")
    records = recall_delivery_records([repeated], shape([repeated]))
    history = DeliveryHistory([{"node_id": key, "delivery": value} for key, value in records.items()])
    selected, residual = _select_distinct_results([first, filler, twin, repeated], [later], 4, history)
    assert selected == [first, filler, repeated, later]
    assert residual == [twin]


@pytest.mark.parametrize("schema_status", ["residual", "withheld", "superseded", "decayed", "other_source"])
def test_only_current_admitted_schema_can_expand_a_twin(schema_status):
    text = "Gauge adjustment procedure. " * 180
    trace, twin, schema = [row(name, text) for name in ("trace", "twin", "schema")]
    schema.node.level = "schema"
    fact = row("fact", "Gauge serial number.")
    if schema_status == "withheld":
        schema = replace(schema, withheld="below_threshold")
    elif schema_status == "superseded":
        schema = replace(schema, superseded=True)
    elif schema_status == "decayed":
        schema.node.decayed = True
    elif schema_status == "other_source":
        schema.node.source_traces = ["independent"]
    if schema_status == "residual":
        limited, residual = [trace, twin], [schema, fact]
    else:
        limited, residual = [trace, schema], [fact]
    selected, _ = _select_distinct_results(limited, residual, 2, DeliveryHistory())
    assert selected[0].node_id == trace.node_id
    assert shape(selected)[0]["delivery"] == "snippet"


@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("gate", ["off", "0.35"])
@pytest.mark.parametrize("form", ["drop", "stub"])
@pytest.mark.parametrize("limit, twins, distinct, selected_indices", [
    (2, 2, 2, [0, 2]),
    (2, 3, 0, [0, 1]),
    (3, 3, 1, [0, 1, 3]),
    (3, 3, 2, [0, 3, 4]),
])
def test_native_recall_preserves_selection_history_and_feedback(
    tmp_path, monkeypatch, recall_selections, view, gate, form, limit, twins, distinct, selected_indices,
):
    for key, value in {"LIVING_MEMORY_EMBEDDING_BACKEND": "hash", "LM_RECALL_MIN_SCORE": gate,
                       "LM_RECALL_GATE_FORM": form,
                       "LM_RECALL_MAP": "0", "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
                       "LM_AUTO_CONSOLIDATE_POLICY": "off", "LM_DELIVERY_SESSION_DEDUP": "1"}.items():
        monkeypatch.setenv(key, value)
    mcp = create_mcp_server(tmp_path / "memory.sqlite3")
    store = mcp.memory_store
    facts = ["approval"] * twins + ["inventory", "receipts"][:distinct]
    nodes = [store.create_node(
        level=("trace", "concept", "schema")[index] if index < twins and index < 3 else "trace",
        content=f"Cobalt routing requires {fact}.", context={"scope": "project:source-test"},
    ) for index, fact in enumerate(facts)]
    selected_ids = [nodes[index].id for index in selected_indices]
    residual_ids = [node.id for index, node in enumerate(nodes) if index not in selected_indices]
    deliveries = ["twin_duplicate" if 0 < index < twins else "full" for index in selected_indices]
    full_ids = [node_id for node_id, delivery in zip(selected_ids, deliveries) if delivery == "full"]
    order = {node.id: i for i, node in enumerate(nodes)}
    rank = MemoryRecallService.rank_candidates

    def ranked(service, *args, **kwargs):
        return sorted(rank(service, *args, **kwargs), key=lambda result: order[result.node.id])

    monkeypatch.setattr(MemoryRecallService, "rank_candidates", ranked)

    async def scenario():
        async with Client(mcp) as client:
            args = {"query": "cobalt routing", "scope": "project:source-test", "depth": 0,
                    "max_results": limit, "view": view}
            first = (await client.call_tool("memory_recall", args)).structured_content
            assert [entry.get("node", entry)["id"] for entry in first["results"]] == selected_ids
            assert [entry["delivery"] for entry in first["results"]] == deliveries
            _, observed_residual = recall_selections[-1]
            assert observed_residual == residual_ids
            assert store.get_recall_event(first["recall_event_id"]).result_ids == selected_ids
            assert [store.get_node(node.id).access_count for node in nodes] == [
                int(index in selected_indices) for index in range(len(nodes))
            ]
            second = (await client.call_tool("memory_recall", {
                **args, "used": full_ids, "irrelevant": [residual_ids[0]],
            })).structured_content
            assert [entry.get("node", entry)["id"] for entry in second["results"]] == selected_ids
            assert [entry["delivery"] for entry in second["results"]] == [
                "session_duplicate" if delivery == "full" else delivery for delivery in deliveries
            ]
            assert second["feedback_marks"] == {
                "accepted": len(full_ids), "dropped": 1, "by_reason": {"not_delivered": 1},
            }
            assert not store.connection.in_transaction

    try:
        asyncio.run(scenario())
    finally:
        mcp.auto_consolidation.close()
        store.close()


def test_rejected_group_leader_cannot_bear_a_selected_session_repeat():
    rows = [replace(row(str(i), text), lexical_score=float(i != 3)) for i, text in enumerate("AAABBB")]
    repeat = rows[-1]
    records = recall_delivery_records([repeat], shape([repeat]))
    history = DeliveryHistory([{"node_id": repeat.node_id, "delivery": records[repeat.node_id]}])
    twins = {}
    selected, residual = _select_distinct_results(
        rows[:3], rows[3:], 3, history, relevance=QueryRelevance(rows, threshold=0.35), twins=twins,
    )
    assert selected == [rows[0], rows[4], repeat]
    assert residual == rows[1:4]
    assert twins == {"5": "4"}
    bodies, _ = select_recall_bodies(
        selected, twins=twins, delivery_history=history, session_dedup=True,
        snippet_ladder=None, snippet_max_chars=1000, query=None,
    )
    assert bodies[-1].duplicate_of == rows[4].node_id


@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("count", [2, 3])
def test_native_recall_compares_each_consumed_source_once_per_snapshot(monkeypatch, view, count):
    for key, value in {"LIVING_MEMORY_EMBEDDING_BACKEND": "hash", "LM_RECALL_MIN_SCORE": "off",
                       "LM_AUTO_CONSOLIDATE_POLICY": "off", "LM_DECAY_SWEEP_INTERVAL_SEC": "0"}.items():
        monkeypatch.setenv(key, value)
    mcp = create_mcp_server(":memory:", mcp_factory=FakeMCP)
    store = mcp.memory_store
    rank = MemoryRecallService.rank_candidates

    def ranked(service, *args, **kwargs):
        return sorted(rank(service, *args, **kwargs), key=lambda r: r.node_id)

    monkeypatch.setattr(MemoryRecallService, "rank_candidates", ranked)
    try:
        for i, level in enumerate(("trace", "concept", "schema")[:count]):
            store.create_node(node_id=str(i), level=level, content="Cobalt routing requires approval.")
        for changed in (False, True):
            if changed:
                store.update_node("1", context={"task": "independent"})
            with identity_work() as work:
                response = mcp.tools["memory_recall"](query="cobalt routing", depth=0, max_results=2, view=view)
            assert work["ids"] == (["0", "1"] if changed or count == 2 else ["0", "1", "2"])
            assert [r["delivery"] for r in response["results"]] == [
                "full", "full" if changed else "twin_duplicate",
            ]
    finally:
        mcp.auto_consolidation.close()
        store.close()
