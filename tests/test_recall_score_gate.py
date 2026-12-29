"""Recall quality gate (``score_gate``): weak results do not take a full slot.

Pins docs/recall-score-gate.md: off is the plain cut; ``drop`` fills from
below with passing results, then bounded references in spare slots;
``stub`` marks failing results inside the cut and ``delivery`` renders them
content-less; every rank needs qualifying evidence; the gate score ignores the store's
retrieval weights; trigger-found schemas are gated on their own scale.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import replace
from typing import Any

import pytest

from living_memory.delivery import (
    DeliveryHistory,
    DELIVERY_BELOW_THRESHOLD,
    shape_recall_results,
)
from living_memory.models import Node
from living_memory.retrieval import MemoryRecallService, RecallResult
from living_memory.score_gate import (
    GATE_FORM_ENV,
    MIN_SCORE_ENV,
    QueryRelevance,
    REFERENCE_WEIGHTS,
    SCHEMA_TRIGGER_GATE_MIN,
    WITHHELD_BELOW_THRESHOLD,
    apply_score_gate,
    gate_score,
    min_score_from_env,
    passes_gate,
    trigger_gate_score,
)
from living_memory.storage import MemoryStore
from test_delivery_shaping import expected_receipt

SCOPE = "project:gate"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MIN_SCORE_ENV, raising=False)
    monkeypatch.delenv(GATE_FORM_ENV, raising=False)


def make_node(node_id: str, content: str = "", **overrides: Any) -> Node:
    defaults: dict[str, Any] = {
        "id": node_id,
        "level": "trace",
        "content": content or f"content of {node_id}",
        "scope": SCOPE,
        "timestamp": "2026-09-29T00:00:00Z",
        "context": {"scope": SCOPE},
        "created_at": "2026-09-29T00:00:00Z",
        "updated_at": "2026-09-29T00:00:00Z",
    }
    defaults.update(overrides)
    return Node(**defaults)


def make_result(node_id: str, strength: float, **overrides: Any) -> RecallResult:
    """A result with lexical support ``strength`` (gate score 0.4 * strength)."""

    defaults: dict[str, Any] = {
        "node": make_node(node_id),
        "score": strength,
        "bm25_score": strength,
        "lexical_score": strength,
        "vector_score": 0.0,
        "methods": ("bm25",),
    }
    defaults.update(overrides)
    return RecallResult(**defaults)


def ids(results: list[RecallResult]) -> list[str]:
    return [result.node.id for result in results]


# Gate scores: a=0.4, b=0.36, c=0.08, d=0.32, e=0.04, f=0.28 at threshold 0.3
# the passing set is a, b, d.
RANKED = [
    make_result("a", 1.0),
    make_result("b", 0.9),
    make_result("c", 0.2),
    make_result("d", 0.8),
    make_result("e", 0.1),
    make_result("f", 0.7),
]


# --- valve parsing --------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "  ", "abc", "0", "0.0", "-0.4", "nan", "inf"])
def test_invalid_or_zero_threshold_is_off(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    if raw is not None:
        monkeypatch.setenv(MIN_SCORE_ENV, raw)
    assert min_score_from_env() is None
    delivered, residual = apply_score_gate(RANKED, 3)
    assert delivered == RANKED[:3]
    assert residual == RANKED[3:]


def test_valid_threshold_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, " 0.35 ")
    assert min_score_from_env() == pytest.approx(0.35)


# --- drop -----------------------------------------------------------------


@pytest.mark.parametrize("form", [None, "drop", "DROP", "bogus"])
def test_drop_fills_from_below_and_residual_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch, form: str | None
) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, "0.3")
    if form is not None:
        monkeypatch.setenv(GATE_FORM_ENV, form)
    delivered, residual = apply_score_gate(RANKED, 3)
    assert ids(delivered) == ["a", "b", "d"]
    assert ids(residual) == ["c", "e", "f"]
    assert all(result.withheld is None for result in delivered)
    # Nothing ranked is lost: delivered + residual is a partition of ranked.
    assert sorted(ids(delivered) + ids(residual)) == sorted(ids(RANKED))


def test_drop_fills_spare_slots_with_withheld_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, "0.3")
    delivered, residual = apply_score_gate(RANKED, 5)
    assert ids(delivered) == ["a", "b", "d", "c", "e"]
    assert [r.withheld for r in delivered] == [None] * 3 + [WITHHELD_BELOW_THRESHOLD] * 2
    assert ids(residual) == ["f"]


@pytest.mark.parametrize("form", ["drop", "stub"])
def test_all_weak_results_are_bounded_references(monkeypatch: pytest.MonkeyPatch, form) -> None:
    weak = [make_result("w1", 0.05), make_result("w2", 0.9), make_result("w3", 0.01)]
    monkeypatch.setenv(MIN_SCORE_ENV, "0.99")
    monkeypatch.setenv(GATE_FORM_ENV, form)
    delivered, residual = apply_score_gate(weak, 2)
    assert ids(delivered) == ["w1", "w2"]
    assert all(r.withheld == WITHHELD_BELOW_THRESHOLD for r in delivered)
    assert residual == weak[2:]
    assert all(r.withheld is None for r in weak)


def test_weak_rank_one_cannot_displace_passing_result(monkeypatch):
    monkeypatch.setenv(MIN_SCORE_ENV, "0.35")
    weak = make_result("weak", 0.05)
    passing = make_result("passing", 1.0)
    delivered, residual = apply_score_gate([weak, passing], 1)
    assert delivered == [passing]
    assert residual == [weak]


def test_empty_ranked_and_zero_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, "0.3")
    assert apply_score_gate([], 5) == ([], [])
    assert apply_score_gate(RANKED, 0) == ([], RANKED)


# --- stub -----------------------------------------------------------------


def test_stub_marks_failures_inside_the_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, "0.3")
    monkeypatch.setenv(GATE_FORM_ENV, "stub")
    delivered, residual = apply_score_gate(RANKED, 4)
    assert ids(delivered) == ["a", "b", "c", "d"]
    assert [result.withheld for result in delivered] == [
        None,
        None,
        WITHHELD_BELOW_THRESHOLD,
        None,
    ]
    assert ids(residual) == ["e", "f"]


def test_stub_shapes_as_content_less_stub_with_content_ref() -> None:
    long_text = "Detailed body sentence. " * 80
    results = [
        make_result("a", 1.0, node=make_node("a", long_text)),
        make_result("c", 0.2, node=make_node("c", long_text + " extra"), withheld="below_threshold"),
        make_result("d", 0.8, node=make_node("d", "short full content")),
    ]
    shaped = shape_recall_results(
        results,
        delivery_history=DeliveryHistory(),
        snippet_max_chars=1200,
        context_value_max_chars=160,
        session_dedup=False,
    )
    assert [entry["delivery"] for entry in shaped] == [
        "full",
        DELIVERY_BELOW_THRESHOLD,
        "full",  # the stub took no ladder slot: d is bearer #2, ladder 1000
    ]
    stub = shaped[1]
    assert stub["node"]["content"] == ""
    assert stub["content_ref"]["node_id"] == "c"
    assert stub["content_ref"]["full_content_chars"] == len(long_text + " extra")
    # Every score field survives, as on any other delivery class.
    for key in ("score", "bm25_score", "vector_score", "graph_score", "trigger_score"):
        assert key in stub


def test_withheld_result_is_not_a_twin_bearer() -> None:
    text = "identical text of two nodes"
    results = [
        make_result("top", 1.0),
        make_result("held", 0.1, node=make_node("held", text), withheld="below_threshold"),
        make_result("twin", 0.9, node=make_node("twin", text)),
    ]
    shaped = shape_recall_results(
        results,
        delivery_history=DeliveryHistory(),
        snippet_max_chars=1200,
        context_value_max_chars=160,
        session_dedup=False,
    )
    assert [entry["delivery"] for entry in shaped] == ["full", DELIVERY_BELOW_THRESHOLD, "full"]
    assert shaped[2]["node"]["content"] == text


def test_shaping_without_withheld_is_unchanged() -> None:
    results = [make_result("a", 1.0), make_result("b", 0.5)]
    shaped = shape_recall_results(
        results,
        delivery_history=DeliveryHistory(),
        snippet_max_chars=1200,
        context_value_max_chars=160,
        session_dedup=False,
    )
    assert [entry["delivery"] for entry in shaped] == ["full", "full"]


# --- the gate score -------------------------------------------------------


def test_gate_score_uses_reference_weights_and_multipliers() -> None:
    base = make_result("x", 0.5, vector_score=0.5)
    expected = REFERENCE_WEIGHTS.bm25 * 0.5 + REFERENCE_WEIGHTS.vector * 0.5
    assert gate_score(base) == pytest.approx(expected)
    # Per-node demotion multiplies.
    assert gate_score(base, {"x": 0.5}) == pytest.approx(expected * 0.5)
    assert gate_score(base, {"other": 0.1}) == pytest.approx(expected)
    # Superseded penalty (0.2x) from the node feedback multiplier.
    assert gate_score(RecallResult(**{**_fields(base), "superseded": True})) == pytest.approx(
        expected * 0.2
    )
    # Positive usefulness affects ranking, not source qualification.
    useful = make_result("y", 0.5, vector_score=0.5, node=make_node("y", usefulness_score=0.8))
    assert gate_score(useful) == gate_score(base)
    # Causal boost applies only with graph evidence.
    graphed = make_result("g", 0.5, graph_score=0.5, source_graph_score=0.5)
    assert gate_score(graphed, causal_mode=True) == pytest.approx(
        gate_score(graphed, causal_mode=False) * 1.5 * _causal_floor_ratio(graphed)
    )


@pytest.mark.parametrize("stats", [
    {"access_count": 1000}, {"usefulness_score": 1}, {"confidence": 1},
    {"access_count": 1000, "usefulness_score": 1, "confidence": 1},
])
def test_positive_history_cannot_qualify_fixed_channel_or_trigger_evidence(stats):
    from living_memory.feedback import feedback_weighted_score

    channel = make_result("x", 0.75)
    trigger = make_result("x", 0, node=make_node("x", level="schema"), trigger_score=0.975)
    carrier = make_result("x", 0, node=make_node("x", level="concept"),
                          trigger_score=0.975, trigger_coverage=0.65)
    for result, demotions in ((channel, {}), (trigger, {"x": 0.4}), (carrier, {})):
        reinforced = replace(result, node=replace(result.node, **stats))
        assert gate_score(reinforced, demotions) == gate_score(result, demotions)
        assert trigger_gate_score(reinforced, demotions) == trigger_gate_score(result, demotions)
        assert not passes_gate(result, 0.35, demotions)
        assert not passes_gate(reinforced, 0.35, demotions)
        assert feedback_weighted_score(reinforced.node, 1) > feedback_weighted_score(result.node, 1)


def test_historical_graph_is_not_source_evidence():
    weak = make_result("x", 0.75)
    anchored = replace(weak, graph_score=1.5)
    sourced = replace(anchored, source_graph_score=0.5)
    assert gate_score(anchored) == gate_score(weak) == pytest.approx(0.3)
    assert not passes_gate(anchored, 0.35)
    assert passes_gate(sourced, 0.35)


def test_positive_history_does_not_offset_negative_source_restrictions():
    negative = {"confidence": 0.1}
    channel = make_result("x", 1, node=make_node("x", **negative))
    trigger = make_result("x", 0, node=make_node("x", level="schema", **negative), trigger_score=0.975)
    positive = {"access_count": 1000, "confidence": 1, "usefulness_score": 1, **negative}
    for result in (channel, trigger):
        reinforced = replace(result, node=replace(result.node, **positive))
        assert gate_score(reinforced) == gate_score(result)
        assert trigger_gate_score(reinforced) == trigger_gate_score(result)
        assert gate_score(result) < gate_score(replace(result, node=make_node("x", level=result.node.level)))


@pytest.mark.parametrize("level", ["trace", "schema", "concept"])
def test_net_usefulness_history_is_not_qualification_evidence(level):
    base = make_result("x", 0.9, node=make_node("x", level=level),
                       trigger_score=0.975, trigger_coverage=0.65)
    for usefulness in (-1, -0.1, 0, 0.1, 1):
        changed = replace(base, node=replace(base.node, usefulness_score=usefulness))
        assert gate_score(changed) == gate_score(base)
        assert trigger_gate_score(changed) == trigger_gate_score(base)
        assert not passes_gate(changed, 0.35, {"x": 0.1})


def test_lookup_cannot_erase_query_restrictions_via_net_usefulness(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    from living_memory.feedback import apply_lookup_credit

    monkeypatch.setenv("LM_LOOKUP_CREDIT_POLICY", "delivered")
    with MemoryStore(tmp_path / "negative.sqlite3") as store:
        node = store.append_trace("Current source", {"scope": SCOPE})
        store.update_node(node.id, stats={"usefulness_score": -0.1})
        before = make_result(node.id, 0.9, node=store.get_node(node.id))
        event = store.record_recall_event(query="Current query", scope=SCOPE,
                    ambient_context={"transport_session_id": "one"},
                    results=[{"node_id": node.id, "bm25_score": 0.9}])
        credit = apply_lookup_credit(store, "lookup", [node.id], "one", datetime.now(UTC))
        assert credit.credited and store.credited_node_ids(event.id) == {node.id}
        after = replace(before, node=store.get_node(node.id))
        assert after.node.usefulness_score > before.node.usefulness_score
        for demotions in ({}, {node.id: 0.5}):
            assert gate_score(after, demotions) == gate_score(before, demotions)
            assert passes_gate(after, 0.35, demotions) == passes_gate(before, 0.35, demotions)


def _fields(result: RecallResult) -> dict[str, Any]:
    return {name: getattr(result, name) for name in RecallResult.__slots__}


def _causal_floor_ratio(result: RecallResult) -> float:
    # Causal mode raises the graph-weight floor 0.25 -> 0.75; reproduce the
    # re-blend so the test isolates the 1.5x boost.
    def blend(floor: float) -> float:
        bm25, vector, graph = REFERENCE_WEIGHTS.bm25, REFERENCE_WEIGHTS.vector, REFERENCE_WEIGHTS.graph
        if graph < floor:
            deficit = floor - graph
            remaining = bm25 + vector
            bm25 -= deficit * bm25 / remaining
            vector -= deficit * vector / remaining
            graph = floor
        return bm25 * result.lexical_score + vector * result.vector_score + graph * result.source_graph_score

    return blend(0.75) / blend(0.25)


def test_gate_score_does_not_read_the_store_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, "0.2")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _seed_corpus(store)
        service = MemoryRecallService(store)

        def run() -> tuple[set[str], dict[str, float]]:
            delivered = service.memory_recall(
                "database migration rollback failure",
                scope=SCOPE,
                max_results=50,
                log_access=False,
                log_event=False,
            )
            everything = delivered + service.last_residual
            return {r.node.id for r in delivered if not r.withheld}, {
                r.node.id: gate_score(r) for r in everything
            }

        store.set_retrieval_weights(SCOPE, bm25=0.9, vector=0.1, graph=0.0)
        passed_a, scores_a = run()
        store.set_retrieval_weights(SCOPE, bm25=0.05, vector=0.9, graph=0.05)
        passed_b, scores_b = run()

    assert scores_a == pytest.approx(scores_b)
    assert passed_a == passed_b
    assert any(score < 0.2 for score in scores_a.values())
    assert any(score >= 0.2 for score in scores_a.values())


def _seed_corpus(store: MemoryStore) -> None:
    store.append_trace(
        "Database migration rollback after deploy failure: restore snapshot first",
        {"scope": SCOPE, "agent": "a"},
    )
    store.append_trace("Migration rollback checklist for the database", {"scope": SCOPE, "agent": "a"})
    store.append_trace("Deploy failure caused by a missing env var", {"scope": SCOPE, "agent": "b"})
    store.append_trace("Database vacuum schedule and disk space", {"scope": SCOPE, "agent": "b"})
    for index in range(30):
        store.append_trace(f"unrelated note {index} about lunch menus", {"scope": SCOPE, "agent": "c"})
    # Gate comparisons require the same indexed corpus on every read.
    service = MemoryRecallService(store)
    for node in store.list_unchunked_nodes(scope=SCOPE):
        assert store.refresh_pending_chunks(node, service.embedder.embed)


# --- trigger-found schemas ------------------------------------------------


def test_trigger_found_schema_gated_on_its_own_scale() -> None:
    schema = make_node("s", level="schema")
    hit = make_result("s", 0.0, node=schema, trigger_score=0.975, score=0.195, methods=("trigger",))
    # The channel score now reflects the same small discovery floor as ranking;
    # the separate availability gate still keeps the instruction reachable.
    assert gate_score(hit) == pytest.approx(0.195)
    assert trigger_gate_score(hit) == pytest.approx(0.975 / 0.95)
    assert passes_gate(hit, 0.4)
    # A demotion that halves it takes it out on both scales.
    assert not passes_gate(hit, 0.4, {"s": 0.4})
    assert trigger_gate_score(hit, {"s": 0.4}) < SCHEMA_TRIGGER_GATE_MIN
    # A trace with a trigger_score (not a schema) is not on the trigger scale.
    trace = make_result("t", 0.0, trigger_score=0.975)
    assert trigger_gate_score(trace) is None
    assert not passes_gate(trace, 0.4)


def test_trigger_found_schema_passes_through_the_live_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(MIN_SCORE_ENV, "0.9")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _seed_corpus(store)
        schema = store.create_node(
            level="schema",
            content="Procedure: quarterly key rotation for vault tokens",
            context={"scope": SCOPE, "trigger": "rotate vault keys"},
        )
        service = MemoryRecallService(store)
        delivered = service.memory_recall(
            "database migration rollback: rotate vault keys too",
            scope=SCOPE,
            max_results=10,
            log_access=False,
            log_event=False,
        )
        everything = delivered + service.last_residual
        assert len(everything) > len(delivered)
        assert all(isinstance(r.node, Node) for r in everything)
        by_id = {r.node.id: r for r in everything}
    assert by_id[schema.id].trigger_score > 0.0
    assert gate_score(by_id[schema.id]) < 0.9
    assert schema.id in ids(delivered)


# --- off is the identity on the live path ---------------------------------


def _recall_snapshot(store: MemoryStore) -> tuple[list[dict[str, Any]], list[str]]:
    service = MemoryRecallService(store)
    delivered = service.memory_recall(
        "database migration rollback failure",
        scope=SCOPE,
        max_results=3,
        log_access=False,
        log_event=False,
    )
    return [r.to_dict() for r in delivered], ids(service.last_residual)


def test_off_is_identical_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _seed_corpus(store)
        baseline = _recall_snapshot(store)
        for raw in ("", "0", "junk"):
            monkeypatch.setenv(MIN_SCORE_ENV, raw)
            monkeypatch.setenv(GATE_FORM_ENV, "stub")
            assert _recall_snapshot(store) == baseline
        assert len(baseline[0]) == 3
        assert all("withheld" not in entry for entry in baseline[0])


def test_live_path_drop_and_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _seed_corpus(store)
        off_delivered, off_residual = _recall_snapshot(store)
        monkeypatch.setenv(MIN_SCORE_ENV, "5")  # nothing passes
        drop_delivered, drop_residual = _recall_snapshot(store)
        monkeypatch.setenv(GATE_FORM_ENV, "stub")
        stub_delivered, stub_residual = _recall_snapshot(store)

    off_ids = [entry["node"]["id"] for entry in off_delivered]
    assert [entry["node"]["id"] for entry in drop_delivered] == off_ids
    assert [entry.get("withheld") for entry in drop_delivered] == [
        WITHHELD_BELOW_THRESHOLD
    ] * len(off_ids)
    assert drop_residual == off_residual
    assert [entry["node"]["id"] for entry in stub_delivered] == off_ids
    assert [entry.get("withheld") for entry in stub_delivered] == [
        WITHHELD_BELOW_THRESHOLD
    ] * len(off_ids)
    assert stub_residual == off_residual


@pytest.mark.parametrize("form", ["drop", "stub"])
def test_withheld_content_reaches_same_session_when_it_becomes_relevant(tmp_path, monkeypatch, form):
    from living_memory.server import create_mcp_server
    from test_lookup import FakeMCP
    monkeypatch.setenv(MIN_SCORE_ENV, "5")
    monkeypatch.setenv(GATE_FORM_ENV, form)
    monkeypatch.setenv("LM_RECALL_MAP", "0")
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    store = mcp.memory_store
    store.append_trace("Harbour ALPHA authorization: pier permit KESTREL.", {"scope": SCOPE})
    target = store.append_trace(
        "Harbour OMEGA authorization includes the standard equipment inspection and routine crew briefing. "
        "The ordinary loading description retains the harbour paperwork and inspection checklist. "
        "Pier permit NIGHTJAR authorizes rescue launch.", {"scope": SCOPE},
    )
    def recall(query):
        return mcp.tools["memory_recall"](query=query, scope=SCOPE, depth=0, max_results=2,
            ambient_context={"transport_session_id": "reader"})
    first = recall("Harbour ALPHA KESTREL")
    withheld = next(item for item in first["results"] if item["id"] == target.id)
    assert withheld["delivery"] == "below_threshold" and withheld["content"] == ""
    monkeypatch.setenv(MIN_SCORE_ENV, "0.35")
    second = recall("Harbour OMEGA NIGHTJAR")
    assert second["results"][0]["id"] == target.id
    assert second["results"][0]["delivery"] == "full"
    assert "NIGHTJAR" in second["results"][0]["content"]
    assert recall("Harbour OMEGA NIGHTJAR")["results"][0]["delivery"] == "session_duplicate"


@pytest.mark.parametrize(("form", "checked"), [("drop", 4), ("stub", 3)])
def test_map_continues_from_the_ranked_cut(monkeypatch, form, checked):
    from living_memory import retrieval

    monkeypatch.setenv(GATE_FORM_ENV, form)
    evidence = QueryRelevance(RANKED, threshold=0.3, corrections_by_superseded={})
    inspected = []
    passes = evidence._passes

    def observe(result, **kwargs):
        inspected.append(result.node.id)
        return passes(result, **kwargs)

    monkeypatch.setattr(evidence, "_passes", observe)
    monkeypatch.setattr(retrieval, "_Candidate", lambda **kw: pytest.fail("rebuilt candidate"))
    apply_score_gate(RANKED, 3, relevance=evidence)
    assert inspected == ids(RANKED[:checked])
    assert evidence.eligible_ids() == {"a", "b", "d"}
    assert inspected == ids(RANKED)


def test_replacement_does_not_qualify_the_ranked_source_by_id():
    evidence = QueryRelevance(RANKED, threshold=0.3, corrections_by_superseded={})
    apply_score_gate(RANKED, 2, relevance=evidence)
    assert evidence.passes(replace(RANKED[2], lexical_score=1.0))
    assert evidence.eligible_ids() == {"a", "b", "d"}


def test_only_unspecified_edges_use_ranked_correction_ids():
    ranked = [
        make_result("new", 0.0),
        make_result("middle", 0.0, correction_ids=("new",)),
        make_result("source", 1.0, correction_ids=("middle",)),
    ]
    inferred = QueryRelevance(ranked, threshold=0.3)
    empty = QueryRelevance(ranked, threshold=0.3, corrections_by_superseded={})
    assert apply_score_gate(ranked, 1, relevance=inferred)[0] == ranked[:1]
    assert apply_score_gate(ranked, 1, relevance=empty)[0] == ranked[-1:]
    assert inferred.eligible_ids() == {"new", "middle", "source"}
    assert empty.eligible_ids() == {"source"}


def test_unused_tail_qualification_stays_outside_required_selection(monkeypatch):
    from living_memory import score_gate
    ranked = [make_result("head", 1.0), make_result("tail", 0.5)]
    monkeypatch.setenv(MIN_SCORE_ENV, "0.35")
    monkeypatch.setenv(GATE_FORM_ENV, "drop")
    evidence = score_gate.QueryRelevance(ranked)

    ordinary = score_gate.passes_gate

    def unavailable(result, *args, **kwargs):
        if result.node.id == "tail":
            raise ValueError("query qualification unavailable")
        return ordinary(result, *args, **kwargs)

    monkeypatch.setattr(score_gate, "passes_gate", unavailable)
    selected, residual = apply_score_gate(ranked, 1, relevance=evidence)
    assert selected == ranked[:1] and residual == ranked[1:]
    with pytest.raises(ValueError, match="query qualification unavailable"):
        evidence.eligible_ids()
    with pytest.raises(ValueError, match="query qualification unavailable"):
        apply_score_gate(ranked, 2, relevance=evidence)


@pytest.mark.parametrize("form", ["drop", "stub"])
def test_mcp_withheld_lookup_is_bounded_and_keeps_session_feedback(tmp_path, monkeypatch, form):
    import asyncio
    from fastmcp import Client
    from living_memory.server import create_mcp_server

    monkeypatch.setenv(MIN_SCORE_ENV, "5")
    monkeypatch.setenv(GATE_FORM_ENV, form)
    mcp = create_mcp_server(tmp_path / "memory.sqlite3")
    private = "INTERNAL_PROCEDURE_FIELD"

    async def scenario():
        async with Client(mcp) as client:
            params = {"query": "Cobalt harbor maintenance rules", "scope": SCOPE, "max_results": 2}
            empty = (await client.call_tool("memory_recall", params)).data
            assert empty["results"] == []
            sources = {}
            for detail in ("Inspect the latch.", "Keep the inlet open.", "Verify the pressure.", "Record the tide."):
                content = "Cobalt harbor maintenance rules: " + detail
                saved = (await client.call_tool("memory_remember", {
                    "content": content, "context": {"scope": SCOPE, "procedure": private},
                })).data
                sources[saved["node"]["id"]] = content

            first = (await client.call_tool("memory_recall", params)).data
            assert first["count"] == 2
            refs = [entry["content_ref"]["node_id"] for entry in first["results"]]
            assert len(set(refs)) == 2
            assert all(entry["delivery"] == "below_threshold" and entry["content"] == ""
                       for entry in first["results"])
            event = mcp.memory_store.get_recall_event(first["recall_event_id"])
            assert [entry["node_id"] for entry in event.results] == refs
            assert all(entry["withheld"] == "below_threshold" for entry in event.results)
            for entry in event.results:
                source = sources[entry["node_id"]]
                assert entry["delivery"] == expected_receipt("below_threshold", source)

            from living_memory.attestation import attest_recall_usage
            attested = attest_recall_usage(mcp.memory_store, event.id, [sources[refs[0]]])
            assert attested["grounded_node_ids"] == []

            closing = (await client.call_tool("memory_remember", {
                "content": sources[refs[0]], "context": {"scope": SCOPE},
            })).data
            assert first["recall_event_id"] in closing["implicit_feedback"]["recall_event_ids"]
            assert closing["implicit_feedback"]["feedback_applied"] is False
            assert mcp.memory_store.credited_node_ids(event.id) == set()

            looked = (await client.call_tool("memory_lookup", {"node_ids": refs})).data
            assert looked["count"] == 2 and looked["missing"] == []
            assert mcp.memory_store.credited_node_ids(event.id) == set(refs)
            assert {entry["id"]: entry["content"] for entry in looked["results"]} == {
                node_id: sources[node_id] for node_id in refs
            }
            assert all("context" not in entry for entry in first["results"] + looked["results"])
            again = (await client.call_tool("memory_recall", {
                **params, "used": [refs[0]], "irrelevant": [refs[1]],
            })).data
            assert again["feedback_marks"] == {"accepted": 2, "dropped": 0, "by_reason": {}}
            assert all(entry["delivery"] == "below_threshold" for entry in again["results"])

    try:
        asyncio.run(scenario())
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()
