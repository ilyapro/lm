"""MCP knowledge recall reads full sources only for consumed identity collisions."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import asdict
from itertools import count
from pathlib import Path
from shutil import copyfile
import sqlite3
from typing import Any
from unittest.mock import patch

from fastmcp import Client
import pytest

from living_memory import storage
from living_memory.embeddings import LocalEmbeddingModel
from living_memory.models import Node
from living_memory.recall_map import RecallMapBuilder
from living_memory.retrieval import MemoryRecallService
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore, RecallCandidateNode

QUERY = "harbor calibration"
SCOPE = "project:harbor"


@contextmanager
def historical_twins(path):
    """Seed simultaneously active exact copies to exercise collision handling on read."""
    with MemoryStore(path) as store, patch.object(store, "_retire_exact_copy_peers", return_value=[]):
        yield store


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_RECALL_MAP": "1",
        "LM_RECALL_MIN_SCORE": "off",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(storage, "_utc_now", lambda: "2026-01-01T00:00:00Z")


def _run_mcp_recall(
    seed_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: list[dict[str, Any]],
    eager_prefix: bool,
    tag: str,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]]]:
    db_path = tmp_path / f"{tag}-eager{int(eager_prefix)}.db"
    copyfile(seed_path, db_path)
    mcp = create_mcp_server(db_path)
    store = mcp.memory_store

    orig_recall_response = MemoryRecallService.recall_response
    if eager_prefix:
        def eager_recall_response(self, *args: Any, **kwargs: Any):
            kwargs["hydrate_selector_prefix"] = True
            return orig_recall_response(self, *args, **kwargs)

        monkeypatch.setattr(MemoryRecallService, "recall_response", eager_recall_response)

    orig_get_recall_nodes = store.get_recall_nodes
    orig_get_map_meta = store.get_recall_map_metadata
    per_call_stats: list[dict[str, Any]] = []
    current: dict[str, Any] = {}

    def observe_nodes(ids, plan, *, include_embedding=True):
        nodes = orig_get_recall_nodes(ids, plan, include_embedding=include_embedding)
        current["node_calls"] += 1
        current["node_ids"].extend(sorted(nodes))
        return nodes

    def observe_map_meta(ids):
        meta = orig_get_map_meta(ids)
        current["map_meta_calls"] += 1
        current["map_meta_ids"].extend(sorted(meta))
        return meta

    monkeypatch.setattr(store, "get_recall_nodes", observe_nodes)
    monkeypatch.setattr(store, "get_recall_map_metadata", observe_map_meta)
    event_ids = count()
    monkeypatch.setattr(storage, "new_ulid", lambda: f"evt-{next(event_ids)}")

    outcomes: list[tuple[dict[str, Any], dict[str, Any]]] = []
    try:
        async def scenario() -> None:
            async with Client(mcp) as client:
                for args in calls:
                    current.clear()
                    current.update({
                        "node_calls": 0,
                        "node_ids": [],
                        "map_meta_calls": 0,
                        "map_meta_ids": [],
                    })
                    resp = await client.call_tool("memory_recall", args)
                    payload = dict(resp.data)
                    event = asdict(store.get_recall_event(payload["recall_event_id"]))
                    outcomes.append((payload, event))
                    per_call_stats.append({
                        "node_calls": current["node_calls"],
                        "node_ids": list(current["node_ids"]),
                        "map_meta_calls": current["map_meta_calls"],
                        "map_meta_ids": list(current["map_meta_ids"]),
                    })

        asyncio.run(scenario())
    finally:
        mcp.auto_consolidation.close()
        store.close()
    return outcomes, per_call_stats


@pytest.mark.parametrize("map_enabled", ["1", "0"])
@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("legacy_vector", [True, False])
def test_unique_winners_need_full_nodes_only_for_full_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, map_enabled: str, view: str, legacy_vector: bool,
) -> None:
    monkeypatch.setenv("LM_RECALL_MAP", map_enabled)
    seed = tmp_path / "seed.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    junk = "z" * 131072
    with MemoryStore(seed) as store:
        if not legacy_vector:
            assert store.drop_node_embedding_column()
        with store.transaction():
            for i in range(20):
                store.create_node(
                    level="trace",
                    node_id=f"record-{i:02d}",
                    content=f"{QUERY} {i}",
                    embedding=vector,
                    context={"scope": SCOPE, "junk": junk},
                )

    calls = [{
        "query": QUERY,
        "depth": 1,
        "max_results": 5,
        "scope": SCOPE,
        "view": view,
        "ambient_context": {"transport_session_id": "sess-1"},
    }]
    columns = set()
    read = MemoryStore.get_node_knowledge

    def observe(store, ids, **kwargs):
        assert store.connection.in_transaction

        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == "nodes":
                columns.add(column)
            return sqlite3.SQLITE_OK

        store.connection.set_authorizer(authorize)
        try:
            return read(store, ids, **kwargs)
        finally:
            store.connection.set_authorizer(None)

    monkeypatch.setattr(MemoryStore, "get_node_knowledge", observe)
    lazy_out, lazy_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag=f"nr-{map_enabled}-{view}",
    )
    eager_out, eager_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag=f"nr-{map_enabled}-{view}",
    )

    assert lazy_out == eager_out
    payload = lazy_out[0][0]
    assert payload["count"] == 5
    if map_enabled == "1":
        assert payload["recall_map"]["pool"] == 15
    assert eager_stats[0]["node_calls"] == 1
    assert len(eager_stats[0]["node_ids"]) == 10
    expected = {"id", "decay_reason", "corrections", "provenance", "source_traces"}
    if legacy_vector:
        expected.add("embedding")
    assert columns == (expected if view == "knowledge" else set())
    assert lazy_stats[0]["node_calls"] == int(view == "full")
    delivered_ids = sorted(entry.get("node", entry)["id"] for entry in payload["results"])
    assert lazy_stats[0]["node_ids"] == (delivered_ids if view == "full" else [])
    if map_enabled == "1":
        assert lazy_stats[0]["map_meta_calls"] == 1
        assert len(lazy_stats[0]["map_meta_ids"]) == 15
        assert set(lazy_stats[0]["map_meta_ids"]).isdisjoint(delivered_ids)
    else:
        assert lazy_stats[0]["map_meta_calls"] == 0
        assert lazy_stats[0]["map_meta_ids"] == []


def test_residual_copy_of_unique_winner_never_hydrates_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = tmp_path / "seed.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    with historical_twins(seed) as store:
        with store.transaction():
            for i in range(12):
                # record-05 duplicates record-00, but top-5 are all distinct so no replacement can occur.
                content = f"{QUERY} 0" if i == 5 else f"{QUERY} {i}"
                store.create_node(
                    level="trace",
                    node_id=f"record-{i:02d}",
                    content=content,
                    embedding=vector,
                    context={"scope": SCOPE},
                    stats={"confidence": 0.9 if i < 5 else 0.5},
                )

    calls = [{
        "query": QUERY, "depth": 1, "max_results": 5, "scope": SCOPE, "view": "knowledge",
        "ambient_context": {"transport_session_id": "sess-res-copy"},
    }]
    lazy_out, lazy_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag="res-copy",
    )
    eager_out, _ = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag="res-copy",
    )

    assert lazy_out == eager_out
    assert lazy_stats[0]["node_ids"] == []


@pytest.mark.parametrize("case", [
    "different_source_in_limited",
    "exact_twin_replaced_by_distinct_residual",
    "colliding_residual_twin_skipped",
    "colliding_residual_distinct_source_promoted",
    "two_colliding_residuals_both_verified",
])
@pytest.mark.parametrize("view", ["knowledge", "full"])
def test_replacement_and_source_identity_parity_with_minimal_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, view: str,
) -> None:
    seed = tmp_path / f"seed-{case}.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    with historical_twins(seed) as store:
        with store.transaction():
            for i in range(15):
                content = f"{QUERY} {i}"
                ctx: dict[str, Any] = {"scope": SCOPE}
                conf = 0.4 - i * 0.01
                if case == "different_source_in_limited":
                    if i in (0, 1):
                        content = f"{QUERY} shared"
                        ctx["source"] = f"src-{i}"
                        conf = 0.95
                    elif i < 5:
                        conf = 0.90
                elif case == "exact_twin_replaced_by_distinct_residual":
                    if i in (0, 1):
                        content = f"{QUERY} shared"
                        conf = 0.95
                    elif i < 5:
                        conf = 0.90
                    elif i == 5:
                        conf = 0.70
                elif case == "colliding_residual_twin_skipped":
                    if i in (0, 1, 5):
                        content = f"{QUERY} shared"
                        conf = 0.95 if i < 2 else 0.70
                    elif i < 5:
                        conf = 0.90
                    elif i == 6:
                        conf = 0.65
                elif case == "colliding_residual_distinct_source_promoted":
                    if i in (0, 1, 5):
                        content = f"{QUERY} shared"
                        if i == 5:
                            ctx["source"] = "independent-residual"
                        conf = 0.95 if i < 2 else 0.70
                    elif i < 5:
                        conf = 0.90
                elif case == "two_colliding_residuals_both_verified":
                    if i in (0, 1, 2):
                        content = f"{QUERY} shared"
                        conf = 0.95
                    elif i < 5:
                        conf = 0.90
                    elif i in (5, 6):
                        content = f"{QUERY} tail"
                        conf = 0.85 - (i - 5) * 0.01
                    elif i == 7:
                        content = f"{QUERY} next"
                        conf = 0.80
                store.create_node(
                    level="trace",
                    node_id=f"record-{i:02d}",
                    content=content,
                    embedding=vector,
                    context=ctx,
                    stats={"confidence": conf},
                )

    calls = [{
        "query": QUERY,
        "depth": 0,
        "max_results": 5,
        "scope": SCOPE,
        "view": view,
        "ambient_context": {"transport_session_id": "sess-replace"},
    }]
    lazy_out, lazy_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag=f"{case}-{view}",
    )
    eager_out, _ = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag=f"{case}-{view}",
    )

    assert lazy_out == eager_out
    hydrated = lazy_stats[0]["node_ids"]
    # No node is ever hydrated twice in one recall.
    assert len(hydrated) == len(set(hydrated))
    collisions, full_count = {
        "different_source_in_limited": ([0, 1], 5),
        "exact_twin_replaced_by_distinct_residual": ([0, 1], 6),
        "colliding_residual_twin_skipped": ([0, 1, 5], 7),
        "colliding_residual_distinct_source_promoted": ([0, 1, 5], 6),
        "two_colliding_residuals_both_verified": ([0, 1, 2, 5, 6], 8),
    }[case]
    expected = collisions if view == "knowledge" else range(full_count)
    assert set(hydrated) == {f"record-{i:02d}" for i in expected}
    if case == "two_colliding_residuals_both_verified":
        delivered = [entry.get("node", entry)["id"] for entry in lazy_out[0][0]["results"]]
        assert "record-05" in delivered and "record-07" in delivered and "record-06" not in delivered


def test_delivery_resolves_collisions_without_residual_and_projects_stored_validity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = tmp_path / "sources.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    with historical_twins(seed) as store:
        for i, source in enumerate(("first", "other", "first", "unique", "independent", "legacy")):
            store.create_node(
                level="trace", node_id=str(i), embedding=vector,
                content=QUERY if i < 3 else f"{QUERY} unique {i}",
                context={"scope": SCOPE, "source": source},
                stats={"confidence": 0.95 - i * 0.1},
                provenance={
                    3: {"supersedes": None, "corrections": [{"reason": "stored"}]},
                    4: {"supersedes\x00extra": "ignore"},
                }.get(i),
            )
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET provenance = ? WHERE id = '5'",
                ('{"supersedes":"first","supersedes":"second"}',),
            )

    calls = [{
        "query": QUERY, "depth": 0, "max_results": 6, "scope": SCOPE, "view": "knowledge",
        "ambient_context": {"transport_session_id": "sess-sources"},
    }]
    lazy, stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag="sources",
    )
    eager, _ = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag="sources",
    )
    assert lazy == eager
    assert stats[0]["node_ids"] == ["0", "1", "2"]
    entries = {entry["id"]: entry for entry in lazy[0][0]["results"]}
    assert entries["0"]["delivery"] == entries["1"]["delivery"] == "full"
    assert entries["2"]["content_ref"]["duplicate_of"] == "0"
    assert entries["3"]["provenance"] == {"supersedes": None, "corrections": [{"reason": "stored"}]}
    assert entries["4"]["provenance"] == {"corrections": []}
    assert entries["5"]["provenance"] == {"supersedes": "second", "corrections": []}


def test_recipe_twin_expansion_and_session_repeat_and_gate_corrections_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0.20")
    monkeypatch.setenv("LM_RECALL_GATE_FORM", "stub")
    monkeypatch.setenv("LM_DELIVERY_SESSION_DEDUP", "1")
    seed = tmp_path / "seed-recipe.db"
    long_recipe = "Harbor calibration checklist step. " * 120
    vector = LocalEmbeddingModel().embed(QUERY)
    with MemoryStore(seed) as store:
        with store.transaction():
            store.create_node(
                level="trace", node_id="trace-twin", content=long_recipe,
                embedding=vector, context={"scope": SCOPE},
                stats={"confidence": 0.99, "usefulness_score": 0.9},
            )
            store.create_node(
                level="schema", node_id="schema-twin", content=long_recipe,
                embedding=vector, context={"scope": SCOPE},
                stats={"confidence": 0.98, "usefulness_score": 0.85},
            )
            store.create_node(
                level="trace", node_id="orig-sup", content=f"{QUERY} legacy rule",
                embedding=vector, context={"scope": SCOPE},
                stats={"confidence": 0.99, "usefulness_score": 1.0, "access_count": 20},
            )
            store.create_node(
                level="trace", node_id="corr-node", content=f"{QUERY} current rule",
                embedding=vector, context={"scope": SCOPE},
                stats={"confidence": 0.80, "usefulness_score": 0.4},
            )
            store.create_connection("corr-node", "orig-sup", "supersedes")
            spare_vec = LocalEmbeddingModel().embed("quartz pendulum orchestra")
            store.create_node(
                level="trace", node_id="spare-0", content="harbor replacement",
                embedding=spare_vec, context={"scope": SCOPE},
                stats={"confidence": 0.5, "usefulness_score": -1.0, "access_count": 20},
            )
            for i in range(1, 8):
                store.create_node(
                    level="trace", node_id=f"spare-{i}", content=f"harbor spare {i}",
                    embedding=spare_vec, context={"scope": SCOPE},
                    stats={"confidence": 0.05, "usefulness_score": -1.0, "access_count": 20},
                )

    calls = [
        {
            "query": QUERY, "depth": 0, "max_results": 4, "scope": SCOPE,
            "view": "knowledge", "ambient_context": {"transport_session_id": "sess-r"},
        },
        {
            "query": QUERY, "depth": 0, "max_results": 4, "scope": SCOPE,
            "view": "full", "ambient_context": {"transport_session_id": "sess-r"},
        },
    ]
    lazy_out, lazy_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag="recipe-gate",
    )
    eager_out, eager_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag="recipe-gate",
    )

    assert lazy_out == eager_out
    first_entries = {entry["id"]: entry for entry in lazy_out[0][0]["results"]}
    assert first_entries["trace-twin"]["delivery"] == "full"
    assert first_entries["orig-sup"]["superseded"] is True
    assert first_entries["orig-sup"]["superseded_by"] == ["corr-node"]
    assert "spare-0" in first_entries and "schema-twin" not in first_entries
    assert len(lazy_stats[0]["node_ids"]) < len(eager_stats[0]["node_ids"])


def test_map_after_explicit_feedback_preserves_snapshot_without_full_node_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_RECALL_MAP", "1")
    monkeypatch.setenv("LM_RECALL_MAP_USEFULNESS_FLOOR", "-0.05")
    seed = tmp_path / "seed-fb.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    with MemoryStore(seed) as store:
        with store.transaction():
            for i in range(14):
                store.create_node(
                    level="trace",
                    node_id=f"fb-{i:02d}",
                    content=f"{QUERY} feedback item {i}",
                    embedding=vector,
                    context={"scope": SCOPE, "junk": "z" * 4096},
                    stats={"confidence": 0.9 - i * 0.03},
                )

    # Call 1 delivers top 6 so fb-03..05 can be marked irrelevant while in residual on Call 2 (max_results=3).
    calls = [
        {
            "query": QUERY, "depth": 0, "max_results": 6, "scope": SCOPE,
            "view": "knowledge", "ambient_context": {"transport_session_id": "sess-fb"},
        },
        {
            "query": QUERY, "depth": 0, "max_results": 3, "scope": SCOPE,
            "view": "full", "irrelevant": ["fb-03", "fb-04", "fb-05"],
            "ambient_context": {"transport_session_id": "sess-fb"},
        },
    ]
    lazy_out, lazy_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag="fb-snap",
    )
    eager_out, eager_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag="fb-snap",
    )

    assert lazy_out == eager_out
    assert lazy_out[1][0]["feedback_marks"]["accepted"] == 3
    assert lazy_out[1][0]["recall_map"]["pool"] == 11
    assert len(lazy_stats[1]["node_ids"]) == 3
    assert len(eager_stats[1]["node_ids"]) == 6


def test_custom_selector_retains_prehydrated_residual_prefix_contract(tmp_path: Path) -> None:
    vector = LocalEmbeddingModel().embed(QUERY)
    with MemoryStore(tmp_path / "custom.db") as store:
        with store.transaction():
            for i in range(10):
                store.create_node(
                    level="trace",
                    node_id=f"c-{i:02d}",
                    content=f"{QUERY} custom {i}",
                    embedding=vector,
                    context={"scope": SCOPE, "tag": f"t-{i}"},
                    stats={"confidence": 0.9 - i * 0.05},
                )

        observed: dict[str, Any] = {}

        def custom_selector(limited, residual, limit, relevance):
            observed["limited_full"] = all(isinstance(r.node, Node) for r in limited)
            observed["prefix_full"] = all(isinstance(r.node, Node) for r in residual[:limit])
            observed["tail_light"] = all(isinstance(r.node, RecallCandidateNode) for r in residual[limit:])
            return [residual[0], *limited[:-1]], [limited[-1], *residual[1:]]

        svc = MemoryRecallService(store, anchor_seeding=False)
        results = svc.memory_recall(
            QUERY, scope=SCOPE, depth=0, max_results=3,
            log_access=False, log_event=False, repair_pending=False,
            select_results=custom_selector,
        )
        assert observed == {"limited_full": True, "prefix_full": True, "tail_light": True}
        assert results[0].node.id == "c-03"
        assert results[0].node.context["tag"] == "t-3"


def test_colliding_residual_hydration_shares_read_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "snap.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    with historical_twins(db_path) as store:
        with store.transaction():
            store.create_node(
                level="trace", node_id="a", content=f"{QUERY} shared",
                embedding=vector, context={"scope": SCOPE}, stats={"confidence": 0.95},
            )
            store.create_node(
                level="trace", node_id="b", content=f"{QUERY} shared",
                embedding=vector, context={"scope": SCOPE}, stats={"confidence": 0.94},
            )
            store.create_node(
                level="trace", node_id="c", content=f"{QUERY} shared",
                embedding=vector, context={"scope": SCOPE}, stats={"confidence": 0.70},
            )
            store.create_node(
                level="trace", node_id="d", content=f"{QUERY} fallback",
                embedding=vector, context={"scope": SCOPE}, stats={"confidence": 0.65},
            )

    mcp = create_mcp_server(db_path)
    store = mcp.memory_store
    writer = MemoryStore(db_path)
    orig_get = store.get_recall_nodes
    mutated = False

    def mutate_before_residual_hydration(ids, plan, *, include_embedding=True):
        nonlocal mutated
        id_list = list(ids)
        if not mutated and id_list == ["c"]:
            mutated = True
            assert store.connection.in_transaction
            with writer.transaction():
                # Concurrent writer mutates c's context so it would look like a different source outside snapshot.
                writer.connection.execute(
                    "UPDATE nodes SET context = ? WHERE id = 'c'",
                    ('{"scope":"project:harbor","source":"concurrent-write"}',),
                )
        return orig_get(id_list, plan, include_embedding=include_embedding)

    monkeypatch.setattr(store, "get_recall_nodes", mutate_before_residual_hydration)
    try:
        async def scenario() -> dict[str, Any]:
            async with Client(mcp) as client:
                return dict((await client.call_tool("memory_recall", {
                    "query": QUERY, "depth": 0, "max_results": 2, "scope": SCOPE, "view": "knowledge",
                })).data)

        payload = asyncio.run(scenario())
        assert mutated is True
        # Inside read_snapshot(), c still has the original identical source -> skipped as twin, d selected.
        assert [entry["id"] for entry in payload["results"]] == ["a", "d"]
    finally:
        writer.close()
        mcp.auto_consolidation.close()
        store.close()


@pytest.mark.parametrize("gate_form", ["drop", "stub"])
def test_rejected_replacements_never_load_colliding_sources(tmp_path, monkeypatch, gate_form):
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0.7")
    monkeypatch.setenv("LM_RECALL_GATE_FORM", gate_form)
    monkeypatch.setenv("LM_RECALL_SCHEMA_TRIGGER", "off")
    seed = tmp_path / "twins.db"
    with MemoryStore(seed) as store:
        for fact in ("approval", "inventory"):
            for level in ("trace", "concept"):
                store.create_node(
                    node_id=f"{fact}-{level}", level=level,
                    content=f"Cobalt routing requires {fact}.", context={"scope": SCOPE},
                )

    calls = [{"query": "cobalt routing approval", "scope": SCOPE, "depth": 0, "max_results": 2,
              "ambient_context": {"transport_session_id": "sess-twins"}}]
    lazy, stats = _run_mcp_recall(seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag="twins")
    eager, _ = _run_mcp_recall(seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag="twins")

    assert lazy == eager
    assert [r["delivery"] for r in lazy[0][0]["results"]] == ["full", "twin_duplicate"]
    assert sorted(stats[0]["node_ids"]) == ["approval-concept", "approval-trace"]


@pytest.mark.parametrize("gate_form", ["drop", "stub"])
def test_withheld_slots_and_gate_filtering_parity_without_residual_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_form: str,
) -> None:
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0.95")
    monkeypatch.setenv("LM_RECALL_GATE_FORM", gate_form)
    seed = tmp_path / f"seed-withheld-{gate_form}.db"
    weak_vec = LocalEmbeddingModel().embed("quartz pendulum orchestra")
    with historical_twins(seed) as store:
        with store.transaction():
            for i in range(10):
                # Identical content across low-evidence nodes; withheld items cannot trigger twin replacement.
                store.create_node(
                    level="trace",
                    node_id=f"weak-{i:02d}",
                    content="harbor weak note",
                    embedding=weak_vec,
                    context={"scope": SCOPE, "junk": "z" * 4096},
                    stats={"confidence": 0.4 - i * 0.02},
                )

    calls = [{
        "query": QUERY,
        "depth": 0,
        "max_results": 3,
        "scope": SCOPE,
        "view": "knowledge",
        "ambient_context": {"transport_session_id": f"sess-w-{gate_form}"},
    }]
    lazy_out, lazy_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=False, tag=f"wh-{gate_form}",
    )
    eager_out, eager_stats = _run_mcp_recall(
        seed, tmp_path, monkeypatch, calls=calls, eager_prefix=True, tag=f"wh-{gate_form}",
    )

    assert lazy_out == eager_out
    assert [entry["delivery"] for entry in lazy_out[0][0]["results"]] == ["below_threshold"] * 3
    assert lazy_stats[0]["node_ids"] == []
    assert len(eager_stats[0]["node_ids"]) == 6


@pytest.mark.parametrize("db_mode", ["memory", "wal_file"])
@pytest.mark.parametrize("view", ["knowledge", "full"])
def test_residual_map_projection_keeps_selection_snapshot_on_ordinary_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db_mode: str, view: str,
) -> None:
    vector = LocalEmbeddingModel().embed(QUERY)
    junk = "z" * 4096

    def run_case(eager: bool) -> tuple[dict[str, Any], dict[str, Any], list[str], list[bool]]:
        db_target: str | Path = ":memory:" if db_mode == "memory" else tmp_path / f"snap-{view}-{int(eager)}.db"
        mcp = create_mcp_server(db_target)
        store = mcp.memory_store
        writer = store if db_mode == "memory" else MemoryStore(db_target)
        with store.transaction():
            for i in range(6):
                store.create_node(
                    level="trace",
                    node_id=f"x{i}",
                    content=f"{QUERY} {i}",
                    embedding=vector,
                    context={"scope": SCOPE, "junk": junk},
                    stats={"confidence": 0.90 - 0.06 * i},
                )

        hydrated_ids: list[str] = []
        meta_in_txn: list[bool] = []
        orig_get = store.get_recall_nodes
        orig_meta = store.get_recall_map_metadata

        def track_get(ids, plan, *, include_embedding=True):
            nodes = orig_get(ids, plan, include_embedding=include_embedding)
            hydrated_ids.extend(sorted(nodes))
            return nodes

        def track_meta(ids):
            meta_in_txn.append(bool(store.connection.in_transaction))
            return orig_meta(ids)

        monkeypatch.setattr(store, "get_recall_nodes", track_get)
        monkeypatch.setattr(store, "get_recall_map_metadata", track_meta)

        orig_rr = MemoryRecallService.recall_response
        if eager:
            def eager_rr(self, *args: Any, **kwargs: Any):
                kwargs["hydrate_selector_prefix"] = True
                return orig_rr(self, *args, **kwargs)

            monkeypatch.setattr(MemoryRecallService, "recall_response", eager_rr)

        orig_build = RecallMapBuilder.build
        updated_once = False

        def update_before_map_build(self, *args: Any, **kwargs: Any):
            nonlocal updated_once
            if not updated_once:
                updated_once = True
                assert not store.connection.in_transaction
                writer.update_node("x3", context={"scope": SCOPE, "kind": "execution_journal", "junk": junk})
            return orig_build(self, *args, **kwargs)

        monkeypatch.setattr(RecallMapBuilder, "build", update_before_map_build)
        event_ids = count()
        monkeypatch.setattr(storage, "new_ulid", lambda: f"snap-evt-{next(event_ids)}")

        try:
            async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
                async with Client(mcp) as client:
                    first = dict((await client.call_tool("memory_recall", {
                        "query": QUERY, "scope": SCOPE, "depth": 1, "max_results": 3, "view": view,
                        "ambient_context": {"transport_session_id": "sess-map-snap"},
                    })).data)
                    second = dict((await client.call_tool("memory_recall", {
                        "query": QUERY, "scope": SCOPE, "depth": 1, "max_results": 3, "view": view,
                        "ambient_context": {"transport_session_id": "sess-map-snap-2"},
                    })).data)
                    return first, second

            first_payload, second_payload = asyncio.run(scenario())
            return first_payload, second_payload, hydrated_ids, meta_in_txn
        finally:
            if writer is not store:
                writer.close()
            mcp.auto_consolidation.close()
            store.close()

    lazy_first, lazy_second, lazy_hydrated, lazy_meta_txn = run_case(False)
    eager_first, eager_second, eager_hydrated, _ = run_case(True)

    assert lazy_first == eager_first
    assert lazy_second == eager_second
    assert [r.get("node", r)["id"] for r in lazy_first["results"]] == ["x0", "x1", "x2"]
    assert lazy_first["recall_map"]["pool"] == 3
    # Subsequent recall observes the landed ordinary update and filters x3 as execution_journal.
    assert lazy_second["recall_map"]["pool"] == 2
    assert lazy_hydrated == (["x0", "x1", "x2"] * 2 if view == "full" else [])
    assert len(eager_hydrated) == 12
    assert lazy_meta_txn == [True, True]


def test_optional_map_metadata_failure_in_snapshot_preserves_recall_and_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LM_RECALL_MAP", "1")
    db_path = tmp_path / "map-fault.db"
    vector = LocalEmbeddingModel().embed(QUERY)
    with MemoryStore(db_path) as store:
        with store.transaction():
            for i in range(8):
                store.create_node(
                    level="trace",
                    node_id=f"mf-{i}",
                    content=f"{QUERY} {i}",
                    embedding=vector,
                    context={"scope": SCOPE},
                    stats={"confidence": 0.9 - i * 0.05},
                )

    mcp = create_mcp_server(db_path)
    store = mcp.memory_store
    try:
        async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
            async with Client(mcp) as client:
                first = dict((await client.call_tool("memory_recall", {
                    "query": QUERY, "scope": SCOPE, "depth": 0, "max_results": 3, "view": "knowledge",
                    "ambient_context": {"transport_session_id": "sess-mf"},
                })).data)

                def fail_map_meta(ids):
                    raise sqlite3.DatabaseError("synthetic map metadata fault")

                monkeypatch.setattr(store, "get_recall_map_metadata", fail_map_meta)
                second = dict((await client.call_tool("memory_recall", {
                    "query": QUERY, "scope": SCOPE, "depth": 0, "max_results": 3, "view": "knowledge",
                    "used": ["mf-0"],
                    "ambient_context": {"transport_session_id": "sess-mf"},
                })).data)
                return first, second

        first, second = asyncio.run(scenario())
        assert first["count"] == 3 and "recall_map" in first
        assert second["count"] == 3
        assert "recall_map" not in second
        assert second["feedback_marks"]["accepted"] == 1
        assert store.get_recall_event(second["recall_event_id"]) is not None
        assert "could not deliver optional recall map for event" in caplog.text
    finally:
        mcp.auto_consolidation.close()
        store.close()
