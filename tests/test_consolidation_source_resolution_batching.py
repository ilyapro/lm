"""Regression tests for batched consolidation source resolution and shared _SourceObservation."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from living_memory import consolidation as c, storage
from living_memory.embeddings import EncodedVector
from living_memory.storage import MemoryStore


class _UnbatchedObservation:
    """Reference reader using direct per-node store reads without batching or caching."""

    def __init__(self, store: MemoryStore, source_ids, *, changing=(), refresh=None) -> None:
        self.store = store
        self.changing = set(changing)
        self.refresh = refresh

    def __getattr__(self, name: str) -> Any:
        return getattr(self.store, name)

    def get_node(self, node_id: str):
        if node_id in self.changing and self.refresh is not None:
            self.refresh(node_id)
        return self.store.get_node(node_id)

    def get_nodes(self, source_ids):
        return {node_id: self.get_node(node_id) for node_id in self.store.get_nodes(source_ids)}

    def updated(self, node) -> None:
        self.changing.discard(node.id)


def _vec(x: float = 1.0, y: float = 0.0) -> EncodedVector:
    return EncodedVector([x, y], "fixture:2")


def _add_trace(
    store: MemoryStore,
    content: str,
    *,
    scope: str = "project:harbor",
    agent: str = "agent-a",
    vec: EncodedVector | None = None,
):
    return store.create_node(
        level="trace",
        content=content,
        context={"scope": scope, "agent": agent},
        representative_embedding=vec or _vec(),
    )


def _count_resolution_selects(sqls: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for raw in sqls:
        sql = " ".join(raw.strip().split())
        low = sql.lower()
        if not low.startswith("select ") or "from connections" not in low:
            continue
        if "join nodes n on n.id = c." in low and "json_extract(c.metadata, '$.kind') = 'duplicate_content'" in low:
            if "n.decayed = 0" in low:
                counts["duplicate_replacements"] += 1
            else:
                counts["duplicate_predecessors"] += 1
        elif "type = 'supersedes'" in low:
            after_from = low.split("from connections", 1)[1]
            where = after_from.split("where", 1)[1] if "where" in after_from else after_from
            if "target_id" in where and "source_id" not in where:
                counts["supersedes_by_target"] += 1
            elif "source_id" in where and "target_id" not in where:
                counts["supersedes_by_source"] += 1
    return counts


def _trace_consolidate(
    store: MemoryStore,
    *,
    scope: str = "project:harbor",
    min_cluster_size: int = 3,
    guard=None,
) -> tuple[c.ConsolidationResult, Counter[str]]:
    sqls: list[str] = []
    store.connection.set_trace_callback(sqls.append)
    try:
        result = c.memory_consolidate(
            store, scope=scope, min_cluster_size=min_cluster_size, guard=guard,
        )
    finally:
        store.connection.set_trace_callback(None)
    return result, _count_resolution_selects(sqls)


def _patch_deterministic_ids_and_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = iter(range(1, 100_000))

    def next_id() -> str:
        return f"DETID{next(counter):021d}"

    monkeypatch.setattr(c, "new_ulid", next_id)
    monkeypatch.setattr(storage, "new_ulid", next_id)
    monkeypatch.setattr(c, "_utc_now", lambda: "2026-06-01T12:00:00Z")
    monkeypatch.setattr(storage, "_utc_now", lambda: "2026-06-01T12:00:00Z")


def test_storage_batch_helpers_match_single_node_readers_and_use_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        a = store.append_trace("Harbor crane check A", {"scope": "project:harbor"})
        b = store.append_trace("Harbor crane check B", {"scope": "project:harbor"})
        d = store.append_trace("Harbor crane check D", {"scope": "project:harbor"})
        # Two supersedes edges with different weights and one non-correction duplicate edge.
        store.create_connection(b.id, a.id, "supersedes", weight=0.6)
        store.create_connection(d.id, a.id, "supersedes", weight=0.9)
        store.create_connection(
            b.id, d.id, "supersedes", weight=1.0,
            metadata={"kind": "duplicate_content"},
        )
        # Exact copy chain via append_trace auto-dedup.
        dup1 = store.append_trace("Harbor exact duplicate text", {"scope": "project:harbor"})
        dup2 = store.append_trace("Harbor exact duplicate text", {"scope": "project:harbor"})

        ids = [a.id, b.id, d.id, dup1.id, dup2.id, "missing-id", a.id]
        by_target = store.list_connections_for_endpoints(ids, by="target", relation_type="supersedes")
        by_source = store.list_connections_for_endpoints(ids, by="source", relation_type="supersedes")
        dup_reps = store.list_duplicate_replacements_batch(ids)
        dup_preds = store.list_duplicate_predecessors_batch(ids)

        for nid in dict.fromkeys(ids):
            assert by_target[nid] == store.list_connections(target_id=nid, relation_type="supersedes")
            assert by_source[nid] == store.list_connections(source_id=nid, relation_type="supersedes")
            assert dup_reps[nid] == store.list_duplicate_replacements(nid)
            assert dup_preds[nid] == store.list_duplicate_predecessors(nid)

        assert [e.source_id for e in by_target[a.id]] == [d.id, b.id]
        assert by_target[d.id] == []
        assert [n.id for n in dup_reps[dup1.id]] == [dup2.id]
        assert [n.id for n in dup_preds[dup2.id]] == [dup1.id]

        # Empty input returns empty mapping with zero queries.
        assert store.list_connections_for_endpoints([], by="target", relation_type="supersedes") == {}
        assert store.list_duplicate_replacements_batch([]) == {}
        assert store.list_duplicate_predecessors_batch([]) == {}

        # Verify SQLite uses endpoint/partial indexes (no full table scan on connections).
        ph = ",".join("?" for _ in (a.id, b.id, d.id))
        plans = [
            store.connection.execute(
                f"EXPLAIN QUERY PLAN SELECT *, weight AS checked_weight"
                f" FROM connections INDEXED BY idx_connections_target_type"
                f" WHERE target_id IN ({ph}) AND type = 'supersedes'"
                f" ORDER BY checked_weight DESC, created_at DESC",
                (a.id, b.id, d.id),
            ).fetchall(),
            store.connection.execute(
                f"EXPLAIN QUERY PLAN SELECT c.target_id AS _dup_endpoint_id, n.*"
                f" FROM connections c JOIN nodes n ON n.id = c.source_id"
                f" WHERE c.target_id IN ({ph}) AND c.source_id <> c.target_id AND n.decayed = 0"
                f" AND c.type IN ('related', 'supersedes')"
                f" AND json_extract(c.metadata, '$.kind') = 'duplicate_content'"
                f" AND {storage._DUPLICATE_CANDIDATE_SQL}"
                f" ORDER BY c.weight DESC, c.created_at DESC",
                (a.id, b.id, d.id),
            ).fetchall(),
        ]
        for plan in plans:
            details = " ".join(row["detail"] for row in plan)
            assert "SCAN connections" not in details
            assert "SCAN c" not in details

        # Malformed edge metadata on a matching endpoint must still raise on batch read.
        store.connection.execute(
            "INSERT INTO connections (id, source_id, target_id, type, weight, metadata, created_at, updated_at)"
            " VALUES ('bad-conn', ?, ?, 'related', 1.0, '{malformed', '2026-06-01T00:00:00Z', '2026-06-01T00:00:00Z')",
            (b.id, dup2.id),
        )
        with pytest.raises(sqlite3.OperationalError):
            store.list_duplicate_replacements_batch([a.id, dup2.id])


@pytest.mark.parametrize("with_existing_owner", [False, True])
def test_cluster_source_resolution_collapses_o_n_query_storm_to_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_existing_owner: bool,
) -> None:
    """Cluster source resolution SQL stays constant as cluster size grows from 15 to 40."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    batched_totals: dict[int, int] = {}
    unbatched_totals: dict[int, int] = {}

    for cluster_size in (15, 40):
        for mode, reader_cls in (("unbatched", _UnbatchedObservation), ("batched", c._SourceObservation)):
            _patch_deterministic_ids_and_clock(monkeypatch)
            monkeypatch.setattr(c, "_SourceObservation", reader_cls)
            with MemoryStore(tmp_path / f"{mode}-{cluster_size}-{with_existing_owner}.sqlite3") as store:
                traces = [
                    _add_trace(
                        store,
                        f"Harbor berth checklist item {i}: verify crane brake pressure and interlock.",
                        agent=f"agent-{i % 3}",
                    )
                    for i in range(cluster_size)
                ]
                if with_existing_owner:
                    store.create_node(
                        level="concept",
                        content="Harbor berth checklist existing summary.",
                        context={"scope": "project:harbor", "agent": "memory_consolidate"},
                        representative_embedding=_vec(),
                        provenance={
                            "strategy": "embedding-cosine",
                            "cluster_key": "harbor berth checklist",
                            "source_traces": [t.id for t in traces[:-2]],
                        },
                    )
                _, counts = _trace_consolidate(store, min_cluster_size=3)
                total = sum(counts.values())
                if mode == "batched":
                    batched_totals[cluster_size] = total
                else:
                    unbatched_totals[cluster_size] = total

    # Unbatched reference exhibits the O(N) storm (~8+ queries/trace across cluster steps).
    assert unbatched_totals[15] >= 120
    assert unbatched_totals[40] >= 2 * unbatched_totals[15]
    # Batched candidate collapses to a small constant independent of cluster size N.
    assert batched_totals[15] == batched_totals[40]
    assert batched_totals[15] <= 20


def _build_fixture(name: str, store: MemoryStore):
    if name == "ordinary":
        traces = [
            _add_trace(
                store,
                f"Harbor berth checklist item {i}: verify crane brake pressure and safety interlock.",
                agent=f"agent-{i % 3}",
            )
            for i in range(15)
        ]
        store.create_node(
            level="concept",
            content="Harbor berth checklist existing summary.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor berth checklist",
                "source_traces": [t.id for t in traces[:-2]],
            },
        )
        return None

    if name == "supersedes_chains":
        traces = [
            _add_trace(
                store,
                f"Harbor valve protocol step {i}: confirm pressure gauge reading before opening line.",
                agent=f"agent-{i % 3}",
            )
            for i in range(10)
        ]
        # 3-hop chain + decayed fallback + cycle.
        rep1 = _add_trace(store, "Harbor valve protocol revision 1.", agent="agent-b")
        rep2 = _add_trace(store, "Harbor valve protocol revision 2.", agent="agent-c")
        rep3 = _add_trace(store, "Harbor valve protocol revision 3.", agent="agent-d")
        store.create_connection(rep1.id, traces[0].id, "supersedes", weight=1.0)
        store.create_connection(rep2.id, rep1.id, "supersedes", weight=1.0)
        store.create_connection(rep3.id, rep2.id, "supersedes", weight=1.0)

        dead_rep = _add_trace(store, "Harbor valve protocol withdrawn revision.", agent="agent-b")
        live_rep = _add_trace(store, "Harbor valve protocol active fallback.", agent="agent-c")
        store.create_connection(dead_rep.id, traces[1].id, "supersedes", weight=1.0)
        store.create_connection(live_rep.id, traces[1].id, "supersedes", weight=0.6)
        store.soft_delete_node(dead_rep.id, "withdrawn")

        cyc1 = _add_trace(store, "Harbor valve protocol cycle A.", agent="agent-b")
        cyc2 = _add_trace(store, "Harbor valve protocol cycle B.", agent="agent-c")
        store.create_connection(cyc1.id, traces[2].id, "supersedes", weight=1.0)
        store.create_connection(cyc2.id, cyc1.id, "supersedes", weight=1.0)
        store.create_connection(traces[2].id, cyc2.id, "supersedes", weight=1.0)

        store.create_node(
            level="concept",
            content="Harbor valve protocol existing owner.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor valve protocol",
                "source_traces": [traces[0].id, traces[3].id, traces[4].id],
            },
        )
        return None

    if name == "duplicates":
        traces = [
            _add_trace(
                store,
                f"Harbor drydock ballast detail {i}: log tank levels before pumping.",
                agent=f"agent-{i % 3}",
            )
            for i in range(10)
        ]
        dup_text = "Harbor drydock ballast exact entry: verify intake valve lock."
        dup1 = store.append_trace(dup_text, {"scope": "project:harbor", "agent": "agent-a"})
        dup2 = store.append_trace(dup_text, {"scope": "project:harbor", "agent": "agent-a"})
        dup3 = store.append_trace(dup_text, {"scope": "project:harbor", "agent": "agent-a"})
        dup_a = store.append_trace(
            "Harbor drydock ballast hatch entry: seal inspection hatch.",
            {"scope": "project:harbor", "agent": "agent-b"},
        )
        dup_b = store.append_trace(
            "Harbor drydock ballast hatch entry: seal inspection hatch.",
            {"scope": "project:harbor", "agent": "agent-b"},
        )
        for dup in (dup1, dup2, dup3, dup_a, dup_b):
            store.update_node(dup.id, representative_embedding=_vec())
        store.create_node(
            level="concept",
            content="Harbor drydock ballast owner citing duplicate predecessors.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor drydock ballast",
                "source_traces": [dup1.id, dup_a.id, traces[0].id, traces[1].id],
            },
        )
        return None

    if name == "displaced_inputs":
        traces = [
            _add_trace(
                store,
                f"Harbor fueling protocol rule {i}: ground hose nozzle before opening manifold.",
                agent=f"agent-{i % 3}",
            )
            for i in range(10)
        ]
        old_derived = store.create_node(
            level="concept",
            content="Harbor fueling protocol old concept.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor fueling protocol",
                "source_traces": [traces[0].id, traces[1].id, traces[2].id],
            },
        )
        manual_derived = store.create_node(
            level="concept",
            content="Harbor fueling protocol manual note.",
            context={"scope": "project:harbor", "agent": "agent-a"},
            representative_embedding=_vec(),
        )
        store.create_connection(
            manual_derived.id, traces[3].id, "related", weight=0.6,
            metadata={"kind": c.DERIVED_FROM_KIND},
        )
        store.create_connection(
            manual_derived.id, traces[4].id, "related", weight=0.6,
            metadata={"kind": c.DERIVED_FROM_KIND},
        )
        store.create_connection(traces[5].id, old_derived.id, "supersedes", weight=1.0)
        store.create_connection(traces[6].id, manual_derived.id, "supersedes", weight=1.0)
        return None

    if name == "overlapping_owners":
        traces = [
            _add_trace(
                store,
                f"Harbor tugboat dispatch guideline {i}: confirm channel clearance with pilot.",
                agent=f"agent-{i % 3}",
            )
            for i in range(14)
        ]
        store.create_node(
            level="concept",
            content="Harbor tugboat dispatch owner alpha.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor tugboat alpha",
                "source_traces": [t.id for t in traces[:5]],
            },
        )
        store.create_node(
            level="concept",
            content="Harbor tugboat dispatch owner beta.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor tugboat beta",
                "source_traces": [t.id for t in traces[3:8]],
            },
        )
        return None

    if name == "concurrent_between_steps":
        traces = [
            _add_trace(
                store,
                f"Harbor crane maintenance notice {i}: inspect hoist cable lubrication weekly.",
                agent=f"agent-{i % 3}",
            )
            for i in range(12)
        ]
        store.create_node(
            level="concept",
            content="Harbor crane maintenance owner alpha.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor crane alpha",
                "source_traces": [t.id for t in traces[:4]],
            },
        )
        owner_b = store.create_node(
            level="concept",
            content="Harbor crane maintenance owner beta.",
            context={"scope": "project:harbor", "agent": "memory_consolidate"},
            representative_embedding=_vec(),
            provenance={
                "strategy": "embedding-cosine",
                "cluster_key": "harbor crane beta",
                "source_traces": [t.id for t in traces[3:7]],
            },
        )
        step_count = 0
        mutated = False

        @contextmanager
        def guard():
            nonlocal step_count, mutated
            step_count += 1
            if not mutated and step_count >= 5:
                mutated = True
                external_rep = _add_trace(
                    store,
                    "Harbor crane maintenance external replacement for trace 0.",
                    agent="agent-ext",
                )
                store.create_connection(external_rep.id, traces[0].id, "supersedes", weight=1.0)
                store.soft_delete_node(owner_b.id, "concurrent external retire")
            yield

        return guard

    raise AssertionError(f"Unknown fixture: {name}")


@pytest.mark.parametrize(
    "fixture_name",
    [
        "ordinary",
        "supersedes_chains",
        "duplicates",
        "displaced_inputs",
        "overlapping_owners",
        "concurrent_between_steps",
    ],
)
def test_batched_consolidation_matches_unbatched_sqlite_dump_and_cuts_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixture_name: str,
) -> None:
    """Every cluster resolution edge case matches the unbatched dump byte-for-byte."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    real_observation = c._SourceObservation
    dumps: dict[str, list[str]] = {}
    results: dict[str, c.ConsolidationResult] = {}
    sql_counts: dict[str, int] = {}

    for mode, reader_cls in (("unbatched", _UnbatchedObservation), ("batched", real_observation)):
        _patch_deterministic_ids_and_clock(monkeypatch)
        monkeypatch.setattr(c, "_SourceObservation", reader_cls)
        with MemoryStore(tmp_path / f"{fixture_name}-{mode}.sqlite3") as store:
            guard = _build_fixture(fixture_name, store)
            result, counts = _trace_consolidate(store, min_cluster_size=3, guard=guard)
            results[mode] = result
            dumps[mode] = list(store.connection.iterdump())
            sql_counts[mode] = sum(counts.values())

    assert results["batched"] == results["unbatched"]
    assert dumps["batched"] == dumps["unbatched"]
    # Substantial query reduction in every single scenario.
    assert sql_counts["batched"] * 4 < sql_counts["unbatched"]
