"""Regression tests for consolidation no-op skipping, owner dedup, diff edges, and fast scoring."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import random
from typing import Any

import pytest

from living_memory import consolidation as c
from living_memory.embeddings import EncodedVector
from living_memory.models import Node
from living_memory.storage import MemoryStore

SCOPE = "project:noop"


def _seed_cluster_traces(
    store: MemoryStore,
    count: int = 10,
    *,
    scope: str = SCOPE,
    prefix: str = "Harbor crane brake inspection protocol",
    vec: EncodedVector | None = None,
) -> list[Node]:
    traces = []
    for index in range(count):
        kwargs: dict[str, Any] = {}
        if vec is not None:
            kwargs["representative_embedding"] = vec
            node = store.create_node(
                level="trace",
                content=f"{prefix} step check item {index} with verified torque log.",
                context={"scope": scope, "agent": f"agent-{index % 2}"},
                stats={"confidence": 0.6, "usefulness_score": 0.4},
                **kwargs,
            )
        else:
            node = store.append_trace(
                f"{prefix} step check item {index} with verified torque log.",
                {"scope": scope, "agent": f"agent-{index % 2}"},
                feedback={"confidence": 0.6, "usefulness_score": 0.4},
            )
        traces.append(node)
    return traces


def _seed_procedural_traces(
    store: MemoryStore,
    *,
    scope: str = SCOPE,
    task_pattern: str = "dock_valve_check",
    with_steps: bool = True,
) -> list[Node]:
    traces = []
    for index in range(3):
        context: dict[str, Any] = {
            "scope": scope,
            "agent": f"operator-{index}",
            "task_pattern": task_pattern,
            "procedure_id": task_pattern,
            "timestamp": f"2026-10-01T0{index}:00:00Z",
        }
        if with_steps:
            context["step_order"] = index + 1
        traces.append(
            store.append_trace(
                f"Perform {task_pattern} action number {index + 1} carefully.",
                context,
                feedback={"confidence": 0.6, "usefulness_score": 0.5},
            )
        )
    return traces


def _count_writes(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"update_node": 0, "create_connection": 0}
    orig_update = store.update_node
    orig_connect = store.create_connection

    def wrapped_update(*args: Any, **kwargs: Any):
        counts["update_node"] += 1
        return orig_update(*args, **kwargs)

    def wrapped_connect(*args: Any, **kwargs: Any):
        counts["create_connection"] += 1
        return orig_connect(*args, **kwargs)

    monkeypatch.setattr(store, "update_node", wrapped_update)
    monkeypatch.setattr(store, "create_connection", wrapped_connect)
    return counts


def test_repeat_consolidation_is_true_noop_for_clusters_and_procedural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Second pass on unchanged traces performs 0 node/edge writes and preserves timestamps."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    clock = ["2026-11-01T10:00:00Z"]
    monkeypatch.setattr(c, "_utc_now", lambda: clock[0])

    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _seed_cluster_traces(store, count=10, vec=EncodedVector([1.0, 0.0], "fixture:2"))
        _seed_procedural_traces(store, task_pattern="dock_valve_check", with_steps=True)
        _seed_procedural_traces(store, task_pattern="dock_case_notes", with_steps=False)

        first = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert len(first.concepts_created) == 1
        assert len(first.schemas_created) == 2

        cluster_concept = store.get_node(first.concepts_created[0].id)
        proc_nodes = [store.get_node(node.id) for node in first.schemas_created]
        assert cluster_concept is not None
        assert all(node is not None for node in proc_nodes)
        assert {node.level for node in proc_nodes if node is not None} == {"schema", "concept"}

        # Advance the wall clock so any spurious rewrite would stamp new timestamps.
        clock[0] = "2026-11-02T12:34:56Z"
        counts = _count_writes(store, monkeypatch)
        changes_before = store.connection.total_changes

        second = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)

        assert second.concepts_created == []
        assert second.concepts_updated == []
        assert second.schemas_created == []
        assert second.schemas_updated == []
        assert counts == {"update_node": 0, "create_connection": 0}
        assert store.connection.total_changes == changes_before

        for before_node in (cluster_concept, *proc_nodes):
            assert before_node is not None
            after_node = store.get_node(before_node.id)
            assert after_node == before_node
            assert after_node.updated_at == before_node.updated_at
            assert after_node.provenance["consolidated_at"] == before_node.provenance["consolidated_at"]
            assert after_node.provenance["source_coverage"] == before_node.provenance["source_coverage"]
            assert (
                after_node.provenance["source_selection"]["assessed_at"]
                == before_node.provenance["source_selection"]["assessed_at"]
            )


def test_repeat_consolidation_is_true_noop_without_legacy_embedding_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Schema v6+ DBs with nodes.embedding dropped remain 0-write no-ops on repeat passes."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        with store.transaction():
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_embedded_active_scope")
            store.connection.execute("ALTER TABLE nodes DROP COLUMN embedding")
        store._node_embedding_column_present(refresh=True)
        assert not store._node_embedding_column_present()

        _seed_cluster_traces(store, count=8)
        first = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        concept, = first.concepts_created

        counts = _count_writes(store, monkeypatch)
        changes_before = store.connection.total_changes
        second = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)

        assert second.concepts_created == []
        assert second.concepts_updated == []
        assert counts == {"update_node": 0, "create_connection": 0}
        assert store.connection.total_changes == changes_before
        assert store.get_node(concept.id) == concept


def test_real_changes_trigger_updates_diff_edges_and_chunk_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New trace, decay, supersedes, access_count growth, and stale chunks all update cleanly."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    vec = EncodedVector([1.0, 0.0], "fixture:2")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        traces = _seed_cluster_traces(store, count=8, vec=vec)
        first = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        concept, = first.concepts_created
        initial_coverage = dict(concept.provenance["source_coverage"])

        # 1. Adding one new trace updates the concept and writes ONLY the new source edge.
        added = store.create_node(
            level="trace",
            content="Harbor crane brake inspection protocol step check item 99 with verified torque log.",
            context={"scope": SCOPE, "agent": "agent-new"},
            stats={"confidence": 0.6, "usefulness_score": 0.4},
            representative_embedding=vec,
        )
        counts = _count_writes(store, monkeypatch)
        res_add = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert [n.id for n in res_add.concepts_updated] == [concept.id]
        assert counts["update_node"] == 1
        assert counts["create_connection"] == 1
        updated = store.get_node(concept.id)
        assert updated is not None
        assert added.id in updated.source_traces
        for tid, ts in initial_coverage.items():
            assert updated.provenance["source_coverage"][tid] == ts

        # 2. Growing access_count on a non-best trace updates ONLY affected edges (node stays no-op).
        best = max(
            store.get_nodes(updated.source_traces).values(),
            key=lambda t: (c._trace_quality(t), t.id),
        )
        other = next(t for t in traces if t.id != best.id)
        store.update_node(other.id, stats={"access_count": 3})
        # Make sure `best` remains best so node content/stats don't change.
        store.update_node(best.id, stats={"access_count": 20})
        # Sync best first (best access_count change may change edges).
        c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        # Now bump `other` access_count from 3 -> 4 (smaller than best's 20).
        store.update_node(other.id, stats={"access_count": 4})
        counts = _count_writes(store, monkeypatch)
        res_access = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert res_access.concepts_updated == []
        assert counts["update_node"] == 0
        # Only the changed cluster edge (concept->other) and co_access pair (best<->other) are written.
        assert 1 <= counts["create_connection"] <= 2
        edge, = store.list_connections(source_id=concept.id, target_id=other.id, relation_type="related")
        assert edge.metadata["co_access"] == 4

        # 3. Soft-deleting (decaying) a source trace removes it from concept.
        victim = traces[0]
        store.soft_delete_node(victim.id, "expired")
        res_decay = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert [n.id for n in res_decay.concepts_updated] == [concept.id]
        after_decay = store.get_node(concept.id)
        assert after_decay is not None
        assert victim.id not in after_decay.source_traces

        # 4. Superseding a source trace swaps it for the replacement.
        old_trace = traces[1]
        replacement = store.create_node(
            level="trace",
            content="Harbor crane brake inspection protocol revised replacement torque rule.",
            context={"scope": SCOPE, "agent": "agent-editor"},
            stats={"confidence": 0.7, "usefulness_score": 0.8},
            representative_embedding=vec,
        )
        store.create_connection(replacement.id, old_trace.id, "supersedes", weight=1.0)
        res_sup = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert [n.id for n in res_sup.concepts_updated] == [concept.id]
        after_sup = store.get_node(concept.id)
        assert after_sup is not None
        assert old_trace.id not in after_sup.source_traces
        assert replacement.id in after_sup.source_traces

        # 5. Stale/missing chunks force a refresh even when metadata/content are unchanged.
        with store.transaction():
            store.connection.execute(
                "DELETE FROM node_chunk_embeddings WHERE node_id = ?", (concept.id,),
            )
        assert not store.node_chunks_are_current(concept.id)
        res_chunks = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert [n.id for n in res_chunks.concepts_updated] == [concept.id]
        assert store.node_chunks_are_current(concept.id)


def test_overlapping_clusters_do_not_rematerialize_same_owner_and_invalidate_on_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple clusters matching the same owner materialize it once unless new sources or writes occur."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    vec_a = EncodedVector([1.0, 0.0], "fixture:2")
    vec_b = EncodedVector([0.0, 1.0], "fixture:2")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        traces_a = _seed_cluster_traces(store, count=6, prefix="Alpha dock hoist check", vec=vec_a)
        traces_b = _seed_cluster_traces(store, count=6, prefix="Beta berth crane log", vec=vec_b)
        all_traces = [*traces_a, *traces_b]

        # Build a single existing owner that already owns ALL traces from both clusters.
        cluster_all = c._TraceCluster(SCOPE, all_traces, Counter({"check": 6}), strategy="embedding-cosine")
        cluster_all.embeddings_by_trace_id = {
            t.id: vec for t in all_traces if (vec := c._stored_vector(t)) is not None
        }
        (owner, created), = c._materialize_cluster(store, cluster_all, min_cluster_size=5)
        assert created

        # Now run memory_consolidate where traces_a and traces_b form 2 distinct clusters >= 5,
        # both overlapping the same `owner`.
        write_calls: list[str] = []
        orig_write = c._write_cluster_concept

        def spy_write(*args: Any, **kwargs: Any):
            existing = kwargs.get("existing")
            if existing is not None:
                write_calls.append(existing.id)
            return orig_write(*args, **kwargs)

        monkeypatch.setattr(c, "_write_cluster_concept", spy_write)
        counts = _count_writes(store, monkeypatch)

        res = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5)
        assert res.clusters_considered == 2
        assert res.concepts_created == []
        assert res.concepts_updated == []
        assert counts == {"update_node": 0, "create_connection": 0}
        # Owner is verified ONCE across both overlapping clusters, not twice!
        assert write_calls == [owner.id]

        # If a concurrent foreground write happens between cluster 1 and cluster 2,
        # pass_state invalidates and cluster 2 sees the fresh state.
        write_calls.clear()
        step_hits = 0
        mutated = False
        new_trace_id: str | None = None

        @contextmanager
        def mutating_guard():
            nonlocal step_hits, mutated, new_trace_id
            step_hits += 1
            if not mutated and step_hits == 4:
                mutated = True
                fresh = store.create_node(
                    level="trace",
                    content="Beta berth crane log urgent replacement notice.",
                    context={"scope": SCOPE, "agent": "foreground"},
                    stats={"confidence": 0.8, "usefulness_score": 0.9},
                    representative_embedding=vec_b,
                )
                store.create_connection(fresh.id, traces_b[0].id, "supersedes", weight=1.0)
                new_trace_id = fresh.id
            yield

        res2 = c.memory_consolidate(store, scope=SCOPE, min_cluster_size=5, guard=mutating_guard)
        assert mutated and new_trace_id is not None
        assert [n.id for n in res2.concepts_updated] == [owner.id]
        current = store.get_node(owner.id)
        assert current is not None
        assert new_trace_id in current.source_traces
        assert traces_b[0].id not in current.source_traces


def test_indexed_clustering_exact_parity_on_boundary_tie_breaks() -> None:
    """Prefix-filtered _cluster_traces_indexed matches _cluster_prepared_reference on edge ties."""

    def make_node(idx: int, scope: str = SCOPE) -> Node:
        return Node(id=f"tie-{idx:04d}", level="trace", content=f"doc {idx}", scope=scope)

    # Craft adversarial boundary cases:
    # - Exact Jaccard ties between earlier and later clusters
    # - Cosine in [0.58, 0.65) tying with Jaccard on an earlier cluster (accepts) vs later (rejects)
    # - Cosine == Jaccard on the same cluster (must pick embedding-cosine)
    # - Fallback representative_tokens transitions when common set empties and refills
    # - Zero-norm vectors, None embeddings, empty token sets
    prepared: list[tuple[Node, set[str], list[float] | None]] = [
        # Cluster 0: tokens {a, b, c, d, e}, vec [1, 0, 0]
        (make_node(0), {"alpha", "bravo", "charlie", "delta", "echo"}, [1.0, 0.0, 0.0]),
        # Cluster 1: tokens {a, b, c, d, f}, vec [0, 1, 0]
        (make_node(1), {"alpha", "bravo", "charlie", "delta", "foxtrot"}, [0.0, 1.0, 0.0]),
        # Exact Jaccard tie (4/6 = 0.6667) with both Cluster 0 and Cluster 1 -> must join Cluster 0
        (make_node(2), {"alpha", "bravo", "charlie", "delta", "golf"}, [0.0, 0.0, 1.0]),
        # Cosine = 0.60 (< 0.65) with Cluster 1, Jaccard = 0.60 (>= 0.58) with Cluster 0 (earlier!) -> joins Cluster 0
        (make_node(3), {"alpha", "bravo", "charlie"}, [0.0, 0.6, 0.8]),
        # Cosine = 0.60 (< 0.65) with Cluster 0, Jaccard = 0.60 (>= 0.58) with Cluster 1 (later!) -> rejected, new cluster!
        (make_node(4), {"alpha", "bravo", "charlie", "foxtrot", "hotel"}, [0.6, 0.0, 0.8]),
        # Same cluster cosine == jaccard == 0.8 -> must pick embedding-cosine
        (make_node(5), {"alpha", "bravo", "charlie", "delta"}, [0.8, 0.6, 0.0]),
        # Zero-norm vector + token match
        (make_node(6), {"alpha", "bravo", "charlie", "delta"}, [0.0, 0.0, 0.0]),
        # Empty tokens + cosine match
        (make_node(7), set(), [0.99, 0.1, 0.0]),
        # None embedding + exact Jaccard match
        (make_node(8), {"alpha", "bravo", "charlie", "delta", "foxtrot"}, None),
        # Trigger fallback when common tokens drop below threshold, then recover
        (make_node(9), {"unique1", "unique2", "unique3"}, [0.0, 0.0, 1.0]),
        (make_node(10), {"unique4", "unique5", "unique6"}, [0.0, 0.0, 1.0]),
        (make_node(11), {"unique7", "unique8", "unique9"}, [0.0, 0.0, 1.0]),
        (make_node(12), {"unique1", "unique4", "unique7"}, [0.0, 0.0, 1.0]),
    ]

    # Add randomized stress cases with dense ties and mixed vectors.
    rng = random.Random(42)
    vocab = [f"tok{i}" for i in range(25)]
    for idx in range(13, 250):
        vec = None if idx % 9 == 0 else [round(rng.uniform(-1, 1), 2) for _ in range(3)]
        toks = set(rng.sample(vocab, rng.randint(0, 6)))
        if not toks and vec is None:
            toks = {"tok0"}
        prepared.append((make_node(idx, SCOPE if idx % 5 else "project:other"), toks, vec))

    ref = c._cluster_prepared_reference(prepared)
    idx_res = c._cluster_traces_indexed(prepared, 3)

    assert [[t.id for t in cl.traces] for cl in idx_res] == [[t.id for t in cl.traces] for cl in ref]
    assert [cl.strategy for cl in idx_res] == [cl.strategy for cl in ref]
    assert [c._cluster_key(cl) for cl in idx_res] == [c._cluster_key(cl) for cl in ref]
    for mine, theirs in zip(idx_res, ref, strict=True):
        if theirs.embedding_sum is None:
            assert mine.embedding_sum is None
        else:
            assert mine.embedding_sum == pytest.approx(theirs.embedding_sum, abs=1e-12)


def test_promotion_matches_numpy_matches_scalar_with_ties_and_mixed_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vectorized _promotion_matches matches scalar fallback on scores, threshold, and tie-breaks."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        seed_a = store.create_node(
            level="concept",
            content="Retry policy with jittered exponential backoff.",
            context={"scope": "project:alpha"},
            embedding=EncodedVector([1.0, 0.0, 0.0], "space:a"),
            stats={"confidence": 0.7, "usefulness_score": 0.5},
        )
        seed_b = store.create_node(
            level="concept",
            content="Database connection pool tuning guide.",
            context={"scope": "project:alpha", "task_pattern": "db_pool"},
            embedding=EncodedVector([0.0, 1.0, 0.0], "space:b"),
            stats={"confidence": 0.7, "usefulness_score": 0.5},
        )
        candidates = [
            # Exact threshold tie in project:beta (earlier candidate must win exact 3-way tie)
            store.create_node(
                level="concept",
                content="Retry policy with jittered exponential backoff beta first.",
                context={"scope": "project:beta"},
                embedding=EncodedVector([0.8, 0.6, 0.0], "space:a"),
                stats={"confidence": 0.75, "usefulness_score": 0.4},
            ),
            store.create_node(
                level="concept",
                content="Retry policy with jittered exponential backoff beta second.",
                context={"scope": "project:beta"},
                embedding=EncodedVector([0.8, 0.6, 0.0], "space:a"),
                stats={"confidence": 0.75, "usefulness_score": 0.4},
            ),
            # Higher confidence breaks tie on similarity in project:gamma
            store.create_node(
                level="concept",
                content="Retry policy gamma low conf.",
                context={"scope": "project:gamma"},
                embedding=EncodedVector([0.9, 0.43589, 0.0], "space:a"),
                stats={"confidence": 0.6, "unique_agents": 2, "usefulness_score": 0.9},
            ),
            store.create_node(
                level="concept",
                content="Retry policy gamma high conf.",
                context={"scope": "project:gamma"},
                embedding=EncodedVector([0.9, 0.43589, 0.0], "space:a"),
                stats={"confidence": 0.8, "unique_agents": 2, "usefulness_score": 0.1},
            ),
            # Different embedding space triggers repair path
            store.create_node(
                level="concept",
                content="Retry policy with jittered exponential backoff.",
                context={"scope": "project:delta"},
                embedding=EncodedVector([0.0, 0.0, 1.0], "space:other"),
                stats={"confidence": 0.7, "usefulness_score": 0.5},
            ),
            # Below threshold (cosine 0.6 < 0.7) -> excluded
            store.create_node(
                level="concept",
                content="Unrelated low similarity concept.",
                context={"scope": "project:eps"},
                embedding=EncodedVector([0.6, 0.8, 0.0], "space:a"),
                stats={"confidence": 0.9, "usefulness_score": 0.9},
            ),
            # Same scope as seed -> excluded
            store.create_node(
                level="concept",
                content="Retry policy same scope.",
                context={"scope": "project:alpha"},
                embedding=EncodedVector([1.0, 0.0, 0.0], "space:a"),
                stats={"confidence": 0.9, "usefulness_score": 0.9},
            ),
            # Matching task_pattern group for seed_b
            store.create_node(
                level="concept",
                content="Database connection pool tuning beta.",
                context={"scope": "project:beta", "task_pattern": "db_pool"},
                embedding=EncodedVector([0.0, 1.0, 0.0], "space:b"),
                stats={"confidence": 0.8, "usefulness_score": 0.6},
            ),
        ]

        vec_result = c._promotion_matches(store, [seed_a, seed_b], candidates=candidates)
        with monkeypatch.context() as patch:
            patch.setattr(c, "_np", None)
            scalar_result = c._promotion_matches(store, [seed_a, seed_b], candidates=candidates)

        assert vec_result.keys() == scalar_result.keys()
        for seed_id in vec_result:
            vec_items = sorted((node.id, score) for node, score in vec_result[seed_id])
            scalar_items = sorted((node.id, score) for node, score in scalar_result[seed_id])
            assert [nid for nid, _ in vec_items] == [nid for nid, _ in scalar_items]
            for (_, v_score), (_, s_score) in zip(vec_items, scalar_items, strict=True):
                assert v_score == pytest.approx(s_score, abs=1e-12)
        # Verify earlier candidate won exact tie in project:beta.
        beta_match = next(node for node, _ in vec_result[seed_a.id] if node.scope == "project:beta")
        assert beta_match.id == candidates[0].id
        # Verify higher confidence won in project:gamma.
        gamma_match = next(node for node, _ in vec_result[seed_a.id] if node.scope == "project:gamma")
        assert gamma_match.id == candidates[3].id
