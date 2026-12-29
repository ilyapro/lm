"""Focused regression tests for lazy candidate hydration, fast recall connections, and WAL size limit."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

import pytest

from fixture_vectors import fixture_vector
from living_memory import retrieval, storage
from living_memory.models import REJECTED_ALTERNATIVE_KIND, Node
from living_memory.recall_map import RecallMapBuilder
from living_memory.retrieval import MemoryRecallService, _ResidualList
from living_memory.scope import resolve_scope
from living_memory.storage import (
    MemoryStore,
    RecallCandidateNode,
    WAL_JOURNAL_SIZE_LIMIT_BYTES,
)


SCOPE = "project:lazy"


class _StaticEncoder:
    def embed(self, text: str):
        if "alpha" in text.lower() or "harbor" in text.lower():
            return fixture_vector([1.0, 0.0, 0.0])
        if "beta" in text.lower():
            return fixture_vector([0.7, 0.7141428, 0.0])
        return fixture_vector([0.1, 0.9949874, 0.0])

    def embed_batch(self, texts: list[str]):
        return [self.embed(text) for text in texts]


def _seed_node(
    store: MemoryStore,
    node_id: str,
    *,
    content: str,
    level: str = "trace",
    scope: str = SCOPE,
    context: dict | None = None,
    provenance: dict | None = None,
    source_traces: list[str] | None = None,
    confidence: float = 0.5,
    usefulness: float = 0.0,
    vector: list[float] | None = None,
) -> Node:
    ctx = {"scope": scope, **(context or {})}
    prov = dict(provenance or {})
    if source_traces is not None:
        prov["source_traces"] = list(source_traces)
    return store.create_node(
        node_id=node_id,
        level=level,
        content=content,
        context=ctx,
        provenance=prov,
        embedding=fixture_vector(vector or [1.0, 0.0, 0.0]),
        stats={"confidence": confidence, "usefulness_score": usefulness},
    )


def _full_body_recall(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    query: str,
    scope: str | None,
    depth: int | str,
    max_results: int,
    include_embedding: bool,
    select_results=None,
):
    """Reference recall forcing full Node hydration for every candidate."""
    svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
    svc.include_candidate_embeddings = include_embedding
    monkeypatch.setattr(
        svc,
        "_load_candidate_nodes",
        lambda ids, plan, shared=None: (
            store.get_recall_nodes(ids, plan, include_embedding=include_embedding)
            if shared is None
            else (shared.update(store.get_recall_nodes(
                (i for i in ids if i not in shared), plan, include_embedding=include_embedding,
            )) or shared)
        ),
    )
    results = svc.memory_recall(
        query,
        scope=scope,
        depth=depth,
        max_results=max_results,
        log_access=False,
        log_event=False,
        repair_pending=False,
        select_results=select_results,
    )
    residual = list(svc.last_residual)
    built_map = (
        RecallMapBuilder(store).build(
            residual, relevance=svc.last_query_relevance, scope=scope or "global",
        )
        if residual
        else None
    )
    return results, residual, built_map.to_dict() if built_map else None


@pytest.mark.parametrize("depth", [0, 1, 2, "causal", "decision"])
@pytest.mark.parametrize("include_embedding", [False, True])
@pytest.mark.parametrize("scope", [SCOPE, None])
def test_lazy_hydration_exact_parity_with_full_body_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth, include_embedding, scope,
):
    with MemoryStore(tmp_path / "parity.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            for i in range(18):
                _seed_node(
                    store,
                    f"n{i:02d}",
                    content=f"harbor alpha calibration note {i}",
                    scope=SCOPE if i < 14 else "global",
                    context={"topic": f"group-{i % 3}", "files": [f"src/mod_{i % 2}/file.py"]},
                    provenance={"detail": "x" * 2048, "note": i},
                    source_traces=[f"src-{i}-a", f"src-{i}-b"],
                    confidence=0.9 - i * 0.03,
                    usefulness=0.1 * (i % 4),
                    vector=[1.0 - i * 0.02, 0.1 * (i % 3), 0.0],
                )
            _seed_node(
                store,
                "rejected-alt",
                content="harbor alpha rejected alternative option",
                context={"is_rejected_alternative": True},
                confidence=0.95,
            )
            _seed_node(
                store,
                "journal-prov",
                content="harbor alpha periodic summary",
                provenance={"kind": "supervision_journal"},
                confidence=0.2,
            )
            store.create_connection("n00", "n05", "caused", weight=0.9)
            store.create_connection("n05", "n10", "requires", weight=0.8)
            store.create_connection(
                "n00", "rejected-alt", "contradicts", weight=0.85,
                metadata={"kind": REJECTED_ALTERNATIVE_KIND},
            )
            store.create_connection(
                "n01", "n06", "related", weight=0.75, metadata={"basis": "cluster", "co_access": 4},
            )
            store.create_connection(
                "n02", "n07", "related", weight=0.6, metadata={"basis": "co_access"},
            )

        ref_results, ref_residual, ref_map = _full_body_recall(
            store, monkeypatch, query="harbor alpha calibration", scope=scope,
            depth=depth, max_results=3, include_embedding=include_embedding,
        )

        svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        svc.include_candidate_embeddings = include_embedding
        actual_results = svc.memory_recall(
            "harbor alpha calibration",
            scope=scope,
            depth=depth,
            max_results=3,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        assert actual_results == ref_results
        assert all(isinstance(r.node, Node) for r in actual_results)
        assert all((r.node.embedding is not None) is include_embedding for r in actual_results)

        # Build recall_map via lazy residual path BEFORE triggering full residual hydration.
        actual_map_obj = (
            RecallMapBuilder(store).build(
                svc.last_residual, relevance=svc.last_query_relevance, scope=scope or "global",
            )
            if svc.last_residual
            else None
        )
        assert (actual_map_obj.to_dict() if actual_map_obj else None) == ref_map

        # Full residual access yields exact parity with full-body baseline.
        assert svc.last_residual == ref_residual
        assert [asdict(r) for r in svc.last_residual] == [asdict(r) for r in ref_residual]


def test_discarded_candidates_skip_full_hydration_and_unread_corrupt_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    with MemoryStore(tmp_path / "lazy-skip.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            for i in range(15):
                _seed_node(
                    store,
                    f"node-{i:02d}",
                    content=f"harbor alpha telemetry record {i}",
                    confidence=0.95 if i < 2 else 0.1,
                    provenance={"blob": "p" * 4096},
                    source_traces=[f"trace-{j}" for j in range(50)],
                )
            # Corrupt unread JSON payloads on low-ranked discarded candidates only.
            store.connection.execute("UPDATE nodes SET provenance = '[]' WHERE id = 'node-10'")
            store.connection.execute("UPDATE nodes SET source_traces = '{bad' WHERE id = 'node-11'")
            store.connection.execute("UPDATE nodes SET corrections = '{bad' WHERE id = 'node-12'")
            store.connection.execute("UPDATE nodes SET embedding = '[bad' WHERE id = 'node-13'")

        hydrated: Counter[str] = Counter()
        orig_decode = storage._node_from_row

        def track_decode(row, *, include_embedding=True):
            hydrated[row["id"]] += 1
            return orig_decode(row, include_embedding=include_embedding)

        monkeypatch.setattr(storage, "_node_from_row", track_decode)
        svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        svc.include_candidate_embeddings = False

        results = svc.memory_recall(
            "harbor alpha telemetry",
            scope=SCOPE,
            depth=1,
            max_results=2,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        assert [r.node.id for r in results] == ["node-00", "node-01"]
        assert hydrated == Counter({"node-00": 1, "node-01": 1})
        assert isinstance(svc.last_residual, _ResidualList)
        assert len(svc.last_residual) == 13
        # Building the recall map uses metadata projection, NOT full _node_from_row hydration.
        built = RecallMapBuilder(store).build(
            svc.last_residual, relevance=svc.last_query_relevance, scope=SCOPE,
        )
        assert built is not None
        assert hydrated == Counter({"node-00": 1, "node-01": 1})

        # Corrupting a selected winner's provenance still raises before access/event writes.
        with store.transaction():
            store.connection.execute("UPDATE nodes SET provenance = '[]' WHERE id = 'node-00'")
        before_dump = list(store.connection.iterdump())
        with pytest.raises(TypeError):
            svc.memory_recall(
                "harbor alpha telemetry",
                scope=SCOPE,
                depth=0,
                max_results=2,
                log_access=True,
                log_event=True,
                repair_pending=False,
            )
        assert list(store.connection.iterdump()) == before_dump


def test_is_rejected_alternative_and_unicode_escape_and_procedural_trigger_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    with MemoryStore(tmp_path / "flags.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            _seed_node(store, "normal", content="harbor alpha deployment checklist", confidence=0.6)
            _seed_node(
                store, "rejected-true", content="harbor alpha deployment rejected",
                context={"is_rejected_alternative": True}, confidence=0.9,
            )
            _seed_node(
                store, "rejected-false", content="harbor alpha deployment allowed false",
                context={"is_rejected_alternative": False}, confidence=0.55,
            )
            _seed_node(
                store, "rejected-empty-list", content="harbor alpha deployment allowed list",
                context={"is_rejected_alternative": []}, confidence=0.54,
            )
            _seed_node(
                store, "rejected-escaped", content="harbor alpha deployment escaped",
                context={"scope": SCOPE}, confidence=0.92,
            )
            # Store JSON key with \u0069 escape for 'i' in is_rejected_alternative.
            store.connection.execute(
                "UPDATE nodes SET context = ? WHERE id = 'rejected-escaped'",
                (r'{"scope":"' + SCOPE + r'","\u0069s_rejected_alternative":true}',),
            )
            _seed_node(
                store, "proc-with-sources", level="concept",
                content="harbor procedural runbook",
                context={"trigger": "harbor alpha checklist"},
                provenance={"strategy": "procedural"},
                source_traces=["normal"],
                confidence=0.5,
                vector=[0.1, 0.9949874, 0.0],
            )
            _seed_node(
                store, "proc-no-sources", level="concept",
                content="harbor procedural empty",
                context={"trigger": "harbor alpha checklist"},
                provenance={"strategy": "procedural"},
                source_traces=[],
                confidence=0.5,
                vector=[0.1, 0.9949874, 0.0],
            )

        for depth in (0, "decision"):
            ref_results, ref_residual, _ = _full_body_recall(
                store, monkeypatch, query="harbor alpha checklist", scope=SCOPE,
                depth=depth, max_results=10, include_embedding=False,
            )
            svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
            svc.include_candidate_embeddings = False
            actual = svc.memory_recall(
                "harbor alpha checklist", scope=SCOPE, depth=depth, max_results=10,
                log_access=False, log_event=False, repair_pending=False,
            )
            assert actual == ref_results
            assert svc.last_residual == ref_residual
            returned_ids = {r.node.id for r in actual}
            if depth == 0:
                assert "rejected-true" not in returned_ids
                assert "rejected-escaped" not in returned_ids
                assert {"rejected-false", "rejected-empty-list"} <= returned_ids
                scores = {r.node.id: r.score for r in actual}
                assert scores["proc-with-sources"] > scores["proc-no-sources"]
            else:
                assert {"rejected-true", "rejected-escaped"} <= returned_ids


@pytest.mark.parametrize("change", ["move", "text", "decay", "delete"])
def test_direct_selection_reads_the_ranked_source(tmp_path, monkeypatch, change):
    path = tmp_path / "selection.db"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        original = _seed_node(store, "source", level="concept", content="harbor alpha", provenance={"source": "initial"})
        service = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        read = store.get_recall_nodes

        def edit(ids, plan, **kwargs):
            assert store.connection.in_transaction
            with writer.transaction():
                if change == "delete":
                    writer.delete_node_chunks(original.id)
                    writer.connection.execute("DELETE FROM nodes WHERE id=?", (original.id,))
                elif change == "decay":
                    writer.soft_delete_node(original.id)
                else:
                    writer.update_node(original.id, content="another source", context={
                        "scope": SCOPE if change == "text" else "project:other",
                    })
            return read(ids, plan, **kwargs)

        monkeypatch.setattr(store, "get_recall_nodes", edit)
        result, = service.memory_recall(
            original.content, scope=SCOPE, depth=0, log_access=False, repair_pending=False,
        )
        assert result.node == original
        assert result.lexical_score == 1
        assert not store.connection.in_transaction


@pytest.mark.parametrize("same", [True, False])
def test_fresh_residual_comparison_reads_each_tail_once(tmp_path, monkeypatch, same):
    with MemoryStore(tmp_path / "compare.db") as store:
        service = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        for scope in (SCOPE, "project:other"):
            for i in range(4):
                _seed_node(store, f"{scope}-{i}", scope=scope, content=f"harbor alpha {i}")

        batches = []
        read = store.get_recall_nodes

        def bodies(ids, plan, **kwargs):
            batch = list(ids)
            batches.append(batch)
            return read(batch, plan, **kwargs)

        monkeypatch.setattr(store, "get_recall_nodes", bodies)

        def recall(scope):
            service.memory_recall(
                "harbor alpha", scope=scope, depth=0, max_results=1, log_access=False, repair_pending=False,
            )
            return service.last_residual

        a = recall(SCOPE)
        b = recall(SCOPE if same else "project:other")
        assert a and b and len(a) == len(b) == 3
        assert service.memory_recall("") == [] and service.last_residual == []
        assert [len(batch) for batch in batches] == [1, 1]
        assert (a == b, b == a, a == b) == (same, same, same)
        assert [len(batch) for batch in batches] == [1, 1, 3, 3]
        assert (a != b) == (b != a) == (not same)
        rows = list(a)
        assert rows == a == rows and a != tuple(rows)
        assert a + b == rows + list(b)
        assert a * 2 == 2 * a == rows * 2
        assert [] < a <= rows and rows >= a > []
        assert len(batches) == 4


@pytest.mark.parametrize("first_read", ["copy", "plus", "reverse", "slice", "index", "repeat"])
def test_residual_reads_filter_before_using_positions(tmp_path, first_read):
    with MemoryStore(tmp_path / "positions.db") as store:
        for i in range(5):
            _seed_node(store, str(i), level="concept", content=f"harbor alpha {i}", confidence=0.9 - i * 0.1)
        service = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        delivered = service.memory_recall(
            "harbor alpha", scope=SCOPE, depth=0, max_results=1, log_access=False, repair_pending=False,
        )
        tail = service.last_residual
        expected = [r._with_node(store.get_node(r.node_id)) for r in service.last_query_relevance.ranked[2:]]
        assert len(tail) == 4 and len(expected) == 3
        store.update_node("1", context={"scope": "project:other"})
        if first_read == "copy":
            copied = tail.copy()
            assert copied == expected
            copied.clear()
        elif first_read == "plus":
            assert delivered + tail == delivered + expected
        elif first_read == "reverse":
            assert list(reversed(tail)) == expected[::-1]
        elif first_read == "slice":
            assert tail[::-1] == expected[::-1]
        elif first_read == "index":
            assert tail.index(expected[-1], -1) == 2
        else:
            assert 2 * tail == expected * 2
        store.update_node("2", content="changed after reading")
        assert list(tail) == expected
        assert len(tail) == 3 and tail[-1] in tail and tail.count(expected[0]) == 1


def test_failed_residual_read_rechecks_only_deferred_sources(tmp_path, monkeypatch):
    path = tmp_path / "retry.db"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        nodes = [
            _seed_node(store, str(i), level="concept", content=f"harbor alpha {i}", confidence=0.9 - i * 0.1)
            for i in range(4)
        ]
        service = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        service.memory_recall(
            "harbor alpha", scope=SCOPE, depth=0, max_results=1, log_access=False, repair_pending=False,
            select_results=lambda limited, residual, limit, relevance: (limited, residual),
        )
        tail = service.last_residual
        read = store.get_recall_nodes

        def fail(ids, plan, **kwargs):
            assert list(ids) == ["2", "3"]
            raise RuntimeError("interrupted read")

        with monkeypatch.context() as patch:
            patch.setattr(store, "get_recall_nodes", fail)
            with pytest.raises(RuntimeError, match="interrupted read"):
                tail.copy()
        assert not store.connection.in_transaction
        writer.update_node("1", content="changed after prefix capture")
        writer.update_node("2", content="changed before retry")

        def race(ids, plan, **kwargs):
            assert store.connection.in_transaction
            writer.update_node("3", content="changed during retry")
            return read(ids, plan, **kwargs)

        monkeypatch.setattr(store, "get_recall_nodes", race)
        assert [r.node for r in tail.copy()] == [nodes[1], nodes[3]]
        assert not store.connection.in_transaction


@pytest.mark.parametrize("repeatable", [False, True])
@pytest.mark.parametrize("scope", [SCOPE, None])
def test_late_map_and_full_tail_only_read_matching_sources(tmp_path, monkeypatch, repeatable, scope):
    path = tmp_path / "residual.db"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        ids = ["first", "move", "text", "decay", "delete", "role", "task", "global", "keep"]
        nodes = {
            key: _seed_node(
                store, key, level="concept", content=f"harbor alpha diagnostic {key}", confidence=0.95 - i * 0.1,
                scope="global" if key == "global" else SCOPE,
                context={"procedure_id": key, "extra": "x" * 8192},
            )
            for i, key in enumerate(ids)
        }
        service = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        full, projected = [], []
        read = store.get_recall_nodes
        metadata = store.get_recall_map_metadata

        def bodies(ids, plan, **kwargs):
            batch = list(ids)
            full.extend(batch)
            return read(batch, plan, **kwargs)

        def project(ids):
            projected.extend(ids)
            return metadata(ids)

        monkeypatch.setattr(store, "get_recall_nodes", bodies)
        monkeypatch.setattr(store, "get_recall_map_metadata", project)
        with service.recall_response(
            "harbor alpha diagnostic", scope=scope, depth=0, max_results=1,
            repeatable_selection=repeatable, log_access=False, repair_pending=False,
        ) as results:
            assert [r.node_id for r in results] == ["first"]
        tail = service.last_residual
        relevance = service.last_query_relevance
        assert len(tail) == len(ids) - 1 and not store.connection.in_transaction
        assert full == ["first"] and not projected
        with writer.transaction():
            writer.update_node("move", context={"scope": "project:other", "procedure_id": "foreign"})
            writer.update_node("text", content="unrelated")
            writer.update_node("task", context={"scope": SCOPE, "task": "another task"})
            writer.update_node("role", context={"scope": SCOPE, "is_rejected_alternative": True})
            writer.soft_delete_node("decay")
            writer.delete_node_chunks("delete")
            writer.connection.execute("DELETE FROM nodes WHERE id='delete'")
        expected = [r for r in relevance.ranked if r.node_id in {"global", "keep"}]
        built = RecallMapBuilder(store).build(tail, relevance=relevance)
        assert built.pool_size == 2
        assert full == ["first"] and projected == [r.node_id for r in expected]
        assert all("extra" not in r.node.context for r in tail.for_recall_map())
        assert not store.connection.in_transaction
        writer.update_node("keep", content="subsequent change")
        assert list(tail) == [r._with_node(nodes["global"]) for r in expected if r.node_id == "global"]
        assert full == ["first", "global"] and not store.connection.in_transaction


def test_direct_selector_cannot_promote_a_replaced_body(tmp_path):
    with MemoryStore(tmp_path / "promotion.db") as store:
        for i in range(4):
            _seed_node(store, str(i), level="concept", content=f"harbor alpha {i}", confidence=0.9 - i * 0.1)

        def promote(limited, residual, limit, relevance):
            assert not store.connection.in_transaction
            assert isinstance(residual[-1].node, RecallCandidateNode)
            store.update_node(residual[-1].node_id, content="changed")
            return [residual[-1]], limited + residual[:-1]

        service = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        assert service.memory_recall(
            "harbor alpha", scope=SCOPE, depth=0, max_results=1, select_results=promote, repair_pending=False,
        ) == []
        assert store.get_recall_event(service.last_recall_event_id).result_ids == []
        assert all(store.get_node(str(i)).access_count == 0 for i in range(4))


def test_select_results_hydrates_promoted_residual_node(tmp_path: Path):
    with MemoryStore(tmp_path / "select.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            for i in range(8):
                _seed_node(
                    store, f"item-{i}", content=f"harbor alpha item {i}",
                    confidence=0.9 - i * 0.05, provenance={"idx": i},
                )

        def promote_tail(limited, residual, limit, relevance):
            # Prefix residual[:limit] is already full Node; promoting beyond prefix must also hydrate.
            assert isinstance(residual[0].node, Node)
            chosen = [residual[-1], *limited[:-1]]
            rest = [limited[-1], *residual[:-1]]
            return chosen, rest

        svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        results = svc.memory_recall(
            "harbor alpha item", scope=SCOPE, depth=0, max_results=2,
            log_access=False, log_event=False, repair_pending=False,
            select_results=promote_tail,
        )
        assert results[0].node.id == "item-7"
        assert isinstance(results[0].node, Node)
        assert results[0].node.provenance["idx"] == 7


def test_list_recall_connections_fast_path_parity_mutation_safety_and_r4b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    with MemoryStore(tmp_path / "conns.sqlite3") as store:
        with store.transaction():
            a = _seed_node(
                store, "a", content="alpha",
                context={"repo": "lm", "files": ["src/a.py", "src/b.py"]},
            )
            b = _seed_node(
                store, "b", content="beta",
                context={"repo": "lm", "files": ["src/a.py", "src/b.py"]},
            )
            c = _seed_node(
                store, "c", content="gamma",
                context={"repo": "lm", "files": ["src/c.py"]},
            )
            d = _seed_node(store, "d", content="delta", scope="project:other")
            store.create_connection(a.id, b.id, "related", weight=0.9, metadata={"rule": "R4b", "files": ["a.py", "b.py"]})
            store.create_connection(a.id, c.id, "related", weight=0.7, metadata={"basis": "cluster", "co_access": 3})
            store.create_connection(b.id, c.id, "related", weight=0.7, metadata={"basis": "cluster", "co_access": 3})
            store.create_connection(a.id, a.id, "requires", weight=0.5, metadata={})
            store.create_connection(c.id, a.id, "caused", weight=0.6, metadata={"basis": "explicit"})
            store.create_connection(a.id, d.id, "related", weight=1.0, metadata={})
            # Empty-string metadata edge
            store.connection.execute(
                "UPDATE connections SET metadata = '' WHERE source_id = 'a' AND target_id = 'a'",
            )

        plan = resolve_scope(scope=SCOPE)
        for source_only in (False, True):
            for limit in (0, 1, 2, 10):
                fast = store.list_recall_connections([a.id, b.id, c.id], limit=limit, source_only=source_only, plan=plan)
                # Compare against sqlite3.Row + _connection_from_row fallback
                orig = storage._connection_from_row
                with monkeypatch.context() as patch:
                    patch.setattr(storage, "_connection_from_row", lambda row: orig(row))
                    slow = store.list_recall_connections(
                        [a.id, b.id, c.id], limit=limit, source_only=source_only, plan=plan,
                    )
                assert fast == slow

        # Verify flat metadata cache returns independent dicts (mutation isolation)
        edges_a = store.list_recall_connections([a.id, b.id, c.id], limit=10, plan=plan)
        cluster_edges = [e for e in edges_a[c.id] if e.metadata.get("basis") == "cluster"]
        assert len(cluster_edges) == 2
        cluster_edges[0].metadata["mutated"] = True
        assert "mutated" not in cluster_edges[1].metadata

        # Malformed metadata JSON still raises JSONDecodeError
        with store.transaction():
            store.connection.execute(
                "UPDATE connections SET metadata = '{bad' WHERE source_id = 'a' AND target_id = 'a'",
            )
        with pytest.raises(json.JSONDecodeError):
            store.list_recall_connections([a.id], limit=10, plan=plan)


def test_source_only_graph_reuse_matches_uncached_sql_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    with MemoryStore(tmp_path / "source-reuse.sqlite3", chunk_embedder=_StaticEncoder().embed_batch) as store:
        with store.transaction():
            for name, content, files in (
                ("root", "harbor alpha root", ["src/a.py"]),
                ("cluster-mid", "cluster middle", ["src/b.py"]),
                ("coacc-mid", "coaccess middle", ["src/c.py"]),
                ("r4b-mid", "shared file middle", ["src/a.py"]),
                ("leaf", "final leaf", ["src/d.py"]),
            ):
                _seed_node(
                    store, name, content=content,
                    context={"repo": "lm", "files": files},
                )
            store.create_connection("root", "cluster-mid", "related", weight=0.8, metadata={"basis": "cluster", "co_access": 2})
            store.create_connection("root", "coacc-mid", "related", weight=0.9, metadata={"basis": "co_access"})
            store.create_connection("root", "r4b-mid", "related", weight=0.75, metadata={"rule": "R4b", "files": ["a.py"]})
            store.create_connection("cluster-mid", "leaf", "requires", weight=0.7)
            store.create_connection("coacc-mid", "leaf", "requires", weight=0.9)
            store.create_connection("r4b-mid", "leaf", "requires", weight=0.6)

        calls: list[tuple[frozenset[str], bool]] = []
        orig_list = store.list_recall_connections

        def spy(ids, *, limit, source_only=False, plan=None):
            id_set = frozenset(ids)
            calls.append((id_set, source_only))
            return orig_list(id_set, limit=limit, source_only=source_only, plan=plan)

        monkeypatch.setattr(store, "list_recall_connections", spy)
        svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        actual = svc.memory_recall(
            "harbor alpha root", scope=SCOPE, depth=2, max_results=10,
            log_access=False, log_event=False, repair_pending=False,
        )
        # Re-run forcing cacheable_read=False so every pass queries SQLite directly
        monkeypatch.setattr(MemoryStore, "cacheable_read", property(lambda _self: False))
        oracle_svc = MemoryRecallService(store, embedder=_StaticEncoder(), anchor_seeding=False)
        expected = oracle_svc.memory_recall(
            "harbor alpha root", scope=SCOPE, depth=2, max_results=10,
            log_access=False, log_event=False, repair_pending=False,
        )
        assert actual == expected
        assert [r.source_graph_score for r in actual] == [r.source_graph_score for r in expected]


def test_wal_journal_size_limit_configured_and_bounds_empty_wal(tmp_path: Path):
    db_path = tmp_path / "wal-limit.sqlite3"
    with MemoryStore(db_path) as store:
        mode = store.connection.execute("PRAGMA journal_mode").fetchone()[0]
        sync = store.connection.execute("PRAGMA synchronous").fetchone()[0]
        limit = store.connection.execute("PRAGMA journal_size_limit").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(sync) == 1  # NORMAL
        assert int(limit) == WAL_JOURNAL_SIZE_LIMIT_BYTES

        # Write enough data to grow the WAL, then verify checkpoint respects the limit.
        with store.transaction():
            for i in range(60):
                store.create_node(
                    node_id=f"big-{i:03d}",
                    level="trace",
                    content=f"payload-{i}-" + ("x" * 4096),
                    context={"scope": SCOPE},
                )
        wal_path = Path(f"{db_path}-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0
        # Set a tight limit on this connection and checkpoint to verify SQLite honors journal_size_limit.
        store.connection.execute("PRAGMA journal_size_limit = 65536")
        store.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        assert wal_path.stat().st_size <= 65536
