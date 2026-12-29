"""Hot-path SQL batching and snapshot-local reuse for recall and recall_map."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path
import shutil
import sqlite3

import pytest
from fastmcp import Client

import living_memory.retrieval as retrieval
import living_memory.storage as storage
from living_memory.embeddings import EncodedVector
from living_memory.retrieval import MemoryRecallService, _Candidate
from living_memory.scope import resolve_scope
from living_memory.server import create_mcp_server
from living_memory.storage import (
    MemoryStore,
    _scope_family,
    _weights_from_row,
)


class _DeterministicEmbedder:
    """Pure deterministic encoder without external model dependencies."""

    encoder_id = "test-sql-batch-v1"

    def embed(self, text: str) -> EncodedVector:
        lowered = text.lower()
        if "zeta" in lowered:
            vec = [1.0, 0.0, 0.0, 0.0]
        else:
            vec = [0.0, 1.0, 0.0, 0.0]
        return EncodedVector(vec, self.encoder_id)

    def embed_batch(self, texts: list[str]) -> list[EncodedVector]:
        return [self.embed(text) for text in texts]


def _count_sql(store: MemoryStore) -> Counter[str]:
    counts: Counter[str] = Counter()

    def trace(sql: str) -> None:
        normalized = " ".join(sql.split())
        if (
            "FROM connections WHERE (source_id IN" in normalized
            or (
                normalized.startswith("WITH requested")
                and "FROM connections INDEXED BY idx_connections_source_type" in normalized
            )
        ):
            counts["connections"] += 1
        if "FROM retrieval_weights" in normalized and normalized.startswith("SELECT "):
            counts["weights"] += 1
        if "FROM nodes_fts_vocab" in normalized and normalized.startswith("SELECT "):
            counts["vocab"] += 1

    store.connection.set_trace_callback(trace)
    return counts


def test_collect_graph_reuses_clean_adjacencies_when_source_roots_differ(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "graph_reuse.sqlite3") as store:
        embedder = _DeterministicEmbedder()
        with store.transaction():
            for name, content, task in (
                ("c1", "zeta calibration protocol", None),
                ("c2", "zeta calibration checklist", "extra_task_token"),
                ("task_only", "unrelated body text", "zeta extra_task_token"),
                ("mid", "intermediate dependency step", None),
                ("leaf", "terminal target note", None),
            ):
                store.create_node(
                    level="trace",
                    node_id=name,
                    content=content,
                    context={"scope": "project:a", **({"task": task} if task else {})},
                    embedding=embedder.embed(content),
                )
            store.create_connection("c1", "mid", "requires", weight=0.9)
            store.create_connection("c2", "mid", "related", weight=0.8)
            store.create_connection("task_only", "leaf", "requires", weight=1.0)
            store.create_connection("mid", "leaf", "requires", weight=0.85)

        service = MemoryRecallService(store, embedder=embedder)
        counts = _count_sql(store)
        results = service.memory_recall(
            "zeta extra_task_token",
            scope="project:a",
            depth=2,
            max_results=10,
            log_access=False,
            log_event=False,
        )
        store.connection.set_trace_callback(None)

        # Ordinary walk reads depth 0 ({c1, c2, task_only}) and depth 1 ({mid, leaf}).
        # Source walk has source_roots != roots (task_only excluded, c2 lexical != bm25),
        # and reuses both depth frontiers from the same valid snapshot with 0 extra SQL reads.
        assert counts["connections"] == 2

        by_id = {r.node.id: r for r in service.last_query_relevance.ranked}
        assert by_id["leaf"].graph_score > 0.0
        assert by_id["leaf"].source_graph_score > 0.0
        # task_only -> leaf is 1 hop (discovery), whereas source path is 2 hops via c1 -> mid -> leaf.
        assert by_id["leaf"].graph_score != pytest.approx(by_id["leaf"].source_graph_score)
        assert [r.node.id for r in results]


def test_collect_graph_reuses_clean_adjacencies_on_low_score_root(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "low_root.sqlite3") as store:
        embedder = _DeterministicEmbedder()
        for name in ("weak_root", "neighbor"):
            store.create_node(
                level="trace",
                node_id=name,
                content=name,
                context={"scope": "project:a"},
            )
        store.create_connection("weak_root", "neighbor", "requires", weight=0.8)

        service = MemoryRecallService(store, embedder=embedder)
        plan = resolve_scope(scope="project:a")
        candidates = {
            "weak_root": _Candidate(
                node=store.get_node("weak_root"),
                bm25_score=0.02,
                lexical_score=0.02,
            ),
        }
        counts = _count_sql(store)
        service._collect_graph(plan, candidates, max_depth=1, causal_mode=False)
        store.connection.set_trace_callback(None)

        # score < 0.05 triggers source_pass because ordinary walk floors seed at 0.05
        # while source_pass keeps 0.02; clean adjacency is reused without a second SQL query.
        assert counts["connections"] == 1
        assert candidates["neighbor"].graph_score == pytest.approx(0.05 * 0.8 * 0.85)
        assert candidates["neighbor"].source_graph_score == pytest.approx(0.02 * 0.8 * 0.85)


def test_collect_graph_preserves_frontier_ties_cap_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "ties.sqlite3") as store:
        embedder = _DeterministicEmbedder()
        for name in ("a_task_drop", "c_hub", "d_out_neighbor"):
            store.create_node(level="trace", node_id=name, content=name, context={"scope": "project:a"})
        # Equal weight and created_at: incoming edge a_task_drop->c_hub vs outgoing c_hub->d_out_neighbor.
        store.create_connection("c_hub", "d_out_neighbor", "related", weight=1.0)
        edge_in = store.create_connection("a_task_drop", "c_hub", "related", weight=1.0)
        with store.transaction():
            store.connection.execute("UPDATE connections SET created_at = '2026-01-01T00:00:00Z'")

        monkeypatch.setattr(retrieval, "MAX_NEIGHBORS_PER_NODE", 1)
        service = MemoryRecallService(store, embedder=embedder)
        plan = resolve_scope(scope="project:a")
        candidates = {
            "a_task_drop": _Candidate(node=store.get_node("a_task_drop"), bm25_score=0.9, lexical_score=0.0),
            "c_hub": _Candidate(node=store.get_node("c_hub"), bm25_score=0.8, lexical_score=0.8),
            "d_out_neighbor": _Candidate(node=store.get_node("d_out_neighbor"), bm25_score=0.0, lexical_score=0.0),
        }
        counts = _count_sql(store)
        service._collect_graph(plan, candidates, max_depth=1, causal_mode=False)
        store.connection.set_trace_callback(None)

        # In discovery {a_task_drop, c_hub} with limit=1, a_task_drop->c_hub fills c_hub's single slot.
        # In source_pass {c_hub} alone with limit=1, c_hub->d_out_neighbor wins c_hub's slot!
        assert counts["connections"] == 2
        assert candidates["d_out_neighbor"].graph_score == 0.0
        assert candidates["d_out_neighbor"].source_graph_score == pytest.approx(0.8 * 0.65)

        # Uncommitted outer transaction reads must never be retained across rollback.
        monkeypatch.setattr(retrieval, "MAX_NEIGHBORS_PER_NODE", 200)
        store.connection.execute("BEGIN")
        store.update_connection(edge_in.id, weight=0.1)
        assert not store.cacheable_read
        original_walk = service._walk_graph
        walk_calls = 0

        def rollback_before_source_walk(*args, **kwargs):
            nonlocal walk_calls
            walk_calls += 1
            if kwargs.get("source_pass"):
                store.connection.rollback()
            return original_walk(*args, **kwargs)

        monkeypatch.setattr(service, "_walk_graph", rollback_before_source_walk)
        rollback_candidates = {
            "a_task_drop": _Candidate(node=store.get_node("a_task_drop"), bm25_score=0.9, lexical_score=0.9),
            "c_hub": _Candidate(node=store.get_node("c_hub"), bm25_score=0.02, lexical_score=0.02),
        }
        counts = _count_sql(store)
        service._collect_graph(plan, rollback_candidates, max_depth=1, causal_mode=False)
        store.connection.set_trace_callback(None)
        assert walk_calls == 2
        assert counts["connections"] == 2
        assert rollback_candidates["c_hub"].graph_score == pytest.approx(0.9 * 0.1 * 0.65)
        assert rollback_candidates["c_hub"].source_graph_score == pytest.approx(0.9 * 1.0 * 0.65)


def test_collect_graph_recomputes_when_tied_incoming_source_leaves_frontier(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "tied_incoming.sqlite3") as store:
        embedder = _DeterministicEmbedder()
        for name in ("a_task_drop", "c_hub", "d_out", "shared"):
            store.create_node(level="trace", node_id=name, content=name, context={"scope": "project:a"})
        store.create_connection("c_hub", "d_out", "requires", weight=1.0)
        store.create_connection("a_task_drop", "c_hub", "requires", weight=1.0)
        store.create_connection("d_out", "shared", "requires", weight=1.0)
        with store.transaction():
            store.connection.execute("UPDATE connections SET created_at = '2026-01-01T00:00:00Z'")

        service = MemoryRecallService(store, embedder=embedder)
        plan = resolve_scope(scope="project:a")
        candidates = {
            "a_task_drop": _Candidate(node=store.get_node("a_task_drop"), bm25_score=0.9, lexical_score=0.0),
            "c_hub": _Candidate(node=store.get_node("c_hub"), bm25_score=0.8, lexical_score=0.8),
            "shared": _Candidate(node=store.get_node("shared")),
        }
        counts = _count_sql(store)
        service._collect_graph(plan, candidates, max_depth=2, causal_mode=False)
        store.connection.set_trace_callback(None)

        # c_hub has an incoming tie from a_task_drop, which is in discovery roots
        # {a_task_drop, c_hub} but absent from source_roots {c_hub}, so level 0 of
        # source_pass re-queries SQLite while level 1 ({d_out}) reuses d_out's clean adjacency.
        assert counts["connections"] == 3
        assert candidates["shared"].source_graph_score == pytest.approx(0.8 * 0.85 * 0.85 * 0.72)


def test_rank_candidates_batches_scope_family_and_default_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LM_RECALL_SCHEMA_TRIGGER", raising=False)
    with MemoryStore(tmp_path / "weights.sqlite3") as store:
        store.set_retrieval_weights("project:custom", bm25=0.8, vector=0.1, graph=0.1)
        store.set_retrieval_weights("project", bm25=0.2, vector=0.6, graph=0.2)
        store.set_retrieval_weights("default", bm25=0.5, vector=0.25, graph=0.25)
        with store.transaction():
            store.connection.execute("DELETE FROM retrieval_weights WHERE scope = 'session'")

        scopes = [
            "project:a",
            "project:b",
            "project:c",
            "project:d",
            "project:custom",
            "session:s1",
            "session:s2",
            "global",
        ]
        candidates = {}
        for idx, scope in enumerate(scopes):
            node = store.create_node(
                level="trace",
                node_id=f"n-{idx}",
                content=f"candidate {idx}",
                context={"scope": scope},
            )
            candidates[node.id] = _Candidate(
                node=node,
                bm25_score=0.4 + idx * 0.02,
                vector_score=0.5,
                graph_score=0.2,
            )

        broad_plan = resolve_scope()
        assert not broad_plan.restricted
        service = MemoryRecallService(store, embedder=_DeterministicEmbedder())

        counts = _count_sql(store)
        ranked = service.rank_candidates(candidates, broad_plan, supersedes=({}, set()))
        store.connection.set_trace_callback(None)
        assert counts["weights"] == 1

        # Compare against a duck-typed per-scope oracle calling get_retrieval_weights individually.
        oracle_weights = {scope: store.get_retrieval_weights(scope) for scope in scopes}
        assert oracle_weights["project:a"].scope == "project"
        assert oracle_weights["project:b"].scope == "project"
        assert oracle_weights["project:custom"].scope == "project:custom"
        assert oracle_weights["session:s1"].scope == "default"
        assert oracle_weights["global"].scope == "global"

        monkeypatch.setattr(store, "get_retrieval_weights", lambda scope: oracle_weights[scope])
        expected = service.rank_candidates(candidates, broad_plan, supersedes=({}, set()))
        assert [asdict(r) for r in ranked] == [asdict(r) for r in expected]
        monkeypatch.undo()

        # Respect SQLITE_LIMIT_VARIABLE_NUMBER when candidate + family + default keys exceed it.
        old_limit = store.connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
        try:
            store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 4)
            counts = _count_sql(store)
            chunked_ranked = service.rank_candidates(candidates, broad_plan, supersedes=({}, set()))
            store.connection.set_trace_callback(None)
            # 8 scopes + 'project' + 'session' + 'default' = 11 unique keys -> ceil(11 / 4) = 3 queries.
            assert counts["weights"] == 3
            assert [asdict(r) for r in chunked_ranked] == [asdict(r) for r in expected]
        finally:
            store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, old_limit)

        # Missing 'default' raises LookupError when an unresolved scope needs it.
        with store.transaction():
            store.connection.execute("DELETE FROM retrieval_weights WHERE scope = 'default'")
        with pytest.raises(LookupError, match="default retrieval weights are missing"):
            service.rank_candidates(candidates, broad_plan, supersedes=({}, set()))


def test_term_document_frequencies_batches_vocab_queries_with_limit_safety(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "vocab.sqlite3") as store:
        plan_rows = store.connection.execute(
            "EXPLAIN QUERY PLAN SELECT term, doc FROM nodes_fts_vocab WHERE col = 'content' AND term IN (?, ?, ?)",
            ("alpha", "beta", "gamma"),
        ).fetchall()
        assert any("VIRTUAL TABLE INDEX 1" in str(row["detail"]) for row in plan_rows)

        distinct_words = [f"tok{i:03d}" for i in range(45)]
        with store.transaction():
            store.create_node(
                level="trace",
                content=" ".join(distinct_words[:30]) + " Café память",
                context={"task": "taskexclusive"},
            )
            store.create_node(
                level="trace",
                content=" ".join(distinct_words[15:]) + " cafe ПАМЯТЬ",
                context={"task": "other"},
            )

        query_terms = [
            *distinct_words,
            "Café",
            "CAFE",
            "cafe",
            "ПАМЯТЬ",
            "память",
            "taskexclusive",
            "absent_single",
            "absenttoken",
            "two words",
            "",
            "---",
        ]
        counts = _count_sql(store)
        batched = store.term_document_frequencies(query_terms)
        store.connection.set_trace_callback(None)
        assert counts["vocab"] == 1

        # Verify every entry against individual single-term calls.
        for term in query_terms:
            assert batched[term] == store.term_document_frequencies([term])[term]
        assert batched["Café"] == batched["CAFE"] == batched["cafe"] == 2
        assert batched["ПАМЯТЬ"] == batched["память"] == 2
        assert batched["taskexclusive"] == 0
        assert batched["absent_single"] == 0
        assert batched["absenttoken"] == 0
        assert batched["two words"] == 0
        assert batched[""] == 0

        # Verify safe splitting across SQLITE_LIMIT_VARIABLE_NUMBER.
        old_limit = store.connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
        try:
            store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 7)
            counts = _count_sql(store)
            chunked = store.term_document_frequencies(query_terms)
            store.connection.set_trace_callback(None)
            # 45 tokNNN + cafe + память + taskexclusive + absenttoken = 49 distinct single tokens.
            assert counts["vocab"] == ceil(49 / 7)
            assert chunked == batched
        finally:
            store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, old_limit)


def test_mcp_memory_recall_reduces_all_three_sql_hotspots_preserving_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")

    now = "2026-01-01T00:00:00Z"
    monkeypatch.setattr(storage, "_utc_now", lambda: now)
    seed_db = tmp_path / "seed.sqlite3"
    with MemoryStore(seed_db) as seed_store:
        server_init = create_mcp_server(seed_db)
        try:
            st = server_init.memory_store
            with st.transaction():
                topics = (
                    ("telemetry", "orbital sensor drift calibration matrix"),
                    ("consensus", "quorum lease election fencing epoch"),
                    ("pipeline", "wal checkpoint snapshot compaction batch"),
                )
                for s_idx, scope in enumerate(("project:alpha", "project:beta", "project:gamma")):
                    ids: list[str] = []
                    for i in range(20):
                        topic_key, topic_words = topics[i % len(topics)]
                        nid = f"{scope.split(':')[1]}-{i:02d}"
                        has_query = i < 3
                        content = (
                            f"{'zygomorph ' if has_query else ''}{topic_key} {topic_words} "
                            f"variant{i} scope{s_idx} token{s_idx}_{i}"
                        )
                        task = "zygomorph_task" if i == 3 else f"flow-{topic_key}"
                        st.create_node(
                            level="trace",
                            node_id=nid,
                            content=content,
                            context={"scope": scope, "task": task},
                        )
                        ids.append(nid)
                    st.create_connection(ids[0], ids[4], "requires", weight=0.9)
                    st.create_connection(ids[1], ids[5], "caused", weight=0.85)
        finally:
            server_init.auto_consolidation.close()
            server_init.memory_store.close()

    def copy_seed(dest: Path) -> Path:
        src_conn = sqlite3.connect(seed_db)
        dst_conn = sqlite3.connect(dest)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        return dest

    async def run_arm(db_path: Path, *, unbatched_oracle: bool) -> dict:
        nonlocal now
        server = create_mcp_server(db_path)
        store = server.memory_store
        try:
            if unbatched_oracle:
                def legacy_weights(scope: str):
                    for cand in (scope, _scope_family(scope), "default"):
                        row = store.connection.execute(
                            "SELECT * FROM retrieval_weights WHERE scope = ?", (cand,)
                        ).fetchone()
                        if row is not None:
                            return _weights_from_row(row)
                    raise LookupError("default retrieval weights are missing")

                def legacy_vocab(terms):
                    result = {str(t): 0 for t in terms}
                    if not result:
                        return result
                    folded = store._fold_fts_terms(list(result))
                    seen: dict[str, int] = {}
                    for term, tok in folded.items():
                        if tok is None:
                            continue
                        if tok not in seen:
                            row = store.connection.execute(
                                "SELECT doc FROM nodes_fts_vocab WHERE term = ? AND col = 'content'",
                                (tok,),
                            ).fetchone()
                            seen[tok] = int(row["doc"]) if row is not None else 0
                        result[term] = seen[tok]
                    return result

                store.get_retrieval_weights = legacy_weights  # type: ignore[method-assign]
                store.term_document_frequencies = legacy_vocab  # type: ignore[method-assign]

            counts = _count_sql(store)
            responses = {}
            async with Client(server) as client:
                for second, view in enumerate(("knowledge", "full"), start=1):
                    now = f"2026-01-01T00:00:0{second}Z"
                    resp = await client.call_tool(
                        "memory_recall",
                        {
                            "query": "zygomorph zygomorph_task",
                            "max_results": 5,
                            "view": view,
                            "ambient_context": {"session_id": "paired-session", "task": "paired-task"},
                        },
                    )
                    payload = json.loads(json.dumps(dict(resp.data)))
                    assert payload.pop("recall_event_id")
                    if view == "full":
                        for item in payload["results"]:
                            item["node"].pop("last_accessed", None)
                            item["node"].pop("updated_at", None)
                    responses[view] = payload
            store.connection.set_trace_callback(None)

            events = [
                {
                    "scope": row["scope"],
                    "requested_scope": row["requested_scope"],
                    "resolved_scopes": row["resolved_scopes"],
                    "query": row["query"],
                    "results": json.loads(row["results"]),
                    "recall_map": json.loads(row["recall_map"]) if row["recall_map"] else None,
                }
                for row in store.connection.execute(
                    "SELECT scope, requested_scope, resolved_scopes, query, results, recall_map FROM recall_events ORDER BY rowid"
                )
            ]
            return {
                "responses": responses,
                "counts": counts,
                "events": events,
            }
        finally:
            server.auto_consolidation.close()
            store.close()

    oracle = asyncio.run(run_arm(copy_seed(tmp_path / "oracle.sqlite3"), unbatched_oracle=True))
    batched = asyncio.run(run_arm(copy_seed(tmp_path / "batched.sqlite3"), unbatched_oracle=False))

    assert batched["responses"] == oracle["responses"]
    assert batched["events"] == oracle["events"]

    # 2 recall calls ("knowledge" + "full"):
    # - connections: 1 SQL query per call (2 total), reusing discovery adjacencies in source_pass
    # - weights: 1 SQL query per call (2 total) vs 12 fallback SELECTs in unbatched oracle (3 project scopes * 2 * 2 calls)
    # - vocab: batched SELECTs vs dozens of per-token SELECTs in unbatched oracle
    assert batched["counts"]["connections"] <= 2
    assert batched["counts"]["weights"] == 2 < oracle["counts"]["weights"]
    assert batched["counts"]["vocab"] <= 6
    assert oracle["counts"]["vocab"] >= 20
    assert batched["counts"]["vocab"] * 3 <= oracle["counts"]["vocab"]


def test_mcp_lookup_and_recall_preserve_payload_across_id_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setattr(storage, "_utc_now", lambda: "2026-01-03T00:00:00Z")
    ids = [f"sample-{i:02}" for i in range(16)]
    recall = dict(query="Zeta", scope="project:focus", depth=0, max_results=len(ids))

    async def run(limit):
        server = create_mcp_server(tmp_path / f"reads-{limit}.sqlite3")
        store = server.memory_store
        db = store.connection
        try:
            with store.transaction():
                for index, key in enumerate(reversed(ids)):
                    store.create_node(
                        node_id=key, level="trace", content=f"Zeta calibration reading {index}",
                        context={"scope": "project:focus", "tag": index}, timestamp="2026-01-01T00:00:00Z",
                    )
            responses = []
            async with Client(server) as client:
                if limit:
                    db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)
                for name, args, expected in [
                    ("memory_lookup", dict(node_ids=[*reversed(ids), "absent", ids[0]], context_key="tag"), 2),
                    ("memory_lookup", dict(node_ids=ids, view="full"), 1),
                    ("memory_recall", recall, 4),
                    ("memory_recall", dict(recall, view="full"), 4),
                ]:
                    statements = []
                    db.set_trace_callback(statements.append)
                    result = dict((await client.call_tool(name, args)).data)
                    db.set_trace_callback(None)
                    if name == "memory_recall":
                        assert result.pop("recall_event_id")
                    assert result["count"] == len(ids)
                    responses.append(result)
                    reads = sum("FROM nodes WHERE id IN (" in q for q in statements)
                    assert reads == (expected if limit else (2 if name == "memory_recall" else 1))
            return responses
        finally:
            server.auto_consolidation.close()
            store.close()

    assert asyncio.run(run(None)) == asyncio.run(run(16))
