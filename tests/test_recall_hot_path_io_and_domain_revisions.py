"""Regression tests for narrow domain-revision read caches, zero-spill hub/chunk plans,
single-scope FTS active-meta reuse, and covering query-anchor indexes.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from living_memory import hubs, storage
from living_memory.chunking import TextChunk
from living_memory.embeddings import EncodedVector
from living_memory.feedback import apply_explicit_marks
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.scope import resolve_scope
from living_memory.storage import (
    CHUNK_EMBEDDING_TABLE,
    QUERY_ANCHOR_TABLE,
    MemoryStore,
    install_derived_only_authorizer,
)


def _seed_store(store: MemoryStore) -> dict[str, str]:
    ids: dict[str, str] = {}
    with store.transaction():
        for scope in ("project:hot", "project:other", "global"):
            for i in range(6):
                node = store.create_node(
                    level="schema" if i == 0 else ("concept" if i == 1 else "trace"),
                    content=(
                        f"alpha harbor signal repeated {scope}"
                        if i in (2, 3)
                        else f"alpha harbor signal {scope} item {i}"
                    ),
                    context={
                        "scope": scope,
                        "agent": "agent-a",
                        **({"trigger": f"harbor trigger {scope}"} if i == 0 else {}),
                    },
                    stats={
                        "confidence": 0.45 + (i % 3) * 0.1,
                        "usefulness_score": 0.1 * i,
                    },
                    provenance=(
                        {"strategy": "procedural", "procedure_key": f"proc-{scope}"}
                        if i == 0
                        else {}
                    ),
                )
                store.replace_node_chunks(
                    node.id,
                    [
                        (
                            TextChunk(f"chunk {c}", c, 0, 5, 0, 5),
                            EncodedVector([1.0, float(c + 1), 0.0], encoder_id="test:enc:3"),
                        )
                        for c in range(3)
                    ],
                )
                ids[f"{scope}:{i}"] = node.id
        store.create_connection(ids["project:hot:2"], ids["project:hot:3"], "related", weight=0.9)
        store.create_connection(ids["project:hot:4"], ids["project:hot:5"], "supersedes", weight=1.0)
    return ids


def test_domain_revisions_survive_feedback_trace_and_maintenance_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", "credit")
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")

    db_path = tmp_path / "domain_revs.sqlite3"
    with MemoryStore(db_path) as store, MemoryStore(db_path) as other:
        ids = _seed_store(store)
        plan = resolve_scope(scope="project:hot", store=store)

        # Warm all 5 read caches.
        meta0 = store._get_active_node_meta()
        sup0 = store._get_supersedes_index()
        graph0 = store._get_graph_edge_cache()
        trigs0 = store._get_schema_triggers_cache()
        dedup0 = store._get_schema_dedup_cache()
        assert all(c is not None for c in (meta0, sup0, graph0, trigs0, dedup0))
        assert store._active_node_meta_state is not None and store._active_node_meta_state[0] == "rev"

        # Prime graph LRU and record a recall event for explicit feedback marks.
        # Note: i=2 is auto-retired as exact duplicate of i=3 in _seed_store; use live i=3 and i=4.
        live_a = ids["project:hot:3"]
        live_b = ids["project:hot:4"]
        _ = store._list_recall_graph_edges([live_a], limit=10, plan=plan)
        ev = store.record_recall_event(
            query="alpha harbor signal",
            scope="project:hot",
            requested_scope="project:hot",
            ambient_context={"transport_session_id": "ts-1"},
            results=[
                {"node_id": live_a, "bm25_score": 0.9, "vector_score": 0.8, "graph_score": 0.0},
                {"node_id": live_b, "bm25_score": 0.7, "vector_score": 0.6, "graph_score": 0.0},
            ],
        )
        store.attach_recall_map(ev.id, {"clusters": [], "pool": 0, "covered": 0, "more": 0})
        store.record_recall_delivery(ev.id, {live_a: {"kind": "full"}})
        store.record_access(live_a)
        store.record_lookup_event([live_a], transport_session_id="ts-1")
        store.term_document_frequencies(["alpha", "harbor"])

        # Mandatory explicit marks (used + irrelevant) touch recall_feedback_marks,
        # recall_explicit_credit, nodes.usefulness_score (inside store.transaction()),
        # retrieval_weights, query_anchors, query_anchor_edges, query_irrelevance.
        outcome = apply_explicit_marks(
            store,
            used=[live_a],
            irrelevant=[live_b],
            via_tool="memory_recall",
            source_id="src-recall-1",
            transport_session_id="ts-1",
        )
        assert any(m.accepted and m.mark == "used" for m in outcome.marks)
        assert any(m.accepted and m.mark == "irrelevant" for m in outcome.marks)

        # ALL 5 caches must survive without rebuilding!
        assert store._get_active_node_meta() is meta0
        assert store._get_supersedes_index() is sup0
        assert store._get_graph_edge_cache() is graph0
        assert store._get_schema_triggers_cache() is trigs0
        assert store._get_schema_dedup_cache() is dedup0
        # And _active_node_meta reflects the updated usefulness_score from explicit credit.
        updated_node = store.get_node(live_a)
        assert updated_node is not None
        assert meta0 is not None
        assert meta0.by_rowid[meta0.rowid_by_id[updated_node.id]][3] == pytest.approx(
            updated_node.usefulness_score
        )

        # Rolled-back transaction with update_usefulness leaves cache untouched.
        stats_before = store.get_node_feedback_stats(live_b)
        assert stats_before is not None
        prev_usef = meta0.by_rowid[meta0.rowid_by_id[live_b]][3]
        with pytest.raises(RuntimeError, match="abort"):
            with store.transaction():
                store.update_usefulness(stats_before, 0.99)
                raise RuntimeError("abort")
        assert store._get_active_node_meta() is meta0
        assert meta0.by_rowid[meta0.rowid_by_id[live_b]][3] == pytest.approx(prev_usef)

        # Trace insert keeps schema/connection caches warm AND updates _active_node_meta in place.
        new_trace = store.append_trace("new harbor trace note", {"scope": "project:hot", "agent": "agent-a"})
        assert store._get_active_node_meta() is meta0
        assert new_trace.id in meta0.scope_by_id
        assert store._get_supersedes_index() is sup0
        assert store._get_schema_triggers_cache() is trigs0
        assert store._get_schema_dedup_cache() is dedup0

        # Connection insert invalidates connection-domain caches ONLY, NOT node/schema caches.
        store.create_connection(live_a, new_trace.id, "requires", weight=0.8)
        assert store._get_active_node_meta() is meta0
        assert store._get_schema_triggers_cache() is trigs0
        assert store._get_schema_dedup_cache() is dedup0
        sup1 = store._get_supersedes_index()
        graph1 = store._get_graph_edge_cache()
        assert sup1 is not sup0
        assert graph1 is not graph0

        # Concept/schema mutation invalidates schema caches (and active_node_meta on insert),
        # NOT supersedes index.
        store.create_node(
            level="concept",
            content="new concept harbor",
            context={"scope": "project:hot", "trigger": "new trigger"},
        )
        assert store._get_supersedes_index() is sup1
        assert store._get_schema_triggers_cache() is not trigs0
        assert store._get_schema_dedup_cache() is not dedup0

        # Uncommitted caller transaction strictly disables read caching.
        store.connection.execute("BEGIN")
        store.connection.execute("UPDATE nodes SET decayed = 1 WHERE id = ?", (live_a,))
        assert store._get_active_node_meta() is None
        assert store._get_supersedes_index() is None
        assert store._get_schema_dedup_cache() is None
        store.connection.rollback()
        assert store._get_active_node_meta() is meta0

        # Cross-connection write bumps domain revision in metadata and invalidates on next read.
        other.soft_delete_node(live_b, "retired")
        meta1 = store._get_active_node_meta()
        assert meta1 is not None and meta1 is not meta0
        assert live_b not in meta1.scope_by_id


def test_unmigrated_readonly_snapshot_fallback_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
    db_path = tmp_path / "unmigrated.sqlite3"
    with MemoryStore(db_path) as store:
        ids = _seed_store(store)
        for i in range(4):
            ev = store.record_recall_event(
                query=f"hub query {i}", scope="project:hot", requested_scope="project:hot",
            )
            store.insert_query_anchor(
                scope="project:hot",
                fingerprint=storage.recall_fingerprint(f"hub query {i}", "project:hot"),
                query=f"hub query {i}",
                embedding=EncodedVector([1.0, 0.0, float(i)], encoder_id="test:enc:3"),
            )
            store.record_feedback_marks([
                {
                    "recall_event_id": ev.id,
                    "node_id": ids["project:hot:2"],
                    "mark": "irrelevant",
                    "accepted": True,
                    "via_tool": "memory_recall",
                    "marked_at": f"2026-09-0{i + 1}T00:00:00Z",
                },
                {
                    "recall_event_id": ev.id,
                    "node_id": ids["project:hot:3"],
                    "mark": "irrelevant",
                    "accepted": True,
                    "via_tool": "memory_recall",
                    "marked_at": f"2026-09-0{i + 1}T00:00:00Z",
                },
            ])
        store.claim_recall_credit(
            "ev-credit", ids["project:hot:3"], basis="explicit", source_id="s1",
            credited_at="2026-09-05T00:00:00Z",
        )
        expected_hubs = hubs.hub_counts(store.connection, min_queries=3)
        expected_hub_ids = hubs.hub_ids(store.connection, min_queries=3)
        expected_chunks = [
            (nid, cidx, bytes(buf))
            for nid, cidx, buf in store.iter_chunk_embedding_rows(scope="project:hot")
        ]
        expected_fts = store.search_content_ids("alpha harbor", scope="project:hot", limit=10)
        expected_triggers = store.schema_triggers(None)
        expected_triggers_hot = store.schema_triggers("project:hot")
        expected_dedup = store.get_recall_schema_dedup_metadata(ids.values())
        expected_browse = store.list_concept_browse_fields(scope="project:hot", limit=10)
        expected_concepts = [n.id for n in store.list_nodes(level="concept", limit=20)]

    # Strip new domain-revision metadata/triggers and new/upgraded indexes to simulate a pre-release snapshot.
    with closing(sqlite3.connect(db_path)) as raw, raw:
        raw.execute(
            "DELETE FROM metadata WHERE key IN ('active_node_meta_revision', 'schema_node_meta_revision', 'connections_revision')"
        )
        for sql in storage._READ_CACHE_REVISION_TRIGGERS:
            raw.execute(f"DROP TRIGGER IF EXISTS {sql.split()[2]}")
        for idx in (
            "idx_nodes_concepts_level_id",
            "idx_recall_feedback_marks_irrelevant_node_event",
            "idx_recall_feedback_marks_used_node_time",
            "idx_recall_explicit_credit_node_time",
            "idx_recall_credit_ledger_node_time",
        ):
            raw.execute(f"DROP INDEX IF EXISTS {idx}")
        raw.execute("DROP INDEX IF EXISTS idx_nodes_active_scope_source")
        raw.execute(
            "CREATE INDEX idx_nodes_active_scope_source"
            " ON nodes(scope, level, id, content_fingerprint) WHERE decayed = 0"
        )
        raw.execute("DROP INDEX IF EXISTS idx_query_anchors_scope_active")
        raw.execute("CREATE INDEX idx_query_anchors_scope_active ON query_anchors(scope) WHERE decayed = 0")
        raw.execute(
            "CREATE INDEX idx_nodes_concepts_content ON nodes(content) "
            "WHERE level IN ('concept', 'schema') AND decayed = 0"
        )
        raw.execute(
            "CREATE INDEX idx_nodes_concepts_scope_content ON nodes(scope, content) "
            "WHERE level IN ('concept', 'schema') AND decayed = 0"
        )

    with ReadOnlyAuditStore.open_path(db_path) as ro:
        assert ro.connection.total_changes == 0
        state = ro._read_cache_state()
        assert state is not None and state[0] == "legacy"
        assert ro._get_active_node_meta() is not None
        assert ro.search_content_ids("alpha harbor", scope="project:hot", limit=10) == expected_fts
        assert hubs.hub_counts(ro.connection, min_queries=3) == expected_hubs
        assert hubs.hub_ids(ro.connection, min_queries=3) == expected_hub_ids
        got_chunks = [
            (nid, cidx, bytes(buf))
            for nid, cidx, buf in ro.iter_chunk_embedding_rows(scope="project:hot")
        ]
        assert got_chunks == expected_chunks
        assert ro.schema_triggers(None) == expected_triggers
        assert ro.schema_triggers("project:hot") == expected_triggers_hot
        assert ro.get_recall_schema_dedup_metadata(ids.values()) == expected_dedup
        assert ro.list_concept_browse_fields(scope="project:hot", limit=10) == expected_browse
        assert [n.id for n in ro.list_nodes(level="concept", limit=20)] == expected_concepts
        assert ro.connection.total_changes == 0


def test_explain_query_plans_avoid_temp_btree_and_use_covering_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "eqp.sqlite3"
    with MemoryStore(db_path) as store:
        _seed_store(store)
        conn = store.connection

        def plan(sql: str, params: tuple = ()) -> list[str]:
            return [str(row[3]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()]

        # 1. hubs.py queries: zero TEMP B-TREE and covering index scans.
        for label, sql, params in [
            (
                "hubs_irrelevant_group",
                "SELECT m.node_id, m.recall_event_id, MIN(m.marked_at), COUNT(*)"
                " FROM recall_feedback_marks m"
                " WHERE m.accepted = 1 AND m.mark = 'irrelevant'"
                " GROUP BY m.node_id, m.recall_event_id",
                (),
            ),
            (
                "hubs_irrelevant_group_before",
                "SELECT m.node_id, m.recall_event_id, MIN(m.marked_at), COUNT(*)"
                " FROM recall_feedback_marks m"
                " WHERE m.accepted = 1 AND m.mark = 'irrelevant' AND m.marked_at < ?"
                " GROUP BY m.node_id, m.recall_event_id",
                ("2026-12-01T00:00:00Z",),
            ),
            (
                "hubs_anchors_covering",
                "SELECT scope, fingerprint FROM query_anchors",
                (),
            ),
            (
                "hubs_used_exists",
                "WITH cands(node_id) AS (VALUES (?),(?))"
                " SELECT c.node_id FROM cands c"
                " WHERE EXISTS (SELECT 1 FROM recall_feedback_marks m"
                "   WHERE m.node_id = c.node_id AND m.accepted = 1 AND m.mark = 'used')",
                ("a", "b"),
            ),
            (
                "hubs_explicit_credit_exists",
                "WITH first(node_id, first_at) AS (VALUES (?,?),(?,?))"
                " SELECT f.node_id FROM first f"
                " WHERE EXISTS (SELECT 1 FROM recall_explicit_credit c"
                "   WHERE c.node_id = f.node_id AND c.credited_at >= f.first_at AND 1 = 1)",
                ("a", "2026-01-01", "b", "2026-01-01"),
            ),
            (
                "hubs_ledger_credit_count",
                "WITH first(node_id, first_at) AS (VALUES (?,?),(?,?))"
                " SELECT f.node_id, (SELECT COUNT(*) FROM recall_credit_ledger c"
                "   WHERE c.node_id = f.node_id AND c.credited_at >= f.first_at"
                "     AND c.basis = 'grounded') FROM first f",
                ("a", "2026-01-01", "b", "2026-01-01"),
            ),
        ]:
            steps = plan(sql, params)
            assert not any("TEMP B-TREE" in s for s in steps), (label, steps)
            assert any("COVERING INDEX" in s for s in steps), (label, steps)

        # 2. Scoped and unscoped chunk scans: zero TEMP B-TREE.
        for label, sql, params in [
            (
                "chunk_scan_scoped_csv_known",
                f"SELECT c.node_id, c.chunk_index, c.embedding, c.id, c.encoder_id, c.content_fingerprint"
                f" FROM {CHUNK_EMBEDDING_TABLE} c JOIN nodes n ON n.id = c.node_id"
                f" WHERE n.decayed = 0 AND n.content_fingerprint != ''"
                f"   AND +c.content_fingerprint = n.content_fingerprint"
                f"   AND n.scope = ? AND c.encoder_id IS NOT NULL"
                f" ORDER BY n.id ASC",
                ("project:hot",),
            ),
            (
                "chunk_scan_scoped_level",
                f"SELECT c.node_id, c.chunk_index, c.embedding"
                f" FROM {CHUNK_EMBEDDING_TABLE} c JOIN nodes n ON n.id = c.node_id"
                f" WHERE n.decayed = 0 AND n.level = ? AND n.scope = ?"
                f" ORDER BY n.id ASC",
                ("trace", "project:hot"),
            ),
            (
                "chunk_scan_unscoped",
                f"SELECT c.node_id, c.chunk_index, c.embedding"
                f" FROM {CHUNK_EMBEDDING_TABLE} c JOIN nodes n ON n.id = c.node_id"
                f" WHERE n.decayed = 0"
                f" ORDER BY c.node_id ASC, c.chunk_index ASC",
                (),
            ),
        ]:
            steps = plan(sql, params)
            assert not any("TEMP B-TREE" in s for s in steps), (label, steps)

        # 3. _schema_dedup_cache uses partial index idx_nodes_concepts_level_id (no full SCAN nodes).
        dedup_steps = plan(
            f"{storage._SCHEMA_DEDUP_SELECT_SQL}"
            " FROM nodes WHERE level IN ('concept', 'schema')"
            r" AND (instr(provenance, 'procedural') OR instr(provenance, '\u'))"
        )
        assert any("idx_nodes_concepts_level_id" in s for s in dedup_steps), dedup_steps
        assert not any(s.startswith("SCAN nodes") for s in dedup_steps), dedup_steps

        # 4. query_anchors layout & foreign queries use covering/upgraded idx_query_anchors_scope_active.
        layout_steps = plan(
            f"SELECT id, scope, rowid FROM {QUERY_ANCHOR_TABLE}"
            " WHERE decayed = 0 AND dimensions = ? AND encoder_id IS ?",
            (3, "test:enc:3"),
        )
        assert any("COVERING INDEX idx_query_anchors_scope_active" in s for s in layout_steps), layout_steps

        foreign_steps = plan(
            f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
            " WHERE decayed = 0 AND scope IN (?) AND encoder_id IS NULL"
            " UNION ALL "
            f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
            " WHERE decayed = 0 AND scope IN (?) AND encoder_id < ?"
            " UNION ALL "
            f"SELECT id, query FROM {QUERY_ANCHOR_TABLE}"
            " WHERE decayed = 0 AND scope IN (?) AND encoder_id > ?",
            ("project:hot", "project:hot", "test:enc:3", "project:hot", "test:enc:3"),
        )
        assert any("INDEX idx_query_anchors_scope_active (scope=? AND encoder_id" in s for s in foreign_steps), foreign_steps
        assert not any("sqlite_autoindex_query_anchors_2" in s for s in foreign_steps), foreign_steps

        # 5. hubs.py incremental rowid probes seek INTEGER PRIMARY KEY (no full partial index scan).
        for label, sql in [
            ("hubs_new_irrelevant", "SELECT 1 FROM recall_feedback_marks WHERE rowid > ? AND +accepted = 1 AND +mark = 'irrelevant' LIMIT 1"),
            ("hubs_lift_used", "SELECT node_id FROM recall_feedback_marks WHERE rowid > ? AND +accepted = 1 AND +mark = 'used'"),
        ]:
            steps = plan(sql, (0,))
            assert any("USING INTEGER PRIMARY KEY (rowid>?)" in s for s in steps), (label, steps)
            assert not any("TEMP B-TREE" in s for s in steps), (label, steps)


def test_single_scope_fts_active_meta_parity_and_chunk_order_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "fts_and_chunks.sqlite3"
    with MemoryStore(db_path) as store:
        _seed_store(store)

        # Exact (node_id ASC, chunk_index ASC) order across scoped & unscoped scans.
        for kwargs in (
            {"scope": "project:hot"},
            {"scope": "project:hot", "current_source_version": True, "known_only": True, "include_identity": True, "include_encoder": True},
            {"scope": "project:hot", "level": "trace"},
            {},
        ):
            keys = [(row[0], row[1]) for row in store.iter_chunk_embedding_rows(**kwargs)]
            assert keys and keys == sorted(keys), kwargs

        # Single-scope and unscoped FTS parity: active-meta fast path vs SQL oracle.
        monkeypatch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 0)
        fast_cases = {}
        for scope in ("project:hot", "project:other", "project:empty", None):
            for query in ("alpha harbor", "harbor item", "repeated"):
                for limit in (0, 2, 10):
                    fast_cases[(scope, query, limit, "ids")] = store.search_content_ids(
                        query, scope=scope, limit=limit,
                    )
                    fast_cases[(scope, query, limit, "nodes")] = [
                        (n.id, s) for n, s in store.search_content(query, scope=scope, limit=limit)
                    ]

        with monkeypatch.context() as patch:
            patch.setattr(storage, "_ACTIVE_NODE_META_MIN_NODES", 10**9)
            store._clear_read_caches()
            for scope in ("project:hot", "project:other", "project:empty", None):
                for query in ("alpha harbor", "harbor item", "repeated"):
                    for limit in (0, 2, 10):
                        assert store.search_content_ids(query, scope=scope, limit=limit) == fast_cases[
                            (scope, query, limit, "ids")
                        ]
                        assert [
                            (n.id, s) for n, s in store.search_content(query, scope=scope, limit=limit)
                        ] == fast_cases[(scope, query, limit, "nodes")]


def test_derived_only_authorizer_allows_chunk_and_anchor_maintenance_with_domain_triggers(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "auth.sqlite3"
    with MemoryStore(db_path) as store:
        node = store.append_trace("authorized chunk maintenance", {"scope": "project:auth"})
        anchor = store.insert_query_anchor(
            scope="project:auth",
            fingerprint=storage.recall_fingerprint("auth query", "project:auth"),
            query="auth query",
            embedding=[1.0, 0.0, 0.0],
        )

    with MemoryStore(db_path) as chunk_store:
        install_derived_only_authorizer(chunk_store.connection, corpus="chunks")
        chunk_store.replace_node_chunks(
            node.id,
            [
                (
                    TextChunk("authorized chunk maintenance", 0, 0, 3, 0, 28),
                    EncodedVector([1.0, 0.0, 0.0], encoder_id="test:enc:3"),
                )
            ],
        )
        # Direct update of content_fingerprint must not fire read-cache triggers.
        chunk_store.connection.execute(
            "UPDATE nodes SET content_fingerprint = content_fingerprint WHERE id = ?",
            (node.id,),
        )
        chunk_store.connection.commit()

    with MemoryStore(db_path) as anchor_store:
        install_derived_only_authorizer(anchor_store.connection, corpus="anchors")
        anchor_store.upsert_query_anchor_edge(anchor.id, node.id, weight=0.5)
        refreshed = anchor_store.refresh_query_anchor_embeddings(
            [(anchor.id, "auth query", EncodedVector([1.0, 0.0, 0.0], encoder_id="test:enc:3"))],
            encoder_id="test:enc:3",
        )
        assert refreshed == {anchor.id}
