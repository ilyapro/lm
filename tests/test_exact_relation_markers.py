"""Exact NUL-safe metadata marker agreement across graph reads and cleanup."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from living_memory import maintenance
from living_memory.health_audit import open_read_only_store
from living_memory.relations import (
    CONTENT_REFERENCE_WEIGHT,
    DERIVED_FROM_WEIGHT,
    correction_sql,
    exact_metadata_sql,
    is_correction,
    is_semantic_relation,
    semantic_relation_sql,
    source_relation_weight,
    source_relation_weight_sql,
)
from living_memory.replay import snapshot_evidence
from living_memory.storage import (
    MemoryStore,
    _DUPLICATE_CANDIDATE_SQL,
    _dead_connection_sql,
    _nonsemantic_implicit_feedback_connection_sql,
)

SCOPE = "project:exact-markers"


def _set_raw_metadata(store: MemoryStore, connection_id: str, raw_json: str) -> None:
    with store.transaction():
        store.connection.execute(
            "UPDATE connections SET metadata = ? WHERE id = ?",
            (raw_json, connection_id),
        )


def _record_sql(conn: sqlite3.Connection, fn):
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        return fn(), statements
    finally:
        conn.set_trace_callback(None)


def _is_write_sql(sql: str) -> bool:
    head = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
    return head in {"BEGIN", "INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER"}


@pytest.mark.parametrize(
    "relation_type,raw_json",
    [
        # related: implicit_recall_feedback fake keys, ordering, and escapes
        ("related", r'{"basis\u0000tail":"implicit_recall_feedback"}'),
        ("related", r'{"\u0062asis\u0000tail":"implicit_recall_feedback"}'),
        ("related", r'{"basis\u0000tail":"other","basis":"implicit_recall_feedback"}'),
        ("related", r'{"basis":"implicit_recall_feedback","basis\u0000tail":"other"}'),
        ("related", r'{"\u0062asis":"implicit_recall_feed\u0062ack"}'),
        ("related", r'{"basis":"implicit_recall_feedback\u0000"}'),
        ("related", r'{"basis\\u0000tail":"implicit_recall_feedback"}'),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"derived_from"}'),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"derived_from"}'),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"content_reference","rule":"R6"}'),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"content_reference"}'),
        ("related", r'{"basis":"implicit_recall_feedback","kind":"derived_from\u0000"}'),
        # related: source weight projection fake keys and ordering
        ("related", r'{"basis\u0000tail":"co_access"}'),
        ("related", r'{"basis\u0000tail":"other","basis":"co_access"}'),
        ("related", r'{"basis\u0000tail":"cluster"}'),
        ("related", r'{"basis\u0000tail":"other","basis":"cluster"}'),
        ("related", r'{"rule\u0000tail":"R4a"}'),
        ("related", r'{"rule\u0000tail":"other","rule":"R4a"}'),
        ("related", r'{"rule":"R4b","files\u0000tail":["a.py"]}'),
        ("related", r'{"rule":"R4b","files\u0000tail":"not-array","files":["a.py"]}'),
        ("related", r'{"rule\u0000tail":"other","rule":"R4b","files":["a.py","b.py"]}'),
        # caused: inferred vs explicit fake keys and ordering
        ("caused", r'{"rule\u0000tail":"R2a"}'),
        ("caused", r'{"rule\u0000tail":"other","rule":"R2a"}'),
        ("caused", r'{"kind\u0000tail":"failure_resolution"}'),
        ("caused", r'{"kind\u0000tail":"other","kind":"failure_resolution"}'),
        ("caused", r'{"rule":"R2a","basis\u0000tail":"explicit"}'),
        ("caused", r'{"rule":"R2a","basis\u0000tail":"other","basis":"explicit"}'),
        ("caused", r'{"kind":"failure_resolution","basis\u0000tail":"other","basis":"explicit"}'),
        ("caused", r'{"rule":"R2a","basis":"explicit\u0000"}'),
        # supersedes: corrections with fake keys and ordering
        ("supersedes", r'{"kind\u0000tail":"duplicate_content"}'),
        ("supersedes", r'{"kind\u0000tail":"other","kind":"duplicate_content"}'),
        ("supersedes", r'{"rule\u0000tail":"R1c"}'),
        ("supersedes", r'{"rule\u0000tail":"other","rule":"R1c"}'),
        ("supersedes", r'{"kind":"duplicate_content","correction\u0000tail":"explicit"}'),
        ("supersedes", r'{"kind":"duplicate_content","correction\u0000tail":"","correction":"explicit"}'),
        ("supersedes", r'{"rule":"R1c","correction":"\u0000"}'),
        ("supersedes", r'{"by\u0000tail":"other","by":"lm_collapse_near_dups.py","reason\u0000tail":"x","reason":"near-duplicate collapse"}'),
        ("supersedes", r'{"by\u0000tail":"lm_collapse_near_dups.py","reason":"near-duplicate collapse"}'),
        # other relation types stay semantic
        ("requires", r'{"basis\u0000tail":"implicit_recall_feedback"}'),
        ("contradicts", r'{"rule\u0000tail":"R2a"}'),
    ],
)
def test_python_and_sql_agree_on_exact_nul_metadata_markers(relation_type: str, raw_json: str) -> None:
    metadata = json.loads(raw_json)
    expected_corr = is_correction(relation_type, metadata)
    expected_sem = is_semantic_relation(relation_type, metadata)
    expected_weight = source_relation_weight(relation_type, 1.0, metadata)

    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE connections (type TEXT, metadata TEXT, weight REAL)")
        db.execute("INSERT INTO connections VALUES (?, ?, 1.0)", (relation_type, raw_json))
        for alias in ("", "c"):
            corr, sem, weight = db.execute(
                f"SELECT {correction_sql(alias)}, {semantic_relation_sql(alias)}, "
                f"{source_relation_weight_sql(alias)} FROM connections AS c"
            ).fetchone()
            assert corr == int(expected_corr)
            assert sem == int(expected_sem)
            assert weight == pytest.approx(expected_weight)


@pytest.mark.parametrize(
    "relation_type,raw_json,expected_semantic,expected_source_weight",
    [
        ("related", r'{"basis\u0000tail":"implicit_recall_feedback"}', True, 0.95),
        ("related", r'{"basis\u0000tail":"other","basis":"implicit_recall_feedback"}', False, 0.0),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"derived_from"}', True, DERIVED_FROM_WEIGHT),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"derived_from"}', False, 0.0),
        ("related", r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"content_reference","rule":"R6"}', True, CONTENT_REFERENCE_WEIGHT),
        ("related", r'{"basis\u0000tail":"co_access"}', True, 0.95),
        ("related", r'{"basis\u0000tail":"other","basis":"co_access"}', True, 0.0),
        ("caused", r'{"rule\u0000tail":"R2a"}', True, 0.95),
        ("caused", r'{"rule\u0000tail":"other","rule":"R2a"}', False, 0.0),
        ("caused", r'{"rule":"R2a","basis\u0000tail":"explicit"}', False, 0.0),
        ("caused", r'{"rule":"R2a","basis\u0000tail":"other","basis":"explicit"}', True, 0.95),
        ("supersedes", r'{"kind\u0000tail":"duplicate_content"}', True, 0.95),
        ("supersedes", r'{"kind\u0000tail":"other","kind":"duplicate_content"}', False, 0.0),
    ],
)
def test_exact_markers_apply_before_graph_limits_and_across_readers(
    tmp_path: Path,
    relation_type: str,
    raw_json: str,
    expected_semantic: bool,
    expected_source_weight: float,
) -> None:
    with MemoryStore(tmp_path / "graph_limits.sqlite3") as store:
        hub = store.append_trace("hub anchor", {"scope": SCOPE})
        peer = store.append_trace("candidate peer", {"scope": SCOPE})
        fallback = store.append_trace("fallback peer", {"scope": SCOPE})

        candidate = store.create_connection(hub.id, peer.id, relation_type, weight=0.95)
        _set_raw_metadata(store, candidate.id, raw_json)

        assert is_semantic_relation(relation_type, json.loads(raw_json)) is expected_semantic
        assert bool(store.list_connections(node_id=hub.id)) is expected_semantic
        assert bool(store.list_connections_for_nodes([hub.id])[hub.id]) is expected_semantic
        assert bool(store.list_connections_for_endpoints([hub.id], by="source")[hub.id]) is expected_semantic
        assert store._has_graph_evidence(SCOPE) is expected_semantic
        assert snapshot_evidence(store.connection)(SCOPE)[1] is expected_semantic
        if relation_type == "supersedes":
            assert bool(store.list_supersedes_pairs([hub.id])) is expected_semantic

        # Add a lower-weight genuine edge and verify adjacency limit=1 selection
        # filters non-semantic / zero-source edges BEFORE consuming the slot.
        genuine = store.create_connection(hub.id, fallback.id, "requires", weight=0.5)

        top_all = store.list_recall_connections([hub.id], limit=1, source_only=False)[hub.id]
        expected_all_id = candidate.id if expected_semantic else genuine.id
        assert [edge.id for edge in top_all] == [expected_all_id]

        top_src = store.list_recall_connections([hub.id], limit=1, source_only=True)[hub.id]
        if expected_semantic and expected_source_weight > 0.5:
            assert [(edge.id, edge.weight) for edge in top_src] == [(candidate.id, pytest.approx(expected_source_weight))]
        else:
            assert [(edge.id, edge.weight) for edge in top_src] == [(genuine.id, pytest.approx(0.5))]

        # Also verify the non-indexed bulk path agrees with the weight-indexed path.
        store.connection.execute("DROP INDEX idx_connections_source_weight")
        store.connection.execute("DROP INDEX idx_connections_target_weight")
        top_bulk_all = store.list_recall_connections([hub.id], limit=1, source_only=False)[hub.id]
        assert [edge.id for edge in top_bulk_all] == [expected_all_id]
        top_bulk_src = store.list_recall_connections([hub.id], limit=1, source_only=True)[hub.id]
        assert [edge.id for edge in top_bulk_src] == [edge.id for edge in top_src]


def test_high_degree_weight_indexed_branch_and_bound_respects_exact_markers(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "high_degree.sqlite3") as store:
        hub = store.append_trace("high-degree hub", {"scope": SCOPE})
        peers = [store.append_trace(f"peer {i}", {"scope": SCOPE}) for i in range(40)]
        # Exceed _RECALL_CONNECTION_INDEX_EXCESS (32) with lower-weight noise edges
        # so list_recall_connections takes the weight-indexed branch-and-bound path.
        for peer in peers[:35]:
            store.create_connection(hub.id, peer.id, "related", weight=0.2)

        # Higher-weight non-semantic edges with fake-before-real NUL keys must NOT win limit=1.
        nonsem_imp = store.create_connection(hub.id, peers[35].id, "related", weight=0.99)
        _set_raw_metadata(
            store, nonsem_imp.id,
            r'{"basis\u0000tail":"other","basis":"implicit_recall_feedback"}',
        )
        nonsem_caused = store.create_connection(hub.id, peers[36].id, "caused", weight=0.98)
        _set_raw_metadata(store, nonsem_caused.id, r'{"rule\u0000tail":"other","rule":"R2a"}')

        # Semantic edge with fake-only NUL basis MUST win limit=1 over the 0.2 noise edges.
        semantic_fake = store.create_connection(
            hub.id, peers[37].id, "related", weight=0.75,
            metadata={"basis\x00tail": "implicit_recall_feedback"},
        )
        for source_only in (False, True):
            top = store.list_recall_connections([hub.id], limit=1, source_only=source_only)[hub.id]
            assert [(edge.id, edge.weight) for edge in top] == [(semantic_fake.id, pytest.approx(0.75))]
            # Also verify lightweight recall graph edge path agrees.
            light = store._list_recall_graph_edges([hub.id], limit=1, source_only=source_only)[hub.id]
            assert [(edge[0], edge[1], edge[2], edge[3]) for edge in light] == [
                (hub.id, peers[37].id, "related", pytest.approx(0.75))
            ]


def test_exact_markers_preview_count_and_purge_in_isolated_store(tmp_path: Path) -> None:
    db_path = tmp_path / "cleanup.sqlite3"
    with MemoryStore(db_path) as store:
        live = [store.append_trace(f"live {i}", {"scope": SCOPE}) for i in range(10)]
        decayed = [store.append_trace(f"decayed {i}", {"scope": SCOPE}) for i in range(6)]

        def add_edge(src, tgt, rel="related", *, meta=None, raw=None, weight=0.4):
            edge = store.create_connection(src.id, tgt.id, rel, weight=weight, metadata=meta)
            if raw is not None:
                _set_raw_metadata(store, edge.id, raw)
            return edge

        # Reproducer: ordinary create_connection with NUL-suffixed fake basis -> semantic & kept!
        keep_fake_basis_api = add_edge(
            live[0], live[1], meta={"basis\x00tail": "implicit_recall_feedback"},
        )
        assert is_semantic_relation("related", store.get_connection(keep_fake_basis_api.id).metadata) is True

        # Additional live edges that MUST be preserved:
        keep_fake_escaped_basis = add_edge(
            live[0], live[2], raw=r'{"\u0062asis\u0000tail":"implicit_recall_feedback"}',
        )
        keep_mixed_derived_order = add_edge(
            live[0], live[3],
            raw=r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"derived_from"}',
        )
        keep_mixed_content_ref_order = add_edge(
            live[0], live[4],
            raw=r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"content_reference","rule":"R6"}',
        )
        keep_mixed_dup_order = add_edge(
            live[0], live[5],
            raw=r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"duplicate_content"}',
        )
        keep_mixed_custom_kind_order = add_edge(
            live[0], live[6],
            raw=r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"custom_semantic"}',
        )
        keep_mixed_rule_order = add_edge(
            live[0], live[7],
            raw=r'{"basis":"implicit_recall_feedback","rule\u0000other":"","rule":"R4b"}',
        )
        keep_mixed_files_order = add_edge(
            live[0], live[8],
            raw=r'{"basis":"implicit_recall_feedback","files\u0000other":"x","files":["a.py"]}',
        )
        keep_nul_kind_value = add_edge(
            live[0], live[9],
            raw=r'{"basis":"implicit_recall_feedback","kind":"\u0000"}',
        )
        keep_live_supersedes = add_edge(
            live[1], live[0], "supersedes", meta={"basis": "implicit_recall_feedback"},
        )
        keep_malformed_live_implicit = add_edge(
            live[1], live[2], raw='{"basis":"implicit_recall_feedback"',
        )
        keep_malformed_live_nul = add_edge(
            live[1], live[3], raw=r'{"basis\u0000tail":"implicit_recall_feedback"',
        )

        # Live pure implicit edges that MUST be counted and purged:
        purge_pure_plain = add_edge(
            live[2], live[3], meta={"basis": "implicit_recall_feedback"},
        )
        purge_pure_fake_before_real = add_edge(
            live[2], live[4], raw=r'{"basis\u0000tail":"other","basis":"implicit_recall_feedback"}',
        )
        purge_pure_fake_kind_only = add_edge(
            live[2], live[5], raw=r'{"basis":"implicit_recall_feedback","kind\u0000other":"derived_from"}',
        )
        purge_pure_fake_rule_only = add_edge(
            live[2], live[6], raw=r'{"basis":"implicit_recall_feedback","rule\u0000other":"R6"}',
        )
        purge_pure_fake_files_only = add_edge(
            live[2], live[7], raw=r'{"basis":"implicit_recall_feedback","files\u0000other":["a.py"]}',
        )
        purge_pure_escaped = add_edge(
            live[2], live[8], raw=r'{"\u0062asis":"implicit_recall_feed\u0062ack"}',
        )

        # Decayed-endpoint edges: protected provenance/duplicates/corrections/malformed vs dead fake-kind.
        keep_decayed_dup_order = add_edge(
            decayed[0], live[0], raw=r'{"kind\u0000other":"any","kind":"duplicate_content"}',
        )
        keep_decayed_derived_order = add_edge(
            decayed[1], live[0], raw=r'{"kind\u0000other":"any","kind":"derived_from"}',
        )
        keep_decayed_supersedes = add_edge(
            live[0], decayed[2], "supersedes", raw=r'{"kind\u0000other":"any","kind":"duplicate_content"}',
        )
        keep_decayed_malformed = add_edge(
            decayed[3], live[0], raw=r'{"kind\u0000other":"any"',
        )
        keep_decayed_raw_nul = add_edge(
            decayed[4], live[0], raw='{"kind\x00other":"any"}',
        )
        purge_decayed_fake_dup_only = add_edge(
            decayed[5], live[0], raw=r'{"kind\u0000other":"duplicate_content"}',
        )
        purge_decayed_fake_derived_only = add_edge(
            live[1], decayed[5], raw=r'{"kind\u0000other":"derived_from"}',
        )

        for node in decayed:
            store.soft_delete_node(node.id, "expired")

        expected_purged = {
            purge_pure_plain.id,
            purge_pure_fake_before_real.id,
            purge_pure_fake_kind_only.id,
            purge_pure_fake_rule_only.id,
            purge_pure_fake_files_only.id,
            purge_pure_escaped.id,
            purge_decayed_fake_dup_only.id,
            purge_decayed_fake_derived_only.id,
        }
        expected_kept = {
            keep_fake_basis_api.id,
            keep_fake_escaped_basis.id,
            keep_mixed_derived_order.id,
            keep_mixed_content_ref_order.id,
            keep_mixed_dup_order.id,
            keep_mixed_custom_kind_order.id,
            keep_mixed_rule_order.id,
            keep_mixed_files_order.id,
            keep_nul_kind_value.id,
            keep_live_supersedes.id,
            keep_malformed_live_implicit.id,
            keep_malformed_live_nul.id,
            keep_decayed_dup_order.id,
            keep_decayed_derived_order.id,
            keep_decayed_supersedes.id,
            keep_decayed_malformed.id,
            keep_decayed_raw_nul.id,
        }

        # Preview on read-only store and direct count/probe all match exactly.
        assert store.has_decayed_connections() is True
        assert store.count_decayed_connections() == len(expected_purged)
        with open_read_only_store(db_path) as ro:
            dry = maintenance.prune_decayed_connections(ro, apply=False)
            assert dry == {
                "mode": "dry-run",
                "applied": False,
                "affected_count": len(expected_purged),
            }

        # Real deletion in bounded batches removes ONLY expected_purged.
        applied = maintenance.prune_decayed_connections(store, batch_size=3, apply=True)
        assert applied["applied"] is True
        assert applied["affected_count"] == len(expected_purged)

        remaining = {
            str(r[0]) for r in store.connection.execute("SELECT id FROM connections").fetchall()
        }
        assert remaining == expected_kept
        assert not (remaining & expected_purged)

        # Clean steady state: zero writes on follow-up purge.
        assert store.has_decayed_connections() is False
        assert store.count_decayed_connections() == 0
        purged, stmts = _record_sql(store.connection, lambda: store.purge_decayed_connections())
        assert purged == 0
        assert not any(_is_write_sql(sql) for sql in stmts)


def test_purge_revalidates_exact_markers_under_immediate_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "revalidate.sqlite3"
    with MemoryStore(db_path) as store:
        live = [store.append_trace(f"node {i}", {"scope": SCOPE}) for i in range(6)]
        dec = store.append_trace("decayed node", {"scope": SCOPE})

        become_fake_basis = store.create_connection(
            live[0].id, live[1].id, "related", weight=0.4,
            metadata={"basis": "implicit_recall_feedback"},
        )
        become_mixed_derived = store.create_connection(
            live[1].id, live[2].id, "related", weight=0.4,
            metadata={"basis": "implicit_recall_feedback"},
        )
        become_decayed_dup = store.create_connection(
            dec.id, live[3].id, "related", weight=0.4,
            metadata={"basis": "explicit"},
        )
        become_malformed = store.create_connection(
            live[3].id, live[4].id, "related", weight=0.4,
            metadata={"basis": "implicit_recall_feedback"},
        )
        stay_dead = store.create_connection(
            live[4].id, live[5].id, "related", weight=0.4,
            metadata={"basis": "implicit_recall_feedback"},
        )
        store.soft_delete_node(dec.id, "expired")

        assert store.count_decayed_connections() == 5

        orig_transaction = store.transaction
        injected = False

        def race_before_delete(*, immediate: bool = False):
            nonlocal injected
            if immediate and not injected:
                injected = True
                # Simulate a concurrent writer committing protected metadata
                # after candidate discovery and before BEGIN IMMEDIATE DELETE.
                with closing(sqlite3.connect(db_path)) as other, other:
                    other.execute(
                        "UPDATE connections SET metadata = ? WHERE id = ?",
                        (r'{"basis\u0000tail":"implicit_recall_feedback"}', become_fake_basis.id),
                    )
                    other.execute(
                        "UPDATE connections SET metadata = ? WHERE id = ?",
                        (
                            r'{"basis":"implicit_recall_feedback","kind\u0000other":"","kind":"derived_from"}',
                            become_mixed_derived.id,
                        ),
                    )
                    other.execute(
                        "UPDATE connections SET metadata = ? WHERE id = ?",
                        (r'{"kind\u0000other":"any","kind":"duplicate_content"}', become_decayed_dup.id),
                    )
                    other.execute(
                        "UPDATE connections SET metadata = ? WHERE id = ?",
                        ('{"basis":"implicit_recall_feedback"', become_malformed.id),
                    )
            return orig_transaction(immediate=immediate)

        monkeypatch.setattr(store, "transaction", race_before_delete)
        deleted = store.purge_decayed_connections(limit=10)
        assert injected is True
        assert deleted == 1

        remaining = {
            str(r[0]) for r in store.connection.execute("SELECT id FROM connections").fetchall()
        }
        assert remaining == {
            become_fake_basis.id,
            become_mixed_derived.id,
            become_decayed_dup.id,
            become_malformed.id,
        }
        assert stay_dead.id not in remaining
        assert store.count_decayed_connections() == 0


@pytest.mark.parametrize(
    "relation_type,malformed_json",
    [
        ("supersedes", r'{"kind\u0000tail":"duplicate_content"'),
        ("caused", r'{"rule\u0000tail":"R2a"'),
        ("related", r'{"basis\u0000tail":"implicit_recall_feedback"'),
        ("related", '{"basis":"implicit_recall_feedback"'),
        ("related", "{bad"),
    ],
)
def test_malformed_connection_metadata_still_errors_on_graph_reads(
    tmp_path: Path, relation_type: str, malformed_json: str,
) -> None:
    with MemoryStore(tmp_path / "malformed.sqlite3") as store:
        a = store.append_trace("alpha", {"scope": SCOPE})
        b = store.append_trace("beta", {"scope": SCOPE})
        edge = store.create_connection(a.id, b.id, relation_type, weight=0.7)
        _set_raw_metadata(store, edge.id, malformed_json)

        with pytest.raises((sqlite3.OperationalError, json.JSONDecodeError)):
            store.list_connections(node_id=a.id)


def test_source_reference_and_duplicate_readers_ignore_nul_aliased_kind(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "lineage.sqlite3") as store:
        src = store.append_trace("shared exact text", {"scope": SCOPE})
        peer = store.append_trace("shared exact text", {"scope": SCOPE})
        derived = store.append_trace("consumer note", {"scope": SCOPE})

        fake_dup = store.create_connection(
            peer.id, src.id, "related", weight=0.9, metadata={"kind\x00other": "duplicate_content"},
        )
        fake_derived = store.create_connection(
            derived.id, src.id, "related", weight=0.6, metadata={"kind\x00other": "derived_from"},
        )

        assert store.list_duplicate_replacements(src.id) == []
        assert store.list_duplicate_predecessors(peer.id) == []
        assert store.nodes_referencing_source(src.id) == []
        assert store.get_connection(fake_dup.id) is not None
        assert store.get_connection(fake_derived.id) is not None


def test_exact_marker_queries_preserve_connection_indexes(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "plans.sqlite3") as store:
        a = store.append_trace("alpha", {"scope": SCOPE})
        b = store.append_trace("beta", {"scope": SCOPE})
        store.create_connection(a.id, b.id, "related", weight=0.8)
        store.create_connection(b.id, a.id, "supersedes", weight=1.0, metadata={"correction": "fix"})
        conn = store.connection

        def plan(sql: str, params: tuple[object, ...] = ()) -> str:
            return " ; ".join(
                str(r["detail"]) for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
            )

        pred = _dead_connection_sql("c")
        assert "idx_connections_source_weight" in plan(
            f"SELECT c.id FROM nodes n CROSS JOIN connections c ON c.source_id = n.id WHERE n.decayed = 1 AND {pred} LIMIT 10"
        )
        assert "idx_connections_target_weight" in plan(
            f"SELECT c.id FROM nodes n CROSS JOIN connections c ON c.target_id = n.id WHERE n.decayed = 1 AND {pred} LIMIT 10"
        )
        assert "idx_connections_type" in plan(
            f"SELECT source_id, target_id FROM connections WHERE type != 'related' AND {correction_sql()}"
        )
        recall_plan = plan(
            f"SELECT rowid, * FROM connections INDEXED BY idx_connections_source_weight"
            f" WHERE source_id = ? AND {semantic_relation_sql()}"
            f" UNION ALL"
            f" SELECT rowid, * FROM connections INDEXED BY idx_connections_target_weight"
            f" WHERE target_id = ? AND source_id <> ? AND {semantic_relation_sql()}"
            f" ORDER BY weight DESC, created_at DESC",
            (a.id, a.id, a.id),
        )
        assert "idx_connections_source_weight" in recall_plan
        assert "idx_connections_target_weight" in recall_plan
        derived = exact_metadata_sql("metadata", lambda m: f"json_extract({m}, '$.kind') = 'derived_from'")
        assert "idx_connections_target_type" in plan(
            f"SELECT source_id, target_id FROM connections WHERE target_id IN (?) AND type = 'related' AND {derived}",
            (a.id,),
        )
        dup_kind = exact_metadata_sql("c.metadata", lambda m: f"json_extract({m}, '$.kind') = 'duplicate_content'")
        assert "idx_connections_duplicate_target" in plan(
            f"SELECT c.target_id, n.id FROM connections c JOIN nodes n ON n.id = c.source_id"
            f" WHERE c.target_id IN (?) AND c.source_id <> c.target_id AND n.decayed = 0"
            f" AND c.type IN ('related', 'supersedes') AND {dup_kind} AND {_DUPLICATE_CANDIDATE_SQL}",
            (a.id,),
        )
