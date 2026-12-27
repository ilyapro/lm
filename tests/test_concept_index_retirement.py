"""Verify retirement of unconsumed full-text concept/schema indexes."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from living_memory.consolidation import memory_consolidate
from living_memory.decay import concept_coverage
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.retrieval import MemoryRecallService
from living_memory.storage import MemoryStore


RETIRED_INDEXES = {
    "idx_nodes_concepts_content",
    "idx_nodes_concepts_scope_content",
}
RETAINED_CONCEPT_INDEXES = {
    "idx_nodes_concepts_level_id",
    "idx_nodes_active_level_source",
    "idx_nodes_dedup",
}


def _schema_objects(conn: sqlite3.Connection) -> dict[str, str]:
    return dict(
        conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL"
        ).fetchall()
    )


def _raw_nodes(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    return [
        tuple(row)
        for row in conn.execute("SELECT rowid, * FROM nodes ORDER BY id").fetchall()
    ]


def _seed_concept_and_schema_corpus(store: MemoryStore) -> dict[str, str]:
    ids: dict[str, str] = {}
    for scope in ("project:alpha", "project:beta", "global"):
        traces = []
        for idx in range(3):
            t = store.create_node(
                level="trace",
                content=(
                    f"Deploy checklist step {idx} for {scope}: verify migration guard, "
                    f"WAL checkpoint and service readiness before switching traffic."
                ),
                context={"scope": scope, "task": "deploy-checklist"},
                timestamp=f"2026-06-0{idx + 1}T10:00:00Z",
            )
            traces.append(t)
            ids[f"{scope}:trace:{idx}"] = t.id

        concept = store.create_node(
            level="concept",
            content=(
                f"Consolidated concept for {scope}: " + ("verification detail " * 120)
            ),
            context={
                "scope": scope,
                "trigger": f"deploy {scope}",
                "task_pattern": "deploy-checklist",
            },
            provenance={
                "source_traces": [t.id for t in traces],
                "strategy": "token-jaccard",
                "procedural_group": f"group-{scope}",
                "source_coverage": {
                    traces[0].id: "2026-06-05T00:00:00Z",
                    traces[1].id: "2026-06-05T00:00:00Z",
                },
            },
            timestamp="2026-06-10T10:00:00Z",
        )
        ids[f"{scope}:concept:live"] = concept.id

        concept_2 = store.create_node(
            level="concept",
            content=f"Second live concept for {scope}: " + ("alpha note " * 100),
            context={"scope": scope, "task_pattern": "ops-audit"},
            provenance={"source_traces": [traces[2].id], "strategy": "manual"},
            timestamp="2026-06-11T10:00:00Z",
        )
        ids[f"{scope}:concept:second"] = concept_2.id

        schema = store.create_node(
            level="schema",
            content=(
                f"Procedure: {scope} release gate. " + ("step check " * 120)
            ),
            context={
                "scope": scope,
                "trigger": f"release gate {scope}",
                "task_pattern": "release-gate",
            },
            provenance={
                "source_traces": [traces[0].id, traces[1].id],
                "strategy": "procedural-schema",
                "procedural_key": f"proc-{scope}",
                "source_coverage": {traces[0].id: "2026-06-04T00:00:00Z"},
            },
            timestamp="2026-06-12T10:00:00Z",
        )
        ids[f"{scope}:schema:live"] = schema.id

        decayed = store.create_node(
            level="schema",
            content=f"Retired procedure for {scope}: " + ("legacy step " * 60),
            context={"scope": scope, "trigger": f"retired {scope}"},
            provenance={"strategy": "procedural-schema"},
            timestamp="2026-06-01T10:00:00Z",
        )
        store.soft_delete_node(decayed.id, reason="superseded")
        ids[f"{scope}:schema:decayed"] = decayed.id

    return ids


def _snapshot_consumers(store: MemoryStore, ids: dict[str, str]) -> dict[str, Any]:
    ranked_ids = [
        ids["project:alpha:concept:live"],
        ids["project:alpha:schema:live"],
        ids["project:beta:schema:live"],
    ]
    with store.stream_global_concept_provenance(limit=10) as stream:
        global_prov = list(stream)

    recall = MemoryRecallService(store)
    recall_alpha = recall.memory_recall(
        "deploy checklist release gate project:alpha",
        scope="project:alpha",
        max_results=5,
        log_access=False,
        log_event=False,
        repair_pending=False,
    )
    recall_global = recall.memory_recall(
        "deploy checklist release gate global",
        scope="global",
        max_results=5,
        log_access=False,
        log_event=False,
        repair_pending=False,
    )

    return {
        "triggers_all": store.schema_triggers(None),
        "triggers_alpha": store.schema_triggers("project:alpha"),
        "triggers_strategy_all": store.schema_triggers(None, strategy="procedural-schema"),
        "triggers_strategy_alpha": store.schema_triggers("project:alpha", strategy="procedural-schema"),
        "triggers_ranked_all": store.schema_triggers(None, node_ids=ranked_ids),
        "triggers_ranked_alpha": store.schema_triggers("project:alpha", node_ids=ranked_ids),
        "dedup_meta": store.get_recall_schema_dedup_metadata(list(ids.values())),
        "exceed_0": store.active_concepts_exceed("project:alpha", 0),
        "exceed_1": store.active_concepts_exceed("project:alpha", 1),
        "exceed_2": store.active_concepts_exceed("project:alpha", 2),
        "browse_alpha": store.list_concept_browse_fields(scope="project:alpha", limit=10),
        "global_prov": global_prov,
        "list_concepts_alpha": [
            n.id for n in store.list_nodes(level="concept", scope="project:alpha", limit=20)
        ],
        "list_concepts_all": [n.id for n in store.list_nodes(level="concept", limit=20)],
        "list_schemas_all": [n.id for n in store.list_nodes(level="schema", limit=20)],
        "by_context_concept": [
            n.id
            for n in store.list_nodes_by_context(
                scope="project:alpha",
                context_filters={"task_pattern": "deploy-checklist"},
                level="concept",
            )
        ],
        "by_context_schema": [
            n.id
            for n in store.list_nodes_by_context(
                scope="project:alpha",
                context_filters={"task_pattern": "release-gate"},
                level="schema",
            )
        ],
        "unchunked_concepts": (
            None
            if isinstance(store, ReadOnlyAuditStore)
            else [
                n.id for n in store.list_unchunked_nodes(level="concept", scope="project:alpha")
            ]
        ),
        "coverage_guard": sorted(concept_coverage(store, include_dates=False).items()),
        "coverage_dates": sorted(concept_coverage(store, include_dates=True).items()),
        "recall_alpha": [(r.node.id, r.node.level) for r in recall_alpha],
        "recall_global": [(r.node.id, r.node.level) for r in recall_global],
    }


def _create_legacy_concept_content_indexes(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_nodes_concepts_content
            ON nodes(content)
            WHERE level IN ('concept', 'schema') AND decayed = 0
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_nodes_concepts_scope_content
            ON nodes(scope, content)
            WHERE level IN ('concept', 'schema') AND decayed = 0
        """
    )


def test_fresh_db_omits_concept_content_indexes_and_retains_consumed_paths(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.sqlite3"
    with MemoryStore(db_path) as store:
        indexes = {
            row["name"]
            for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'nodes'"
            )
        }
        assert RETIRED_INDEXES.isdisjoint(indexes)
        assert RETAINED_CONCEPT_INDEXES <= indexes

        # Every real concept/schema consumer query uses retained indexes (no full table scan).
        consumer_plans = [
            (
                "schema_triggers_all",
                "SELECT id, scope, JSON_EXTRACT(context, '$.trigger') FROM nodes "
                "WHERE level IN ('schema', 'concept') AND decayed = 0 "
                "AND JSON_EXTRACT(context, '$.trigger') IS NOT NULL",
                (),
                "idx_nodes_active_level_source",
            ),
            (
                "schema_triggers_scoped",
                "SELECT nodes.id, JSON_EXTRACT(context, '$.trigger') FROM nodes "
                "WHERE level IN ('schema', 'concept') AND decayed = 0 AND scope = ? "
                "AND JSON_EXTRACT(context, '$.trigger') IS NOT NULL",
                ("project:alpha",),
                "idx_nodes_active_level_source",
            ),
            (
                "schema_dedup_cache",
                "SELECT id, context, provenance, source_traces FROM nodes "
                "WHERE level IN ('concept', 'schema') "
                r"AND (instr(provenance, 'procedural') OR instr(provenance, '\u'))",
                (),
                "idx_nodes_concepts_level_id",
            ),
            (
                "active_concepts_exceed",
                "SELECT 1 FROM nodes WHERE level = 'concept' AND scope = ? AND decayed = 0 LIMIT 1 OFFSET ?",
                ("project:alpha", 1),
                "idx_nodes_active_level_source",
            ),
            (
                "list_concept_browse_fields",
                "SELECT id, scope, confidence, usefulness_score, access_count, timestamp "
                "FROM nodes WHERE level = 'concept' AND scope = ? AND decayed = 0 "
                "ORDER BY timestamp DESC, id DESC LIMIT ?",
                ("project:alpha", 10),
                "idx_nodes_active_level_source",
            ),
            (
                "decay_concept_coverage",
                "SELECT source_traces FROM nodes WHERE decayed = 0 AND level IN (?, ?)",
                ("concept", "schema"),
                "idx_nodes_active_level_source",
            ),
            (
                "insert_node_dedup",
                "SELECT * FROM nodes "
                "WHERE level = ? AND scope = ? AND content_fingerprint = ? "
                "AND decayed = 0 AND id <> ?",
                ("concept", "project:alpha", "fp", "other"),
                "idx_nodes_dedup",
            ),
        ]
        for label, sql, params, expected_index in consumer_plans:
            plan = [
                str(r[3])
                for r in store.connection.execute("EXPLAIN QUERY PLAN " + sql, params)
            ]
            assert any(expected_index in step for step in plan), (label, plan)
            assert not any(step.startswith("SCAN nodes") for step in plan), (label, plan)

        for level in ("concept", "schema"):
            first = store.create_node(
                level=level,
                content=f"Unique {level} body for dedup verification.",
                context={"scope": "project:alpha"},
            )
            second = store.create_node(
                level=level,
                content=f"Unique {level} body for dedup verification.",
                context={"scope": "project:alpha"},
            )
            assert second.id != first.id
            old = store.get_node(first.id)
            assert old is not None and old.decayed is True
            assert old.decay_reason == "duplicate_content"
            edges = store.list_connections(source_id=second.id)
            assert any(e.target_id == first.id and e.type == "related" for e in edges)


@pytest.mark.parametrize("with_analyze", [False, True])
def test_upgrade_drops_only_retired_concept_indexes_and_preserves_consumers(
    tmp_path: Path, with_analyze: bool
) -> None:
    db_path = tmp_path / "upgrade.sqlite3"
    with MemoryStore(db_path) as store:
        ids = _seed_concept_and_schema_corpus(store)
        original_rows = _raw_nodes(store.connection)

    # Simulate an existing pre-retirement DB carrying both full-text concept indexes.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        _create_legacy_concept_content_indexes(conn)
        if with_analyze:
            conn.execute("ANALYZE")
        before_schema = _schema_objects(conn)
        assert RETIRED_INDEXES <= before_schema.keys()
        freelist_before = int(conn.execute("PRAGMA freelist_count").fetchone()[0])

    # Read consumers on the pre-retirement schema without mutating it.
    with ReadOnlyAuditStore.open_path(db_path) as ro_before:
        before_consumers = _snapshot_consumers(ro_before, ids)
        assert ro_before.connection.total_changes == 0

    # Ordinary MemoryStore open must drop only the two retired indexes, without VACUUM.
    with MemoryStore(db_path) as store:
        after_schema = _schema_objects(store.connection)
        assert before_schema.keys() - after_schema.keys() == RETIRED_INDEXES
        assert after_schema.keys() - before_schema.keys() == set()
        assert all(
            after_schema[name] == sql
            for name, sql in before_schema.items()
            if name not in RETIRED_INDEXES
        )
        assert _raw_nodes(store.connection) == original_rows
        assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        freelist_after = int(store.connection.execute("PRAGMA freelist_count").fetchone()[0])
        assert freelist_after > freelist_before

        after_consumers = _snapshot_consumers(store, ids)
        assert after_consumers["unchunked_concepts"] == sorted(
            [ids["project:alpha:concept:live"], ids["project:alpha:concept:second"]],
            key=lambda nid: (
                store.get_node(nid).timestamp,
                nid,
            ),
        )
        assert {k: v for k, v in after_consumers.items() if k != "unchunked_concepts"} == {
            k: v for k, v in before_consumers.items() if k != "unchunked_concepts"
        }

        # Consolidation continues to produce concepts cleanly on the upgraded DB.
        consolidation = memory_consolidate(store, scope="project:alpha", min_cluster_size=2)
        assert consolidation is not None

        sv_after_first = int(store.connection.execute("PRAGMA schema_version").fetchone()[0])

    # Repeated open is a clean no-op (no schema_version churn).
    with MemoryStore(db_path) as store:
        sv_after_second = int(store.connection.execute("PRAGMA schema_version").fetchone()[0])
        assert sv_after_second == sv_after_first
        assert RETIRED_INDEXES.isdisjoint(_schema_objects(store.connection))
        assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_old_readonly_snapshot_with_legacy_indexes_remains_readable(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_ro.sqlite3"
    with MemoryStore(db_path) as store:
        ids = _seed_concept_and_schema_corpus(store)
        expected = _snapshot_consumers(store, ids)

    with closing(sqlite3.connect(db_path)) as conn, conn:
        _create_legacy_concept_content_indexes(conn)
        conn.execute("DROP INDEX IF EXISTS idx_nodes_concepts_level_id")
        legacy_indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'nodes'"
            )
        }
        assert RETIRED_INDEXES <= legacy_indexes
        assert "idx_nodes_concepts_level_id" not in legacy_indexes

    with ReadOnlyAuditStore.open_path(db_path) as ro:
        got = _snapshot_consumers(ro, ids)
        assert {k: v for k, v in got.items() if k != "unchunked_concepts"} == {
            k: v for k, v in expected.items() if k != "unchunked_concepts"
        }
        assert ro.connection.total_changes == 0
        still_present = {
            row[0]
            for row in ro.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'nodes'"
            )
        }
        assert RETIRED_INDEXES <= still_present
