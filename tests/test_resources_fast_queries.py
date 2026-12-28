"""Parity and query-count contracts for the consolidated resource reads."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
import heapq
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from living_memory import health_audit, resources
from living_memory.config import MemoryConfig
from living_memory.health_audit import (
    ReadOnlyAuditStore,
    _ratio,
    access_metrics,
    duplicate_density,
    feedback_metrics,
    instructions_metrics,
    storage_metrics,
)
from living_memory.resources import (
    count_nodes,
    coverage_summary,
    feedback_closure_metrics,
    memory_health,
    memory_stats,
    memory_status,
    nodes_to_dict,
    promotion_summary,
    recent_interactions,
    retrieval_policy_for_scope,
    retrieval_skew_metrics,
    retrieval_weights_summary,
)
from living_memory.scope import resolve_scope
from living_memory.storage import MemoryStore

_NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


@pytest.fixture
def fixed_now(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return _NOW

    monkeypatch.setattr(resources, "datetime", Clock)
    return _NOW


def _insert_node(
    store: MemoryStore,
    node_id: str,
    *,
    scope: str,
    level: str = "trace",
    content: str | None = None,
    timestamp: str,
    last_accessed: str | None = None,
    access_count: int = 0,
    decayed: int = 0,
    confidence: float = 0.5,
) -> None:
    store.create_node(
        node_id=node_id,
        level="trace",
        content=content or node_id,
        context={"scope": scope},
        stats={"confidence": confidence},
    )
    store.connection.execute("PRAGMA ignore_check_constraints=ON")
    with store.connection:
        store.connection.execute(
            """
            UPDATE nodes
            SET level = ?, content = ?, timestamp = ?, last_accessed = ?,
                access_count = ?, decayed = ?, decay_reason = ?, confidence = ?
            WHERE id = ?
            """,
            (
                level,
                content or node_id,
                timestamp,
                last_accessed,
                access_count,
                decayed,
                "decayed fixture" if decayed else None,
                confidence,
                node_id,
            ),
        )


def _mixed_store(config: Path | MemoryConfig) -> MemoryStore:
    store = MemoryStore(config)

    def ago(**kwargs: float) -> str:
        return (_NOW - timedelta(**kwargs)).isoformat().replace("+00:00", "Z")

    rows = [
        ("alpha-old", "project:alpha", "shared", ago(days=20), ago(days=10), 2, 0, 0.1),
        ("alpha-boundary", "project:alpha", "shared", ago(hours=1), None, 0, 0, 0.2),
        ("alpha-outside", "project:alpha", "outside", "2026-12-11T10:59:59.999999Z", "", 0, 0, 0.3),
        ("alpha-offset", "project:alpha", "offset", ago(days=8), "2026-12-10T17:00:00+05:00", 1, 0, 0.4),
        ("alpha-broken", "project:alpha", "broken", ago(days=4), "not-a-date", 1, 0, 0.5),
        ("alpha-future", "project:alpha", "future", "2026-12-12T12:00:00Z", None, 0, 0, 0.6),
        ("alpha-empty", "project:alpha", "empty", "", None, 0, 0, 0.7),
        ("alpha-decayed", "project:alpha", "shared", ago(days=30), None, 0, 1, 0.8),
        ("beta-shared", "project:beta", "shared", ago(days=3), None, 0, 0, 0.9),
        ("beta-unique", "project:beta", "beta", ago(days=2), ago(hours=2), 4, 0, 0.25),
        ("global-concept", "global", "concept", ago(days=1), None, 0, 0, 0.75),
        ("unknown-level", "raw scope", "unknown", ago(days=1), None, 0, 0, 0.35),
    ]
    for node_id, scope, content, timestamp, accessed, count, decayed, confidence in rows:
        _insert_node(
            store,
            node_id,
            scope=scope,
            level=("concept" if node_id == "global-concept" else
                   "future-level" if node_id == "unknown-level" else "trace"),
            content=content,
            timestamp=timestamp,
            last_accessed=accessed,
            access_count=count,
            decayed=decayed,
            confidence=confidence,
        )

    for index, (scope, created_at, applied_at) in enumerate((
        ("project:alpha", ago(hours=1), ago(hours=1)),
        ("project:alpha", "2026-12-11T10:59:59.999999Z", None),
        ("project:beta", ago(hours=2), ago(hours=2)),
        ("global", ago(days=1), None),
    )):
        event = store.record_recall_event(
            query=f"query-{index}",
            scope=scope,
            ambient_context={},
            results=[{"bm25_score": 1.0, "methods": ["bm25"]}],
        )
        if applied_at is not None:
            store.mark_recall_event_feedback(event.id, "alpha-old")
        with store.connection:
            store.connection.execute(
                """
                UPDATE recall_events
                SET created_at = ?, feedback_applied_at = ?
                WHERE id = ?
                """,
                (created_at, applied_at, event.id),
            )
    return store


def _reference_duplicate_density(store: MemoryStore, scope: str | None) -> dict[str, Any]:
    where = "level = 'trace' AND decayed = 0"
    params: list[Any] = []
    if scope is not None:
        where += " AND scope = ?"
        params.append(scope)
    row = store.connection.execute(
        f"""
        SELECT COUNT(*) total, COUNT(DISTINCT content) distinct_contents
        FROM nodes WHERE {where}
        """,
        params,
    ).fetchone()
    total = int(row["total"])
    distinct = int(row["distinct_contents"])
    excess = max(0, total - distinct)
    return {
        "total_traces": total,
        "distinct_contents": distinct,
        "duplicate_excess": excess,
        "duplicate_density": excess / total if total else 0.0,
    }


def _reference_access_metric(
    store: MemoryStore, scope: str | None, *, traces: bool
) -> dict[str, Any]:
    clauses = ["decayed = 0"]
    params: list[Any] = []
    if traces:
        clauses.append("level = 'trace'")
    if scope is not None:
        clauses.append("scope = ?")
        params.append(scope)
    row = store.connection.execute(
        f"""
        SELECT COUNT(*) total,
               SUM(CASE WHEN access_count = 0 THEN 1 ELSE 0 END) never_accessed
        FROM nodes WHERE {' AND '.join(clauses)}
        """,
        params,
    ).fetchone()
    total = int(row["total"])
    never = int(row["never_accessed"] or 0)
    return {"total": total, "never_accessed": never,
            "never_accessed_ratio": _ratio(never, total)}


def _reference_access(store: MemoryStore, scope: str | None) -> dict[str, Any]:
    return {
        "active_nodes": _reference_access_metric(store, scope, traces=False),
        "active_traces": _reference_access_metric(store, scope, traces=True),
    }


def _reference_stats(store: MemoryStore) -> dict[str, Any]:
    rows = store.connection.execute(
        """
        SELECT scope, level, decayed, COUNT(*) count
        FROM nodes GROUP BY scope, level, decayed ORDER BY scope, level
        """
    ).fetchall()
    by_level = {
        level: {"active": 0, "decayed": 0, "total": 0}
        for level in ("trace", "concept", "schema")
    }
    scopes: dict[str, dict[str, Any]] = {}
    for row in rows:
        scope = str(row["scope"])
        level = str(row["level"])
        state = "decayed" if int(row["decayed"]) else "active"
        count = int(row["count"])
        level_counts = by_level.setdefault(level, {"active": 0, "decayed": 0, "total": 0})
        level_counts[state] += count
        level_counts["total"] += count
        scope_counts = scopes.setdefault(scope, {"scope": scope, "count": 0, "active": 0})
        scope_counts["count"] += count
        if state == "active":
            scope_counts["active"] += count
    counts = {
        "by_level": by_level,
        "total": sum(item["total"] for item in by_level.values()),
        "active": sum(item["active"] for item in by_level.values()),
        "decayed": sum(item["decayed"] for item in by_level.values()),
    }
    return {
        "uri": "memory://stats",
        "counts": counts,
        "confidence": resources.confidence_summary(store),
        "promotions": promotion_summary(store),
        "scopes": list(scopes.values()),
        "retrieval_weights": retrieval_weights_summary(store),
    }


def _reference_status(store: MemoryStore, scope: str | None) -> dict[str, Any]:
    normalized = resources.normalize_scope(scope) if scope else None
    return {
        "scope": normalized or "all",
        "counts": count_nodes(store, scope=normalized),
        "confidence": resources.confidence_summary(store, scope=normalized),
        "coverage": coverage_summary(store, scope=normalized),
        "promotions": promotion_summary(store, scope=normalized),
        "retrieval_policy": retrieval_policy_for_scope(store, normalized or "global"),
    }


def _reference_recent(store: MemoryStore, limit: int) -> dict[str, Any]:
    traces = store.list_nodes(
        level="trace", include_decayed=False, include_embedding=False, limit=max(0, limit)
    )
    return {
        "uri": "memory://recent",
        "limit": max(0, limit),
        "count": len(traces),
        "traces": nodes_to_dict(store, traces, resolve_scope()),
    }


def _reference_health(
    store: MemoryStore,
    scope: str | None,
    *,
    window_hours: int,
    top_stale: int,
) -> dict[str, Any]:
    normalized = resources.normalize_scope(scope) if scope else None
    now = _NOW
    cutoff = (now - timedelta(hours=window_hours)).isoformat().replace("+00:00", "Z")
    feedback = feedback_metrics(store, scope=normalized)
    scope_where = "scope = ?" if normalized else ""
    scope_params = [normalized] if normalized else []
    event_where = " AND ".join(filter(None, (scope_where, "created_at >= ?")))
    recall_window = int(store.connection.execute(
        f"SELECT COUNT(*) FROM recall_events WHERE {event_where}",
        [*scope_params, cutoff],
    ).fetchone()[0])

    trace_where = "level = 'trace' AND decayed = 0"
    trace_params: list[Any] = []
    if normalized:
        trace_where += " AND scope = ?"
        trace_params.append(normalized)
    remember = int(store.connection.execute(
        f"SELECT COUNT(*) FROM nodes WHERE {trace_where} AND timestamp >= ?",
        [*trace_params, cutoff],
    ).fetchone()[0])

    ages: list[float] = []
    now_epoch = now.timestamp()

    def dated_traces():
        for row in age_rows:
            ref = row["last_accessed"] or row["timestamp"]
            if not ref:
                continue
            try:
                parsed = datetime.fromisoformat(str(ref).replace("Z", "+00:00"))
            except ValueError:
                continue
            age = max(0.0, now_epoch - parsed.timestamp())
            ages.append(age)
            yield str(row["id"]), age

    with closing(store.connection.execute(
        f"SELECT id, timestamp, last_accessed FROM nodes WHERE {trace_where}", trace_params
    )) as age_rows:
        if top_stale:
            stale_ids = [node_id for node_id, _ in heapq.nlargest(
                top_stale, dated_traces(), key=lambda item: item[1]
            )]
        else:
            for _ in dated_traces():
                pass
            stale_ids = []
    ages.sort()
    stale_rows = []
    if stale_ids:
        stale_rows = store.connection.execute(
            f"""
            SELECT nodes.id, content, timestamp, access_count, last_accessed
            FROM json_each(?) selected JOIN nodes ON nodes.id = selected.value
            WHERE {trace_where} ORDER BY selected.key
            """,
            [json.dumps(stale_ids), *trace_params],
        ).fetchall()

    counts = count_nodes(store, scope=normalized)
    trace_counts = counts["by_level"]["trace"]
    decay_pool = trace_counts["active"] + trace_counts["decayed"]
    return {
        "scope": normalized or "all",
        "window_hours": window_hours,
        "generated_at": now.isoformat().replace("+00:00", "Z"),
        "counts": counts,
        "activity": {
            "recall_total": feedback["recall_events"],
            "recall_in_window": recall_window,
            "remember_in_window": remember,
            "recall_to_remember_ratio": recall_window / remember if remember else None,
        },
        "dedup": _reference_duplicate_density(store, normalized),
        "staleness": {
            "decay_rate": trace_counts["decayed"] / decay_pool if decay_pool else 0.0,
            "age_seconds_p50": ages[round(0.5 * (len(ages) - 1))] if ages else None,
            "age_seconds_p90": ages[round(0.9 * (len(ages) - 1))] if ages else None,
            "top_stale": [{
                "id": str(row["id"]),
                "content_preview": str(row["content"])[:120],
                "timestamp": str(row["timestamp"]),
                "access_count": int(row["access_count"]),
                "last_accessed": str(row["last_accessed"]) if row["last_accessed"] else None,
            } for row in stale_rows],
        },
        "retrieval_policy": retrieval_policy_for_scope(store, normalized or "global"),
        "retrieval_skew": retrieval_skew_metrics(store, scope=normalized),
        "feedback_closure": feedback_closure_metrics(
            store, scope=normalized, window_hours=window_hours, cutoff=cutoff
        ),
        "feedback": feedback,
        "access": _reference_access(store, normalized),
        "storage": storage_metrics(store),
        "latency": None,
        "instructions": instructions_metrics(None, default_scope=store.config.default_scope),
    }


@pytest.mark.parametrize("populated", [False, True])
@pytest.mark.parametrize("scope", [None, "project:alpha", " alpha ", "project:absent"])
def test_status_and_stats_exact_population_parity(tmp_path, fixed_now, populated, scope):
    path = tmp_path / "population.sqlite3"
    with (_mixed_store(path) if populated else MemoryStore(path)) as store:
        assert memory_status(store, scope) == _reference_status(store, scope)
        assert memory_stats(store) == _reference_stats(store)
        normalized = resources.normalize_scope(scope) if scope else None
        assert duplicate_density(store, scope=normalized) == _reference_duplicate_density(
            store, normalized
        )
        assert access_metrics(store, scope=normalized) == _reference_access(store, normalized)


@pytest.mark.parametrize("scope", [None, "project:alpha", " alpha ", "project:absent"])
@pytest.mark.parametrize("window_hours", [1, 168])
@pytest.mark.parametrize("top_stale", [0, 5])
def test_health_exact_parity_on_dates_duplicates_and_window_edges(
    tmp_path, fixed_now, scope, window_hours, top_stale
):
    with _mixed_store(tmp_path / "health.sqlite3") as store:
        expected = _reference_health(
            store, scope, window_hours=window_hours, top_stale=top_stale
        )
        assert memory_health(
            store, scope=scope, window_hours=window_hours, top_stale=top_stale
        ) == expected


@pytest.mark.parametrize("limit", [0, 2, 20])
def test_recent_exact_parity(tmp_path, limit):
    with _mixed_store(tmp_path / "recent.sqlite3") as store:
        assert recent_interactions(store, limit=limit) == _reference_recent(store, limit)


def _queries(store: MemoryStore, call) -> list[str]:
    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        call()
    finally:
        store.connection.set_trace_callback(None)
    return statements


_NODES_READ = re.compile(r"\b(?:from|join)\s+nodes\b", re.IGNORECASE)


def _nodes_queries(store: MemoryStore, call) -> list[str]:
    return [sql for sql in _queries(store, call) if _NODES_READ.search(sql)]


def test_scoped_population_across_index_upgrade(tmp_path, fixed_now):
    path = tmp_path / "population.sqlite3"
    scope = "project:small"
    with MemoryStore(path) as store:
        # Grouping the alternating levels before AVG can change the last bit.
        for i, confidence in enumerate([2**-107, 0.5, 2**-54, 2**-107, 2**-107]):
            _insert_node(
                store, f"tie-{5-i}", scope=scope, level="concept" if i % 2 else "trace",
                confidence=confidence, timestamp="2025-01-01T00:00:00Z",
            )
        for level in ("trace", "schema", "future"):
            _insert_node(store, level, scope=scope, level=level, decayed=1, timestamp="")
        _insert_node(store, "foreign", scope="global", timestamp="2025-01-01T00:00:00Z")
        conn = store.connection
        conn.execute("DROP INDEX idx_nodes_nontrace_scope")
        conn.execute("CREATE INDEX idx_nodes_concepts_level_id ON nodes(level, id) "
                     "WHERE level IN ('concept', 'schema')")

    with ReadOnlyAuditStore.open_path(path) as old:
        expected = memory_status(old, scope)
        assert expected["counts"]["total"] == 8
        assert expected["counts"]["by_level"]["future"]["decayed"] == 1
        assert expected["coverage"] == coverage_summary(old, scope)
        assert expected["confidence"]["average"] == old.connection.execute(
            "SELECT AVG(confidence) FROM nodes NOT INDEXED WHERE scope = ? AND decayed = 0",
            (scope,),
        ).fetchone()[0]
        health = [memory_health(old, scope=s, top_stale=2) for s in (None, scope)]
        recent = recent_interactions(old)
        assert old.connection.total_changes == 0

    with MemoryStore(path) as store:
        conn = store.connection
        assert "idx_nodes_concepts_level_id" not in {
            row["name"] for row in conn.execute("PRAGMA index_list(nodes)")
        }
        assert recent_interactions(store) == recent
        for s, report in zip((None, scope), health):
            assert memory_health(store, scope=s, top_stale=2) == dict(
                report, storage=storage_metrics(store),
            )
        assert memory_status(store, scope) == expected
        conn.execute("ANALYZE nodes")
        assert memory_status(store, scope) == expected


def test_population_seeks_even_if_statistics_only_know_one_scope(tmp_path):
    with MemoryStore(tmp_path / "seeks.sqlite3") as store:
        conn = store.connection
        with store.transaction():
            for i in range(128):
                store.create_node(level="trace" if i % 2 else "concept", content=f"item {i}")
        for analyzed in (False, True):
            if analyzed:
                conn.execute("ANALYZE nodes")
            for call in (memory_status, memory_health):
                queries = _nodes_queries(store, lambda: call(store, scope="project:empty"))
                sql = next(q for q in queries if "AS trace_active" in q)
                plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql)]
                for index in ("idx_nodes_trace_scope", "idx_nodes_nontrace_scope"):
                    assert any(f"SEARCH nodes USING COVERING INDEX {index} " in p for p in plan), plan
                assert not any("SCAN nodes" in p for p in plan), plan


def test_consolidated_node_query_counts(tmp_path, fixed_now):
    # Retrieval floors probe nodes independently for vector and graph evidence.
    config = MemoryConfig(db_path=tmp_path / "counts.sqlite3", retrieval_policy_floors={})
    with _mixed_store(config) as store:
        with store.connection:
            store.connection.execute(
                "UPDATE nodes SET level = 'schema' WHERE id = 'unknown-level'"
            )
        for scope in ("project:alpha", None, "project:absent"):
            for top_stale in (0, 5):
                details = top_stale > 0 and scope != "project:absent"
                queries = [
                    " ".join(statement.lower().split())
                    for statement in _queries(
                        store,
                        lambda: memory_health(store, scope=scope, top_stale=top_stale),
                    )
                ]
                nodes = [query for query in queries if _NODES_READ.search(query)]
                assert len(nodes) == 2 + details
                assert sum("as remember_window" in query for query in nodes) == 1
                assert not any("confidence" in query for query in queries)
                assert sum(
                    "from recall_events" in query and "created_at" in query for query in queries
                ) == 1
                assert sum(
                    "last_accessed, rowid, content from nodes" in query for query in nodes
                ) == 1
                assert sum(
                    "join nodes on nodes.id = selected.value" in query for query in nodes
                ) == int(details)
        assert len(_nodes_queries(
            store, lambda: memory_status(store, "project:alpha")
        )) == 2
        assert len(_nodes_queries(store, lambda: memory_stats(store))) == 2
        assert len(_nodes_queries(
            store, lambda: duplicate_density(store, scope="project:alpha")
        )) == 1
        assert len(_nodes_queries(store, lambda: access_metrics(store))) == 1
        assert len(_nodes_queries(
            store, lambda: access_metrics(store, scope="project:alpha")
        )) == 2


@pytest.mark.parametrize("collision", [False, True])
def test_density_batches_distant_repeats_and_checks_exact_text(
    tmp_path, fixed_now, monkeypatch, collision,
):
    if collision:
        monkeypatch.setattr(health_audit, "hash", lambda text: 0, raising=False)
    with MemoryStore(tmp_path / "pairs.sqlite3") as store:
        texts = ["same", "other"] + ["я" * 100 + "\0" + str(i) for i in range(600)]
        with store.connection:
            store.connection.executemany(
                """
                INSERT INTO nodes(id, level, content, content_fingerprint, scope,
                                  timestamp, created_at, updated_at)
                VALUES (?, 'trace', ?, ?, 'project:alpha', '2025-01-01', '', '')
                """,
                ((str(i), text, str(i // len(texts))) for i, text in enumerate(texts * 12)),
            )
        store.connection.execute("PRAGMA query_only = ON")
        for scope in (None, "project:alpha"):
            expected = _reference_health(store, scope, window_hours=168, top_stale=5)
            assert memory_health(store, scope=scope) == expected
            assert duplicate_density(store, scope=scope) == expected["dedup"]
            queries = _nodes_queries(store, lambda: duplicate_density(store, scope=scope))
            # Further cycles through the same texts must stop rereading them.
            assert len(queries) < 20


@pytest.mark.parametrize("report", [duplicate_density, memory_health])
@pytest.mark.parametrize("failure", [False, True])
def test_density_finishes_in_the_scan_snapshot(tmp_path, report, failure):
    path = tmp_path / "snapshot.sqlite3"
    with MemoryStore(path) as writer, ReadOnlyAuditStore.open_path(path) as reader:
        assert writer.connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for i, text in enumerate(("a", "b", "a")):
            writer.create_node(
                node_id=str(i), level="trace", content=text * 200, context={"agent": str(i)},
            )
        conn = reader.connection
        conn.execute("PRAGMA query_only = ON")
        scanned = 0
        comparisons = []

        def interleave(cursor, values):
            nonlocal scanned
            row = sqlite3.Row(cursor, values)
            if "rowid" in row.keys() and "content" in row.keys():
                scanned += 1
                if scanned == 3:
                    with writer.connection:
                        writer.connection.execute("UPDATE nodes SET content = content || id")
            if row.keys() == ["content"]:
                comparisons.append(cursor)
                if failure:
                    raise sqlite3.OperationalError("comparison failed")
            return row

        conn.row_factory = interleave
        if failure:
            with pytest.raises(sqlite3.OperationalError, match="comparison failed"):
                report(reader)
        else:
            result = report(reader)
            assert result.get("dedup", result)["distinct_contents"] == 2
        assert scanned == 3
        assert len(comparisons) == 1
        with pytest.raises(sqlite3.ProgrammingError, match="closed cursor"):
            comparisons[0].fetchone()
        assert not conn.in_transaction
        conn.row_factory = sqlite3.Row
        assert duplicate_density(reader)["distinct_contents"] == 3
