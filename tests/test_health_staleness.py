"""Native health staleness contract and lazy SQLite cursor lifetime."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from datetime import UTC, datetime

import pytest
from fastmcp import Client

from living_memory import resources
from living_memory.config import MemoryConfig
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore


@pytest.fixture
def frozen_clock(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 29, 12, tzinfo=UTC)

    monkeypatch.setattr(resources, "datetime", Clock)
    return Clock


@pytest.mark.parametrize("timezone,naive_age", [("UTC", 2 * 86400), ("Etc/GMT-7", 2 * 86400 + 7 * 3600)])
@pytest.mark.parametrize("reverse_scan", [False, True])
def test_native_health_staleness_matches_frozen_oracle(
    tmp_path, monkeypatch, frozen_clock, timezone, naive_age, reverse_scan,
):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    with monkeypatch.context() as clock_env:
        clock_env.setenv("TZ", timezone)
        time.tzset()
        try:
            _check_native_health(tmp_path, naive_age, reverse_scan)
        finally:
            clock_env.undo()
            time.tzset()


def _check_native_health(tmp_path, naive_age, reverse_scan):
    server = create_mcp_server(
        config=MemoryConfig(db_path=tmp_path / "native.sqlite3"), expose_operator_tools=True,
    )
    store = server.memory_store
    old = "2026-09-29T12:00:00Z"
    # Ages are fixture facts, independent of the production parser and selection.
    fixtures = [
        ("z-tie", old, None, 30 * 86400, "project:alpha", "trace", False),
        ("a-tie", old, "", 30 * 86400, "project:alpha", "trace", False),
        ("never", "2026-10-19T12:00:00Z", None, 10 * 86400, "project:alpha", "trace", False),
        ("naive", old, "2026-10-27T12:00:00", naive_age, "project:alpha", "trace", False),
        ("offset", "invalid", "2026-10-28T17:00:00+05:00", 86400, "project:alpha", "trace", False),
        ("future", old, "2026-10-30T12:00:00Z", 0, "project:alpha", "trace", False),
        ("invalid-access", old, "invalid", None, "project:alpha", "trace", False),
        ("blank-access", old, " ", None, "project:alpha", "trace", False),
        ("invalid-created", "invalid", None, None, "project:alpha", "trace", False),
        ("missing", "", None, None, "project:alpha", "trace", False),
        ("foreign", old, None, 30 * 86400, "project:beta", "trace", False),
        ("global", old, None, 30 * 86400, "global", "trace", False),
        ("concept", old, None, 30 * 86400, "project:alpha", "concept", False),
        ("decayed", old, None, 30 * 86400, "project:alpha", "trace", True),
    ]
    try:
        for node_id, created, accessed, age, scope, level, decayed in fixtures:
            store.create_node(node_id=node_id, level=level, content=node_id * 130,
                              context={"scope": scope})
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET timestamp=?, last_accessed=?, access_count=3, decayed=? WHERE id=?",
                    (created, accessed, decayed, node_id),
                )
        conn = store.connection
        conn.execute(f"PRAGMA reverse_unordered_selects = {int(reverse_scan)}")
        before = list(conn.iterdump())
        changes = conn.total_changes
        conn.execute("PRAGMA query_only = ON")

        async def check():
            async with Client(server) as client:
                for scope in ("project:alpha", None, "global", "project:empty"):
                    clause = " AND scope = ?" if scope else ""
                    # SQLite's actual input order is the tie contract, not ID order.
                    order = [row[0] for row in conn.execute(
                        "SELECT id, timestamp, last_accessed FROM nodes WHERE level = 'trace' AND decayed = 0" + clause,
                        [scope] if scope else [],
                    )]
                    facts = {row[0]: row for row in fixtures}
                    eligible = [node_id for node_id in order if facts[node_id][3] is not None]
                    ranked = sorted(eligible, key=lambda node_id: -facts[node_id][3])
                    ages = sorted(facts[node_id][3] for node_id in eligible)
                    expected_p50 = ages[round((len(ages) - 1) / 2)] if ages else None
                    expected_p90 = ages[round(9 * (len(ages) - 1) / 10)] if ages else None
                    for limit in (0, 1, 2, 5, 6, 100):
                        response = await client.call_tool("memory_health", {"scope": scope, "top_stale": limit})
                        assert not response.is_error
                        stale = response.data["staleness"]
                        selected = ranked[:limit]
                        assert stale["age_seconds_p50"] == expected_p50
                        assert stale["age_seconds_p90"] == expected_p90
                        assert stale["top_stale"] == [
                            {"id": node_id, "content_preview": (node_id * 130)[:120],
                             "timestamp": facts[node_id][1], "access_count": 3,
                             "last_accessed": facts[node_id][2] or None}
                            for node_id in selected
                        ]
                error = await client.call_tool("memory_health", {"top_stale": -1}, raise_on_error=False)
                assert error.is_error
                assert "top_stale must be >= 0" in error.content[0].text

        asyncio.run(check())
        assert conn.total_changes == changes
        assert list(conn.iterdump()) == before
    finally:
        store.close()


@pytest.mark.parametrize("bad_count, error", [
    ("'invalid'", ValueError),
    ("CAST(x'ff' AS TEXT)", sqlite3.OperationalError),
    ("x'ff'", ValueError),
])
def test_health_previews_and_only_selected_counts(tmp_path, frozen_clock, bad_count, error):
    with MemoryStore(tmp_path / "previews.sqlite3") as store:
        text = "я" * 50 + "\0" + "🙂" * 100
        blob = b"abc\x00\xff" * 100 + b"'"
        conn = store.connection
        with conn:
            conn.executemany(
                """
                INSERT INTO nodes(id, level, content, timestamp, created_at, updated_at)
                VALUES (?, 'trace', ?, ?, '', '')
                """,
                [("young", "young", "2026-10-28"), ("text", text, "2026-10-27"),
                 ("blob", blob, "2026-10-26")],
            )
            conn.execute(f"UPDATE nodes SET access_count = {bad_count} WHERE id = 'young'")
            conn.execute("UPDATE nodes SET access_count = '٣' WHERE id = 'text'")
        conn.execute("PRAGMA query_only = ON")
        assert resources.memory_health(store, top_stale=0)["staleness"]["top_stale"] == []
        rows = resources.memory_health(store, top_stale=2)["staleness"]["top_stale"]
        assert [(r["id"], r["content_preview"], r["access_count"]) for r in rows] == [
            ("blob", str(blob)[:120], 0), ("text", text[:120], 3),
        ]
        with pytest.raises(error):
            resources.memory_health(store, top_stale=3)
        assert not conn.in_transaction


@pytest.mark.parametrize("limit", [0, 2])
@pytest.mark.parametrize("failure", [None, "iteration", "parse", "timestamp"])
def test_health_date_cursor_closes_on_success_and_failure(
    tmp_path, monkeypatch, frozen_clock, limit, failure,
):
    with MemoryStore(tmp_path / "cursor.sqlite3") as store:
        for i in range(3):
            store.create_node(node_id=str(i), level="trace", content=f"trace {i}")
        conn = store.connection
        cursors = []
        reads = []

        class Cursor:
            def __init__(self, cursor):
                self.cursor = cursor
                cursors.append(cursor)

            def __iter__(self):
                return self

            def __next__(self):
                if failure == "iteration" and reads:
                    raise RuntimeError("date iteration failed")
                row = next(self.cursor)
                reads.append(row["id"])
                return row

            def fetchall(self):
                pytest.fail("date rows must be consumed lazily")

            def close(self):
                self.cursor.close()

        class Connection:
            def __getattr__(self, name):
                return getattr(conn, name)

            def execute(self, sql, params=()):
                cursor = conn.execute(sql, params)
                return Cursor(cursor) if "SELECT id, timestamp, last_accessed" in sql else cursor

        monkeypatch.setattr(MemoryStore, "connection", property(lambda self: Connection()))
        if limit == 0:
            monkeypatch.setattr(resources.heapq, "heappush", lambda *a, **kw: pytest.fail("zero must not rank IDs"))
        if failure in {"parse", "timestamp"}:
            class BrokenDate:
                def timestamp(self):
                    raise ValueError("timestamp failed")

            def parse(value):
                if failure == "parse":
                    raise OverflowError("parse failed")
                return BrokenDate()

            monkeypatch.setattr(frozen_clock, "fromisoformat", parse)
        before = list(conn.iterdump())
        conn.execute("PRAGMA query_only = ON")
        if failure:
            error = {"iteration": RuntimeError, "parse": OverflowError, "timestamp": ValueError}[failure]
            with pytest.raises(error, match="failed"):
                resources.memory_health(store, top_stale=limit)
        else:
            resources.memory_health(store, top_stale=limit)
            assert len(reads) == 3
        assert len(cursors) == 1
        with pytest.raises(sqlite3.ProgrammingError, match="closed cursor"):
            cursors[0].fetchone()
        assert list(conn.iterdump()) == before


def test_native_health_reads_one_trace_population(tmp_path, monkeypatch, frozen_clock):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    path = tmp_path / "health.sqlite3"
    server = create_mcp_server(config=MemoryConfig(db_path=path), expose_operator_tools=True)
    scope = "project:alpha"
    args = {"level": "trace", "context": {"scope": scope}}
    with server.memory_store as reader, MemoryStore(path) as writer:
        reader.create_node(node_id="first", content="first", timestamp="2026-10-28T12:00:00Z", **args)
        assert reader.connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        reader.connection.execute("PRAGMA query_only = ON")
        committed = []
        storage_transactions = []

        def interleave(sql):
            if "SELECT id, timestamp, last_accessed, rowid, content" in sql and not committed:
                node = writer.create_node(node_id="second", content="second", timestamp="2026-10-27T12:00:00Z", **args)
                committed.append(node.id)
            if sql == "PRAGMA page_count":
                storage_transactions.append(reader.connection.in_transaction)

        reader.connection.set_trace_callback(interleave)

        async def check():
            async with Client(server) as client:
                for ids in (["first"], ["second", "first"]):
                    response = await client.call_tool("memory_health", {"scope": scope})
                    report = response.data
                    assert committed == ["second"]
                    assert (
                        report["dedup"]["total_traces"],
                        report["counts"]["by_level"]["trace"]["active"],
                        [row["id"] for row in report["staleness"]["top_stale"]],
                    ) == (len(ids), len(ids), ids)
                    assert report["activity"]["remember_in_window"] == len(ids)
                    assert report["access"]["active_traces"]["total"] == len(ids)
                    assert report["dedup"]["distinct_contents"] == len(ids)
                    assert report["staleness"]["age_seconds_p50"] == 86400
                    assert report["staleness"]["age_seconds_p90"] == len(ids) * 86400

        asyncio.run(check())
        assert storage_transactions == [False, False]
