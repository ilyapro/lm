"""Grouped evidence keeps its values and ends before the anchor observation."""

from contextlib import closing
import hashlib
import sqlite3
from types import SimpleNamespace
import weakref

import pytest

from living_memory import hubs
from living_memory.storage import recall_fingerprint


@pytest.fixture(params=["diagnostic", "runtime"])
def read_evidence(request):
    if request.param == "diagnostic":
        return hubs.hub_counts
    return lambda conn: hubs._full(conn, 3, hubs.store_revision(conn)).hubs


class ObservedCursor(sqlite3.Cursor):
    closed = False
    exhausted = False
    read = 0

    def __next__(self):
        if self.connection.failure == "iteration" and self.read == 1:
            raise sqlite3.OperationalError("grouped read failed")
        try:
            row = super().__next__()
        except StopIteration:
            self.exhausted = True
            raise
        self.read += 1
        return row

    def close(self):
        super().close()
        self.closed = True


class ObservedConnection(sqlite3.Connection):
    failure = None
    grouped = None
    anchors = None
    anchor_reads = 0
    before_anchors = None

    def execute(self, sql, parameters=()):
        if "GROUP BY m.node_id, m.recall_event_id" in sql:
            self.grouped = self.cursor(factory=ObservedCursor)
            return self.grouped.execute(sql, parameters)
        if "SELECT scope, fingerprint FROM query_anchors" in sql:
            assert self.grouped.closed and self.grouped.exhausted
            self.anchor_reads += 1
            if self.before_anchors is not None:
                self.before_anchors()
            if self.failure == "anchor":
                raise sqlite3.OperationalError("anchor read failed")
            self.anchors = self.cursor(factory=ObservedCursor)
            return self.anchors.execute(sql, parameters)
        return super().execute(sql, parameters)


def seed(conn, *, events=True, anchors=True, empty=False):
    conn.execute("CREATE TABLE recall_feedback_marks(node_id, recall_event_id, marked_at, accepted, mark)")
    if not empty:
        conn.executemany("INSERT INTO recall_feedback_marks VALUES (?, ?, ?, 1, 'irrelevant')", [
            (node, event, stamp)
            for node in ("n2", "n1")
            for event, stamp in (("e1", "2026-01-01"), ("e1", "2026-01-02"),
                                 ("e2", "2026-01-02"), ("missing", "2026-01-03"))
        ])
    if events:
        conn.execute("CREATE TABLE recall_events(id, query, scope, requested_scope)")
        conn.executemany("INSERT INTO recall_events VALUES (?, ?, ?, ?)", [
            ("e1", " Shared\t Вопрос ", " repo:one ", "project:requested"),
            ("e2", "Shared Вопрос", "project:one", None),
        ])
    if anchors:
        conn.execute("CREATE TABLE query_anchors(scope, fingerprint, id)")
        conn.execute("INSERT INTO query_anchors VALUES (?, ?, 'a1')", (
            "project:one", recall_fingerprint("Shared Вопрос", "project:one"),
        ))
    conn.commit()


@pytest.mark.parametrize("events,anchors", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("before", [None, "2026-01-03"])
def test_grouped_values_order_cutoff_and_optional_tables(events, anchors, before):
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn, events=events, anchors=anchors)
        count = (2 if events else 3) - (before is not None)
        expected = [
            hubs.HubCount(node, count, count, 4 if before is None else 3,
                          "2026-01-01", 0, 0, count >= 2)
            for node in ("n1", "n2")
        ]
        assert hubs.hub_counts(conn, min_queries=2, before=before) == expected
        assert conn.grouped.closed and conn.grouped.exhausted
        assert conn.anchor_reads == int(events and anchors)
        assert not conn.in_transaction
        if before is None:
            cache = hubs._full(conn, 2, hubs.store_revision(conn))
            assert list(cache.hubs.items()) == [
                (item.node_id, item.first_irrelevant_at) for item in expected if item.hub
            ]
            assert not conn.in_transaction


@pytest.mark.parametrize("missing_marks,events", [(True, True), (False, True), (False, False)])
def test_empty_skips_anchor_observation(missing_marks, events, read_evidence):
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn, events=events, empty=True)
        if missing_marks:
            conn.execute("DROP TABLE recall_feedback_marks")
        conn.failure = "anchor"
        assert not read_evidence(conn)
        assert conn.anchor_reads == 0
        assert conn.grouped is None or conn.grouped.closed


@pytest.mark.parametrize("events,failure", [(True, "iteration"), (False, "iteration"), (True, "anchor")])
def test_cursor_closes_on_read_error_and_cache_fails_open(monkeypatch, events, failure, read_evidence):
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn, events=events)
        conn.failure = failure
        with pytest.raises(sqlite3.OperationalError, match="read failed"):
            read_evidence(conn)
        assert conn.grouped.closed
        monkeypatch.setenv("LM_HUB_SUPPRESSION_FACTOR", "0.2")
        store = SimpleNamespace(connection=conn)
        assert hubs.hub_demotions(store) == {}
        assert not hasattr(store, "_hub_suppression_cache")
        assert conn.grouped.closed
        conn.failure = None
        assert hubs.hub_counts(conn)


def test_event_values_released_before_positive_evidence(read_evidence):
    class Query(str):
        pass

    with closing(sqlite3.connect(":memory:")) as conn:
        seed(conn)
        conn.execute("INSERT INTO recall_feedback_marks VALUES ('n1', 'other', 'now', 1, 'irrelevant')")
        conn.execute("INSERT INTO recall_feedback_marks VALUES ('n1', 'e1', 'now', 1, 'used')")
        queries = []
        checked = []

        def observe(cursor, row):
            if len(row) == 3 and cursor.description[1][0] == "query":
                query = Query(row[1])
                queries.append(weakref.ref(query))
                return row[0], query, row[2]
            if cursor.description[0][0] == "node_id" and len(row) <= 2:
                assert queries and all(ref() is None for ref in queries)
                checked.append(row[0])
            return row

        conn.row_factory = observe
        read_evidence(conn)
        assert checked == ["n1"]


@pytest.mark.parametrize("size", [256, 257])
def test_batched_identities_and_legacy_node_keys(monkeypatch, size):
    with closing(sqlite3.connect(":memory:")) as conn:
        seed(conn, empty=True)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 16)
        conn.executemany("INSERT INTO recall_events VALUES (?, ?, 'global', NULL)",
                         [(i, f"question {i}") for i in range(size)])
        conn.execute("INSERT INTO recall_events VALUES (-1, 'unused', 'invalid:scope', NULL)")
        conn.executemany("INSERT INTO recall_feedback_marks VALUES (?, ?, ?, 1, 'irrelevant')",
                         [(1, 0, "b"), (2, 1, "b")] + [("1", i, "a") for i in range(1, size)])
        # Only the first two questions have the same exact scoped identity.
        conn.execute("INSERT INTO query_anchors VALUES ('global', 'shared', 'a2')")
        conn.execute("INSERT INTO query_anchors VALUES ('project:other', 'other', 'a3')")

        def identity(query, scope):
            return query, "shared" if query in ("question 0", "question 1") else "other"

        monkeypatch.setattr(hubs, "recall_query_identity", identity)
        statements = []
        conn.set_trace_callback(statements.append)
        assert hubs.hub_counts(conn, min_queries=size) == [
            hubs.HubCount("1", size - 1, size, size, "a", 0, 0, False),
            hubs.HubCount("2", 1, 1, 1, "b", 0, 0, False),
        ]
        assert sum("FROM recall_events" in sql for sql in statements) == (16 if size == 256 else 1)
        assert list(hubs._full(conn, size - 1, hubs.store_revision(conn)).hubs.items()) == [("1", "a")]


@pytest.mark.parametrize("scope", [None, "", " repo:Ё\0 "])
@pytest.mark.parametrize("query,collapsed", [
    ("  Ё\u00a0\tΣ\0\ne\u0301\u2003", "Ё Σ\0 e\u0301"),
    ("\r\n\t ", ""),
    (17, "17"),
    (2.5, "2.5"),
    (b"bytes", "b'bytes'"),
])
def test_exact_query_identity_bytes(query, collapsed, scope):
    payload = (collapsed + "\n" + (scope or "")).encode("utf-8")
    expected = hashlib.sha256(payload).hexdigest()
    assert hubs.recall_query_identity(query, scope) == (collapsed, expected)
    assert recall_fingerprint(query, scope) == expected


def test_raw_values_reach_identity_after_anchors(monkeypatch):
    values = [" Equal\té ", " Equal\té ", "Equal é", "equal é", "Equal e\u0301", 17, 2.5, b"bytes", "Equal é\0", None]
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn, empty=True)
        conn.execute("DELETE FROM recall_events")
        for index, query in enumerate(values):
            conn.execute("INSERT INTO recall_events VALUES (?, ?, 'global', 'project:requested')", (index, query))
            conn.execute("INSERT INTO recall_feedback_marks VALUES ('n', ?, 'stamp', 1, 'irrelevant')", (index,))
        conn.commit()
        seen = []
        original = hubs.recall_query_identity

        def identity(query, scope):
            assert conn.anchor_reads == 1 and conn.grouped.closed
            assert conn.anchors.exhausted and conn.anchors.closed
            seen.append(query)
            assert scope == "global"
            return original(query, scope)

        monkeypatch.setattr(hubs, "recall_query_identity", identity)
        assert hubs.hub_counts(conn) == [hubs.HubCount("n", 8, 8, 10, "stamp", 0, 0, True)]
        assert seen == values[:-1]
        assert [type(value) for value in seen] == [type(value) for value in values[:-1]]
        assert seen[0] is seen[1]


@pytest.mark.parametrize("custom", [False, True])
def test_string_subclasses_and_custom_values_are_not_hashed(monkeypatch, custom):
    conversions = []

    class Text(str):
        __hash__ = None

    class Value:
        __hash__ = None

        def __str__(self):
            conversions.append(self)
            return "Shared Вопрос"

    value = Value() if custom else Text("Shared Вопрос")
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn)

        def row_factory(cursor, row):
            if len(row) == 3 and row[1] is not None:
                return (row[0], value, row[2])
            return row

        conn.row_factory = row_factory
        original = hubs.recall_query_identity
        seen = []

        def identity(query, scope):
            seen.append(query)
            return original(query, scope)

        monkeypatch.setattr(hubs, "recall_query_identity", identity)
        assert len(hubs.hub_counts(conn)) == 2
        assert len(seen) == 2 and all(query is value for query in seen)
        if custom:
            assert conversions == seen


def test_anchor_error_precedes_scope_normalization(read_evidence):
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn)
        conn.execute("UPDATE recall_events SET scope = 'unsupported:scope'")
        conn.failure = "anchor"
        with pytest.raises(sqlite3.OperationalError, match="anchor read failed"):
            read_evidence(conn)
        conn.failure = None
        with pytest.raises(ValueError, match="unsupported scope"):
            read_evidence(conn)
        assert conn.grouped.closed


def test_wal_anchor_drop_between_statements_is_observed(tmp_path, read_evidence):
    path = tmp_path / "hubs.sqlite3"
    with closing(sqlite3.connect(path, factory=ObservedConnection)) as conn:
        seed(conn)
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        conn.execute("PRAGMA query_only=1")

        def drop_anchors():
            with closing(sqlite3.connect(path, timeout=1)) as writer:
                writer.execute("DROP TABLE query_anchors")
                writer.commit()

        conn.before_anchors = drop_anchors
        with pytest.raises(sqlite3.OperationalError, match="no such table: query_anchors"):
            read_evidence(conn)
        assert conn.grouped.closed and conn.grouped.exhausted
        assert conn.anchor_reads == 1 and not conn.in_transaction


@pytest.mark.parametrize("min_queries", [0, 1, 3, 5])
def test_runtime_finalizes_only_hubs_in_diagnostic_order(monkeypatch, min_queries):
    with closing(sqlite3.connect(":memory:", factory=ObservedConnection)) as conn:
        seed(conn, empty=True)
        conn.execute("DELETE FROM recall_events")
        conn.executemany("INSERT INTO recall_events VALUES (?, ?, 'global', NULL)", [
            (f"e{i}", f"question {i}") for i in range(4)
        ])
        conn.execute("CREATE TABLE recall_credit_ledger(node_id, credited_at, basis)")
        conn.execute("CREATE TABLE recall_explicit_credit(node_id, credited_at)")
        for node, count in (("used", 4), ("small", 1), ("repeat", 3), ("top", 4),
                            ("tie-a", 3), ("tie-b", 3), ("grounded", 4), ("explicit", 4)):
            conn.executemany("INSERT INTO recall_feedback_marks VALUES (?, ?, '2026-01-01', 1, 'irrelevant')",
                             [(node, f"e{i}") for i in range(count)])
        conn.executemany("INSERT INTO recall_feedback_marks VALUES ('repeat', 'e0', '2026-01-02', 1, 'irrelevant')",
                         [(), ()])
        conn.execute("INSERT INTO recall_feedback_marks VALUES ('used', 'e0', '2025-01-01', 1, 'used')")
        conn.execute("INSERT INTO recall_feedback_marks VALUES ('top', 'e0', '2026-01-02', 0, 'used')")
        conn.execute("INSERT INTO recall_feedback_marks VALUES ('small', 'e1', '2026-01-02', 0, 'irrelevant')")
        conn.execute("INSERT INTO recall_credit_ledger VALUES ('grounded', '2026-01-01', 'grounded')")
        conn.execute("INSERT INTO recall_explicit_credit VALUES ('explicit', '2026-01-02')")
        conn.execute("INSERT INTO recall_credit_ledger VALUES ('top', '2026-01-02', 'lookup')")
        conn.execute("INSERT INTO recall_credit_ledger VALUES ('top', '2025-01-01', 'grounded')")
        conn.commit()

        diagnostic = hubs.hub_counts(conn, min_queries=min_queries)
        assert diagnostic == [
            hubs.HubCount(node, count, count, marks, "2026-01-01", used, credits,
                          count >= max(1, min_queries) and not used and not credits)
            for node, count, marks, used, credits in (
                ("explicit", 4, 4, 0, 1), ("grounded", 4, 4, 0, 1),
                ("top", 4, 4, 0, 0), ("used", 4, 4, 1, 0),
                ("repeat", 3, 5, 0, 0), ("tie-a", 3, 3, 0, 0),
                ("tie-b", 3, 3, 0, 0), ("small", 1, 1, 0, 0),
            )
        ]
        selected = [item for item in diagnostic if item.hub]
        assert list(hubs.hub_ids(conn, min_queries=min_queries).items()) == [
            (item.node_id, item.distinct_anchors) for item in selected
        ]
        constructed = []
        original = hubs.HubCount

        def count_record(**kwargs):
            record = original(**kwargs)
            constructed.append(record)
            return record

        monkeypatch.setattr(hubs, "HubCount", count_record)
        cache = hubs._full(conn, min_queries, hubs.store_revision(conn))
        assert list(cache.hubs.items()) == [
            (item.node_id, item.first_irrelevant_at) for item in selected
        ]
        assert sorted(constructed, key=lambda item: item.node_id) == sorted(selected, key=lambda item: item.node_id)
        assert not conn.in_transaction
