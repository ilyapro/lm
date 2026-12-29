"""Explicit feedback on a map member follows the returned version and query."""

import asyncio
import sqlite3

from fastmcp import Client
from fastmcp.exceptions import ToolError
import pytest

from living_memory import feedback, storage as storage_module
from living_memory.irrelevance import list_query_irrelevance
from living_memory.server import create_mcp_server
from living_memory.storage import RecallWork
from test_recall_map_work import SCOPE, recall, seed, verdict


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_DELIVERY_SESSION_DEDUP": "0",
        "LM_EXPLICIT_FEEDBACK_POLICY": "credit",
    }.items():
        monkeypatch.setenv(key, value)
    clock = ["2026-01-01T12:00:00Z"]
    monkeypatch.setattr(storage_module, "_utc_now", lambda: clock[0])
    mcp = create_mcp_server(tmp_path / "memory.sqlite3")
    try:
        seed(mcp.memory_store)
        yield mcp, mcp.memory_store, clock
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()


async def call(client, tool, **arguments):
    return (await client.call_tool(tool, arguments)).data


def member(response):
    node_id = response["recall_map"]["clusters"][0]["medoid"]["node_id"]
    assert node_id not in {entry["id"] for entry in response["results"]}
    return node_id


@pytest.mark.parametrize("source", ["A", "B", "ordinary", "unknown", "foreign", "failed"])
def test_shared_medoid_reopens_only_the_read_work(runtime, source):
    mcp, store, _ = runtime

    async def scenario():
        async with Client(mcp) as client, Client(mcp) as other:
            shown = {}
            for task in "AB":
                reader = other if source == "foreign" and task == "A" else client
                for _ in range(3):
                    shown[task] = await recall(reader, ambient_context={"task": task})
                assert verdict(store, task=task).streak == 3
            node_id = member(shown["A"])
            assert node_id == member(shown["B"])

            origin = shown["B" if source == "B" else "A"]
            event = origin["recall_event_id"]
            if source == "ordinary":
                event = None
            elif source == "unknown":
                event = "unknown"
            if source == "failed":
                store.connection.execute("""CREATE TEMP TRIGGER reject_map_read BEFORE INSERT
                    ON recall_map_reads BEGIN SELECT RAISE(ABORT, 'unavailable'); END""")
            read = await call(client, "memory_lookup", node_id=node_id, map_event_id=event)
            entry, = read["results"]
            assert entry["id"] == node_id
            example = origin["recall_map"]["clusters"][0]["medoid"]["example"]
            assert entry["content"] == store.get_node(node_id).content
            assert entry["content"].startswith(example.removesuffix("…"))
            assert ("feedback_ref" in entry) == (source in ("A", "B"))

            for task in "AB":
                followed = task == ("A" if source == "A" else "B")
                assert verdict(store, task=task).streak == (0 if followed else 3)
                response = await recall(client, ambient_context={"task": task})
                payload = response["recall_map"]
                assert bool(payload["clusters"]) == followed
                assert payload.get("curtailed", False) != followed

    asyncio.run(scenario())


@pytest.mark.parametrize("at,streak", [("12:00:00", 0), ("12:00:01", 3)])
def test_confirmed_read_keeps_offer_window_across_node_changes(runtime, monkeypatch, at, streak):
    mcp, store, clock = runtime
    monkeypatch.setenv("LM_LOOKUP_CREDIT_WINDOW_SECONDS", "90000")

    async def scenario():
        async with Client(mcp) as client:
            for _ in range(3):
                shown = await recall(client, ambient_context={"task": "A"})
            node_id = member(shown)
            await recall(client, ambient_context={"task": "B"})
            clock[0] = f"2026-01-02T{at}Z"
            read = await call(client, "memory_lookup", node_id=node_id, map_event_id=shown["recall_event_id"])
            ref = read["results"][0]["feedback_ref"]
            store.update_node(node_id, level="concept")
            store.update_node(node_id, content="Changed after the read.")
            assert verdict(store, task="A").streak == streak
            marked = await recall(client, "amber", used=[ref])
            assert marked["feedback_marks"]["by_reason"] == {"not_delivered": 1}

    asyncio.run(scenario())


def test_mixed_lookup_selects_work_per_request_and_returned_medoid(runtime):
    mcp, store, clock = runtime

    async def scenario():
        async with Client(mcp) as client:
            first = await recall(client, "cobalt", ambient_context={"task": "A"})
            second = await recall(client, "amber", ambient_context={"task": "B"})
            a, b = member(first), member(second)
            assert b not in {c["medoid"]["node_id"] for c in first["recall_map"]["clusters"]}
            ids = [a, b, "missing"]
            read = await call(client, "memory_lookup", node_ids=ids, map_event_id=first["recall_event_id"])
            assert [r["id"] for r in read["results"] if "feedback_ref" in r] == [a]
            assert read["missing"] == ["missing"]

            def lookups(task):
                rows = store.recall_work_followups(RecallWork.resolve(SCOPE, task=task),
                                                   since=clock[0], medoid_ids=ids)
                return sorted(row["node_ids"][0] for row in rows if row["event_id"] is None)

            assert lookups("A") == [a]
            assert lookups("B") == sorted([b, "missing"])
            await call(client, "memory_lookup", node_id=a)
            assert lookups("A") == [a]
            assert lookups("B") == sorted(ids)

    asyncio.run(scenario())


@pytest.mark.parametrize("corrupt", [None, "foreign", "required"])
def test_mixed_marks_read_only_the_winning_event_per_pass(runtime, monkeypatch, corrupt):
    mcp, store, _ = runtime

    async def read(client, query):
        shown = await recall(client, query)
        target = member(shown)
        event = shown["recall_event_id"]
        lookup = await call(client, "memory_lookup", node_id=target, map_event_id=event)
        entry, = lookup["results"]
        assert entry["content"] == store.get_node(target).content
        return event, shown["results"][0]["id"], target, entry["feedback_ref"]

    async def scenario():
        async with Client(mcp) as client, Client(mcp) as other:
            event, ranked, medoid, ref = await read(client, "cobalt")
            foreign, _, rejected, wrong = await read(other, "amber")
            if corrupt:
                with store.transaction():
                    store.connection.execute(
                        "UPDATE recall_events SET query = CAST(X'FF' AS TEXT) WHERE id = ?",
                        (event if corrupt == "required" else foreign,),
                    )
            texts = []

            def observe(cursor, values):
                row = sqlite3.Row(cursor, values)
                if "query" in row.keys() and "fingerprint" not in row.keys():
                    texts.append(row["query"])
                return row

            with monkeypatch.context() as patch:
                patch.setattr(store.connection, "row_factory", observe)
                result = await recall(client, "amber", used=[ranked, ref], irrelevant=[wrong])
            assert result["results"]
            audit = [tuple(row) for row in store.connection.execute(
                "SELECT node_id, recall_event_id, rank, reject_reason FROM recall_feedback_marks ORDER BY id"
            )]
            if corrupt == "required":
                assert result["feedback_marks"]["by_reason"] == {"unconfirmed": 3}
                assert audit == [(target, "", None, "unconfirmed") for target in (ranked, medoid, rejected)]
                assert not store.credited_node_ids(event)
                assert not store.count_query_anchors()
                return

            # Missing anchor, guarded revalidation, current header. The writer needs no query.
            assert texts == ["cobalt"] * 3
            assert result["feedback_marks"] == {
                "accepted": 2, "dropped": 1, "by_reason": {"not_delivered": 1},
            }
            assert audit == [(ranked, event, 0, None), (medoid, event, None, None),
                             (rejected, "", None, "not_delivered")]
            assert store.credited_node_ids(event) == {ranked, medoid}
            assert store.get_node(ranked).usefulness_score > 0
            assert store.get_node(medoid).usefulness_score == 0
            anchor, = store.list_query_anchors(scope=SCOPE)
            assert anchor.query == "cobalt"
            assert {edge.target_id for edge in store.list_query_anchor_edges(anchor_id=anchor.id)} == {ranked, medoid}
            assert not list_query_irrelevance(store)

    asyncio.run(scenario())


READER = {"session_id": "session", "scope": SCOPE, "agent": "agent", "task": "task"}


def issue(runtime, query, texts):
    _, store, clock = runtime
    nodes = [store.append_trace(text, {"scope": SCOPE}) for text in texts]
    event = store.record_recall_event(
        query=query, scope=SCOPE, ambient_context={**READER, "transport_session_id": "reader"},
        recall_map={"clusters": [{"medoid": {"node_id": node.id}} for node in nodes]},
    )
    ids = [node.id for node in nodes]
    lookup = store.record_lookup_event(ids, transport_session_id="reader")
    refs = feedback.map_feedback_refs(
        store, event.id, lookup,
        [{"id": n.id, "scope": SCOPE, "content": n.content} for n in nodes], "reader", clock[0],
    )
    return event, dict.fromkeys(ids, lookup), list(refs.values())


@pytest.fixture
def receipts(runtime):
    return issue(runtime, "  shared query  ", ["first", "second"])


def check_selection(runtime, monkeypatch, used, irrelevant, expected, prefix, transport="reader"):
    """Check both readers and the audit against facts from the issuing calls."""
    _, store, clock = runtime
    options = dict(used=used, irrelevant=irrelevant, transport_session_id=transport, context=READER)
    visited = []

    def observe(cursor, values):
        row = sqlite3.Row(cursor, values)
        if "event_rowid" in row.keys():
            visited.append(row["id"])
        return row

    with monkeypatch.context() as patch:
        patch.setattr(store.connection, "row_factory", observe)
        queries = feedback._feedback_queries(
            store, **options, occurred_at=clock[0], lookup_ids=None, trace_content=None, trace_context=None,
        )
        assert visited == prefix
        visited.clear()
        marks = feedback.resolve_explicit_marks(store, **options)
        assert visited == prefix

    texts = {}
    for i, (mark, (node, event, rank, reason)) in enumerate(zip(marks, expected, strict=True)):
        assert (mark.node_id, mark.accepted, mark.reject_reason, mark.rank) == (node, bool(event), reason, rank)
        assert mark.result == (event.results[rank] if rank is not None else {})
        if event:
            assert (mark.event.id, mark.event.scope, mark.event.query) == (event.id, event.scope, event.query)
            texts.setdefault(event.id, event.query if i < len(used) else event.query.strip())
        else:
            assert mark.event is None
    assert list(queries.values()) == list(texts.values())
    applied = feedback.apply_explicit_marks(
        store, **options, via_tool="memory_recall", source_id="carrier", resolved=marks,
        preparation={key: [1., 0.] for key in queries},
    )
    assert len(applied.mark_ids) == len(expected)
    audit = store.connection.execute(
        "SELECT node_id, recall_event_id, rank, reject_reason FROM recall_feedback_marks ORDER BY id"
    )
    assert [tuple(row) for row in audit] == [
        (node, event.id if event else "", rank, reason) for node, event, rank, reason in expected
    ]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_newest_map_reads_stop_at_the_first_event(runtime, receipts, monkeypatch, count):
    _, store, _ = runtime
    event, reads, refs = receipts
    with store.transaction():
        store.connection.executemany(
            """INSERT INTO recall_events(id, query, created_at, transport_session_id, session_id)
               VALUES (?, 'older', '2026-01-01', 'reader', 'session')""",
            ((str(i),) for i in range(199)),
        )
    if count:
        expected = [(node, event, None, None) for node in list(reads)[:count]]
        check_selection(runtime, monkeypatch, refs[:count], [], expected, [event.id])
    else:
        check_selection(runtime, monkeypatch, ["map-read:missing:x"], [], [("x", None, None, "not_delivered")], [])


@pytest.mark.parametrize("ranked_first", [False, True])
def test_one_scan_until_both_kinds_of_delivery_are_settled(runtime, monkeypatch, ranked_first):
    _, store, _ = runtime
    store.record_recall_event(query="unused", scope=SCOPE, ambient_context={"transport_session_id": "reader"})
    node = store.append_trace("ranked", READER)

    def ranked():
        return store.record_recall_event(
            query="ranked", scope=SCOPE, ambient_context={**READER, "transport_session_id": "previous"},
            results=[{"node_id": "other"}, {"node_id": node.id, "graph_score": .4}],
        )

    if ranked_first:
        item = ranked()
    shared, (a, b), (first, second) = issue(runtime, "  shared  ", ["first", "second"])
    if not ranked_first:
        item = ranked()
    newest, (c,), (third,) = issue(runtime, "newest", ["third"])
    prefix = [shared.id, item.id] if ranked_first else [item.id, shared.id]
    check_selection(runtime, monkeypatch, [second, node.id, third, third], [first], [
        (b, shared, None, None), (node.id, item, 1, None), (c, newest, None, None),
        (c, None, None, "duplicate"), (a, shared, None, None),
    ], [newest.id, *prefix])


@pytest.mark.parametrize("case", ["missing", "content", "scope", "lookup", "event", "conflict"])
def test_unusable_references_do_not_extend_the_scan(runtime, receipts, monkeypatch, case):
    _, store, _ = runtime
    old, (a, _), (first, _) = receipts
    new, (c,), (third,) = issue(runtime, "new", ["third"])
    db = store.connection
    if case == "missing":
        first = f"map-read:missing:{a}"
    elif case == "content":
        store.update_node(a, level="concept")
        store.update_node(a, content="replaced")
    elif case == "scope":
        db.execute("UPDATE recall_map_reads SET scope = 'project:other' WHERE node_id = ?", (a,))
    elif case == "lookup":
        db.execute("UPDATE recall_lookup_events SET occurred_at = '2020-01-01' WHERE node_id = ?", (a,))
    elif case == "event":
        db.execute("UPDATE recall_events SET created_at = '2020-01-01' WHERE id = ?", (old.id,))
    conflict = case == "conflict"
    reason = "conflict" if conflict else "not_delivered"
    expected = [(a, None, None, reason), (c, new, None, None)]
    if conflict:
        expected.append((a, None, None, reason))
    check_selection(runtime, monkeypatch, [first, third], [a] if conflict else [], expected,
                    [new.id, old.id] if case == "event" else [new.id])


@pytest.mark.parametrize("newer", [199, 200])
def test_map_window_counts_unique_caller_events_before_time(runtime, receipts, monkeypatch, newer):
    _, store, clock = runtime
    event, (a, b), refs = receipts
    # Same-second ties, overlapping transports, closed and future events count.
    with store.transaction():
        store.connection.executemany(
            """INSERT INTO recall_events(id, query, created_at, transport_session_id, session_id, feedback_applied)
               VALUES (?, 'other', ?, 'next', 'session', 1)""",
            ((str(i), clock[0] if i < 198 else "2027-01-01") for i in range(newer)),
        )
    store.record_recall_event(query="foreign", scope=SCOPE,
                              ambient_context={**READER, "transport_session_id": "other", "agent": "other"})
    prefix = [str(i) for i in reversed(range(newer))]
    if newer == 199:
        prefix.append(event.id)
        expected = [(node, event, None, None) for node in (a, b)]
    else:
        expected = [(node, None, None, "not_delivered") for node in (a, b)]
    check_selection(runtime, monkeypatch, refs, [], expected, prefix, transport="next")


def test_resolution_keeps_one_snapshot_and_writer_rechecks(runtime, receipts, monkeypatch):
    _, store, _ = runtime
    event, _, refs = receipts
    current = store.current_map_reads

    def change_transport(*args, **kwargs):
        rows = current(*args, **kwargs)
        with sqlite3.connect(store.db_path) as writer:
            writer.execute("""UPDATE recall_events SET transport_session_id = 'other',
                              query = CAST(X'FF' AS TEXT) WHERE id = ?""", (event.id,))
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(store, "current_map_reads", change_transport)
        marks = feedback.resolve_explicit_marks(store, refs, None, "reader")
    assert [mark.event.query for mark in marks] == [event.query, event.query]
    applied = feedback.apply_explicit_marks(
        store, refs, None, via_tool="memory_recall", source_id="carrier",
        transport_session_id="reader", resolved=marks,
    )
    assert applied.summary()["by_reason"] == {"not_delivered": 2}
    assert len(applied.mark_ids) == 2
    assert not store.credited_node_ids(event.id)


def test_map_query_follows_both_times_and_is_shared_across_receipts(runtime, receipts, monkeypatch):
    _, store, clock = runtime
    event, reads, refs = receipts
    monkeypatch.setenv("LM_LOOKUP_CREDIT_WINDOW_SECONDS", "86400")
    instant = feedback._lookup_instant(clock[0])
    rows = store.current_map_reads(reads)
    hits = store.map_read_deliveries(reads, "reader", None, instant, instant, 1)
    assert hits == {row["node_id"]: dict(row, rank=None, result={}) for row in rows}
    assert [hit["query"] for hit in hits.values()] == [event.query, event.query]

    def prepare():
        return feedback._feedback_queries(
            store, used=None, irrelevant=refs, transport_session_id="reader",
            occurred_at=clock[0], context=None, lookup_ids=None, trace_content=None, trace_context=None,
        )

    texts = []

    def decode(raw):
        if raw == event.query.encode():
            texts.append(raw)
        return raw.decode()

    with monkeypatch.context() as patch:
        patch.setattr(store.connection, "text_factory", decode)
        assert list(prepare().values()) == ["shared query"]
        assert len(texts) == 1
        marks = feedback.resolve_explicit_marks(store, refs, None, "reader")
        assert len(texts) == 2
        assert all(m.accepted and m.event.query == event.query and m.rank is None for m in marks)

    with store.transaction():
        store.connection.execute("UPDATE recall_events SET query = CAST(X'FF' AS TEXT) WHERE id = ?", (event.id,))
    with pytest.raises(sqlite3.OperationalError, match="UTF-8"):
        prepare()
    with pytest.raises(sqlite3.OperationalError, match="UTF-8"):
        feedback.resolve_explicit_marks(store, refs, None, "reader")
    for table, field in (("recall_events", "created_at"), ("recall_lookup_events", "occurred_at")):
        for outside in ("2025-12-31T11:59:59Z", "2026-01-01T12:00:01Z"):
            with store.transaction():
                store.connection.execute(f"UPDATE {table} SET {field} = ?", (outside,))
                assert prepare() == {}
                store.connection.execute(f"UPDATE {table} SET {field} = ?", (clock[0],))


def test_returned_reference_selects_query_despite_competing_map(runtime):
    mcp, store, _ = runtime

    async def scenario():
        async with Client(mcp) as client:
            first = await recall(client)
            second = await recall(client, query="cobalt backup")
            node_id = member(first)
            assert node_id in {c["medoid"]["node_id"] for c in second["recall_map"]["clusters"]}
            assert node_id not in {r["id"] for r in second["results"]}
            event = first["recall_event_id"]
            unqualified = await call(client, "memory_lookup", node_id=node_id)
            assert "feedback_ref" not in unqualified["results"][0]
            wrong = await call(client, "memory_lookup", node_id=node_id, map_event_id="unknown")
            assert wrong == unqualified
            ordinary = await call(client, "memory_remember", content="Unrelated observation.",
                                  context={"scope": SCOPE}, used=[node_id])
            assert ordinary["feedback_marks"]["by_reason"] == {"not_delivered": 1}
            response = await call(client, "memory_lookup", node_ids=[node_id, "missing"],
                                  map_event_id=event, view="full")
            entry, = response["results"]
            assert entry["content"] == store.get_node(node_id).content
            assert response["missing"] == ["missing"]
            ref = entry["feedback_ref"]
            assert store.connection.execute("SELECT count(*) FROM recall_explicit_credit").fetchone()[0] == 0
            before = store.get_node(node_id).usefulness_score
            target = await call(client, "memory_remember", content="Different synthetic observation.",
                                context={"scope": SCOPE}, irrelevant=[ref])
            assert target["feedback_marks"]["accepted"] == 1
            assert [r["node_id"] for r in list_query_irrelevance(store)] == [node_id]
            teach = await call(client, "memory_teach", trace_id=target["node"]["id"],
                               correction="Corrected observation.", context={"scope": SCOPE}, used=[ref])
            assert teach["feedback_marks"]["accepted"] == 1
            negative, = list_query_irrelevance(store)
            assert negative["marks"] == negative["cancels"] == 1
            marked = await recall(client, "amber", used=[ref])
            assert marked["feedback_marks"]["accepted"] == 1
            rows = store.connection.execute(
                "SELECT recall_event_id, node_id, rank FROM recall_feedback_marks WHERE accepted=1"
            ).fetchall()
            assert [tuple(row) for row in rows] == [(event, node_id, None)] * 3
            claims = store.connection.execute("SELECT recall_event_id, node_id FROM recall_explicit_credit")
            assert [tuple(row) for row in claims] == [(event, node_id)]
            anchor, = [a for a in store.list_query_anchors(scope=SCOPE) if a.query == first["query"]]
            edge, = store.list_query_anchor_edges(anchor_id=anchor.id)
            assert edge.target_id == node_id
            assert store.get_node(node_id).usefulness_score == before
            conflict = await recall(client, "amber", irrelevant=[node_id], used=[ref])
            assert conflict["feedback_marks"]["by_reason"] == {"conflict": 2}
    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["reconnect", "caller", "scope", "version", "expired", "cap", "forged"])
def test_reference_preserves_attribution_and_version(runtime, reason):
    mcp, store, clock = runtime
    context = {"agent": "reader", "session_id": "synthetic-session", "scope": SCOPE}

    async def scenario():
        async with Client(mcp) as first:
            response = await recall(first, ambient_context=context)
            node_id = member(response)
            args = {"node_id": node_id, "map_event_id": response["recall_event_id"]}
            async with Client(mcp) as stranger:
                foreign = await call(stranger, "memory_lookup", **args)
                assert "feedback_ref" not in foreign["results"][0]
            read = await call(first, "memory_lookup", **args)
            ref = read["results"][0]["feedback_ref"]
            if reason == "version":
                store.update_node(node_id, level="concept")
                store.update_node(node_id, content="Changed exact content.")
            elif reason == "expired":
                clock[0] = "2026-01-02T12:00:01Z"
            elif reason == "cap":
                transport = store.get_recall_event(args["map_event_id"]).transport_session_id
                for _ in range(200):
                    store.record_recall_event(query="other", scope=SCOPE,
                                              ambient_context=context | {"transport_session_id": transport})
            elif reason == "forged":
                ref = f"map-read:unobserved:{node_id}"
        current = dict(context)
        if reason == "caller":
            current["agent"] = "different"
        elif reason == "scope":
            current["scope"] = "project:other"
        async with Client(mcp) as next_client:
            result = await call(next_client, "memory_remember", context=current, content="Fresh observation.",
                                irrelevant=[ref])
            expected = {} if reason == "reconnect" else {"not_delivered": 1}
            assert result["feedback_marks"]["by_reason"] == expected
            assert result["feedback_marks"]["accepted"] == int(reason == "reconnect")
    asyncio.run(scenario())


def test_failed_lookup_or_receipt_cannot_authorize_a_mark(runtime):
    mcp, store, _ = runtime

    async def scenario():
        async with Client(mcp) as client:
            response = await recall(client)
            args = {"node_id": member(response), "map_event_id": response["recall_event_id"]}
            invalid = await call(client, "memory_lookup", **args, view="bad")
            assert invalid["results"] == []
            store.connection.set_authorizer(lambda act, table, col, *_:
                sqlite3.SQLITE_DENY if (act, table, col) == (sqlite3.SQLITE_READ, "nodes", "content")
                else sqlite3.SQLITE_OK)
            try:
                with pytest.raises(ToolError):
                    await call(client, "memory_lookup", **args)
            finally:
                store.connection.set_authorizer(None)
            store.connection.execute("""CREATE TEMP TRIGGER reject_map_read BEFORE INSERT ON recall_map_reads
                                        BEGIN SELECT RAISE(ABORT, 'unavailable'); END""")
            read = await call(client, "memory_lookup", **args)
            assert read["results"][0]["id"] == args["node_id"]
            assert "feedback_ref" not in read["results"][0]
            assert store.connection.execute("SELECT count(*) FROM recall_map_reads").fetchone()[0] == 0
            dropped = await recall(client, "amber", used=[args["node_id"]])
            assert dropped["feedback_marks"]["by_reason"] == {"not_delivered": 1}
    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["audit", "off"])
def test_observation_obeys_explicit_policy_without_map_click_credit(runtime, monkeypatch, policy):
    mcp, store, _ = runtime
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", policy)

    async def scenario():
        async with Client(mcp) as client:
            response = await recall(client)
            node_id = member(response)
            score = store.get_node(node_id).usefulness_score
            read = await call(client, "memory_lookup", map_event_id=response["recall_event_id"],
                              node_id=node_id)
            entry, = read["results"]
            if policy == "audit":
                result = await recall(client, "amber", used=[entry["feedback_ref"]])
                assert result["feedback_marks"]["accepted"] == 1
            else:
                assert "feedback_ref" not in entry
                assert not store.connection.execute("SELECT * FROM recall_map_reads").fetchall()
            assert not store.connection.execute("SELECT * FROM recall_explicit_credit").fetchall()
            assert not store.connection.execute("SELECT * FROM recall_credit_ledger").fetchall()
            assert store.get_node(node_id).usefulness_score == score
    asyncio.run(scenario())


def test_recall_rechecks_version_after_resolving_earlier_event(runtime, monkeypatch):
    mcp, store, _ = runtime

    async def scenario():
        async with Client(mcp) as client:
            shown = await recall(client)
            node_id = member(shown)
            read = await call(client, "memory_lookup", node_id=node_id, map_event_id=shown["recall_event_id"])
            record = store.record_recall

            def change_then_record(**kwargs):
                store.update_node(node_id, level="concept")
                store.update_node(node_id, content="Changed while forming the carrier.")
                return record(**kwargs)

            monkeypatch.setattr(store, "record_recall", change_then_record)
            marked = await recall(client, "amber", used=[read["results"][0]["feedback_ref"]])
            assert marked["feedback_marks"]["by_reason"] == {"not_delivered": 1}
            assert not store.connection.execute("SELECT * FROM recall_explicit_credit").fetchall()
    asyncio.run(scenario())


@pytest.mark.parametrize("delivery", ["ordinary", "map", "both"])
@pytest.mark.parametrize("fault", ["none", "audit_abort", "audit_ignore", "credit"])
@pytest.mark.parametrize("carrier", ["recall", "remember"])
def test_public_feedback_matches_stored_audit(runtime, delivery, fault, carrier):
    mcp, store, _ = runtime

    async def scenario():
        async with Client(mcp) as client:
            shown = await recall(client)
            event = shown["recall_event_id"]
            ids, refs = [], []
            if delivery in ("ordinary", "both"):
                ids.append(shown["results"][0]["id"])
                refs.append(ids[-1])
            if delivery in ("map", "both"):
                ids.append(member(shown))
                read = await call(client, "memory_lookup", node_id=ids[-1], map_event_id=event)
                refs.append(read["results"][0]["feedback_ref"])

            if fault.startswith("audit_"):
                action = "IGNORE" if fault == "audit_ignore" else "ABORT, 'unavailable'"
                store.connection.execute(f"""CREATE TEMP TRIGGER refuse_mark BEFORE INSERT
                    ON recall_feedback_marks WHEN NEW.accepted = 0
                    BEGIN SELECT RAISE({action}); END""")
            elif fault == "credit":
                store.connection.execute("""CREATE TEMP TRIGGER refuse_credit BEFORE INSERT
                    ON recall_explicit_credit BEGIN SELECT RAISE(ABORT, 'unavailable'); END""")

            used = [*refs, refs[0]]
            if carrier == "recall":
                result = await recall(client, "amber", used=used)
                source = result["recall_event_id"]
                assert result["results"]
                assert store.get_recall_event(source).query == "amber"
            else:
                result = await call(client, "memory_remember", content="Synthetic new fact.",
                                    context={"scope": SCOPE}, used=used)
                source = result["node"]["id"]
                assert store.get_node(source).content == "Synthetic new fact."

            accepted = 0 if fault.startswith("audit_") else len(ids)
            reasons = {"duplicate": 1}
            if not accepted:
                reasons["unconfirmed"] = len(ids)
            assert result["feedback_marks"] == {
                "accepted": accepted, "dropped": len(used) - accepted, "by_reason": reasons,
            }
            with sqlite3.connect(store.db_path) as reader:
                audits = reader.execute("""SELECT node_id, accepted, reject_reason, recall_event_id,
                    source_id FROM recall_feedback_marks ORDER BY id""").fetchall()
                assert audits == ([(target, 1, None, event, source) for target in ids]
                                  + [(ids[0], 0, "duplicate", "", source)] if accepted else [])
                claims = reader.execute(
                    "SELECT node_id, recall_event_id FROM recall_explicit_credit ORDER BY node_id"
                ).fetchall()
                assert claims == (sorted((target, event) for target in ids) if fault == "none" else [])

    asyncio.run(scenario())


def test_unconfirmed_audit_acknowledgement_is_not_retried(runtime, monkeypatch):
    mcp, store, _ = runtime
    record = store.record_feedback_marks

    def lose_acknowledgement(rows):
        record(rows)
        raise RuntimeError("audit acknowledgement unavailable")

    async def scenario():
        async with Client(mcp) as client:
            shown = await recall(client)
            target = shown["results"][0]["id"]
            monkeypatch.setattr(store, "record_feedback_marks", lose_acknowledgement)
            result = await recall(client, "amber", used=[target])
            assert result["feedback_marks"] == {
                "accepted": 0, "dropped": 1, "by_reason": {"unconfirmed": 1},
            }
            with sqlite3.connect(store.db_path) as reader:
                assert reader.execute(
                    "SELECT node_id, accepted FROM recall_feedback_marks"
                ).fetchall() == [(target, 1)]
                assert not reader.execute("SELECT * FROM recall_explicit_credit").fetchall()

    asyncio.run(scenario())
