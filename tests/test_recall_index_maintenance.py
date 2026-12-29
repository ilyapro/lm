"""Ordinary recall keeps current evidence when bounded chunk indexing fails."""

import asyncio
from contextlib import contextmanager
import logging
import sqlite3

from fastmcp import Client
from fastmcp.exceptions import ToolError
import pytest

from living_memory import retrieval
from living_memory.chunking import chunk_text
from living_memory.retrieval import LAZY_CHUNK_NODE_LIMIT, MemoryRecallService
from living_memory.server import create_mcp_server
from living_memory.storage import MemoryStore


SCOPE = "project:maintenance"
ALPHA = "project:alpha"
BETA = "project:beta"
QUERY = "cobalt release signature verification"
CONTENT = "Only publish the cobalt release when signature verification succeeds."
ARGUMENTS = {"query": QUERY, "scope": SCOPE, "depth": 0, "max_results": 1}


@pytest.fixture
def mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setenv("LM_DECAY_SWEEP_INTERVAL_SEC", "0")
    monkeypatch.setenv("LM_RECALL_MAP", "0")
    server = create_mcp_server(tmp_path / "memory.sqlite3")
    try:
        yield server
    finally:
        server.auto_consolidation.close()
        server.memory_store.close()


async def recall(client, **arguments):
    return (await client.call_tool("memory_recall", ARGUMENTS | arguments)).data


def body(response):
    entry, = response["results"]
    return entry.get("node", entry)


def deny_index(store, node, *, ordinal=0):
    """Fail a real chunk insert, observing attempts outside SQLite rollback."""
    attempts = []
    store.connection.create_function(
        "observe_chunk_attempt", 1, lambda index: attempts.append(index) or 0,
    )
    with store.transaction():
        store.connection.execute("CREATE TABLE denied_index (id TEXT PRIMARY KEY)")
        store.connection.execute("INSERT INTO denied_index VALUES (?)", (node.id,))
        store.connection.execute(f"""
            CREATE TRIGGER refuse_index BEFORE INSERT ON node_chunk_embeddings
            WHEN NEW.node_id IN (SELECT id FROM denied_index)
            BEGIN
                SELECT observe_chunk_attempt(NEW.chunk_index);
                SELECT CASE WHEN NEW.chunk_index = {ordinal}
                    THEN RAISE(ABORT, 'private diagnostic must not appear') END;
            END
        """)
    return attempts


def event_for(store, response):
    event = store.get_recall_event(response["recall_event_id"])
    assert event.transport_session_id
    assert event.requested_scope == SCOPE
    return event


def ranked(results):
    """Consumer-visible evidence: identity, content, scores and selection reasons."""

    return [
        {
            "id": result.node_id,
            "content": result.node.content,
            "score": result.score,
            "bm25_score": result.bm25_score,
            "vector_score": result.vector_score,
            "graph_score": result.graph_score,
            "trigger_score": result.trigger_score,
            "lexical_score": result.lexical_score,
            "methods": result.methods,
            "path": result.path,
            "scope_rank": result.scope_rank,
            "withheld": result.withheld,
            "superseded": result.superseded,
            "corrections": result.correction_ids,
        }
        for result in results
    ]


def count_discovery(store, monkeypatch):
    """Record every pending-discovery scan by the scope it asked for."""

    scans = []
    discover = store.list_unchunked_node_positions

    def scan(**kwargs):
        scans.append(kwargs["scope"])
        return discover(**kwargs)

    monkeypatch.setattr(store, "list_unchunked_node_positions", scan)
    return scans


@pytest.mark.parametrize("view", ["knowledge", "full"])
@pytest.mark.parametrize("feedback_policy", ["audit", "credit"])
@pytest.mark.parametrize("fault", ["index", "hydration"])
def test_unrelated_index_failure_preserves_delivery_and_feedback(
    mcp, monkeypatch, caplog, view, feedback_policy, fault,
):
    monkeypatch.setenv("LM_EXPLICIT_FEEDBACK_POLICY", feedback_policy)
    store = mcp.memory_store
    target = store.append_trace(CONTENT, {"scope": SCOPE})
    old = store.append_trace("Publish the cobalt release unconditionally.", {"scope": SCOPE})
    store.connect_nodes(target.id, old.id, "supersedes")
    store.soft_delete_node(old.id, "replaced")
    foreign = store.append_trace(CONTENT, {"scope": "project:excluded"})
    blocker = store.create_node(
        level="concept", content="Violet botanical inventory.",
        context={"scope": SCOPE, "timestamp": "2026-02-02T00:00:00Z"},
    )

    async def scenario():
        async with Client(mcp) as client:
            baseline = await recall(client, view=view)
            assert body(baseline)["id"] == target.id
            assert body(baseline)["content"] == CONTENT
            assert store.node_chunks_are_current(target.id)
            assert store.node_chunks_are_current(blocker.id)
            initial_score = event_for(store, baseline).results[0]["vector_score"]
            assert initial_score > 0
            store.update_node(blocker.id, content="Violet botanical inventory. " * 160)
            provenance = store.connection.execute(
                "SELECT provenance FROM nodes WHERE id = ?", (blocker.id,),
            ).fetchone()[0]
            if fault == "hydration":
                with store.transaction():
                    store.connection.execute("UPDATE nodes SET provenance = '[]' WHERE id = ?", (blocker.id,))
            before_blocker = tuple(store.connection.execute(
                "SELECT * FROM nodes WHERE id = ?", (blocker.id,),
            ).fetchone())
            earlier = store.append_trace("Amber mineral inventory.", {
                "scope": "global", "timestamp": "2026-02-01T00:00:00Z",
            })
            later = store.append_trace("Indigo floral inventory.", {
                "scope": SCOPE, "timestamp": "2026-02-03T00:00:00Z",
            })
            attempts = deny_index(store, blocker, ordinal=1) if fault == "index" else []
            access = store.get_node(target.id).access_count
            events = len(store.list_recall_events())
            usefulness = store.get_node(target.id).usefulness_score
            response = await recall(client, view=view, used=[target.id])
            assert response["count"] == 1
            assert body(response)["id"] == target.id
            assert body(response)["content"] == CONTENT
            assert body(response)["scope"] == SCOPE
            assert body(response).get("decayed", False) is False
            assert response["results"][0]["superseded"] is False
            assert response["results"][0]["superseded_by"] == []
            assert response["results"][0]["delivery"] == "session_duplicate"
            assert response["results"][0]["content_ref"] == {
                "node_id": target.id, "full_content_chars": len(CONTENT),
            }
            event = event_for(store, response)
            assert event.result_ids == [target.id]
            assert event.results[0]["vector_score"] == initial_score
            assert store.get_node(target.id).access_count == access + 1
            assert len(store.list_recall_events()) == events + 1
            assert response["feedback_marks"] == {"accepted": 1, "dropped": 0, "by_reason": {}}
            mark, = store.connection.execute("SELECT * FROM recall_feedback_marks").fetchall()
            assert mark["node_id"] == target.id and mark["mark"] == "used"
            assert mark["recall_event_id"] == baseline["recall_event_id"]
            assert mark["source_id"] == response["recall_event_id"]
            assert mark["transport_session_id"] == event.transport_session_id
            credits = store.connection.execute("SELECT * FROM recall_explicit_credit").fetchall()
            assert len(credits) == (1 if feedback_policy == "credit" else 0)
            assert (store.get_node(target.id).usefulness_score > usefulness) == (feedback_policy == "credit")
            # Both neighbors commit while the failing source stays unchanged.
            assert attempts == ([0, 1] if fault == "index" else [])
            assert store.node_chunks_are_current(earlier.id)
            assert store.count_node_chunks(blocker.id) == 0
            assert tuple(store.connection.execute(
                "SELECT * FROM nodes WHERE id = ?", (blocker.id,),
            ).fetchone()) == before_blocker
            assert store.node_chunks_are_current(later.id)
            assert not store.node_chunks_are_current(foreign.id)
            assert not store.connection.in_transaction
            if fault == "hydration":
                with pytest.raises(TypeError):
                    store.list_unchunked_nodes(scope=SCOPE)
                with pytest.raises(TypeError):
                    store.get_node(blocker.id)
                with store.transaction():
                    store.connection.execute("UPDATE nodes SET provenance = ? WHERE id = ?", (provenance, blocker.id))
            else:
                assert [n.id for n in store.list_unchunked_nodes(scope=SCOPE)] == [blocker.id]
                store.connection.execute("DROP TRIGGER refuse_index")
            recovered = await recall(client, view=view)
            assert body(recovered)["id"] == target.id
            assert body(recovered)["content"] == CONTENT
            assert store.node_chunks_are_current(blocker.id)
            assert store.node_chunks_are_current(later.id)
            assert not store.node_chunks_are_current(foreign.id)
            assert not store.connection.in_transaction
            assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    with caplog.at_level(logging.WARNING, logger="living_memory.retrieval"):
        asyncio.run(scenario())
    warnings = [r for r in caplog.records if "lazy chunk indexing deferred" in r.message]
    assert len(warnings) == 1
    assert ("IntegrityError" if fault == "index" else "TypeError") in warnings[0].message
    assert len(warnings[0].message) < 150 and warnings[0].exc_info is None
    assert "private diagnostic" not in caplog.text
    assert CONTENT not in caplog.text


@pytest.mark.parametrize("column, malformed, error", [
    ("provenance", "[]", TypeError), ("embedding", "not-json", ValueError),
])
def test_direct_recall_preserves_healthy_result_and_retries_malformed_source(
    mcp, caplog, column, malformed, error,
):
    store = mcp.memory_store
    target = store.append_trace(CONTENT, {"scope": SCOPE})
    service = MemoryRecallService(store)
    service.refresh_pending_chunks(scope=SCOPE)
    blocker = store.create_node(level="concept", content="Violet botanical inventory.", context={"scope": SCOPE})
    original = store.connection.execute(f"SELECT {column} FROM nodes WHERE id = ?", (blocker.id,)).fetchone()[0]
    with store.transaction():
        store.connection.execute(f"UPDATE nodes SET {column} = ? WHERE id = ?", (malformed, blocker.id))
    arguments = ARGUMENTS | {"log_access": False, "log_event": False}
    baseline = service.memory_recall(**arguments, repair_pending=False)
    assert [result.node_id for result in baseline] == [target.id]
    with caplog.at_level(logging.WARNING, logger="living_memory.retrieval"):
        for _ in range(2):
            assert service.memory_recall(**arguments) == baseline
            assert store.count_node_chunks(blocker.id) == 0
            with pytest.raises(error):
                store.list_unchunked_nodes(scope=SCOPE)
    warnings = [record for record in caplog.records if "lazy chunk indexing deferred" in record.message]
    assert len(warnings) == 2
    assert all("1/1 nodes" in record.message for record in warnings)
    with store.transaction():
        store.connection.execute(f"UPDATE nodes SET {column} = ? WHERE id = ?", (original, blocker.id))
    assert service.memory_recall(**arguments)[0].node_id == target.id
    assert store.node_chunks_are_current(blocker.id)


@pytest.mark.parametrize("route", ["direct", "native"])
def test_required_malformed_knowledge_still_raises(mcp, route):
    store = mcp.memory_store
    target = store.append_trace(CONTENT, {"scope": SCOPE})
    with store.transaction():
        store.connection.execute("UPDATE nodes SET provenance = '[]' WHERE id = ?", (target.id,))
    if route == "direct":
        with pytest.raises(TypeError):
            MemoryRecallService(store).memory_recall(**ARGUMENTS)
    else:
        async def scenario():
            async with Client(mcp) as client:
                with pytest.raises(ToolError, match="provenance must be a JSON object"):
                    await recall(client)
        asyncio.run(scenario())
    assert store.list_recall_events() == []
    assert store.connection.execute("SELECT access_count FROM nodes WHERE id = ?", (target.id,)).fetchone()[0] == 0


@pytest.mark.parametrize("column,raw", [
    ("provenance", '{"supersedes":true,}'),
    ("provenance", '{"other":1}\x00trailing'),
    ("provenance", "{unquoted:1}"),
    ("provenance", "null"),
    ("provenance", b'{"other":"\xff"}'),
    ("source_traces", "[1,]"),
    ("embedding", "[1,]"),
    ("corrections", "[1,]"),
])
def test_bad_selected_knowledge_fails_before_recording(mcp, monkeypatch, column, raw):
    store = mcp.memory_store
    target = store.append_trace(CONTENT, {"scope": SCOPE})
    with store.transaction():
        store.connection.execute(f"UPDATE nodes SET {column} = CAST(? AS TEXT) WHERE id = ?", (raw, target.id))

    def unexpected(**kwargs):
        pytest.fail("invalid knowledge reached consumption")

    monkeypatch.setattr(store, "record_recall", unexpected)

    async def scenario():
        async with Client(mcp) as client:
            with pytest.raises(ToolError):
                await recall(client)

    asyncio.run(scenario())
    assert store.list_recall_events() == []
    assert store.connection.execute("SELECT access_count FROM nodes WHERE id = ?", (target.id,)).fetchone()[0] == 0


@pytest.mark.parametrize("column", ["content_fingerprint", "provenance"])
def test_pending_discovery_and_hydration_sql_read_errors_still_raise(mcp, column):
    store = mcp.memory_store
    store.append_trace("Violet botanical inventory.", {"scope": SCOPE})
    denied = []

    def authorize(action, table, field, *_):
        if action == sqlite3.SQLITE_READ and table == "nodes" and field == column:
            denied.append(field)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    store.connection.set_authorizer(authorize)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="prohibited|authorized"):
            MemoryRecallService(store).refresh_pending_chunks(scope=SCOPE)
    finally:
        store.connection.set_authorizer(None)
    assert denied
    assert store.list_recall_events() == []
    assert not store.connection.in_transaction


def test_native_pending_reads_one_source_before_encoding_and_one_under_writer_lock(mcp, monkeypatch):
    store = mcp.memory_store
    node = store.append_trace(CONTENT, {"scope": SCOPE})
    steps = []
    expected = retrieval.LocalEmbeddingModel().embed(CONTENT)
    encode = retrieval.LocalEmbeddingModel.embed

    def observe(model, text):
        if text == CONTENT:
            steps.append(("encode", mcp.runtime_lock._is_owned(), store.connection.in_transaction))
        return encode(model, text)

    def trace(sql):
        if sql.startswith("SELECT * FROM nodes WHERE id =") and node.id in sql:
            steps.append(("read", mcp.runtime_lock._is_owned(), store.connection.in_transaction))
        elif sql == "BEGIN IMMEDIATE" and steps and steps[-1][0] == "encode":
            steps.append("writer")

    async def scenario():
        async with Client(mcp) as client:
            for pending in (True, False):
                steps.clear()
                store.connection.set_trace_callback(trace)
                try:
                    response = await recall(client)
                finally:
                    store.connection.set_trace_callback(None)
                assert body(response)["id"] == node.id
                if pending:
                    assert steps == [
                        ("read", True, True), ("encode", False, False), "writer", ("read", True, True),
                    ]
                else:
                    assert not steps
                chunk, = store.list_node_chunks(node.id)
                assert chunk.embedding == pytest.approx(expected)

    monkeypatch.setattr(retrieval.LocalEmbeddingModel, "embed", observe)
    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["after_read", "during_encode", "relabel"])
def test_pending_space_repair_preserves_peer_index_and_retries(mcp, monkeypatch, change):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    model = service.embedder
    node = store.create_node(level="concept", content=CONTENT, embedding=[1.0, 0.0])
    read = store.get_node
    encode = model.embed_batch
    with MemoryStore(store.db_path) as writer:
        def replace():
            writer.replace_node_chunks(node.id, [(chunk_text(CONTENT)[0], [0.0, 1.0])])

        def read_then_replace(node_id):
            current = read(node_id)
            monkeypatch.setattr(store, "get_node", read)
            replace()
            return current

        def encode_after_change(texts):
            assert not store.connection.in_transaction
            if change == "during_encode":
                replace()
            elif change == "relabel":
                with writer.transaction():
                    writer.connection.execute(
                        "UPDATE node_chunk_embeddings SET encoder_id = 'peer' WHERE node_id = ?", (node.id,),
                    )
            return encode(texts)

        if change == "after_read":
            monkeypatch.setattr(store, "get_node", read_then_replace)
        with monkeypatch.context() as patch:
            patch.setattr(model, "embed_batch", encode_after_change)
            service.refresh_pending_chunks(encoder_id=model.encoder_id())
        peer, = store.list_node_chunks(node.id)
        assert peer.encoder_id == ("peer" if change == "relabel" else None)
        assert peer.embedding == ([1.0, 0.0] if change == "relabel" else [0.0, 1.0])
        service.refresh_pending_chunks(encoder_id=model.encoder_id())
        repaired, = store.list_node_chunks(node.id)
        assert repaired.id != peer.id and repaired.encoder_id == model.encoder_id()
        assert repaired.embedding == pytest.approx(model.embed(CONTENT))
        assert store.get_node(node.id).embedding == node.embedding


@pytest.mark.parametrize("change", ["content", "scope", "decay", "delete", "index"])
def test_pending_hydration_uses_current_source_after_discovery(mcp, change):
    store = mcp.memory_store
    node = store.create_node(level="concept", content="Violet botanical inventory.", context={"scope": SCOPE})
    service = MemoryRecallService(store)
    changed = False
    expected_chunks = []

    @contextmanager
    def guard():
        nonlocal changed, expected_chunks
        yield
        if changed:
            return
        changed = True
        if change == "content":
            store.update_node(node.id, content="Amber mineral inventory.")
        elif change == "scope":
            store.update_node(node.id, context={"scope": "project:moved"})
        elif change == "decay":
            store.soft_delete_node(node.id)
        elif change == "delete":
            with store.transaction():
                store.connection.execute("DELETE FROM nodes WHERE id = ?", (node.id,))
        else:
            store.update_node(node.id, embedding=service.embedder.embed(node.content))
            expected_chunks = store.list_node_chunks(node.id)

    service.refresh_pending_chunks(scope=SCOPE, guard=guard)
    if change == "content":
        assert store.node_chunks_are_current(node.id)
        current = store.get_node(node.id)
        chunk, = store.list_node_chunks(node.id)
        assert current.content[chunk.char_start:chunk.char_end] == "Amber mineral inventory."
        assert chunk.embedding == pytest.approx(service.embedder.embed(current.content))
    else:
        assert store.list_node_chunks(node.id) == expected_chunks
    assert not store.connection.in_transaction


@pytest.mark.parametrize("scope", [None, SCOPE])
def test_repeated_mcp_recall_skips_empty_scan_until_writer_adds_work(mcp, monkeypatch, scope):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)

    async def scenario():
        async with Client(mcp) as client:
            await client.call_tool("memory_remember", {"content": CONTENT, "context": {"scope": SCOPE}})
            blank = "\xa0\u2003\u3000\x1c"
            saved = await client.call_tool("memory_remember", {"content": blank, "context": {"scope": SCOPE}})
            node_id = saved.data["node"]["id"]
            first = await recall(client, scope=scope)
            assert body(first)["content"] == CONTENT and scans
            scans.clear()
            await recall(client, scope=scope)
            assert not scans
            assert store.get_node(node_id).content == blank
            assert not store.count_node_chunks(node_id)
            with MemoryStore(store.db_path) as writer:
                target = writer.append_trace("A fresh " + QUERY, {"scope": SCOPE})
                assert writer.count_node_chunks(target.id) == 0
            await recall(client, scope=scope)
            assert scans and store.node_chunks_are_current(target.id)

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", [None, SCOPE])
def test_recall_retries_an_edited_blank_then_reuses_the_empty_plan(mcp, monkeypatch, scope):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)
    target = store.create_node(level="concept", content=CONTENT, context={"scope": SCOPE})
    store.update_node(target.id, content="\u3000")
    assert not store.refresh_pending_chunks(target.id, lambda _: pytest.fail("encoded a blank edit"))

    async def scenario():
        async with Client(mcp) as client:
            await recall(client, scope=scope)
            assert scans
            scans.clear()
            await recall(client, scope=scope)
            assert not scans
            with MemoryStore(store.db_path) as writer:
                writer.update_node(target.id, content="\u3000zirconium\xa0")
            attempts = deny_index(store, target)
            await recall(client, scope=scope, query="zirconium")
            assert scans and attempts == [0]
            store.connection.execute("DROP TRIGGER refuse_index")
            repaired = await recall(client, scope=scope, query="zirconium")
            assert body(repaired)["id"] == target.id
            assert store.get_recall_event(repaired["recall_event_id"]).results[0]["vector_score"] > 0
            assert store.node_chunks_are_current(target.id)
            await recall(client, scope=scope)
            scans.clear()
            await recall(client, scope=scope)
            assert not scans

    asyncio.run(scenario())


@pytest.mark.parametrize("mutation", ["move", "restore", "blank", "chunk-loss", "rowid-replace"])
def test_empty_scoped_plan_notices_pending_source(mcp, mutation):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    with MemoryStore(store.db_path) as writer:
        node = writer.create_node(
            level="concept", content=" " if mutation == "blank" else CONTENT,
            context={"scope": "project:other" if mutation == "move" else SCOPE},
        )
        if mutation == "restore":
            writer.soft_delete_node(node.id)
        if mutation in {"chunk-loss", "rowid-replace"}:
            writer.update_node(node.id, embedding=service.embedder.embed(CONTENT))
        service.refresh_pending_chunks(scope=SCOPE)
        with writer.transaction():
            if mutation == "move":
                writer.update_node(node.id, context={"scope": SCOPE})
            elif mutation == "restore":
                writer.connection.execute("UPDATE nodes SET decayed=0 WHERE id=?", (node.id,))
            elif mutation == "blank":
                # A legacy writer can change text without maintaining the fingerprint.
                writer.connection.execute("UPDATE nodes SET content=? WHERE id=?", (CONTENT, node.id))
            elif mutation == "chunk-loss":
                writer.delete_node_chunks(node.id)
            else:
                other = writer.create_node(level="concept", content="Foreign source",
                                           context={"scope": "project:other"},
                                           embedding=service.embedder.embed("Foreign source"))
                writer.connection.execute(
                    "UPDATE OR REPLACE node_chunk_embeddings SET rowid="
                    "(SELECT rowid FROM node_chunk_embeddings WHERE node_id=?) WHERE node_id=?",
                    (node.id, other.id),
                )
        assert not store.node_chunks_are_current(node.id)
        service.refresh_pending_chunks(scope=SCOPE)
        assert store.node_chunks_are_current(node.id)


def prove_empty(service, scans, scope):
    """Repair anything pending, then prove the empty plan is reused without discovery."""

    for _ in range(3):
        service.refresh_pending_chunks(scope=scope)
    scans.clear()
    service.refresh_pending_chunks(scope=scope)
    assert scans == []


def test_broad_repair_and_confirmation_only_scan_changed_scopes(mcp, monkeypatch):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    scans = count_discovery(store, monkeypatch)
    arguments = dict(query=QUERY, log_access=False, log_event=False)
    store.append_trace(CONTENT, {"scope": ALPHA})
    service.memory_recall(**arguments)
    service.memory_recall(**arguments)
    scans.clear()

    with MemoryStore(store.db_path) as writer:
        beta = writer.append_trace(QUERY, {"scope": BETA})
    assert not store.node_chunks_are_current(beta.id)
    first = service.memory_recall(**arguments)
    assert store.node_chunks_are_current(beta.id)
    assert scans == [BETA]
    for _ in range(2):
        assert service.memory_recall(**arguments) == first
    assert scans == [BETA, BETA]

    with store.transaction():
        store.delete_node_chunks(beta.id)
        store.update_node(beta.id, context={"scope": SCOPE})
    scans.clear()
    service.memory_recall(**arguments)
    assert sorted(scans) == sorted([BETA, SCOPE])
    assert store.node_chunks_are_current(beta.id)
    scans.clear()
    service.memory_recall(**arguments)
    assert scans == [SCOPE]


def test_broad_mixed_repairs_match_full_discovery(tmp_path, monkeypatch):
    """Compare complete results, attempts and cyclic cursors on two independent stores."""
    from itertools import count
    from living_memory import storage

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setattr(retrieval, "LAZY_CHUNK_NODE_LIMIT", 3)
    monkeypatch.setattr(storage, "_utc_now", lambda: "2026-01-03T00:00:00Z")

    def scenario(store, full):
        ids = count()
        monkeypatch.setattr(storage, "new_ulid", lambda: f"{next(ids):026d}")
        service = MemoryRecallService(store)
        attempts = []
        repair = store.refresh_pending_chunks

        def record(node_id, *args, **kwargs):
            attempts.append(node_id)
            return repair(node_id, *args, **kwargs)

        monkeypatch.setattr(store, "refresh_pending_chunks", record)
        if full:
            def complete(plan, encoder_id, after):
                assert not plan.restricted
                return store.list_unchunked_node_positions(
                    scope=None, after=after, encoder_id=encoder_id, limit=4,
                )

            monkeypatch.setattr(service, "_list_pending_chunks", complete)
        arguments = dict(query=QUERY, log_access=False, log_event=False, max_results=20)
        store.append_trace(CONTENT, {"scope": ALPHA})
        service.memory_recall(**arguments)
        service.memory_recall(**arguments)
        scans = count_discovery(store, monkeypatch)
        with store.transaction():
            for i in reversed(range(13)):
                node = store.create_node(
                    level="trace", node_id=f"source-{i:02}", content=f"{QUERY} {i}",
                    timestamp=f"2026-01-0{1 + i % 2}T00:00:00Z",
                    context={"scope": (BETA, SCOPE, "global")[i % 3]},
                    embedding=[1.0, 0.0] if i in (2, 5) else None,
                )
                if i == 5:
                    store.connection.execute(
                        "UPDATE node_chunk_embeddings SET content_fingerprint='stale' WHERE node_id=?",
                        (node.id,),
                    )
        failures = deny_index(store, node)
        history = []
        for step in range(10):
            if step == 6:
                with store.transaction():
                    store.connection.execute("DELETE FROM denied_index")
            attempts.clear()
            results = service.memory_recall(**arguments)
            assert len(attempts) <= 3
            history.append((results, tuple(attempts), service._pending_chunk_positions.get((None,))))
        assert len(failures) >= 2
        assert history[-1][1:] == ((), None)
        if not full:
            assert ALPHA not in scans and None not in scans
        assert not store.list_unchunked_node_positions(encoder_id=service.embedder.encoder_id(), scope=None)
        return history

    with MemoryStore(tmp_path / "full.sqlite3") as reference, MemoryStore(tmp_path / "delta.sqlite3") as store:
        expected = scenario(reference, True)
        assert scenario(store, False) == expected


def test_broad_pending_prefix_wrap_and_failed_discovery(mcp, monkeypatch):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    plan = service.scope_resolver.resolve(scope=None)
    monkeypatch.setattr(retrieval, "LAZY_CHUNK_NODE_LIMIT", 2)
    assert not service._list_pending_chunks(plan, None, None)
    stamp = "2026-01-01T00:00:00Z"
    for i in reversed(range(12)):
        store.create_node(
            level="trace", node_id=f"id-{i:02}", timestamp=stamp, content=f"{CONTENT} {i}",
            context={"scope": (ALPHA, BETA)[i % 2]},
        )
    discover = store.list_unchunked_node_positions
    for cursor in (None, (stamp, "id-04"), (stamp, "id-10"), (stamp, "id-11")):
        expected = discover(limit=3, after=cursor)
        assert service._list_pending_chunks(plan, None, cursor) == expected

    with monkeypatch.context() as patch:
        def fail(**kwargs):
            if kwargs["scope"] == BETA:
                raise sqlite3.OperationalError("pending scan")
            return discover(**kwargs)

        patch.setattr(store, "list_unchunked_node_positions", fail)
        with pytest.raises(sqlite3.OperationalError, match="pending scan"):
            service.refresh_pending_chunks()
    assert not store.connection.in_transaction
    assert service._list_pending_chunks(plan, None, None) == discover(limit=3)


@pytest.mark.parametrize("gap", ["format", "unknown", "missing", "invalid", "regression", "overflow", "encoder"])
def test_broad_incomplete_proof_requires_full_discovery(mcp, monkeypatch, gap):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    scans = count_discovery(store, monkeypatch)
    store.append_trace(CONTENT, {"scope": ALPHA})
    prove_empty(service, scans, None)
    if gap == "overflow":
        monkeypatch.setattr(retrieval, "LAZY_CHUNK_SCOPE_LIMIT", 1)
    with store.transaction():
        if gap in ("format", "unknown"):
            store.connection.execute(
                "UPDATE metadata SET value=? WHERE key='chunk_scope_revision_format'",
                ("5" if gap == "format" else "3",),
            )
        elif gap in ("missing", "invalid", "regression", "overflow"):
            node = store.append_trace(QUERY, {"scope": BETA})
            if gap == "missing":
                store.connection.execute("DELETE FROM metadata WHERE key=?", ("pending_scope_revision:" + BETA,))
            elif gap in ("regression", "invalid"):
                store.connection.execute(
                    "UPDATE metadata SET value=? WHERE key=?",
                    ("0" if gap == "regression" else "invalid", "pending_scope_revision:" + ALPHA),
                )
    service.refresh_pending_chunks(encoder_id=service.embedder.encoder_id() if gap == "encoder" else None)
    assert scans == [None]
    if gap in ("missing", "invalid", "regression", "overflow"):
        assert store.node_chunks_are_current(node.id)


def test_broad_incremental_snapshot_and_rollback(mcp, monkeypatch):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    scans = count_discovery(store, monkeypatch)
    store.append_trace(CONTENT, {"scope": ALPHA})
    prove_empty(service, scans, None)
    beta = store.append_trace(QUERY, {"scope": BETA})
    with MemoryStore(store.db_path) as writer:
        discover = store.list_unchunked_node_positions

        def move(**kwargs):
            writer.update_node(beta.id, context={"scope": ALPHA})
            return discover(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(store, "list_unchunked_node_positions", move)
            service.refresh_pending_chunks()
        assert scans == [BETA] and store.node_chunks_are_current(beta.id)
        scans.clear()
        service.refresh_pending_chunks()
        assert set(scans) == {ALPHA, BETA}

    with pytest.raises(RuntimeError), store.transaction():
        store.append_trace("   ", {"scope": SCOPE})
        service.refresh_pending_chunks()
        raise RuntimeError
    real = store.append_trace("Real work", {"scope": SCOPE})
    scans.clear()
    service.refresh_pending_chunks()
    assert scans == [SCOPE] and store.node_chunks_are_current(real.id)


def test_unrelated_scope_write_reuses_warmed_plan_with_identical_delivery(mcp, monkeypatch):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)
    target = store.create_node(level="concept", content=CONTENT, context={"scope": ALPHA})
    service = MemoryRecallService(store)
    arguments = {
        "query": QUERY, "scope": ALPHA, "depth": 0, "max_results": 3,
        "log_access": False, "log_event": False,
    }
    service.memory_recall(**arguments)
    warm = service.memory_recall(**arguments)
    assert store.node_chunks_are_current(target.id)
    scans.clear()
    assert ranked(service.memory_recall(**arguments)) == ranked(warm)
    assert scans == []

    with MemoryStore(store.db_path) as writer:
        foreign = writer.append_trace("Beta-only cobalt release signature.", {"scope": BETA})
    assert not store.node_chunks_are_current(foreign.id)

    scans.clear()
    cached = service.memory_recall(**arguments)
    assert scans == [], "a write in project:beta must not reopen project:alpha or global discovery"
    assert [result.node_id for result in cached] == [target.id]
    assert ranked(cached) == ranked(MemoryRecallService(store).memory_recall(**arguments))

    broad = arguments | {"scope": None}
    scans.clear()
    service.memory_recall(**broad)
    assert scans == [None], "unrestricted recall must process the new beta source"
    assert store.node_chunks_are_current(foreign.id)
    scans.clear()
    proven = service.memory_recall(**broad)
    assert scans == [None], "the repair's own chunk write advances the all-scope identity once"
    scans.clear()
    assert ranked(service.memory_recall(**broad)) == ranked(proven)
    assert scans == []
    assert ranked(proven) == ranked(MemoryRecallService(store).memory_recall(**broad))


@pytest.mark.parametrize(
    "mutation, repaired",
    [
        ("insert", True), ("edit", True), ("delete", False), ("decay", False),
        ("restore", True), ("move-in", True), ("move-out", False), ("chunk-loss", True),
    ],
)
def test_alpha_source_mutations_invalidate_and_repair_alpha_plan(mcp, monkeypatch, mutation, repaired):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)
    service = MemoryRecallService(store)
    alpha = store.create_node(level="concept", content=CONTENT, context={"scope": ALPHA})
    incoming = None
    if mutation == "restore":
        store.soft_delete_node(alpha.id)
    if mutation == "move-in":
        with MemoryStore(store.db_path) as preparer:
            incoming = preparer.append_trace(CONTENT, {"scope": BETA})
    prove_empty(service, scans, ALPHA)

    updated = "Only publish the cobalt release when the harbor authority signs the manifest."
    with MemoryStore(store.db_path) as writer:
        if mutation == "insert":
            target = writer.append_trace(CONTENT, {"scope": ALPHA})
        elif mutation == "edit":
            writer.update_node(alpha.id, content=updated)
            target = alpha
        elif mutation == "delete":
            with writer.transaction():
                writer.connection.execute(
                    "DELETE FROM node_chunk_embeddings WHERE node_id = ?", (alpha.id,))
                writer.connection.execute("DELETE FROM nodes WHERE id = ?", (alpha.id,))
        elif mutation == "decay":
            writer.soft_delete_node(alpha.id)
            target = alpha
        elif mutation == "restore":
            with writer.transaction():
                writer.connection.execute(
                    "UPDATE nodes SET decayed = 0 WHERE id = ?", (alpha.id,))
            target = alpha
        elif mutation == "move-in":
            writer.update_node(incoming.id, context={"scope": ALPHA})
            target = incoming
        elif mutation == "move-out":
            writer.update_node(alpha.id, context={"scope": BETA})
            target = alpha
        else:
            writer.delete_node_chunks(alpha.id)
            target = alpha

    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == [ALPHA, "global"], f"{mutation} must invalidate the warmed alpha plan"
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == ([ALPHA, "global"] if repaired else [])
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == []

    if repaired:
        assert store.node_chunks_are_current(target.id)
    if mutation == "edit":
        chunk, = store.list_node_chunks(target.id)
        assert store.get_node(target.id).content[chunk.char_start:chunk.char_end] == updated
    elif mutation == "delete":
        assert store.get_node(alpha.id) is None
    elif mutation == "decay":
        assert store.get_node(alpha.id).decayed
    elif mutation == "move-in":
        assert store.get_node(incoming.id).scope == ALPHA
    elif mutation == "move-out":
        assert store.get_node(alpha.id).scope == BETA


def test_alpha_mutation_keeps_beta_plan_cached_while_global_invalidates_both(mcp, monkeypatch):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)
    service = MemoryRecallService(store)
    alpha = store.create_node(level="concept", content=CONTENT, context={"scope": ALPHA})
    beta = store.create_node(
        level="concept", content="Beta release signature verification.", context={"scope": BETA},
    )
    prove_empty(service, scans, ALPHA)
    prove_empty(service, scans, BETA)
    prove_empty(service, scans, "global")
    assert store.node_chunks_are_current(alpha.id)
    assert store.node_chunks_are_current(beta.id)

    with MemoryStore(store.db_path) as writer:
        writer.append_trace(CONTENT, {"scope": ALPHA})
    scans.clear()
    service.refresh_pending_chunks(scope=BETA)
    service.refresh_pending_chunks(scope="global")
    assert scans == [], "an alpha-only source mutation must not reopen beta or global plans"
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == [ALPHA, "global"]
    prove_empty(service, scans, ALPHA)

    with MemoryStore(store.db_path) as writer:
        writer.append_trace("Global cobalt release signature.", {"scope": "global"})
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    service.refresh_pending_chunks(scope=BETA)
    service.refresh_pending_chunks(scope="global")
    assert scans == [ALPHA, "global", BETA, "global", "global"]


def test_pending_scope_revisions_follow_chunkless_sources_and_moves(mcp):
    store = mcp.memory_store
    with MemoryStore(store.db_path) as writer:
        before = store.pending_scope_revisions([ALPHA, BETA, "global"])
        all_scopes = store.pending_chunk_revision()
        vector_before = store.chunk_corpus_revisions([ALPHA, BETA])
        assert before is not None and all_scopes is not None

        node = writer.append_trace(CONTENT, {"scope": ALPHA})
        assert store.pending_scope_revisions([ALPHA, BETA, "global"]) == (
            before[0] + 1, before[1], before[2],
        )
        assert store.pending_chunk_revision() == all_scopes + 1
        assert store.chunk_corpus_revisions([ALPHA, BETA]) == vector_before

        writer.update_node(node.id, context={"scope": BETA})
        assert store.pending_scope_revisions([ALPHA, BETA, "global"]) == (
            before[0] + 2, before[1] + 1, before[2],
        )
        assert store.chunk_corpus_revisions([ALPHA, BETA]) == vector_before

        with writer.transaction():
            writer.connection.execute("DELETE FROM nodes WHERE id = ?", (node.id,))
        assert store.pending_scope_revisions([ALPHA, BETA, "global"]) == (
            before[0] + 2, before[1] + 2, before[2],
        )
        assert store.chunk_corpus_revisions([ALPHA, BETA]) == vector_before


def test_rolled_back_source_write_restores_scope_revision(mcp):
    store = mcp.memory_store
    node = store.append_trace(CONTENT, {"scope": ALPHA})
    committed = store.pending_scope_revisions([ALPHA, "global"])
    assert committed is not None
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.update_node(node.id, context={"scope": BETA})
            assert store.pending_scope_revisions([ALPHA, "global"]) == (
                committed[0] + 1, committed[1],
            )
            raise RuntimeError("rollback the move")
    assert store.pending_scope_revisions([ALPHA, "global"]) == committed
    assert store.get_node(node.id).scope == ALPHA


def test_empty_plan_is_specific_to_requested_encoder(mcp):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    node = store.create_node(level="concept", content=CONTENT, embedding=[1.0, 0.0])
    service.refresh_pending_chunks()
    encoder = service.embedder.encoder_id()
    assert store.node_chunks_are_current(node.id)
    assert not store.node_chunks_are_current(node.id, encoder_id=encoder)
    service.refresh_pending_chunks(encoder_id=encoder)
    assert store.node_chunks_are_current(node.id, encoder_id=encoder)


def test_old_revision_format_keeps_discovering_chunkless_inserts(mcp):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    with store.transaction():
        store.connection.execute("DROP TRIGGER chunk_corpus_node_insert")
        store.connection.execute("UPDATE metadata SET value='3' WHERE key='chunk_scope_revision_format'")
    service.refresh_pending_chunks()
    node = store.append_trace(CONTENT)
    service.refresh_pending_chunks()
    assert store.node_chunks_are_current(node.id)


def test_legacy_format_falls_back_to_all_scope_pending_identity(mcp, monkeypatch):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)
    service = MemoryRecallService(store)
    store.create_node(level="concept", content=CONTENT, context={"scope": ALPHA})
    prove_empty(service, scans, ALPHA)
    with store.transaction():
        store.connection.execute("UPDATE metadata SET value='5' WHERE key='chunk_scope_revision_format'")
        store.connection.execute("DELETE FROM metadata WHERE key LIKE 'pending_scope_revision:%'")
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == [ALPHA, "global"], "the fallback identity must not certify the old plan"
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == [], "the coarse all-scope identity still certifies emptiness"
    with MemoryStore(store.db_path) as writer:
        writer.append_trace(CONTENT, {"scope": ALPHA})
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == [ALPHA, "global"], "legacy fallback notices a chunkless source insert"


def test_absent_scope_identity_is_stable_until_first_source(mcp, monkeypatch):
    store = mcp.memory_store
    scans = count_discovery(store, monkeypatch)
    service = MemoryRecallService(store)
    assert store.pending_scope_revisions([ALPHA, "global"]) == (0, 0)
    prove_empty(service, scans, ALPHA)
    with MemoryStore(store.db_path) as writer:
        node = writer.append_trace(CONTENT, {"scope": ALPHA})
    assert store.pending_scope_revisions([ALPHA, "global"]) == (1, 0)
    scans.clear()
    service.refresh_pending_chunks(scope=ALPHA)
    assert scans == [ALPHA, "global"]
    assert store.node_chunks_are_current(node.id)


def test_writable_upgrade_seeds_scope_identity_and_preserves_vector_clocks(mcp, monkeypatch):
    store = mcp.memory_store
    alpha = store.create_node(level="concept", content=CONTENT, context={"scope": ALPHA})
    beta = store.create_node(
        level="concept", content="Beta release signature verification.", context={"scope": BETA},
    )
    service = MemoryRecallService(store)
    service.refresh_pending_chunks(scope=ALPHA)
    service.refresh_pending_chunks(scope=BETA)
    assert store.node_chunks_are_current(alpha.id)
    assert store.node_chunks_are_current(beta.id)
    with store.transaction():
        store.connection.execute("UPDATE metadata SET value='5' WHERE key='chunk_scope_revision_format'")
        store.connection.execute("DELETE FROM metadata WHERE key LIKE 'pending_scope_revision:%'")
    pending_revision = store.pending_chunk_revision()
    vector_revisions = store.chunk_corpus_revisions()
    map_revision = store.recall_map_revision()

    with MemoryStore(store.db_path) as upgraded:
        format_version = upgraded.connection.execute(
            "SELECT value FROM metadata WHERE key='chunk_scope_revision_format'").fetchone()[0]
        assert format_version == "6"
        assert upgraded.pending_chunk_revision() == pending_revision
        assert upgraded.chunk_corpus_revisions() == vector_revisions
        assert upgraded.recall_map_revision() == map_revision
        seeded = {
            row[0].removeprefix("pending_scope_revision:")
            for row in upgraded.connection.execute(
                "SELECT key FROM metadata WHERE key LIKE 'pending_scope_revision:%'")
        }
        assert {ALPHA, BETA} <= seeded
        assert upgraded.pending_scope_revisions([ALPHA, BETA]) == (0, 0)

        scans = count_discovery(upgraded, monkeypatch)
        warm = MemoryRecallService(upgraded)
        prove_empty(warm, scans, ALPHA)
        with MemoryStore(store.db_path) as writer:
            writer.append_trace(CONTENT, {"scope": BETA})
        scans.clear()
        warm.refresh_pending_chunks(scope=ALPHA)
        assert scans == [], "the migrated scope identity must isolate the beta write"


def test_writer_commit_between_revision_and_scan_is_visible_next_call(mcp, monkeypatch):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    with MemoryStore(store.db_path) as writer:
        discover = store.list_unchunked_node_positions
        with monkeypatch.context() as patch:
            def concurrently_insert(**kwargs):
                writer.create_node(level="trace", content=CONTENT, node_id="new")
                return discover(**kwargs)
            patch.setattr(store, "list_unchunked_node_positions", concurrently_insert)
            service.refresh_pending_chunks()
            assert store.count_node_chunks("new") == 0
        service.refresh_pending_chunks()
        assert store.node_chunks_are_current("new")


def test_writer_commit_between_scope_revision_and_scan_is_visible_next_call(mcp, monkeypatch):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    with MemoryStore(store.db_path) as writer:
        discover = store.list_unchunked_node_positions
        inserted = []
        with monkeypatch.context() as patch:
            def concurrently_insert(**kwargs):
                if not inserted:
                    inserted.append(writer.create_node(
                        level="trace", content=CONTENT, node_id="new",
                        context={"scope": ALPHA},
                    ))
                return discover(**kwargs)
            patch.setattr(store, "list_unchunked_node_positions", concurrently_insert)
            service.refresh_pending_chunks(scope=ALPHA)
            assert store.count_node_chunks("new") == 0
        service.refresh_pending_chunks(scope=ALPHA)
        assert store.node_chunks_are_current("new")


def test_rolled_back_empty_plan_cannot_mask_work_at_reused_revision(mcp):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    pending = store.append_trace(CONTENT)
    store.connection.execute("UPDATE nodes SET decayed=1 WHERE id=?", (pending.id,))
    rolled_back = store.pending_chunk_revision()
    service.refresh_pending_chunks()
    store.connection.rollback()
    store.append_trace("Another pending source")
    assert store.pending_chunk_revision() == rolled_back
    service.refresh_pending_chunks()
    assert store.node_chunks_are_current(pending.id)


def test_rolled_back_scope_revision_cannot_mask_work_at_reused_revision(mcp):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    pending = store.append_trace(CONTENT, {"scope": ALPHA})
    store.connection.execute("UPDATE nodes SET decayed=1 WHERE id=?", (pending.id,))
    rolled_back = store.pending_scope_revisions([ALPHA, "global"])
    service.refresh_pending_chunks(scope=ALPHA)
    store.connection.rollback()
    store.append_trace("Another pending source", {"scope": ALPHA})
    assert store.pending_scope_revisions([ALPHA, "global"]) == rolled_back
    service.refresh_pending_chunks(scope=ALPHA)
    assert store.node_chunks_are_current(pending.id)


def test_empty_pending_selection_resets_position_without_encoder_setup(mcp, monkeypatch):
    store = mcp.memory_store
    service = MemoryRecallService(store)
    monkeypatch.setattr(retrieval, "LAZY_CHUNK_NODE_LIMIT", 1)
    store.append_trace("Violet botanical inventory.", {
        "scope": SCOPE, "timestamp": "2026-01-02T00:00:00Z",
    })
    service.refresh_pending_chunks(scope=SCOPE)
    with monkeypatch.context() as patch:
        def unexpected_share():
            pytest.fail("empty selection must not initialize the encoder")
        patch.setattr(service, "_share_embedder_with_store", unexpected_share)
        service.refresh_pending_chunks(scope=SCOPE)
    earlier = store.append_trace("Amber mineral inventory.", {
        "scope": SCOPE, "timestamp": "2026-01-01T00:00:00Z",
    })
    later = store.append_trace("Indigo floral inventory.", {
        "scope": SCOPE, "timestamp": "2026-01-03T00:00:00Z",
    })
    service.refresh_pending_chunks(scope=SCOPE)
    assert store.node_chunks_are_current(earlier.id)
    assert not store.node_chunks_are_current(later.id)


@pytest.mark.parametrize("fault", ["global", "selected_nodes"])
def test_failed_repair_batch_has_bounded_attempts_and_diagnostics(mcp, caplog, fault):
    store = mcp.memory_store
    attempts = []
    store.connection.create_function("chunk_attempt", 1, lambda node: attempts.append(node) or 0)

    async def scenario():
        async with Client(mcp) as client:
            target = (await client.call_tool("memory_remember", {
                "content": CONTENT, "context": {"scope": SCOPE},
            })).data["node"]["id"]
            baseline = await recall(client)
            score = event_for(store, baseline).results[0]["vector_score"]
            assert score > 0 and store.node_chunks_are_current(target)
            pending = [store.append_trace(f"Violet botanical inventory {index}.", {
                "scope": SCOPE if index % 2 else "global",
                "timestamp": f"2026-02-01T00:00:{index:02d}Z",
            }).id for index in range(LAZY_CHUNK_NODE_LIMIT + 1)]
            store.connection.execute("CREATE TABLE denied_index (id TEXT PRIMARY KEY)")
            with store.transaction():
                store.connection.executemany("INSERT INTO denied_index VALUES (?)", [(node,) for node in pending[:-1]])
            condition = "1" if fault == "global" else "NEW.node_id IN (SELECT id FROM denied_index)"
            store.connection.execute(f"""CREATE TRIGGER reject_index BEFORE INSERT ON node_chunk_embeddings
                BEGIN
                    SELECT chunk_attempt(NEW.node_id);
                    SELECT CASE WHEN {condition} THEN RAISE(ABORT, 'private diagnostic') END;
                END""")
            for round_index in range(2):
                attempts.clear()
                response = await recall(client)
                assert body(response)["id"] == target
                assert body(response)["content"] == CONTENT
                assert event_for(store, response).results[0]["vector_score"] == score
                expected = pending[:-1] if round_index == 0 else [pending[-1], *pending[:-2]]
                assert attempts == expected
                assert len(attempts) == LAZY_CHUNK_NODE_LIMIT
                assert all(store.count_node_chunks(node) == 0 for node in pending[:-1])
                assert store.node_chunks_are_current(pending[-1]) == (
                    round_index == 1 and fault == "selected_nodes"
                )
                assert not store.connection.in_transaction
            store.connection.execute("DROP TRIGGER reject_index")
            for _ in range(2):
                await recall(client)
            assert all(store.node_chunks_are_current(node) for node in pending)
            assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    with caplog.at_level(logging.WARNING, logger="living_memory.retrieval"):
        asyncio.run(scenario())
    warnings = [record for record in caplog.records if "lazy chunk indexing deferred" in record.message]
    assert len(warnings) == 2
    for index, record in enumerate(warnings):
        failed = LAZY_CHUNK_NODE_LIMIT - (index == 1 and fault == "selected_nodes")
        assert f"{failed}/{LAZY_CHUNK_NODE_LIMIT}" in record.message
        assert "IntegrityError" in record.message
        assert len(record.message) < 150 and record.exc_info is None
    assert "private diagnostic" not in caplog.text and CONTENT not in caplog.text


@pytest.mark.parametrize("view", ["knowledge", "full"])
def test_edited_source_remains_lexical_without_stale_vector_evidence(mcp, view):
    store = mcp.memory_store
    target = store.create_node(level="concept", content=CONTENT, context={"scope": SCOPE})
    updated = "Only publish the cobalt release when the harbor authority signs the manifest."

    async def scenario():
        async with Client(mcp) as client:
            warm = await recall(client, view=view)
            assert event_for(store, warm).results[0]["vector_score"] > 0
            store.update_node(target.id, content=updated)
            assert not store.node_chunks_are_current(target.id)
            attempts = deny_index(store, target)
            for attempt in (1, 2):
                response = await recall(client, query="cobalt harbor authority manifest", view=view)
                assert body(response)["content"] == updated
                summary, = event_for(store, response).results
                assert summary["vector_score"] == 0
                assert summary["bm25_score"] > 0
                assert "vector" not in summary["methods"]
                assert attempts == [0] * attempt
                assert store.count_node_chunks(target.id) == 0
                assert not store.connection.in_transaction
            store.connection.execute("DROP TRIGGER refuse_index")
            recovered = await recall(client, query="cobalt harbor authority manifest", view=view)
            assert body(recovered)["content"] == updated
            assert event_for(store, recovered).results[0]["vector_score"] > 0
            assert store.node_chunks_are_current(target.id)

    asyncio.run(scenario())


@pytest.mark.parametrize("table", ["nodes", "connections"])
def test_required_source_and_validity_read_failures_still_raise(mcp, table):
    store = mcp.memory_store
    target = store.append_trace(CONTENT, {"scope": SCOPE})
    denied = []

    def authorize(action, name, *_):
        if action == sqlite3.SQLITE_READ and name == table:
            denied.append(name)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    async def scenario():
        async with Client(mcp) as client:
            await recall(client)
            blocker = store.append_trace("Violet botanical inventory.", {"scope": SCOPE})
            # Invalidate the warmed target so its validity requires a fresh read.
            store.create_connection(blocker.id, target.id, "supersedes")
            deny_index(store, blocker)
            access = store.get_node(target.id).access_count
            events = len(store.list_recall_events())
            store.connection.set_authorizer(authorize)
            try:
                with pytest.raises(ToolError, match="prohibited|authorized"):
                    await recall(client)
            finally:
                store.connection.set_authorizer(None)
            assert denied
            assert store.get_node(target.id).access_count == access
            assert len(store.list_recall_events()) == events
            assert not store.connection.in_transaction

    asyncio.run(scenario())


@pytest.mark.parametrize("required_write", ["access", "event"])
def test_required_recall_writes_still_raise_when_indexing_also_fails(mcp, required_write):
    store = mcp.memory_store
    target = store.append_trace(CONTENT, {"scope": SCOPE})
    statements = {
        "access": "BEFORE UPDATE OF access_count ON nodes WHEN NEW.access_count > OLD.access_count",
        "event": "BEFORE INSERT ON recall_events",
    }

    async def scenario():
        async with Client(mcp) as client:
            await recall(client)
            blocker = store.append_trace("Violet botanical inventory.", {"scope": SCOPE})
            attempts = deny_index(store, blocker)
            access = store.get_node(target.id).access_count
            events = len(store.list_recall_events())
            store.connection.execute(f"""CREATE TRIGGER refuse_required {statements[required_write]}
                BEGIN SELECT RAISE(ABORT, 'required write unavailable'); END""")
            with pytest.raises(ToolError, match="required write unavailable"):
                await recall(client, used=[target.id])
            assert attempts == [0]
            assert store.get_node(target.id).access_count == access
            assert len(store.list_recall_events()) == events
            assert store.connection.execute("SELECT COUNT(*) FROM recall_feedback_marks").fetchone()[0] == 0
            assert not store.connection.in_transaction

    asyncio.run(scenario())
