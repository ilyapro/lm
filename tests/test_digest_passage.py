"""Public passage lookup follows one recorded copy at a time."""

import asyncio
import sys

from fastmcp import Client
from fastmcp.exceptions import ToolError
import pytest

from living_memory import consolidation as c
from living_memory import storage
from living_memory.delivery import knowledge_node
from living_memory.server import create_mcp_server


SCOPE = "project:harbor"
CLAIM = "The cobalt lamp signals that the pier gate is open."


@pytest.fixture
def mcp(tmp_path, monkeypatch):
    for key, value in {
        "LIVING_MEMORY_EMBEDDING_BACKEND": "hash",
        "LIVING_MEMORY_CHUNK_TOKENIZER": "heuristic",
        "LM_AUTO_CONSOLIDATE_POLICY": "off",
        "LM_DECAY_SWEEP_INTERVAL_SEC": "0",
        "LM_DELIVERY_SESSION_DEDUP": "0",
        "LM_RECALL_MIN_SCORE": "off",
        "LM_RECALL_MAP": "0",
    }.items():
        monkeypatch.setenv(key, value)
    runtime = create_mcp_server(tmp_path / "harbor.sqlite")
    try:
        yield runtime
    finally:
        runtime.auto_consolidation.close()
        runtime.memory_store.close()


def cluster(store, *nodes, existing=None):
    members = list(nodes)
    return c._write_cluster_concept(
        store, members[0].scope, c._SourceSelection(members, members, {}),
        existing=existing, strategy="token-jaccard",
    )


async def lookup(client, **kwargs):
    return (await client.call_tool("memory_lookup", kwargs)).data


def ref(node, passage=CLAIM):
    return {"node_id": node.id, "digest_version": node.provenance["digest_version"], "passage": passage}


def test_shared_claim_and_independent_corrections(mcp):
    store = mcp.memory_store
    shared = store.append_trace(CLAIM + "\n\nCheck the tide chart.", {"scope": SCOPE},
                                feedback={"usefulness_score": 1})
    notes = [store.append_trace(f"Pier {i} inspects its own safety harness.", {"scope": SCOPE})
             for i in range(6)]
    owners = [cluster(store, note, shared) for note in notes]
    ids = [node.id for node in owners]

    async def scenario():
        async with Client(mcp) as client:
            reply = (await client.call_tool("memory_recall", {
                "query": "pier gate cobalt lamp harness", "scope": SCOPE, "max_results": 10,
            })).data
            hits = [entry for entry in reply["results"] if entry["id"] in ids]
            assert len(hits) == 6
            for hit in hits:
                assert CLAIM in hit["content"]
                assert set(hit["provenance"]) == {"corrections", "digest_version"}
                result = await lookup(client, node_id=hit["id"], scope=SCOPE, passage=CLAIM,
                                      digest_version=hit["provenance"]["digest_version"])
                source, = result["results"]
                assert source["id"] == shared.id and source["content"] == shared.content
                assert not source["decayed"] and not source["superseded"]

            async def teach(key, text):
                await client.call_tool("memory_teach", {
                    "trace_id": key, "correction": text, "context": {"scope": SCOPE},
                })

            for i, key in enumerate(ids[:3]):
                await teach(key, f"Use the separate report for pier {i}.")
            history = (await lookup(client, node_ids=[*ids, shared.id]))["results"]
            assert [r["superseded"] for r in history] == [True] * 3 + [False] * 4
            assert all(CLAIM in r["content"] for r in history[3:])
            await teach(source["id"], "The cobalt lamp reports battery power only.")
            final = (await lookup(client, node_ids=[*ids, shared.id]))["results"]
            assert final[-1]["content"] == shared.content and final[-1]["superseded"]
            assert len(final[-1]["superseded_by"]) == 1
            for node, entry, note in zip(owners[3:], final[3:-1], notes[3:], strict=True):
                assert CLAIM not in entry["content"] and note.content in entry["content"]
                assert not entry["decayed"] and not entry["superseded"]
                assert not (await lookup(client, **ref(node)))["results"]
                independent, = (await lookup(client, node_id=node.id, passage=note.content,
                                               digest_version=entry["provenance"]["digest_version"]))["results"]
                assert independent["id"] == note.id

    asyncio.run(scenario())


def test_exact_occurrence_versions_and_unverified_history(mcp):
    store = mcp.memory_store
    lead = store.append_trace("⚓ Вход закрыт.\n\n" + CLAIM, {"scope": SCOPE},
                              feedback={"usefulness_score": 1})
    extra = store.append_trace(CLAIM + "\n\nВход открыт.", {"scope": SCOPE})
    node = cluster(store, lead, extra)
    legacy = store.create_node(level="concept", content=node.content, context={"scope": SCOPE},
                               provenance={"source_traces": [lead.id, extra.id]})
    notice = cluster(store, store.append_trace("a" * 1400, {"scope": SCOPE}))
    assert "digest_version" not in notice.provenance

    async def scenario():
        async with Client(mcp) as client:
            args = ref(node)
            for request in [
                {**args, "node_id": legacy.id}, ref(node, "Вход"), ref(node, "вход открыт."),
                ref(node, CLAIM + "\n\nВход"), {**args, "passage_start": 0},
                {**args, "scope": "global"}, {**args, "digest_version": "unknown"},
            ]:
                assert await lookup(client, **request) == {"count": 0, "results": []}
            for invalid in [{"digest_version": None}, {"node_ids": [lead.id]}, {"view": "full"},
                            {"context_key": "task"}, {"map_event_id": "unused"}, {"passage": " "}]:
                assert "error" in await lookup(client, **(args | invalid))
            chosen, = (await lookup(client, **args))["results"]
            assert chosen["id"] == lead.id
            for offset, expected in [(node.content.index("Вход"), lead), (node.content.rindex("Вход"), extra)]:
                result = await lookup(client, **ref(node, "Вход"), passage_start=offset)
                assert result["source_start"] == expected.content.index("Вход")
                assert result["results"][0]["id"] == expected.id
            store.update_node(node.id, content="Changed\n\n" + node.content)
            assert not (await lookup(client, **ref(node, "открыт.")))["results"]

    asyncio.run(scenario())


def test_same_text_new_input_and_live_validity(mcp):
    store = mcp.memory_store
    a, b = [store.append_trace(CLAIM, {"scope": SCOPE, "agent": agent}) for agent in ("a", "b")]
    node = cluster(store, a, b)
    old = max(a.id, b.id)
    other = b if old == a.id else a

    async def scenario():
        async with Client(mcp) as client:
            assert (await lookup(client, **ref(node)))["results"][0]["id"] == old
            current = cluster(store, other, existing=node)
            assert current.content == node.content and current.id == node.id
            assert not (await lookup(client, **ref(node)))["results"]
            correction = store.append_trace("A restricted update.", {"scope": "project:other"})
            store.create_connection(correction.id, other.id, "supersedes")
            store.soft_delete_node(other.id)
            item, = (await lookup(client, scope=SCOPE, **ref(current)))["results"]
            assert item["id"] == other.id and item["decayed"] and item["superseded"]
            assert item["superseded_by"] == [] and correction.id not in str(item)
            broad, = (await lookup(client, **ref(current)))["results"]
            assert broad["superseded_by"] == [correction.id]
            store.update_node(other.id, context={"scope": "project:other"})
            assert not (await lookup(client, **ref(current)))["results"]

    asyncio.run(scenario())


def test_promotion_stops_at_direct_concept_and_respects_both_scopes(mcp):
    store = mcp.memory_store
    trace = store.append_trace(CLAIM, {"scope": SCOPE})
    local = cluster(store, trace)
    remote = cluster(store, store.append_trace("Private log.", {"scope": "project:other"}))
    promoted = c._write_global_promotion(store, [local, remote])

    async def scenario():
        async with Client(mcp) as client:
            for scope in ("global", "project:other"):
                assert await lookup(client, scope=scope, **ref(promoted)) == {"count": 0, "results": []}
            assert not (await lookup(client, scope=SCOPE, **ref(promoted, "Private log.")))["results"]
            concept, = (await lookup(client, scope=SCOPE, **ref(promoted)))["results"]
            assert concept["id"] == local.id and "source_traces" not in str(concept)
            origin, = (await lookup(client, node_id=concept["id"], scope=SCOPE, passage=CLAIM,
                                    digest_version=concept["provenance"]["digest_version"]))["results"]
            assert origin["id"] == trace.id
            store.update_node(local.id, content=CLAIM + " Another condition.")
            assert not (await lookup(client, **ref(promoted)))["results"]
            copy = store.append_trace(CLAIM, {"scope": SCOPE, "agent": "another"})
            updated = cluster(store, copy, existing=store.get_node(local.id))
            assert updated.content == local.content
            assert not (await lookup(client, **ref(promoted)))["results"]

    asyncio.run(scenario())


def test_lookup_from_recall_excerpt_after_consolidation(mcp, monkeypatch):
    monkeypatch.setenv("LM_DELIVERY_SNIPPET_LADDER", "120")
    common = "The harbor inspection team files a routine written report every morning before leaving the office. "
    notes = [mcp.memory_store.append_trace(
        common * 3 + "\n\n" + detail, {"scope": SCOPE},
    ) for detail in (CLAIM, "Record the weather.", "Record the water level.")]

    async def scenario():
        async with Client(mcp) as client:
            built = (await client.call_tool("memory_consolidate", {"scope": SCOPE, "force": True})).data
            digest, = built["concepts_created"]
            assert "digest_spans" not in digest["provenance"]
            recall = (await client.call_tool("memory_recall", {
                "scope": SCOPE, "query": "cobalt lamp pier gate", "max_results": 5,
            })).data
            hit = next(item for item in recall["results"] if item["id"] == digest["id"])
            assert hit["delivery"] == "snippet" and CLAIM in hit["content"]
            result = await lookup(client, node_id=hit["id"], scope=SCOPE, passage=CLAIM,
                                  digest_version=hit["provenance"]["digest_version"])
            source, = result["results"]
            assert source["id"] == notes[0].id and source["content"] == notes[0].content
            assert result["source_start"] == notes[0].content.index(CLAIM)

    asyncio.run(scenario())


@pytest.mark.parametrize("same_text", [False, True])
def test_refresh_nested_claim_with_unchanged_promotion(mcp, same_text):
    store = mcp.memory_store
    traces = [store.append_trace(
        CLAIM if same_text else CLAIM + "\n\n" + agent * 70, {"scope": SCOPE, "agent": agent},
    ) for agent in ("alpha", "bravo")]
    next_source, first_source = sorted(traces, key=lambda node: node.id)

    def consolidate():
        return c.memory_consolidate(store, scope=SCOPE, force=True, min_cluster_size=2)

    local, = consolidate().concepts_created
    # Leave room for the claim but neither longer passage in the promotion.
    for name, text in [("weather", "Weather " * 134), ("north", "North pier.")]:
        store.create_node(
            level="concept", content=text, context={"scope": f"project:{name}"},
            embedding=c._stored_vector(local),
            stats={"confidence": 0.9, "unique_agents": 2, "usefulness_score": int(name == "weather")},
        )
    promoted, = c._cross_scope_promotion(store, local)

    async def follow(client, node):
        result = await lookup(client, scope=SCOPE, **ref(node))
        concept, = result["results"]
        assert concept["id"] == local.id
        origin, = (await lookup(
            client, scope=SCOPE, node_id=concept["id"], passage=CLAIM,
            passage_start=result["source_start"], digest_version=concept["provenance"]["digest_version"],
        ))["results"]
        return origin["id"]

    async def scenario():
        async with Client(mcp) as client:
            assert await follow(client, promoted) == first_source.id
            store.update_node(next_source.id, stats={"access_count": 20})
            consolidate()
            current = store.get_node(promoted.id)
            assert (store.get_node(local.id).content == local.content) == same_text
            assert current.content == promoted.content
            for key in ("promotion_events", "source_coverage", "source_concepts"):
                assert current.provenance[key] == promoted.provenance[key]
            for stale in (local, promoted):
                assert not (await lookup(client, scope=SCOPE, **ref(stale)))["results"]
            assert not (await lookup(client, scope="global", **ref(current)))["results"]
            assert await follow(client, current) == next_source.id

            before = store.connection.total_changes
            consolidate()
            assert store.connection.total_changes == before

    asyncio.run(scenario())


def test_passage_projects_only_the_source_version(mcp, monkeypatch):
    store = mcp.memory_store
    source = store.append_trace(CLAIM, {"scope": SCOPE})
    digest = cluster(store, source)
    decode, hydrate = storage._json_loads, storage._node_from_row
    reads, nodes = [], []

    def counted(raw, default):
        reads.append(len(raw or ""))
        return decode(raw, default)

    def materialized(row, **kwargs):
        nodes.append(row["id"])
        return hydrate(row, **kwargs)

    async def scenario():
        async with Client(mcp) as client:
            work = []
            for size in (1, 2 * 1024 * 1024):
                other = "x" * size
                store.update_node(source.id, context={"scope": SCOPE, "procedure": other},
                                  provenance={"supersedes": other, "corrections": [{"reason": other}]})
                full = store.get_nodes([source.id], include_embedding=False)[source.id]
                expected = knowledge_node(full, history=False) | {"superseded": False, "superseded_by": []}
                reads.clear()
                nodes.clear()
                before = store.connection.total_changes
                with monkeypatch.context() as capture:
                    capture.setattr(storage, "_json_loads", counted)
                    capture.setattr(storage, "_node_from_row", materialized)
                    result = await lookup(client, scope=SCOPE, **ref(digest))
                assert result == {"results": [expected], "count": 1, "source_start": 0}
                assert before == store.connection.total_changes
                assert nodes == [digest.id]
                work.append(sum(reads))
            assert work[0] == work[1]

    asyncio.run(scenario())


@pytest.mark.parametrize("level", ["trace", "schema", "concept"])
def test_source_version_uses_stored_value_even_if_hidden(mcp, level):
    store = mcp.memory_store
    source = store.create_node(level=level, content=CLAIM, context={"scope": SCOPE})
    raw = r'{"digest_version":"old","digest_version\u0000suffix":0,"dig\u0065st_version":[true,null]}'
    with store.transaction():
        store.connection.execute("UPDATE nodes SET provenance=? WHERE id=?", (raw.encode(), source.id))
    current = store.get_node(source.id)
    digest = cluster(store, current)

    async def scenario():
        async with Client(mcp) as client:
            result = await lookup(client, **ref(digest))
            expected = knowledge_node(current, history=False) | {"superseded": False, "superseded_by": []}
            assert result == {"results": [expected], "count": 1, "source_start": 0}
            store.update_node(source.id, provenance={"digest_version": [1, None]})
            assert await lookup(client, **ref(digest)) == {"count": 0, "results": []}

    asyncio.run(scenario())


def test_passage_keeps_source_and_validity_in_the_digest_snapshot(mcp, monkeypatch):
    store = mcp.memory_store
    source = store.append_trace(CLAIM, {"scope": SCOPE})
    correction = store.append_trace("Updated lamp.", {"scope": SCOPE})
    digest = cluster(store, source)
    read = store.get_node_knowledge

    def change_then_read(*args, **kwargs):
        assert store.connection.in_transaction
        with storage.MemoryStore(store.db_path) as writer:
            writer.create_connection(correction.id, source.id, "supersedes")
            writer.soft_delete_node(source.id, reason="retired")
        return read(*args, **kwargs)

    async def scenario():
        async with Client(mcp) as client:
            with monkeypatch.context() as capture:
                capture.setattr(store, "get_node_knowledge", change_then_read)
                old = await lookup(client, scope=SCOPE, **ref(digest))
            new = await lookup(client, scope=SCOPE, **ref(digest))
            for result, node, links in [(old, source, []), (new, store.get_node(source.id), [correction.id])]:
                entry = knowledge_node(node, history=False) | {"superseded": bool(links), "superseded_by": links}
                assert result == {"results": [entry], "count": 1, "source_start": 0}

    asyncio.run(scenario())


def test_passage_scope_precedes_each_body(mcp):
    store = mcp.memory_store
    source = store.append_trace(CLAIM, {"scope": SCOPE})
    digest = cluster(store, source)

    async def scenario():
        async with Client(mcp) as client:
            for node in (source, digest):
                with store.transaction():
                    store.connection.execute(
                        "UPDATE nodes SET scope='project:other', provenance='{' WHERE id=?", (node.id,),
                    )
                assert await lookup(client, scope=SCOPE, **ref(digest)) == {"count": 0, "results": []}
                with pytest.raises(ToolError, match="Expecting"):
                    await lookup(client, **ref(digest))

    asyncio.run(scenario())


def test_passage_requires_readable_source(mcp):
    store = mcp.memory_store
    source = store.append_trace(CLAIM, {"scope": SCOPE})
    digest = cluster(store, source)
    cases = [
        ("context", '{"task":1}\x00bad'), ("corrections", "{"), ("embedding", "bad"),
        ("source_traces", b"["), ("provenance", "[]"), ("provenance", "{bad:true}"),
        ("access_count", "bad"),
    ]
    if limit := sys.get_int_max_str_digits():
        cases.append(("context", '{"other":' + "9" * (limit + 1) + "}"))

    async def scenario():
        async with Client(mcp) as client:
            for column, value in cases:
                original = store.connection.execute(
                    f"SELECT {column} FROM nodes WHERE id=?", (source.id,),
                ).fetchone()[0]
                sql = f"UPDATE nodes SET {column}=? WHERE id=?"
                with store.transaction():
                    store.connection.execute(sql, (value, source.id))
                with pytest.raises((ValueError, TypeError)) as full:
                    store.get_nodes([source.id], include_embedding=False)
                with pytest.raises(type(full.value)):
                    store.get_node_knowledge([source.id], history=False)
                before = store.connection.total_changes
                with pytest.raises(ToolError):
                    await lookup(client, **ref(digest))
                assert store.connection.total_changes == before
                with store.transaction():
                    store.connection.execute(sql, (original, source.id))

    asyncio.run(scenario())
