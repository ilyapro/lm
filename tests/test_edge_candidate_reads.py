"""Bounded provenance readers retain rule semantics without full node bodies."""

import asyncio
import json
import sqlite3
import threading

from fastmcp import Client
import pytest

from living_memory import edge_derivation as ed, server, storage
from living_memory.file_evidence import file_citations


def tuples(edges):
    return sorted((e.source_id, e.target_id, e.type, e.weight,
                   json.dumps(e.metadata, sort_keys=True)) for e in edges)


def expected(a, b, weight, metadata):
    return (*sorted((a.id, b.id)), "related", weight, json.dumps(metadata, sort_keys=True))


@pytest.mark.parametrize("kind,peers,duplicates,edge_count", [
    ("commit", 9, 1, 9), ("commit", 10, 1, 0),
    ("file", 19, 1, 19), ("file", 20, 1, 0),
    ("file", 18, 2, 18), ("file", 19, 2, 0),
])
def test_caps_include_source_and_duplicate_occurrences(
    tmp_path, kind, peers, duplicates, edge_count,
):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        context = {"commit": "abc1234ff"} if kind == "commit" else {"scope": "project:edges", "files": ["shared"]}
        targets = [store.create_node(level=("trace", "concept", "schema")[i % 3],
                                     content=f"Peer {i}", context=context) for i in range(peers)]
        stale = store.append_trace("Retired peer", context)
        store.soft_delete_node(stale.id)
        note = store.append_trace("Source", context if kind == "commit" else {"scope": "project:edges", "files": ["shared"] * duplicates})
        metadata = ({"rule": "R4a", "basis": "same_commit", "commit": "abc1234"}
                    if kind == "commit" else {"rule": "R4b", "basis": "shared_files", "files": ["shared"]})
        oracle = [expected(note, peer, 0.9 if kind == "commit" else 0.65, metadata)
                  for peer in targets[:edge_count]]
        with pytest.raises(RuntimeError, match="rollback"):
            with store.transaction():
                assert tuples(ed.derive_edges_for_new_trace(store, note)) == sorted(oracle)
                raise RuntimeError("rollback")
        assert store.list_connections() == []


@pytest.mark.parametrize("kind", ["commit", "file"])
def test_json_truthiness_and_multiple_shared_files(tmp_path, kind):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        context = {"commit": " ABC1234abcdef "} if kind == "commit" else {"scope": "project:edges", "files": ["one", "one", "two"]}
        flags = [True, False, [], {}, "false", 0, None, 1]
        peers = [store.append_trace(f"Peer {i}", {**context, "is_rejected_alternative": flag})
                 for i, flag in enumerate(flags)]
        note = store.append_trace("Source", {**context, "is_rejected_alternative": True})
        metadata = ({"rule": "R4a", "basis": "same_commit", "commit": "abc1234"}
                    if kind == "commit" else {"rule": "R4b", "basis": "shared_files", "files": ["one", "two"]})
        oracle = [expected(note, peers[i], 0.9 if kind == "commit" else 0.8, metadata)
                  for i in [1, 2, 3, 5, 6]]
        assert tuples(ed.derive_edges_for_new_trace(store, note)) == sorted(oracle)


@pytest.mark.parametrize("value,prefix,selected,linked", [
    (" ABC1234ff ", "abc1234", True, True),
    ("\tabc1234ff\t", "abc1234", False, False),
    (123456789, "1234567", True, True),
    (1234567.5, "1234567", True, True),
    (123456789012345678901234567890, "1.23456", True, False),
    (["abcdefg"], '["abcde', True, False),
    ({"abcdefg": 1}, '{"abcde', True, False),
    ([], "abcdefg", False, False), ({}, "abcdefg", False, False),
    (False, "abcdefg", False, False), (None, "abcdefg", False, False),
])
def test_commit_sql_membership_and_python_normalization(tmp_path, value, prefix, selected, linked):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        peer = store.append_trace("Peer", {"commit": value})
        note = store.append_trace("Source", {"commit": prefix})
        candidates = ed._commit_group_candidates(store, note, prefix)
        assert [c.id for c in candidates] == ([peer.id] if selected else [])
        if selected:
            assert candidates[0].context["commit"] == value
            assert type(candidates[0].context["commit"]) is type(value)
        oracle = [expected(note, peer, 0.9, {"rule": "R4a", "basis": "same_commit", "commit": prefix})] if linked else []
        assert tuples(ed.derive_edges_for_new_trace(store, note)) == oracle


@pytest.mark.parametrize("kind", ["commit", "file", "files"])
@pytest.mark.parametrize("denied", ["content", "provenance", "id", "decayed", "context", "SQL"])
def test_required_reads_fail_and_unused_bodies_can_be_denied(tmp_path, monkeypatch, kind, denied):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        context = {"commit": "abc1234ff"} if kind == "commit" else {"scope": "project:edges", "files": ["shared", "second"] if kind == "files" else ["shared"]}
        peer = store.create_node(level="trace", content="b" * 131072,
                                 context={**context, "procedure": "p" * 131072},
                                 provenance={"unrelated": "h" * 65536})
        note = store.append_trace("Source", context)
        # Unrelated malformed provenance must never reach a full node decoder.
        store.connection.execute("UPDATE nodes SET provenance = '{' WHERE id = ?", (peer.id,))
        reads = set()

        def authorize(action, table, column, *_args):
            if action == sqlite3.SQLITE_SELECT and denied == "SQL":
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and table == "nodes":
                reads.add(column)
                if column == denied:
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def unexpected(_row):
            pytest.fail("candidate materialized a full Node")

        monkeypatch.setattr(storage, "_node_from_row", unexpected)
        store.connection.set_authorizer(authorize)
        try:
            if denied in {"content", "provenance"}:
                assert len(ed.derive_edges_for_new_trace(store, note)) == 1
                assert reads == ({"id", "decayed", "context"} if kind == "commit" else {"id", "decayed", "context", "scope"})
            else:
                with pytest.raises(sqlite3.DatabaseError):
                    ed.derive_edges_for_new_trace(store, note)
        finally:
            store.connection.set_authorizer(None)
        if denied not in {"content", "provenance"}:
            assert store.list_connections() == []


@pytest.mark.parametrize("kind", ["commit", "file", "files"])
def test_malformed_required_context_is_not_a_missing_candidate(tmp_path, kind):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        context = {"commit": "abc1234ff"} if kind == "commit" else {"scope": "project:edges", "files": ["shared", "second"] if kind == "files" else ["shared"]}
        peer = store.append_trace("Peer", context)
        note = store.append_trace("Source", context)
        # Corruption fixture: expression indexes otherwise reject this UPDATE.
        store.connection.execute("DROP INDEX idx_nodes_commit_prefix")
        store.connection.execute("DROP INDEX idx_nodes_files_present")
        store.connection.execute("UPDATE nodes SET context = '{' WHERE id = ?", (peer.id,))
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            ed.derive_edges_for_new_trace(store, note)
        assert store.list_connections() == []


@pytest.mark.parametrize("field", ["commit", "is_rejected_alternative"])
def test_malformed_selected_json_is_not_swallowed(tmp_path, field):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        row = store.connection.execute(f'SELECT \'peer\' AS id, 0 AS decayed, \'{{\' AS "{field}"').fetchone()
        with pytest.raises(json.JSONDecodeError):
            ed._candidate_from_row(row)


def test_rules_merge_weights_metadata_and_remain_idempotent(tmp_path):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        context = {"scope": "project:edges", "commit": "abc1234ff", "files": ["one", "two"]}
        peer = store.append_trace("Peer", context)
        note = store.append_trace("Source", context)
        store.create_connection(*sorted((peer.id, note.id)), "related", weight=0.94, metadata={"kept": True})
        ed.derive_edges_for_new_trace(store, note)
        first = store.list_connections()
        assert tuples(first) == [expected(peer, note, 0.94, {
            "kept": True, "rule": "R4b", "basis": "shared_files", "commit": "abc1234", "files": ["one", "two"],
        })]
        ed.derive_edges_for_new_trace(store, note)
        assert tuples(store.list_connections()) == tuples(first)
        # The final contribution by itself is an unchanged upsert.
        edge = ed.rule_r4b_shared_files(note, {key: [peer, note] for key, _ in file_citations(note.scope, note.context)})[0]
        before = store.list_connections()[0]
        assert ed.upsert_derived_edge(store, edge) == before


@pytest.mark.parametrize("kind", ["commit", "file", "files"])
@pytest.mark.parametrize("fault", ["removed", "writer"])
def test_writer_revalidates_endpoints_and_enclosing_transaction_rolls_back(tmp_path, monkeypatch, kind, fault):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        context = {"commit": "abc1234ff"} if kind == "commit" else {"scope": "project:edges", "files": ["shared", "second"] if kind == "files" else ["shared"]}
        peers = [store.append_trace(f"Peer {i}", context) for i in range(2)]
        note = store.append_trace("Source", context)
        name = "_commit_group_candidates" if kind == "commit" else "_file_citation_candidates"
        read = getattr(ed, name)

        def removed(*args):
            rows = read(*args)
            store.connection.execute("DELETE FROM nodes WHERE id = ?", (peers[1].id,))
            return rows

        if fault == "removed":
            monkeypatch.setattr(ed, name, removed)
        else:
            store.connection.execute(f"""CREATE TRIGGER reject_edge BEFORE INSERT ON connections
                WHEN NEW.source_id = '{peers[1].id}' OR NEW.target_id = '{peers[1].id}'
                BEGIN SELECT RAISE(ABORT, 'edge fault'); END""")
        with pytest.raises(KeyError if fault == "removed" else sqlite3.IntegrityError):
            with store.transaction():
                ed.derive_edges_for_new_trace(store, note)
        assert store.get_node(peers[1].id) == peers[1]
        assert store.list_connections() == []


@pytest.mark.parametrize("kind", ["commit", "file", "files"])
@pytest.mark.parametrize("fault", [None, "context", "SQL", "writer"])
def test_fastmcp_remember_keeps_required_commit_and_guard(tmp_path, monkeypatch, kind, fault):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    monkeypatch.setattr(server, "_decay_sweep_if_due", lambda store: None)
    guard = threading.RLock()
    monkeypatch.setattr(server, "RLock", lambda: guard)
    mcp = server.create_mcp_server(tmp_path / "memory.sqlite3")
    store = mcp.memory_store
    try:
        context = {"commit": "abc1234ff"} if kind == "commit" else {"scope": "project:edges", "files": ["shared", "second"] if kind == "files" else ["shared"]}
        peer = store.append_trace("Peer", context)
        name = "_commit_group_candidates" if kind == "commit" else "_file_citation_candidates"
        read = getattr(ed, name)
        observations = []

        def authorize(action, table, column, *_args):
            if fault == "SQL" and action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and table == "nodes" and column in {"content", "provenance", fault}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def observed(*args):
            observations.append((guard._is_owned(), store.connection.in_transaction))
            store.connection.set_authorizer(authorize)
            try:
                return read(*args)
            finally:
                store.connection.set_authorizer(None)

        monkeypatch.setattr(ed, name, observed)
        if fault == "writer":
            store.connection.execute("""CREATE TRIGGER reject_edge BEFORE INSERT ON connections
                BEGIN SELECT RAISE(ABORT, 'edge fault'); END""")

        async def scenario():
            async with Client(mcp) as client:
                result = await client.call_tool("memory_remember", {"content": "Source", "context": context})
                assert not result.is_error
                return result.data["node"]["id"]

        node_id = asyncio.run(scenario())
        assert observations == [(True, False)]
        node = store.get_node(node_id)
        assert node is not None
        metadata = ({"rule": "R4a", "basis": "same_commit", "commit": "abc1234"}
                    if kind == "commit" else {"rule": "R4b", "basis": "shared_files", "files": context["files"]})
        assert tuples(store.list_connections()) == ([expected(node, peer, 0.9 if kind == "commit" else (0.8 if kind == "files" else 0.65), metadata)] if fault is None else [])
        assert not store.connection.in_transaction
    finally:
        mcp.auto_consolidation.close()
        store.close()


def test_grouped_files_preserve_occurrences_sql_values_and_input_order(tmp_path):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        peer = store.append_trace("Peer", {"scope": "project:edges", "files": [
            "a", "a", "b", 7, True, None, {"a": 1}, [1], "7", "True", "None", "[1]",
        ], "is_rejected_alternative": []})
        stale = store.append_trace("Retired", {"scope": "project:edges", "files": ["a", "b"]})
        store.soft_delete_node(stale.id)
        store.append_trace("Scalar files", {"scope": "project:edges", "files": "a"})
        names = ["b", "a", "7", "True", "None", "[1]", '{"a":1}', "1", "null"]
        names += [f"absent-{i}" for i in range(ed._FILE_CITATION_BATCH_SIZE)]
        note = store.append_trace("Source", {"scope": "project:edges", "files": names + ["a"]})
        counts = dict(zip(names[:9], [1, 2, 1, 1, 1, 1, 0, 0, 0]))
        citing = ed._file_citation_candidates(store, dict(file_citations(note.scope, note.context)))
        assert [key.split("\0")[1] for key in citing] == names
        for key, rows in citing.items():
            fname = key.split("\0")[1]
            expected_ids = [peer.id] * counts.get(fname, 0)
            expected_ids += [note.id] * (2 if fname == "a" else 1)
            assert [row.id for row in rows] == sorted(expected_ids)
            assert all(row.context == {"is_rejected_alternative": []}
                       for row in rows if row.id == peer.id)
        edges = ed.derive_edges_for_new_trace(store, note)
        assert tuples(edges) == [expected(note, peer, 0.95, {
            "rule": "R4b", "basis": "shared_files", "files": names[:6],
        })]
        assert [edge.id for edge in ed.derive_edges_for_new_trace(store, note)] == [edge.id for edge in edges]


def test_file_owner_does_not_rescan_context_for_each_occurrence(tmp_path):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        store.append_trace("Peer", {"scope": "project:edges", "files": ["other/a"] * 50})
        scans = []

        def instr(text, part):
            scans.append(part)
            return text.find(part) + 1

        def valid(text):
            scans.append("json_valid")
            return 1

        store.connection.create_function("instr", 2, instr, deterministic=True)
        store.connection.create_function("json_valid", 1, valid, deterministic=True)
        key = "project:edges\0src/a"
        assert ed._file_citation_candidates(store, [key]) == {key: []}
        assert scans == [r"\u0000", "json_valid"]


def test_grouped_files_bound_each_file_before_selected_json(tmp_path, monkeypatch):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        hub = store.create_node(level="trace", node_id="a-hub", content="Hub", context={"scope": "project:edges", "files": ["hot"] * 21})
        overflow = store.create_node(level="trace", node_id="b-overflow", content="Overflow", context={"scope": "project:edges", "files": ["hot"] * 100})
        peer = store.create_node(level="trace", node_id="c-peer", content="Peer", context={"scope": "project:edges", "files": ["cold"]})
        note = store.create_node(level="trace", node_id="d-source", content="Source", context={"scope": "project:edges", "files": ["hot", "cold"]})
        decode = ed._candidate_from_row
        decoded = []

        def selected(row):
            assert row["id"] != overflow.id
            decoded.append(row["id"])
            return decode(row)

        monkeypatch.setattr(ed, "_candidate_from_row", selected)
        assert tuples(ed.derive_edges_for_new_trace(store, note)) == [expected(note, peer, 0.65, {
            "rule": "R4b", "basis": "shared_files", "files": ["cold"],
        })]
        assert decoded == [hub.id] * 21 + [peer.id, note.id]


@pytest.mark.parametrize("names,raises", [
    (["hot", "warm"], False), (["hot", "absent"], True),
])
def test_grouped_file_limit_preserves_required_source_errors(tmp_path, names, raises):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        hub = store.create_node(level="trace", node_id="a-hub", content="Hub",
                                context={"scope": "project:edges", "files": ["hot", "warm"] * 21})
        bad = store.create_node(level="trace", node_id="z-tail", content="Bad tail",
                                context={"scope": "project:edges", "files": ["hot"]})
        store.connection.execute("DROP INDEX idx_nodes_commit_prefix")
        store.connection.execute("DROP INDEX idx_nodes_files_present")
        store.connection.execute("UPDATE nodes SET context = '{' WHERE id = ?", (bad.id,))
        if raises:
            with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
                ed._file_citation_candidates(store, ["project:edges\0" + f for f in names])
        else:
            rows = ed._file_citation_candidates(store, ["project:edges\0" + f for f in names])
            assert {f.split("\0")[1]: [r.id for r in citing] for f, citing in rows.items()} == {
                f: [hub.id] * 21 for f in names
            }
        # Neither success nor failure leaves the request callback registered.
        with pytest.raises(sqlite3.OperationalError):
            store.connection.execute("SELECT _lm_file_citation_admit('hot', 'global', '[]')").fetchone()


def test_grouped_file_selected_json_failure_closes_cursor(tmp_path, monkeypatch):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        peer = store.append_trace("Peer", {"scope": "project:edges", "files": ["one", "two"]})
        decode = ed._candidate_from_row

        def malformed(row):
            return decode({"id": row["id"], "decayed": row["decayed"],
                           "is_rejected_alternative": "{"})

        with monkeypatch.context() as patch:
            patch.setattr(ed, "_candidate_from_row", malformed)
            with pytest.raises(json.JSONDecodeError):
                ed._file_citation_candidates(store, ["project:edges\0one", "project:edges\0two"])
        rows = ed._file_citation_candidates(store, ["project:edges\0one", "project:edges\0two"])
        assert {f.split("\0")[1]: [r.id for r in citing] for f, citing in rows.items()} == {
            "one": [peer.id], "two": [peer.id],
        }


def _set_raw_context(store: storage.MemoryStore, node_id: str, raw_json: str) -> None:
    store.connection.execute("UPDATE nodes SET context = ? WHERE id = ?", (raw_json, node_id))


@pytest.mark.parametrize("kind,key,value,counts", [
    ("file", "files", ["src/shared.py"], (0, 1, 20)),
    ("commit", "commit", "abc1234", (0, 1, 10)),
])
def test_nul_alias_peers_do_not_match_or_consume_limit(kind, key, value, counts):
    for decoy_count in counts:
        with storage.MemoryStore(":memory:") as store:
            for index in range(decoy_count):
                store.append_trace(
                    f"Decoy {index}",
                    {"scope": "project:edges", f"{key}\0else": value},
                )
            first = store.append_trace("First real", {"scope": "project:edges", key: value})
            second = store.append_trace("Second real", {"scope": "project:edges", key: value})
            edges = ed.derive_edges_for_new_trace(store, second)
            assert len(edges) == 1
            assert {edges[0].source_id, edges[0].target_id} == {first.id, second.id}
            assert store.list_connections() == edges


@pytest.mark.parametrize("field", ['"commit":"abc1234"', '"files":["shared"]'])
def test_repeated_rejection_marker_matches_full_peers(field):
    with storage.MemoryStore(":memory:") as store:
        context = {"scope": "project:edges", **json.loads("{" + field + "}")}
        for first, last in [("true", "false"), ("false", "true")]:
            peer = store.append_trace(first, context)
            _set_raw_context(
                store, peer.id,
                f'{{{field},"is_rejected_alternative":{first},"is_rejected_alternative":{last}}}',
            )
        source = store.append_trace("Source", {**context, "is_rejected_alternative": True})
        expected_ids = {n.id for n in store.list_nodes() if not ed.is_rejected_alternative(n)}
        edges = ed.derive_edges_for_new_trace(store, source)
        assert {e.source_id if e.target_id == source.id else e.target_id for e in edges} == expected_ids


def test_r4a_nul_coexistence_both_orders_ra_decay_and_pure_rule_parity():
    with storage.MemoryStore(":memory:") as store:
        real_first = store.append_trace("Real first", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, real_first.id,
            r'{"scope":"project:edges","commit":"ABC1234ff","commit\u0000else":"zzz9999"}',
        )
        fake_first = store.append_trace("Fake first", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, fake_first.id,
            r'{"scope":"project:edges","commit\u0000else":"zzz9999","commit":" ABC1234ff "}',
        )
        fake_null_first = store.append_trace("Fake null first", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, fake_null_first.id,
            r'{"scope":"project:edges","commit\u0000else":null,"commit":"abc123499"}',
        )
        fake_match_real_other = store.append_trace("Fake matches real differs", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_match_real_other.id,
            r'{"scope":"project:edges","commit\u0000else":"abc1234","commit":"zzz9999"}',
        )
        fake_ra_only = store.append_trace("Fake RA only", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, fake_ra_only.id,
            r'{"scope":"project:edges","commit":"abc1234","is_rejected_alternative\u0000else":true}',
        )
        fake_ra_true_real_false = store.append_trace("Fake RA true real false", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, fake_ra_true_real_false.id,
            r'{"scope":"project:edges","commit":"abc1234","is_rejected_alternative\u0000else":true,"is_rejected_alternative":false}',
        )
        fake_ra_false_real_true = store.append_trace("Fake RA false real true", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, fake_ra_false_real_true.id,
            r'{"scope":"project:edges","commit":"abc1234","is_rejected_alternative\u0000else":false,"is_rejected_alternative":true}',
        )
        fake_ra_false_real_str_false = store.append_trace("Fake RA false real str false", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, fake_ra_false_real_str_false.id,
            r'{"scope":"project:edges","commit":"abc1234","is_rejected_alternative\u0000else":false,"is_rejected_alternative":"false"}',
        )
        decayed = store.append_trace("Decayed", {"scope": "project:edges", "commit": "abc1234"})
        _set_raw_context(
            store, decayed.id,
            r'{"scope":"project:edges","commit\u0000else":"zzz9999","commit":"abc1234"}',
        )
        store.soft_delete_node(decayed.id)

        source = store.append_trace(
            "Source RA",
            {"scope": "project:edges", "commit": "abc1234", "is_rejected_alternative": True},
        )
        all_nodes = store.list_nodes(include_decayed=True, limit=100)
        oracle = ed.rule_r4a_same_commit(source, all_nodes)
        actual = ed.derive_edges_for_new_trace(store, source)
        assert tuples(actual) == sorted(
            (e.source_id, e.target_id, e.type, e.weight, json.dumps(e.metadata, sort_keys=True))
            for e in oracle
        )
        linked_ids = {e.source_id if e.target_id == source.id else e.target_id for e in actual}
        assert linked_ids == {
            real_first.id,
            fake_first.id,
            fake_null_first.id,
            fake_ra_only.id,
            fake_ra_true_real_false.id,
        }


def test_r4b_nul_coexistence_both_orders_owner_ra_duplicates_and_pure_rule_parity():
    with storage.MemoryStore(":memory:") as store:
        real_first = store.append_trace("Real files first", {"scope": "project:edges"})
        _set_raw_context(
            store, real_first.id,
            r'{"scope":"project:edges","files":["src/shared.py","src/shared.py"],"files\u0000else":["src/other.py"]}',
        )
        fake_first = store.append_trace("Fake files first", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_first.id,
            r'{"scope":"project:edges","files\u0000else":["src/other.py"],"files":["src/shared.py"]}',
        )
        fake_null_first = store.append_trace("Fake null files first", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_null_first.id,
            r'{"scope":"project:edges","files\u0000else":null,"files":["src/shared.py"]}',
        )
        fake_scalar_first = store.append_trace("Fake scalar files first", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_scalar_first.id,
            r'{"scope":"project:edges","files\u0000else":"not-array","files":["src/shared.py"]}',
        )
        real_scalar_fake_array = store.append_trace("Real scalar fake array", {"scope": "project:edges"})
        _set_raw_context(
            store, real_scalar_fake_array.id,
            r'{"scope":"project:edges","files\u0000else":["src/shared.py"],"files":"src/shared.py"}',
        )
        fake_repo_only = store.append_trace("Fake repo falls back to scope", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_repo_only.id,
            r'{"scope":"project:edges","repo\u0000else":"/wrong/repo","files":["src/shared.py"]}',
        )
        fake_project_before_real = store.append_trace("Fake project before real", {"scope": "project:other"})
        _set_raw_context(
            store, fake_project_before_real.id,
            r'{"scope":"project:other","project\u0000else":"wrong","project":"edges","files":["src/shared.py"]}',
        )
        fake_ra_true_real_false = store.append_trace("Fake RA true real false", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_ra_true_real_false.id,
            r'{"scope":"project:edges","files":["src/shared.py"],"is_rejected_alternative\u0000else":true,"is_rejected_alternative":false}',
        )
        fake_ra_false_real_true = store.append_trace("Fake RA false real true", {"scope": "project:edges"})
        _set_raw_context(
            store, fake_ra_false_real_true.id,
            r'{"scope":"project:edges","files":["src/shared.py"],"is_rejected_alternative\u0000else":false,"is_rejected_alternative":true}',
        )
        repo_peer_fake_first = store.append_trace("Repo peer fake first", {"scope": "project:other"})
        _set_raw_context(
            store, repo_peer_fake_first.id,
            r'{"scope":"project:other","repo\u0000else":"/wrong/repo","repo":"/code/real","files":["src/shared.py"]}',
        )
        worktree_peer_fake_first = store.append_trace("Worktree peer fake first", {"scope": "project:other"})
        _set_raw_context(
            store, worktree_peer_fake_first.id,
            r'{"scope":"project:other","worktree\u0000else":"/wrong/wt","worktree":"/code/real/.worktrees/wt1","files":["src/shared.py"]}',
        )

        # Scope-owned source (RA=True to verify exact RA filtering).
        source = store.append_trace(
            "Source scope",
            {"scope": "project:edges", "files": ["src/shared.py"], "is_rejected_alternative": True},
        )
        active = store.list_nodes(limit=100)
        postings: dict[str, list[storage.Node]] = {}
        for item in active:
            for key, _ in file_citations(item.scope, item.context):
                postings.setdefault(key, []).append(item)
        oracle = ed.rule_r4b_shared_files(source, postings)
        actual = ed.derive_edges_for_new_trace(store, source)
        assert tuples(actual) == sorted(
            (e.source_id, e.target_id, e.type, e.weight, json.dumps(e.metadata, sort_keys=True))
            for e in oracle
        )
        linked_ids = {e.source_id if e.target_id == source.id else e.target_id for e in actual}
        assert linked_ids == {
            real_first.id,
            fake_first.id,
            fake_null_first.id,
            fake_scalar_first.id,
            fake_repo_only.id,
            fake_project_before_real.id,
            fake_ra_true_real_false.id,
        }

        # Duplicate occurrences inside a NUL-bearing node count toward MAX_FILE_FANOUT.
        citing = ed._file_citation_candidates(store, dict(file_citations(source.scope, source.context)))
        key = "project:edges\0src/shared.py"
        assert [c.id for c in citing[key]].count(real_first.id) == 2

        # Repo/worktree owner parity when fake repo/worktree precedes real key.
        repo_source = store.append_trace(
            "Repo source",
            {"scope": "project:third", "repo": "/code/real", "files": ["src/shared.py"]},
        )
        repo_edges = ed.derive_edges_for_new_trace(store, repo_source)
        assert {e.source_id if e.target_id == repo_source.id else e.target_id for e in repo_edges} == {
            repo_peer_fake_first.id,
            worktree_peer_fake_first.id,
        }


def test_r4a_r4b_ordinary_query_plans_stay_indexed_without_body_hydration(tmp_path, monkeypatch):
    with storage.MemoryStore(tmp_path / "memory.sqlite3") as store:
        for i in range(40):
            store.create_node(
                level="trace",
                content="x" * 16384,
                context={"scope": "project:edges", "extra": f"item-{i}"},
                provenance={"blob": "p" * 8192},
            )
        peer = store.create_node(
            level="trace",
            content="y" * 16384,
            context={"scope": "project:edges", "commit": "abc1234ff", "files": ["src/shared.py"]},
            provenance={"blob": "q" * 8192},
        )
        note = store.append_trace(
            "Source",
            {"scope": "project:edges", "commit": "abc1234ff", "files": ["src/shared.py"]},
        )

        r4a_plan = [
            row[3] for row in store.connection.execute(
                f"""
                EXPLAIN QUERY PLAN
                SELECT id, decayed, {ed._COMMIT_PROJECTION_SQL} AS context_fields
                FROM nodes
                WHERE substr(lower(trim(json_extract(context, '$.commit'))), 1, 7) = ?
                  AND json_extract(context, '$.commit') IS NOT NULL
                  AND decayed = 0 AND id != ? AND instr(context, '\\u0000') = 0
                UNION ALL
                SELECT id, decayed, {ed._COMMIT_PROJECTION_SQL} AS context_fields
                FROM nodes
                WHERE instr(context, '\\u0000') > 0 AND decayed = 0 AND id != ?
                  AND ({ed._EXACT_COMMIT_SQL}) IS NOT NULL
                  AND substr(lower(trim({ed._EXACT_COMMIT_SQL})), 1, 7) = ?
                LIMIT ?
                """,
                ("abc1234", note.id, note.id, "abc1234", ed.MAX_COMMIT_GROUP),
            ).fetchall()
        ]
        assert any("idx_nodes_commit_prefix" in step for step in r4a_plan), r4a_plan
        assert any("idx_nodes_context_nul" in step for step in r4a_plan), r4a_plan
        assert not any(step == "SCAN nodes" for step in r4a_plan), r4a_plan

        statements = []
        store.connection.set_trace_callback(statements.append)
        try:
            ed._file_citation_candidates(store, dict(file_citations(note.scope, note.context)))
        finally:
            store.connection.set_trace_callback(None)
        query, = (sql for sql in statements if "_lm_file_citation_admit" in sql)
        store.connection.create_function("_lm_file_citation_admit", 3, lambda *_a: True)
        try:
            r4b_plan = [row[3] for row in store.connection.execute("EXPLAIN QUERY PLAN " + query)]
        finally:
            store.connection.create_function("_lm_file_citation_admit", 3, None)
        assert any("idx_nodes_files_present" in step for step in r4b_plan), r4b_plan
        assert any("idx_nodes_context_nul" in step for step in r4b_plan), r4b_plan
        assert not any(step == "SCAN n" for step in r4b_plan), r4b_plan

        def unexpected(_row):
            pytest.fail("ordinary derivation hydrated a full Node")

        monkeypatch.setattr(storage, "_node_from_row", unexpected)
        edges = ed.derive_edges_for_new_trace(store, note)
        assert len(edges) == 2
        assert {edges[0].source_id, edges[0].target_id} == {peer.id, note.id}
