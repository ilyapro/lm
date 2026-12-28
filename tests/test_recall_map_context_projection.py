"""Exact narrow metadata projection for recall-map residuals."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastmcp import Client
import pytest

from living_memory import recall_map as recall_map_module
from living_memory import storage as storage_module
from living_memory.recall_map import (
    RecallMapBuilder,
    SELECTION_LEDGER_REASON_CODES,
    _ballast_reason,
    _iter_path_strings,
    _node_subsystem,
    _structural_key,
)
from living_memory.retrieval import MemoryRecallService, RecallCandidateNode
from living_memory.server import create_mcp_server
from living_memory.storage import (
    MemoryStore,
    RECALL_MAP_CONTEXT_KEYS,
    RECALL_MAP_JOURNAL_KEYS,
    RECALL_MAP_PATH_FIELDS,
    RECALL_MAP_PROVENANCE_KEYS,
    RECALL_MAP_STRUCTURAL_FIELDS,
)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LM_RECALL_MIN_SCORE",
        "LM_RECALL_GATE_FORM",
        "LM_MAP_POOL_USEFULNESS_GATE",
        "LM_MAP_POOL_MIN_USEFULNESS",
        "LM_MAP_CURTAIL_DECAY",
        "LM_RECALL_MAP",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")


def _read_metadata_both_paths(
    store: MemoryStore,
    node_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, tuple[dict[str, object], dict[str, object]]]:
    """Read map metadata via both rowid-cache and id-query paths and assert equality."""
    with monkeypatch.context() as patch:
        patch.setattr(storage_module, "_ACTIVE_NODE_META_MIN_NODES", 0)
        store._clear_read_caches()
        rowid_meta = store.get_recall_map_metadata(node_ids)
        assert store._active_node_meta is not None
    with monkeypatch.context() as patch:
        patch.setattr(storage_module, "_ACTIVE_NODE_META_MIN_NODES", 10**9)
        store._clear_read_caches()
        id_meta = store.get_recall_map_metadata(node_ids)
        assert store._active_node_meta is None
    assert rowid_meta == id_meta
    return id_meta


def test_recall_map_key_sets_have_single_source_of_truth() -> None:
    assert recall_map_module.STRUCTURAL_FIELDS is RECALL_MAP_STRUCTURAL_FIELDS
    assert recall_map_module._PATH_FIELDS is RECALL_MAP_PATH_FIELDS
    assert recall_map_module._JOURNAL_METADATA_KEYS is RECALL_MAP_JOURNAL_KEYS
    assert RECALL_MAP_PROVENANCE_KEYS == RECALL_MAP_JOURNAL_KEYS
    expected_context_keys = tuple(
        dict.fromkeys((
            *RECALL_MAP_STRUCTURAL_FIELDS,
            *RECALL_MAP_PATH_FIELDS,
            *RECALL_MAP_JOURNAL_KEYS,
        ))
    )
    assert RECALL_MAP_CONTEXT_KEYS == expected_context_keys


def test_ambiguous_provenance_and_context_keys_match_full_node_on_both_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(":memory:")
    try:
        # Exact reproduction case plus exact-key control.
        nul_prov = store.create_node(
            level="trace",
            content="normal search note",
            provenance={"kind\u0000other": "monitoring_journal"},
        )
        exact_prov = store.create_node(
            level="trace",
            content="normal search note",
            provenance={"kind": "monitoring_journal"},
        )
        nul_ctx = store.create_node(
            level="trace",
            content="normal search note",
            context={
                "scope": "project:probe",
                "kind\u0000other": "monitoring_journal",
                "type\u0000other": "supervision_journal",
                "topic\u0000other": "phantom-topic",
                "procedure_id\u0000other": "phantom-proc",
                "files\u0000other": ["src/phantom/mod.py"],
                "procedure": {"steps": ["do not keep"]},
            },
        )
        exact_ctx = store.create_node(
            level="trace",
            content="normal search note",
            context={
                "scope": "project:probe",
                "kind": "monitoring_journal",
                "topic": "real-topic",
                "files": ["src/real/mod.py"],
                "procedure": {"steps": ["do not keep"]},
            },
        )
        order_cases = [
            r'{"kind":"supervision_journal","ki\u006ed":"evidence"}',
            r'{"ki\u006ed":"evidence","kind":"supervision_journal"}',
            '{"kind":"supervision_journal","kind":null}',
            '{"kind":null,"kind":"supervision_journal"}',
            '{"kind\\u0000other":"monitoring_journal","kind":"normal"}',
            '{"kind":"normal","kind\\u0000other":"monitoring_journal"}',
            '{"kind\\u0000other":null,"kind":"monitoring_journal"}',
            '{"kind":null,"kind\\u0000other":"monitoring_journal"}',
        ]
        order_nodes = []
        for idx, raw_json in enumerate(order_cases):
            n = store.create_node(level="trace", content=f"order probe {idx}")
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET provenance = ?, context = ? WHERE id = ?",
                    (raw_json, raw_json, n.id),
                )
            order_nodes.append(store.get_node(n.id))

        # Decayed node to exercise mixed active(rowid) + decayed(id) batch in one call.
        decayed_nul = store.create_node(
            level="trace",
            content="decayed nul note",
            provenance={"kind\u0000other": "monitoring_journal"},
        )
        store.soft_delete_node(decayed_nul.id, "retired")

        all_nodes = [nul_prov, exact_prov, nul_ctx, exact_ctx, *order_nodes, store.get_node(decayed_nul.id)]
        all_ids = [n.id for n in all_nodes]
        meta = _read_metadata_both_paths(store, all_ids, monkeypatch)

        assert _ballast_reason(nul_prov.content, nul_prov.context, nul_prov.provenance) is None
        assert _ballast_reason(nul_prov.content, *meta[nul_prov.id]) is None
        assert _ballast_reason(exact_prov.content, exact_prov.context, exact_prov.provenance) == "sj"
        assert _ballast_reason(exact_prov.content, *meta[exact_prov.id]) == "sj"

        for node in all_nodes:
            proj_ctx, proj_prov = meta[node.id]
            for projected, full, keys in (
                (proj_ctx, node.context, RECALL_MAP_CONTEXT_KEYS),
                (proj_prov, node.provenance, RECALL_MAP_PROVENANCE_KEYS),
            ):
                assert list(projected.items()) == [(k, full[k]) for k in keys if full.get(k) is not None]
            assert _ballast_reason(node.content, proj_ctx, proj_prov) == _ballast_reason(
                node.content, node.context, node.provenance,
            )
            proj_holder = RecallCandidateNode(
                id=node.id,
                level=node.level,
                content=node.content,
                scope=node.scope,
                task=node.task,
                decayed=node.decayed,
                access_count=node.access_count,
                usefulness_score=node.usefulness_score,
                confidence=node.confidence,
                context=proj_ctx,
                provenance=proj_prov,
            )
            assert _structural_key(proj_holder) == _structural_key(node)
            assert list(_iter_path_strings(proj_holder)) == list(_iter_path_strings(node))
            assert _node_subsystem(proj_holder) == _node_subsystem(node)
    finally:
        store.close()


def test_only_repeated_requested_names_require_the_full_object() -> None:
    with MemoryStore(":memory:") as store:
        sql = storage_module._json_object_projection_sql("context", RECALL_MAP_CONTEXT_KEYS)
        raw = r'{"kind":true,"nested":{"kind":false},"unused":1,"unused":"' + "x" * 32768 + '"}'
        fields, = store.connection.execute(
            f"SELECT {sql} FROM (SELECT ? AS context)", (raw,),
        ).fetchone()
        assert len(fields) < 128
        assert storage_module._decode_projected_json_object(fields, RECALL_MAP_CONTEXT_KEYS) == {"kind": True}


def test_unicode_escaping_value_types_and_legacy_json_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(":memory:")
    try:
        rich_context = {
            "scope": "project:probe",
            "topic": 'тема 🚀 "quotes" \\slash\nline\t\r',
            "files": ['src/подсистема/файл "1".py', r"src\win\mod.py", 1, True, None],
            "procedure_id": "proc-unicode-😀",
            "task_pattern": r"pattern\\u0000literal",
            "type": False,
            "lesson_kind": 0,
            "kind": 10**40,
            "record_kind": 1.25,
            "path": "",
            "paths": [],
            "files_seen": {},
            "files_owned": None,
            "procedure": {"steps": ["huge" * 500]},
            "unrelated": "drop me",
        }
        n_ascii = store.create_node(
            level="trace",
            content="rich ascii-escaped node",
            context=rich_context,
            provenance={"kind": "monitoring_journal\u0000", "extra": "ignored"},
        )
        n_utf8 = store.create_node(level="trace", content="raw utf8 node")
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET context = ? WHERE id = ?",
                (json.dumps(rich_context, ensure_ascii=False), n_utf8.id),
            )
        n_esc_keys = store.create_node(level="trace", content="escaped keys node")
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET context = ?, provenance = ? WHERE id = ?",
                (
                    r'{"\u0074opic":"escaped-тема","\u0066iles":["src/esc/a.py"],"procedure":{"x":1}}',
                    r'{"\u006bind":"monitoring_journal"}',
                    n_esc_keys.id,
                ),
            )
        n_nul_val = store.create_node(
            level="trace",
            content="nul in value node",
            context={"topic": "a\x00b", "files": ["src/a\x00b/c.py"], "procedure": "drop"},
            provenance={"kind": "monitoring_journal\x00tail"},
        )

        # Legacy / malformed / non-object / BLOB / deep-nesting compatibility.
        legacy_payloads: list[tuple[object, object, dict[str, object], dict[str, object]]] = [
            ("{bad", "{bad", {}, {}),
            ("", "", {}, {}),
            ("{}", "{}", {}, {}),
            ("[]", "[]", {}, {}),
            ('["\\u0000"]', '["\\u0000"]', {}, {}),
            ('"just text"', "42", {}, {}),
            ("null", "true", {}, {}),
            (b'{"topic":"from-blob","procedure":"drop"}', b'{"kind":"monitoring_journal"}',
             {"topic": "from-blob"}, {"kind": "monitoring_journal"}),
            (b'{"topic":"\xff"}', b'{"kind":"\xff"}', {}, {}),
            ('{"topic":"deep","unused":' + "[" * 1100 + "0" + "]" * 1100 + "}", "{}",
             {"topic": "deep"}, {}),
            (42, 42, {}, {}),
        ]
        # Drop modern context json_extract expression indexes to simulate legacy DB rows
        # holding malformed / non-strict / BLOB JSON in context/provenance.
        with store.transaction():
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_commit_prefix")
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_files_present")
        legacy_nodes = []
        for idx, (raw_ctx, raw_prov, exp_ctx, exp_prov) in enumerate(legacy_payloads):
            ln = store.create_node(level="trace", content=f"legacy {idx}")
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET context = ?, provenance = ? WHERE id = ?",
                    (raw_ctx, raw_prov, ln.id),
                )
            legacy_nodes.append((ln.id, exp_ctx, exp_prov))

        all_ids = [n_ascii.id, n_utf8.id, n_esc_keys.id, n_nul_val.id, *(lid for lid, _, _ in legacy_nodes)]
        meta = _read_metadata_both_paths(store, all_ids, monkeypatch)

        expected_rich_projected = {
            k: rich_context[k]
            for k in RECALL_MAP_CONTEXT_KEYS
            if k in rich_context and rich_context[k] is not None
        }
        for nid in (n_ascii.id, n_utf8.id):
            ctx, _ = meta[nid]
            assert ctx == expected_rich_projected
            assert "procedure" not in ctx
            assert "unrelated" not in ctx
            assert type(ctx["type"]) is bool
            assert type(ctx["lesson_kind"]) is int
            assert ctx["kind"] == 10**40 and type(ctx["kind"]) is int

        assert meta[n_ascii.id][1] == {"kind": "monitoring_journal\x00"}
        assert _ballast_reason(n_ascii.content, *meta[n_ascii.id]) is None

        assert meta[n_esc_keys.id] == (
            {"topic": "escaped-тема", "files": ["src/esc/a.py"]},
            {"kind": "monitoring_journal"},
        )
        assert _ballast_reason(n_esc_keys.content, *meta[n_esc_keys.id]) == "sj"

        assert meta[n_nul_val.id] == (
            {"topic": "a\x00b", "files": ["src/a\x00b/c.py"]},
            {"kind": "monitoring_journal\x00tail"},
        )
        assert _ballast_reason(n_nul_val.content, *meta[n_nul_val.id]) is None

        for lid, exp_ctx, exp_prov in legacy_nodes:
            assert meta[lid] == (exp_ctx, exp_prov)
    finally:
        store.close()


def test_residual_map_projection_drops_procedure_while_preserving_full_reads_and_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "memory.db"
    store = MemoryStore(str(db_path))
    try:
        big_procedure = {
            "steps": [f"Шаг {i}: проверить артефакты и миграцию #{i}" for i in range(40)],
            "checksum": "proc-secret-payload-marker",
        }
        created_ids = []
        for idx in range(12):
            node = store.create_node(
                level="trace",
                content=f"deployment migration rollback runbook signal item {idx}",
                context={
                    "scope": "project:alpha",
                    "procedure_id": f"deploy-proc-{idx % 2}" if idx % 3 == 0 else None,
                    "procedure": big_procedure,
                    "unrelated_blob": "x" * 2048,
                },
            )
            created_ids.append(node.id)

        svc = MemoryRecallService(store, anchor_seeding=False)
        top = svc.memory_recall(
            "deployment migration rollback runbook",
            scope="project:alpha",
            max_results=2,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        assert len(top) == 2
        # Top results stay fully hydrated.
        assert top[0].node.context["procedure"] == big_procedure

        residual = svc.last_residual
        assert len(residual) == 10
        map_items = residual.for_recall_map()
        assert len(map_items) == 10
        for item in map_items:
            assert isinstance(item.node, RecallCandidateNode)
            assert "procedure" not in item.node.context
            assert "unrelated_blob" not in item.node.context
            assert set(item.node.context) <= set(RECALL_MAP_CONTEXT_KEYS)
            assert set(item.node.provenance) <= set(RECALL_MAP_PROVENANCE_KEYS)

        # Ordinary full reading of residual still hydrates complete context.
        full_residual = list(residual)
        assert len(full_residual) == 10
        for item in full_residual:
            assert item.node.context["procedure"] == big_procedure
            assert item.node.context["unrelated_blob"] == "x" * 2048

        # Ordinary storage full read and exact context_key lookup remain untouched.
        target_id = created_ids[0]
        assert store.get_node(target_id).context["procedure"] == big_procedure
        assert store.get_node_knowledge([target_id], context_key="procedure")[target_id]["context"] == {
            "procedure": big_procedure,
        }
    finally:
        store.close()

    # Verify MCP memory_lookup full view & context_key remain complete.
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setenv("LM_AUTO_CONSOLIDATE_POLICY", "off")
    mcp = create_mcp_server(db_path)
    try:
        async def check_mcp() -> None:
            async with Client(mcp) as client:
                full_res = (await client.call_tool("memory_lookup", {"node_id": target_id, "view": "full"})).data
                assert full_res["results"][0]["context"]["procedure"] == big_procedure
                key_res = (await client.call_tool("memory_lookup", {"node_id": target_id, "context_key": "procedure"})).data
                assert key_res["results"][0]["context"] == {"procedure": big_procedure}

        asyncio.run(check_mcp())
    finally:
        mcp.auto_consolidation.close()
        mcp.memory_store.close()


def test_full_recall_map_parity_with_full_node_oracle_on_both_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(":memory:")
    try:
        big_procedure = {"steps": [f"step-{i}" for i in range(60)]}
        # High-BM25 top nodes so ballast and decoy nodes land in the residual.
        for i in range(2):
            store.create_node(
                level="trace",
                content=f"release pipeline verification release pipeline verification top {i}",
                context={"scope": "project:alpha"},
            )
        # Structural cluster (procedure_id + huge procedure)
        for i in range(4):
            store.create_node(
                level="trace",
                content=f"release pipeline verification checklist delta {i}",
                context={
                    "scope": "project:alpha",
                    "procedure_id": "release-checklist",
                    "procedure": big_procedure,
                    "extra": "discarded",
                },
            )
        # Structural cluster (Unicode topic)
        for i in range(4):
            store.create_node(
                level="trace",
                content=f"release pipeline verification database index tuning {i}",
                context={
                    "scope": "project:alpha",
                    "topic": "миграции-бд",
                    "extra": "discarded",
                },
            )
        # Path cluster (files with Cyrillic & backslashes)
        for i in range(4):
            store.create_node(
                level="trace",
                content=f"release pipeline verification storage compaction module {i}",
                context={
                    "scope": "project:alpha",
                    "files": [f"src/living_memory/compaction/part_{i}.py"],
                    "procedure": big_procedure,
                },
            )
        # Embedding / ungrouped nodes + NUL-aliased decoys that MUST remain eligible
        nul_decoy_ids: list[str] = []
        for i in range(3):
            decoy = store.create_node(
                level="trace",
                content=f"release pipeline verification normal search note {i}",
                context={
                    "scope": "project:alpha",
                    "kind\u0000other": "monitoring_journal",
                    "topic\u0000other": "fake-topic",
                    "files\u0000other": ["src/fake_sub/mod.py"],
                    "procedure": big_procedure,
                },
                provenance={"kind\u0000other": "monitoring_journal"},
            )
            nul_decoy_ids.append(decoy.id)
        # True ballast nodes (exact provenance.kind, exact context.kind, file-chunk, stagnation)
        store.create_node(
            level="trace",
            content="release pipeline verification periodic report",
            context={"scope": "project:alpha"},
            provenance={"kind": "monitoring_journal"},
        )
        store.create_node(
            level="trace",
            content="release pipeline verification context journal",
            context={"scope": "project:alpha", "kind": "execution-journal"},
        )
        store.create_node(
            level="trace",
            content="Strategy stagnation detected on release pipeline verification\nreason: stuck",
            context={"scope": "project:alpha"},
        )

        svc = MemoryRecallService(store, anchor_seeding=False)

        def run_build(active_min_nodes: int) -> tuple[dict[str, object], dict[str, object], str, list[str]]:
            with monkeypatch.context() as patch:
                patch.setattr(storage_module, "_ACTIVE_NODE_META_MIN_NODES", active_min_nodes)
                store._clear_read_caches()
                svc.memory_recall(
                    "release pipeline verification",
                    scope="project:alpha",
                    max_results=2,
                    log_access=False,
                    log_event=False,
                    repair_pending=False,
                )
                residual = svc.last_residual
                builder = RecallMapBuilder(store)
                pool, selection = builder._pool(residual, relevance=svc.last_query_relevance)
                assignment = builder._anchor_assignment(pool)
                digest = builder._pool_digest(pool, assignment=assignment.by_node)
                built = builder.build(
                    residual,
                    scope="project:alpha",
                    relevance=svc.last_query_relevance,
                )
                assert built is not None
                return built.to_dict(), selection.to_dict(), digest, [m.node.id for m in pool]

        id_map, id_sel, id_digest, id_pool_ids = run_build(10**9)
        rowid_map, rowid_sel, rowid_digest, rowid_pool_ids = run_build(0)

        # Full-node oracle: hydrate every residual entry into a full Node without projection.
        svc.memory_recall(
            "release pipeline verification",
            scope="project:alpha",
            max_results=2,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        full_residual = [r._with_node(store.get_node(r.node_id)) for r in list(svc.last_residual)]
        oracle_builder = RecallMapBuilder(store)
        oracle_pool, oracle_selection = oracle_builder._pool(
            full_residual, relevance=svc.last_query_relevance,
        )
        oracle_assignment = oracle_builder._anchor_assignment(oracle_pool)
        oracle_digest = oracle_builder._pool_digest(
            oracle_pool, assignment=oracle_assignment.by_node,
        )
        oracle_built = oracle_builder.build(
            full_residual,
            scope="project:alpha",
            relevance=svc.last_query_relevance,
        )
        assert oracle_built is not None
        oracle_map = oracle_built.to_dict()
        oracle_sel = oracle_selection.to_dict()
        oracle_pool_ids = [m.node.id for m in oracle_pool]

        # Sanity: ballast actually fired (2 sj + 1 ss) and NUL decoys stayed admitted.
        reason_counts = dict(zip(SELECTION_LEDGER_REASON_CODES, oracle_selection.excluded))
        assert reason_counts["sj"] == 2
        assert reason_counts["ss"] == 1
        assert set(nul_decoy_ids) <= set(oracle_pool_ids)
        assert len(oracle_map["clusters"]) >= 2

        assert id_map == oracle_map
        assert rowid_map == oracle_map
        assert id_sel == oracle_sel
        assert rowid_sel == oracle_sel
        assert id_digest == oracle_digest
        assert rowid_digest == oracle_digest
        assert id_pool_ids == oracle_pool_ids
        assert rowid_pool_ids == oracle_pool_ids
    finally:
        store.close()
