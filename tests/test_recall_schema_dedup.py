from dataclasses import replace
import json
from pathlib import Path

import pytest

from living_memory.models import Node
from living_memory.recall_map import RecallMapBuilder
from living_memory.retrieval import MemoryRecallService, RecallCandidateNode, RecallResult
from living_memory.schema_dedup import (
    SCHEMA_DEDUP_ENV,
    collapse_schema_duplicates,
    schema_title,
)
from living_memory.scope import resolve_scope
from living_memory.server import create_mcp_server
from living_memory.storage import (
    MemoryStore,
    SCHEMA_DEDUP_CONTEXT_KEYS,
    SCHEMA_DEDUP_PROVENANCE_KEYS,
)
from test_lookup import FakeMCP

ON = {SCHEMA_DEDUP_ENV: "1"}


def _result(node_id: str, level: str, content: str, score: float) -> RecallResult:
    return RecallResult(node=Node(id=node_id, level=level, content=content), score=score)


def _ranked() -> list[RecallResult]:
    return [
        _result("s1", "schema", "Procedure: verify pass\n1. a", 0.9),
        _result("t1", "trace", "Procedure: verify pass\n1. a", 0.8),
        _result("s2", "schema", "Procedure:  Verify   Pass\n1. b", 0.7),
        _result("s3", "schema", "Procedure: task outcome\n1. c", 0.6),
        _result("t2", "trace", "Procedure: verify pass\n1. a", 0.5),
        _result("s4", "schema", "Procedure: verify pass\n1. d", 0.4),
    ]


def test_unset_is_identity() -> None:
    ranked = _ranked()
    kept, collapsed = collapse_schema_duplicates(ranked, env={})
    assert kept == ranked
    assert collapsed == []


@pytest.mark.parametrize("value", ["", "0", "false", "off"])
def test_non_enabling_values_are_identity(value: str) -> None:
    ranked = _ranked()
    kept, collapsed = collapse_schema_duplicates(ranked, env={SCHEMA_DEDUP_ENV: value})
    assert kept == ranked and collapsed == []


def test_same_title_without_recorded_identity_never_hides_knowledge() -> None:
    kept, collapsed = collapse_schema_duplicates(_ranked(), env=ON)
    assert kept == _ranked()
    assert not collapsed


def test_untitled_schemas_are_not_collapsed() -> None:
    ranked = [
        _result("a", "schema", "Procedure\n1. x", 0.9),
        _result("b", "schema", "Procedure\n1. y", 0.8),
        _result("c", "schema", "", 0.7),
        _result("d", "schema", "   ", 0.6),
    ]
    kept, collapsed = collapse_schema_duplicates(ranked, env=ON)
    assert kept == ranked and collapsed == []


def test_schema_title_definition() -> None:
    node = Node(id="x", level="schema", content="  Procedure: Reopen  lesson \n1. step")
    assert schema_title(node) == "procedure: reopen lesson"
    assert schema_title(Node(id="y", level="concept", content="Procedure: reopen lesson")) is None
    carrier = Node(id="z", level="concept", content="Evidence: Reopen  lesson\n- a", context={"trigger": "reopen lesson"})
    assert schema_title(carrier) == "evidence: reopen lesson"


def test_group_carriers_sharing_a_title_keep_their_slots() -> None:
    """A title does not identify the records represented by a carrier."""

    def carrier(node_id: str, score: float) -> RecallResult:
        node = Node(id=node_id, level="concept", content="Evidence: verify pass\n- x", context={"trigger": "verify pass"})
        return RecallResult(node=node, score=score)

    ranked = [carrier("c1", 0.9), _result("t1", "trace", "x", 0.8), carrier("c2", 0.7)]
    kept, collapsed = collapse_schema_duplicates(ranked, env=ON)
    assert kept == ranked
    assert not collapsed


def _seed(store: MemoryStore) -> list[str]:
    ids = []
    source = store.append_trace("Recorded input for the release.", {"scope": "project:alpha"})
    for index in range(3):
        node = store.create_node(
            level="schema",
            content=(
                "Procedure: deploy rollback\n"
                f"1. restore release variant {index}"
            ),
            context={"scope": "project:alpha", "procedure_id": "deploy_rollback"},
            stats={"confidence": 0.9 - index * 0.1},
        )
        store.update_node(
            node.id, content="Procedure: deploy rollback\n1. restore release",
            provenance={"strategy": "procedural", "source_traces": [source.id],
                        "procedure_key": "deploy rollback"},
        )
        ids.append(node.id)
    for index in range(4):
        store.append_trace(
            f"Release checklist note {index} for a deploy: record the owner, "
            "then confirm backups before starting the rollback to restore service.",
            {"scope": "project:alpha", "agent": "agent-a"},
        )
    return ids


@pytest.mark.parametrize("projected", [True, False])
def test_read_only_light_members_of_possible_matches(monkeypatch, projected):
    with MemoryStore(":memory:") as store:
        a, b, c = _seed(store)
        plan = resolve_scope(scope="project:alpha", store=store)
        service = MemoryRecallService(store)
        light = store.get_recall_candidates([a, b, c], plan)
        full = store.get_node(a)
        reads = []
        method = "get_recall_schema_dedup_metadata" if projected else "get_recall_nodes"
        read = getattr(store, method)

        def observe(ids, *args, **kwargs):
            ids = list(ids)
            reads.append(sorted(ids))
            return read(ids, *args, **kwargs)

        if not projected:
            monkeypatch.setattr(store, "get_recall_schema_dedup_metadata", None)
        monkeypatch.setattr(store, method, observe)

        def split(*nodes):
            ranked = [RecallResult(node=n, score=1 - i / 10) for i, n in enumerate(nodes)]
            prepared = service._prepare_results_for_schema_dedup(ranked, plan)
            kept, dropped = collapse_schema_duplicates(prepared, env=ON)
            return [[(r.node_id, r.score) for r in part] for part in (kept, dropped)]

        split(light[a], replace(light[b], scope="global"), replace(light[c], level="concept"),
              replace(full, id="unknown", source_traces=[]), replace(full, id="other", provenance={}))
        split(full, store.get_node(b))
        assert not reads
        for first, second in [(full, light[b]), (light[b], full), (light[b], light[b])]:
            assert split(first, second, replace(light[c], content=full.content + " ")) == [
                [(first.id, 1), (c, 0.8)], [(second.id, 0.9)],
            ]
            assert reads.pop() == [b]
        assert split(light[b], light[c], light[b]) == [[(b, 1)], [(c, 0.9), (b, 0.8)]]
        assert reads == [sorted([b, c])]


def test_dedup_reads_current_sources_only_for_matches(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as store, MemoryStore(path) as writer:
        a, b, c = _seed(store)
        plan = resolve_scope(scope="project:alpha", store=store)
        service = MemoryRecallService(store)
        light = store.get_recall_candidates([a, b, c], plan)
        ranked = [RecallResult(node=light[nid], score=1) for nid in (a, b)]

        def dropped():
            prepared = service._prepare_results_for_schema_dedup(ranked, plan)
            return [r.node_id for r in collapse_schema_duplicates(prepared, env=ON)[1]]

        sql = "UPDATE nodes SET source_traces = ? WHERE id = ?"
        with writer.transaction():
            writer.connection.execute(sql, ("{bad", c))
        with store.read_snapshot():
            assert dropped() == [b]
            with writer.transaction():
                writer.connection.execute(sql, ('["other"]', b))
            assert dropped() == [b]
        assert dropped() == []
        store.connection.execute("BEGIN")
        store.connection.execute(sql, ("{bad", b))
        with pytest.raises(json.JSONDecodeError):
            dropped()
        store.connection.rollback()
        assert dropped() == []


@pytest.mark.parametrize("view", ["full", "knowledge"])
def test_delivery_resolves_cross_level_twins_without_schema_metadata(tmp_path, monkeypatch, view):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0")
    monkeypatch.setenv(SCHEMA_DEDUP_ENV, "1")
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=FakeMCP)
    with mcp.memory_store as store:
        for level in ("schema", "concept"):
            store.create_node(
                level=level, content="Canary deployment rollback",
                context={"scope": "project:alpha", "procedure_id": "deploy"},
                provenance={"strategy": "procedural", "source_traces": ["shared"]},
            )
        monkeypatch.setattr(store, "get_recall_schema_dedup_metadata", lambda ids: pytest.fail(str(ids)))
        response = mcp.tools["memory_recall"](
            "canary deployment rollback", scope="project:alpha", max_results=2, view=view,
        )
        first, second = response["results"]
        assert [first["delivery"], second["delivery"]] == ["full", "twin_duplicate"]
        assert second["content_ref"]["duplicate_of"] == first.get("node", first)["id"]
        event = store.get_recall_event(response["recall_event_id"])
        assert event.result_ids == [r.get("node", r)["id"] for r in response["results"]]


def test_live_path_frees_slots_for_next_ranked(tmp_path: Path, monkeypatch) -> None:
    # Exercise real retrieval with a deterministic local backend. The concise
    # schemas deliberately match more closely than the supporting notes, so
    # duplicates occupy baseline slots regardless of an installed model.
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        schema_ids = set(_seed(store))
        service = MemoryRecallService(store)

        monkeypatch.delenv(SCHEMA_DEDUP_ENV, raising=False)
        baseline = service.memory_recall(
            "deploy rollback restore release",
            scope="project:alpha",
            max_results=4,
            log_access=False,
            log_event=False,
        )
        base_schemas = [r for r in baseline if r.node_id in schema_ids]
        assert len(base_schemas) >= 2, "fixture must deliver duplicates without the valve"
        expected_ids = [
            r.node_id
            for r in baseline + service.last_residual
            if r.node_id not in schema_ids or r.node_id == base_schemas[0].node_id
        ][:4]

        monkeypatch.setenv(SCHEMA_DEDUP_ENV, "1")
        deduped = service.memory_recall(
            "deploy rollback restore release",
            scope="project:alpha",
            max_results=4,
            log_access=False,
            log_event=False,
        )
        schemas = [r for r in deduped if r.node_id in schema_ids]
        assert len(schemas) == 1
        # The kept one is the highest-ranked schema of the baseline answer.
        assert schemas[0].node_id == base_schemas[0].node_id
        # Freed slots go to the next ranked results, not left empty.
        assert len(deduped) == len(baseline) == 4
        assert [r.node_id for r in deduped] == expected_ids
        assert set(expected_ids) - {r.node_id for r in baseline}
        assert all(r.node.level == "trace" for r in deduped if r.node_id not in schema_ids)


@pytest.mark.parametrize("difference", ["scope", "group", "sources", "content", "unknown"])
def test_recorded_procedures_need_the_same_scope_group_inputs_and_content(difference):
    def node(node_id):
        return Node(id=node_id, level="schema", content="Procedure: release\n1. check manifest",
                    scope="project:alpha", context={"task_pattern": "north"},
                    provenance={"strategy": "procedural"}, source_traces=["source"])
    first, duplicate, independent = node("first"), node("duplicate"), node("independent")
    if difference == "scope":
        independent.scope = "project:beta"
    elif difference == "group":
        independent.context["task_pattern"] = "south"
    elif difference == "sources":
        independent.source_traces = ["different-source"]
    elif difference == "content":
        independent.content += " and signature"
    else:
        independent.provenance = {}
    ranked = [RecallResult(node=n, score=1.0) for n in [first, duplicate, independent]]
    kept, collapsed = collapse_schema_duplicates(ranked, env=ON)
    assert [r.node_id for r in kept] == [first.id, independent.id]
    assert [r.node_id for r in collapsed] == [duplicate.id]


def _seed_schema_row(
    store: MemoryStore,
    *,
    content: str,
    context: dict,
    provenance: dict,
    level: str = "schema",
    raw_update: tuple[object, object] | None = None,
    confidence: float = 0.8,
) -> str:
    node = store.create_node(
        level=level,
        content=f"{content}\n__seed_{confidence}_{len(context)}_{len(provenance)}",
        context={"scope": "project:alpha", **context},
        provenance=provenance,
        stats={"confidence": confidence},
    )
    store.update_node(node.id, content=content)
    if raw_update is not None:
        raw_ctx, raw_prov = raw_update
        with store.transaction():
            store.connection.execute(
                "UPDATE nodes SET context = ?, provenance = ? WHERE id = ?",
                (raw_ctx, raw_prov, node.id),
            )
    return node.id


def test_schema_dedup_projection_matches_full_node_on_ambiguous_strategy_and_group_keys() -> None:
    store = MemoryStore(":memory:")
    try:
        src = store.append_trace("Shared derivation source", {"scope": "project:alpha"})
        big_proc = {"steps": [f"Шаг {i}: проверить артефакты #{i}" for i in range(40)]}

        # Exact reproduction: two schemas with identical content, shared source_traces,
        # provenance.strategy='procedural', context.task_pattern='second', one with
        # procedure_key='common' and one with only 'procedure_key\u0000else'='common',
        # plus a true duplicate of the first.
        repro_common = _seed_schema_row(
            store,
            content="Procedure: release gate\n1. verify checksum",
            context={
                "task_pattern": "second",
                "procedure_key": "common",
                "procedure": big_proc,
                "unrelated": "drop me",
            },
            provenance={"strategy": "procedural", "source_traces": [src.id], "extra_prov": "drop"},
            confidence=0.95,
        )
        repro_dup = _seed_schema_row(
            store,
            content="Procedure: release gate\n1. verify checksum",
            context={"task_pattern": "second", "procedure_key": "common", "procedure": big_proc},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.90,
        )
        repro_nul = _seed_schema_row(
            store,
            content="Procedure: release gate\n1. verify checksum",
            context={
                "task_pattern": "second",
                "procedure_key\u0000else": "common",
                "procedure": big_proc,
            },
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.85,
        )

        repeated_groups = [
            _seed_schema_row(
                store,
                content="Procedure: release gate\n1. verify checksum",
                context={},
                provenance={"strategy": "procedural", "source_traces": [src.id]},
                raw_update=(raw_ctx, '{"strategy":"procedural"}'),
                confidence=0.84 - idx * 0.01,
            )
            for idx, raw_ctx in enumerate((
                r'{"procedure_key":"common","procedure_\u006bey":"independent"}',
                r'{"procedure_\u006bey":"independent","procedure_key":"common"}',
            ))
        ]

        strat_nul_a = _seed_schema_row(
            store,
            content="Procedure: fake strategy\n1. step",
            context={"task_pattern": "grp"},
            provenance={"strategy\u0000else": "procedural", "source_traces": [src.id]},
            confidence=0.84,
        )
        strat_nul_b = _seed_schema_row(
            store,
            content="Procedure: fake strategy\n1. step",
            context={"task_pattern": "grp"},
            provenance={"strategy\u0000else": "procedural", "source_traces": [src.id]},
            confidence=0.83,
        )
        strat_orders = [
            _seed_schema_row(
                store,
                content="Procedure: strategy order\n1. step",
                context={"task_pattern": "ord"},
                provenance={"strategy": "procedural", "source_traces": [src.id]},
                raw_update=('{"task_pattern":"ord"}', raw_prov),
                confidence=0.82 - idx * 0.01,
            )
            for idx, raw_prov in enumerate((
                '{"strategy":"procedural","strategy":"other"}',
                '{"strategy":"other","strategy":"procedural"}',
                '{"strategy\\u0000else":"procedural","strategy":"other"}',
                '{"strategy":"other","strategy\\u0000else":"procedural"}',
                '{"strategy\\u0000else":"other","strategy":"procedural"}',
                '{"strategy":"procedural","strategy\\u0000else":"other"}',
            ))
        ]

        # Provenance procedure_key, context task_pattern, and context procedure_id NUL aliasing.
        prov_pk_exact = _seed_schema_row(
            store,
            content="Procedure: prov pk\n1. step",
            context={"task_pattern": "fallback-tp"},
            provenance={"strategy": "procedural", "procedure_key": "common", "source_traces": [src.id]},
            confidence=0.77,
        )
        prov_pk_nul = _seed_schema_row(
            store,
            content="Procedure: prov pk\n1. step",
            context={"task_pattern": "fallback-tp"},
            provenance={"strategy": "procedural", "procedure_key\u0000else": "common", "source_traces": [src.id]},
            confidence=0.76,
        )
        tp_exact = _seed_schema_row(
            store,
            content="Procedure: tp group\n1. step",
            context={"procedure_id": "fallback-pid", "task_pattern": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.75,
        )
        tp_nul = _seed_schema_row(
            store,
            content="Procedure: tp group\n1. step",
            context={"procedure_id": "fallback-pid", "task_pattern\u0000else": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.74,
        )
        pid_exact = _seed_schema_row(
            store,
            content="Procedure: pid group\n1. step",
            context={"procedure_id": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.73,
        )
        pid_nul = _seed_schema_row(
            store,
            content="Procedure: pid group\n1. step",
            context={"procedure_id\u0000else": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.72,
        )

        # Escaped keys, BLOB JSON, and deep-nested JSON (>1000 levels where SQLite json_valid=0).
        esc_a = _seed_schema_row(
            store,
            content="Procedure: escaped keys\n1. step",
            context={"procedure_key": "esc-grp"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            raw_update=(
                r'{"\u0070rocedure_key":"esc-grp","extra":"drop"}',
                r'{"\u0073trategy":"\u0070rocedural","extra":"drop"}',
            ),
            confidence=0.71,
        )
        esc_b = _seed_schema_row(
            store,
            content="Procedure: escaped keys\n1. step",
            context={"procedure_key": "esc-grp"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.70,
        )

        with store.transaction():
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_commit_prefix")
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_files_present")

        blob_a = _seed_schema_row(
            store,
            content="Procedure: blob payload\n1. step",
            context={"task_pattern": "blob-grp"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            raw_update=(
                b'{"task_pattern":"blob-grp","unrelated":"drop"}',
                b'{"strategy":"procedural","unrelated":"drop"}',
            ),
            confidence=0.69,
        )
        blob_b = _seed_schema_row(
            store,
            content="Procedure: blob payload\n1. step",
            context={"task_pattern": "blob-grp"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.68,
        )
        deep_a = _seed_schema_row(
            store,
            content="Procedure: deep nesting\n1. step",
            context={"procedure_key": "deep-grp"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            raw_update=(
                '{"procedure_key":"deep-grp","deep":' + "[" * 1100 + "0" + "]" * 1100 + "}",
                '{"strategy":"procedural","deep":' + "[" * 1100 + "0" + "]" * 1100 + "}",
            ),
            confidence=0.67,
        )
        deep_b = _seed_schema_row(
            store,
            content="Procedure: deep nesting\n1. step",
            context={"procedure_key": "deep-grp"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.66,
        )

        all_ids = [
            repro_common, repro_dup, repro_nul, *repeated_groups,
            strat_nul_a, strat_nul_b, *strat_orders,
            prov_pk_exact, prov_pk_nul,
            tp_exact, tp_nul,
            pid_exact, pid_nul,
            esc_a, esc_b,
            blob_a, blob_b,
            deep_a, deep_b,
        ]

        # Full-node oracle via store.get_node.
        oracle_ranked = [
            RecallResult(node=store.get_node(nid), score=1.0 - idx * 0.001)
            for idx, nid in enumerate(all_ids)
        ]
        oracle_kept, oracle_collapsed = collapse_schema_duplicates(oracle_ranked, env=ON)
        oracle_identities = {
            r.node_id: (r.node.materializer, r.node.derivation_identity)
            for r in oracle_ranked
        }

        # Confirm the exact reproduction has two distinct groups ('common', 'second') and
        # only the true duplicate collapses.
        assert oracle_identities[repro_common][1][1] == "common"
        assert oracle_identities[repro_nul][1][1] == "second"
        assert repro_common in {r.node_id for r in oracle_kept}
        assert repro_nul in {r.node_id for r in oracle_kept}
        assert repeated_groups[0] in {r.node_id for r in oracle_kept}
        assert {repro_dup, repeated_groups[1]} <= {r.node_id for r in oracle_collapsed}
        assert {strat_nul_a, strat_nul_b} <= {r.node_id for r in oracle_kept}
        assert {prov_pk_exact, prov_pk_nul, tp_exact, tp_nul, pid_exact, pid_nul} <= {
            r.node_id for r in oracle_kept
        }
        assert {esc_b, blob_b, deep_b} <= {r.node_id for r in oracle_collapsed}

        plan = resolve_scope(scope="project:alpha", store=store)
        svc = MemoryRecallService(store, anchor_seeding=False)

        cands = store.get_recall_candidates(all_ids, plan)
        ranked = [
            RecallResult(node=cands[nid], score=1.0 - idx * 0.001)
            for idx, nid in enumerate(all_ids)
        ]
        prepped = svc._prepare_results_for_schema_dedup(ranked, plan)

        for item in prepped:
            assert isinstance(item.node, RecallCandidateNode)
            assert set(item.node.context) <= set(SCHEMA_DEDUP_CONTEXT_KEYS)
            assert set(item.node.provenance) <= set(SCHEMA_DEDUP_PROVENANCE_KEYS)
            assert "procedure" not in item.node.context
            assert "unrelated" not in item.node.context

        kept, collapsed = collapse_schema_duplicates(prepped, env=ON)
        assert [r.node_id for r in kept] == [r.node_id for r in oracle_kept]
        assert [r.node_id for r in collapsed] == [r.node_id for r in oracle_collapsed]
        assert {
            r.node_id: (r.node.materializer, r.node.derivation_identity)
            for r in prepped
        } == oracle_identities

        # Full storage read remains complete and untouched.
        assert store.get_node(repro_common).context["procedure"] == big_proc
    finally:
        store.close()


def test_schema_dedup_malformed_and_non_object_rows_do_not_crash() -> None:
    store = MemoryStore(":memory:")
    try:
        with store.transaction():
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_commit_prefix")
            store.connection.execute("DROP INDEX IF EXISTS idx_nodes_files_present")
        src = store.append_trace("source", {"scope": "project:alpha"})
        bad_rows = [
            ("{bad procedural", "{bad"),
            ('["procedural"]', '["common"]'),
            ('{"strategy":"procedural"}', "{bad"),
            (b'{"strategy":"procedural","x":"\xff"}', b'{"procedure_key":"\xff"}'),
        ]
        ids = []
        for idx, (raw_prov, raw_ctx) in enumerate(bad_rows):
            n = store.create_node(
                level="schema",
                content=f"Procedure: bad row {idx}\n1. step",
                context={"scope": "project:alpha"},
                provenance={"strategy": "procedural", "source_traces": [src.id]},
            )
            with store.transaction():
                store.connection.execute(
                    "UPDATE nodes SET provenance = ?, context = ? WHERE id = ?",
                    (raw_prov, raw_ctx, n.id),
                )
            ids.append(n.id)

        meta = store.get_recall_schema_dedup_metadata(ids)
        assert ids[0] not in meta
        assert ids[1] not in meta
        assert meta[ids[2]] == ({}, {"strategy": "procedural"}, [src.id])
        assert ids[3] not in meta
    finally:
        store.close()


def test_live_recall_preserves_nul_independent_schema_and_collapses_true_duplicate_with_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0")
    monkeypatch.setenv(SCHEMA_DEDUP_ENV, "1")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        src = store.append_trace("Shared release evidence", {"scope": "project:alpha"})
        common_a = _seed_schema_row(
            store,
            content="Procedure: canary rollback\n1. revert release",
            context={"task_pattern": "second", "procedure_key": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.95,
        )
        common_dup = _seed_schema_row(
            store,
            content="Procedure: canary rollback\n1. revert release",
            context={"task_pattern": "second", "procedure_key": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.90,
        )
        second_nul = _seed_schema_row(
            store,
            content="Procedure: canary rollback\n1. revert release",
            context={"task_pattern": "second", "procedure_key\u0000else": "common"},
            provenance={"strategy": "procedural", "source_traces": [src.id]},
            confidence=0.85,
        )
        traces = [
            store.append_trace(
                f"Canary rollback checklist note {i}: verify release manifest before revert.",
                {"scope": "project:alpha", "topic": "rollback-notes"},
            ).id
            for i in range(6)
        ]

        svc = MemoryRecallService(store, anchor_seeding=False)
        delivered = svc.memory_recall(
            "canary rollback revert release",
            scope="project:alpha",
            max_results=3,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        delivered_ids = [r.node_id for r in delivered]
        # Both independent groups survive; true duplicate collapses and frees slot #3.
        assert common_a in delivered_ids
        assert second_nul in delivered_ids
        assert common_dup not in delivered_ids
        assert len(delivered_ids) == 3
        assert any(nid in traces for nid in delivered_ids)

        # Recall map on the residual still builds cleanly with full parity.
        builder = RecallMapBuilder(store)
        built = builder.build(
            svc.last_residual,
            scope="project:alpha",
            relevance=svc.last_query_relevance,
        )
        full_residual = [r._with_node(store.get_node(r.node_id)) for r in list(svc.last_residual)]
        oracle_built = builder.build(
            full_residual,
            scope="project:alpha",
            relevance=svc.last_query_relevance,
        )
        assert (built.to_dict() if built else None) == (
            oracle_built.to_dict() if oracle_built else None
        )
