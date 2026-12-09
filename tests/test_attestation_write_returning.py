"""The attestation ledger consumes the rows its own writes persisted.

``claim_recall_attestation`` and ``complete_recall_attestation`` already know
the row they inserted or updated, so an ordinary schema needs no per-id read
between the write and the verdict. The INSERT/UPDATE ``RETURNING`` rows serve
both callers; only an AFTER trigger that changes further rows keeps the
readback for the final saved state, exactly as ``mark_recall_event_feedback``
does for recall closure.

The SQL regression runs the real in-process ``attest_recall_usage`` on
disposable databases. Its baseline arm adds back the three removed per-id
reads on top of the current write, then response and every persisted table are
compared against the candidate. The remaining checks pin replay, absent
grounding, existing closure, the missing ledger row, rollback and trigger
boundaries.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from living_memory import feedback, storage
from living_memory.attestation import attest_recall_usage
from living_memory.storage import MemoryStore

SCOPE = "project:attestation-write-returning"
QUERY = "cobalt certificate renewal"
CONTENT = "Cobalt certificate renewal requires preserving the trusted issuer chain."
TRACE = "The certificate rollout completed after renewal."
CONTEXT = {
    "agent": "extractor",
    "task": "attest",
    "session_id": "extraction-run-1",
    "source_session_key": "claude/2026-12-09T00-00-00Z/abc123",
}
UNRELATED = "the toolbar palette swatches moved into the ColorDock component last week"

_ULID = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}")
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")


@pytest.fixture(autouse=True)
def _deterministic_store(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LM_RETRIEVAL_TUNING_POLICY",
        "LM_RECALL_CREDIT_POLICY",
        "LM_LOOKUP_CREDIT_POLICY",
        "LM_EXPLICIT_FEEDBACK_POLICY",
        "LM_AUTO_CONSOLIDATE_POLICY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "heuristic")
    monkeypatch.setattr(storage, "_utc_now", lambda: "2030-01-01T00:00:00Z")


def _seed(store: MemoryStore) -> tuple[Any, Any, Any]:
    node = store.create_node(
        level="concept", content=CONTENT, context={"scope": SCOPE},
    )
    trace = store.create_node(
        level="trace", content=TRACE, context={"scope": SCOPE},
    )
    event = store.record_recall_event(
        query=QUERY,
        scope=SCOPE,
        results=[{
            "node_id": node.id,
            "bm25_score": 1.0,
            "vector_score": 0.8,
            "graph_score": 0.0,
        }],
    )
    # The attestation path only probes this table cache once per store; warm it
    # so the traced SQL is the operation's own work.
    assert store.has_query_anchor(SCOPE, "warmup") is False
    return node, trace, event


def _trace(
    store: MemoryStore, action: Callable[[], Any],
) -> tuple[Any, list[str]]:
    statements: list[str] = []
    store.connection.set_trace_callback(statements.append)
    try:
        return action(), [" ".join(statement.split()) for statement in statements]
    finally:
        store.connection.set_trace_callback(None)


def _selects(statements: list[str]) -> list[str]:
    return [statement for statement in statements if statement.startswith("SELECT")]


def _per_id_reads(statements: list[str]) -> list[str]:
    return [
        statement for statement in statements
        if statement.startswith("SELECT * FROM recall_attestations WHERE id =")
    ]


def _replay_key_reads(statements: list[str]) -> list[str]:
    return [
        statement for statement in statements
        if statement.startswith("SELECT * FROM recall_attestations")
        and "WHERE recall_event_id =" in statement
        and "evidence_sha256 =" in statement
    ]


def _write_index(statements: list[str], verb: str) -> int:
    return next(
        index for index, statement in enumerate(statements)
        if statement.startswith(f"{verb} recall_attestations")
    )


def _normalized_dump(store: MemoryStore) -> list[str]:
    """Iterdump with random ids tokenized and timestamps erased."""

    ids: dict[str, str] = {}
    tokens = iter(f"<id:{index}>" for index in range(1, 10_000))

    def tokenize(match: re.Match[str]) -> str:
        value = match.group(0)
        if value not in ids:
            ids[value] = next(tokens)
        return ids[value]

    return [_TIMESTAMP.sub("<ts>", _ULID.sub(tokenize, line))
            for line in store.connection.iterdump()]


def _normalized_response(value: Any, roles: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _normalized_response(item, roles) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalized_response(item, roles) for item in value]
    if isinstance(value, str):
        return roles.get(value) or _TIMESTAMP.sub("<ts>", value)
    return value


def _install_reread_arm(store: MemoryStore) -> None:
    """Add back the three per-id reads the candidate no longer performs."""

    claim = store.claim_recall_attestation
    complete = store.complete_recall_attestation

    def claim_with_readback(**kwargs: Any) -> Any:
        record = claim(**kwargs)
        return None if record is None else store.get_recall_attestation(record.id)

    def complete_with_readback(attestation_id: str, **kwargs: Any) -> Any:
        if store.get_recall_attestation(attestation_id) is None:
            raise KeyError(attestation_id)
        record = complete(attestation_id, **kwargs)
        return store.get_recall_attestation(attestation_id)

    store.claim_recall_attestation = claim_with_readback  # type: ignore[method-assign]
    store.complete_recall_attestation = complete_with_readback  # type: ignore[method-assign]


def _fresh(db: Path, *, reread: bool) -> dict[str, Any]:
    with MemoryStore(db) as store:
        node, trace, event = _seed(store)
        if reread:
            _install_reread_arm(store)
        response, statements = _trace(
            store,
            lambda: attest_recall_usage(
                store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
            ),
        )
        persisted = store.get_recall_attestation(response["attestation_id"])
        closed = store.get_recall_event(event.id)
        anchor_ids = list(response["anchor_ids"])
        edges = [
            edge for anchor_id in anchor_ids
            for edge in store.list_query_anchor_edges(anchor_id=anchor_id)
        ]
        return {
            "node_id": node.id,
            "trace_id": trace.id,
            "event_id": event.id,
            "response": response,
            "persisted": persisted,
            "statements": statements,
            "dump": _normalized_dump(store),
            "closed": closed,
            "edges": edges,
            "anchor_id": anchor_ids[0] if anchor_ids else None,
        }


def _roles(result: dict[str, Any]) -> dict[str, str]:
    roles = {
        result["node_id"]: "<node>",
        result["trace_id"]: "<trace>",
        result["event_id"]: "<event>",
        result["response"]["attestation_id"]: "<attestation>",
    }
    if result["anchor_id"] is not None:
        roles[result["anchor_id"]] = "<anchor>"
    return roles


def test_fresh_attestation_drops_only_the_three_per_id_reads(
    tmp_path: Path,
) -> None:
    candidate = _fresh(tmp_path / "candidate.sqlite3", reread=False)
    baseline = _fresh(tmp_path / "baseline.sqlite3", reread=True)

    candidate_statements = candidate["statements"]
    baseline_statements = baseline["statements"]
    candidate_per_id = _per_id_reads(candidate_statements)
    baseline_per_id = _per_id_reads(baseline_statements)

    # The baseline arm performs the claim readback and the completion's
    # existence probe plus readback; the candidate performs none of them.
    assert candidate_per_id == []
    assert len(baseline_per_id) == 3
    assert len(candidate_statements) == len(baseline_statements) - 3
    assert len(_selects(candidate_statements)) == len(_selects(baseline_statements)) - 3

    insert_at = _write_index(candidate_statements, "INSERT INTO")
    update_at = _write_index(candidate_statements, "UPDATE")
    replay_reads = _replay_key_reads(candidate_statements)
    assert len(replay_reads) == 3
    assert max(candidate_statements.index(statement) for statement in replay_reads) < insert_at
    assert insert_at < update_at
    assert candidate_statements[insert_at].endswith("RETURNING *")
    assert candidate_statements[update_at].endswith("RETURNING *")

    response = candidate["response"]
    persisted = candidate["persisted"]
    assert persisted is not None
    assert persisted == candidate["persisted"]
    assert persisted.id == response["attestation_id"]
    assert persisted.credited is response["credited"] is True
    assert persisted.closed is response["closed"] is True
    assert persisted.closed_by_attestation is response["closed_by_attestation"] is True
    assert persisted.feedback_trace_id == response["feedback_trace_id"] == candidate["trace_id"]
    assert list(persisted.anchor_ids) == response["anchor_ids"] == [candidate["anchor_id"]]
    assert list(persisted.containments) == response["results"]
    assert list(persisted.grounded_node_ids) == response["grounded_node_ids"] == [
        candidate["node_id"]
    ]
    assert (persisted.agent, persisted.task, persisted.session_id) == (
        CONTEXT["agent"], CONTEXT["task"], CONTEXT["session_id"],
    )
    assert persisted.source_session_key == CONTEXT["source_session_key"]

    # Response and every persisted table match the removed-readback behavior.
    assert _normalized_response(
        response, _roles(candidate),
    ) == _normalized_response(baseline["response"], _roles(baseline))
    assert candidate["dump"] == baseline["dump"]

    # Credit, anchor and closure each happened exactly once.
    with MemoryStore(tmp_path / "candidate.sqlite3") as store:
        node = store.get_node(candidate["node_id"])
        assert node is not None and node.usefulness_score == pytest.approx(0.1)
        event = store.get_recall_event(candidate["event_id"])
        assert event is not None
        assert event.feedback_applied is True
        assert event.feedback_trace_id == candidate["trace_id"]
        assert len(store.list_recall_attestations(
            recall_event_id=candidate["event_id"],
        )) == 1
        assert len(candidate["edges"]) == 1
        edge = candidate["edges"][0]
        assert (edge.target_id, edge.hits) == (candidate["node_id"], 1)


def test_claim_and_completion_return_their_write_rows_without_select(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, trace, event = _seed(store)
        claimed, claim_statements = _trace(
            store,
            lambda: store.claim_recall_attestation(
                recall_event_id=event.id,
                evidence_sha256="c" * 64,
                evidence_items=1,
                evidence_chars=len(CONTENT),
                min_containment=0.5,
                containments=[{"node_id": node.id, "rank": 0, "grounded": True}],
                grounded_node_ids=[node.id],
                context=CONTEXT,
            ),
        )
        assert claimed is not None
        assert _selects(claim_statements) == []
        claimed_snapshot = store.get_recall_attestation(claimed.id)

        completed, completion_statements = _trace(
            store,
            lambda: store.complete_recall_attestation(
                claimed.id,
                credited=True,
                closed=True,
                closed_by_attestation=True,
                anchor_ids=[trace.id],
                feedback_trace_id=trace.id,
            ),
        )
        assert _selects(completion_statements) == []

        assert claimed == claimed_snapshot
        assert completed == store.get_recall_attestation(claimed.id)
        assert (
            completed.credited,
            completed.closed,
            completed.closed_by_attestation,
            completed.feedback_trace_id,
        ) == (True, True, True, trace.id)
        assert list(completed.anchor_ids) == [trace.id]
        assert list(completed.grounded_node_ids) == [node.id]

        before = list(store.connection.iterdump())
        with pytest.raises(KeyError) as error:
            store.complete_recall_attestation(
                "absent-attestation",
                credited=False,
                closed=False,
                closed_by_attestation=False,
            )
        assert error.value.args == ("absent-attestation",)
        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before


def test_replay_applies_nothing_after_the_returning_writes(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, trace, event = _seed(store)
        first = attest_recall_usage(
            store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
        )
        before = list(store.connection.iterdump())
        usefulness = store.get_node(node.id).usefulness_score
        edge = store.list_query_anchor_edges(anchor_id=first["anchor_ids"][0])[0]

        replay, statements = _trace(
            store,
            lambda: attest_recall_usage(
                store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
            ),
        )

        assert replay == dict(first, replay=True)
        assert not [
            statement for statement in statements
            if statement.startswith(("INSERT", "UPDATE", "DELETE"))
        ]
        assert store.get_node(node.id).usefulness_score == usefulness
        current_edge = store.list_query_anchor_edges(anchor_id=first["anchor_ids"][0])[0]
        assert (current_edge.weight, current_edge.hits) == (edge.weight, edge.hits)
        assert list(store.connection.iterdump()) == before


def test_absent_grounding_records_no_credit_or_anchor(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, trace, event = _seed(store)
        before = store.get_node(node.id).usefulness_score

        result = attest_recall_usage(
            store, event.id, [UNRELATED], trace_id=trace.id, context=CONTEXT,
        )

        assert result["grounded_node_ids"] == []
        assert result["credited"] is False
        assert result["anchor_ids"] == []
        assert result["closed"] is True and result["closed_by_attestation"] is True
        assert all(entry["grounded"] is False for entry in result["results"])
        assert store.get_node(node.id).usefulness_score == before
        assert store.list_query_anchors(scope=SCOPE) == []
        assert store.count_query_anchor_edges() == 0
        persisted = store.get_recall_attestation(result["attestation_id"])
        assert persisted is not None
        assert persisted.credited is False
        assert persisted.feedback_trace_id == trace.id


def test_existing_closure_is_preserved(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, trace, event = _seed(store)
        first_trace = store.create_node(
            level="trace", content="first consuming trace", context={"scope": SCOPE},
        )
        store.mark_recall_event_feedback(event.id, first_trace.id)

        result = attest_recall_usage(
            store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
        )

        assert result["credited"] is True
        assert result["closed"] is True and result["closed_by_attestation"] is False
        assert result["feedback_trace_id"] == first_trace.id
        persisted = store.get_recall_attestation(result["attestation_id"])
        assert persisted is not None
        assert persisted.feedback_trace_id == first_trace.id
        assert store.get_recall_event(event.id).feedback_trace_id == first_trace.id


def test_failure_after_claim_rolls_back_the_whole_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, trace, event = _seed(store)
        before = list(store.connection.iterdump())

        def fail(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("injected numeric failure")

        with monkeypatch.context() as patch:
            patch.setattr(feedback, "apply_retrieval_feedback", fail)
            with pytest.raises(RuntimeError, match="injected numeric failure"):
                attest_recall_usage(
                    store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
                )

        assert not store.connection.in_transaction
        assert list(store.connection.iterdump()) == before
        assert store.list_recall_attestations() == []
        assert store.get_node(node.id).usefulness_score == 0.0

        result = attest_recall_usage(
            store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
        )
        assert result["credited"] is True and result["replay"] is False


def test_after_insert_trigger_state_is_the_claimed_row(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, _trace_node, event = _seed(store)
        store.connection.execute("""
            CREATE TRIGGER attestation_insert_verdict
            AFTER INSERT ON recall_attestations
            BEGIN
                UPDATE recall_attestations SET credited = 1, session_id = 'triggered'
                WHERE id = NEW.id;
            END
        """)

        claimed, statements = _trace(
            store,
            lambda: store.claim_recall_attestation(
                recall_event_id=event.id,
                evidence_sha256="d" * 64,
                evidence_items=1,
                evidence_chars=len(CONTENT),
                min_containment=0.5,
                grounded_node_ids=[node.id],
                context=CONTEXT,
            ),
        )

        assert claimed is not None
        # RETURNING cannot read the post-trigger state, so the readback stays.
        assert len(_per_id_reads(statements)) == 1
        persisted = store.get_recall_attestation(claimed.id)
        assert persisted == claimed
        assert claimed.credited is True
        assert claimed.session_id == "triggered"
        assert claimed.agent == CONTEXT["agent"]


def test_after_update_trigger_state_is_the_completed_row(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node, trace, event = _seed(store)
        claimed = store.claim_recall_attestation(
            recall_event_id=event.id,
            evidence_sha256="e" * 64,
            evidence_items=1,
            evidence_chars=len(CONTENT),
            min_containment=0.5,
            grounded_node_ids=[node.id],
            context=CONTEXT,
        )
        assert claimed is not None
        store.connection.execute("""
            CREATE TRIGGER attestation_update_verdict
            AFTER UPDATE OF credited ON recall_attestations
            BEGIN
                UPDATE recall_attestations SET closed_by_attestation = 0,
                    feedback_trace_id = NULL WHERE id = NEW.id;
            END
        """)

        completed, statements = _trace(
            store,
            lambda: store.complete_recall_attestation(
                claimed.id,
                credited=True,
                closed=True,
                closed_by_attestation=True,
                anchor_ids=[trace.id],
                feedback_trace_id=trace.id,
            ),
        )

        assert len(_per_id_reads(statements)) == 1
        persisted = store.get_recall_attestation(claimed.id)
        assert persisted == completed
        assert completed.closed is True
        assert completed.closed_by_attestation is False
        assert completed.feedback_trace_id is None


def test_fresh_attestation_returns_triggered_saved_state_and_replays_it(
    tmp_path: Path,
) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        _node, trace, event = _seed(store)
        store.connection.execute("""
            CREATE TRIGGER attestation_close_reaudit
            AFTER UPDATE OF credited ON recall_attestations
            BEGIN
                UPDATE recall_attestations SET closed_by_attestation = 0
                WHERE id = NEW.id;
            END
        """)

        first = attest_recall_usage(
            store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
        )
        persisted = store.get_recall_attestation(first["attestation_id"])
        assert persisted is not None
        assert first["closed"] is True and first["closed_by_attestation"] is False
        assert persisted.closed_by_attestation is False
        assert (persisted.credited, list(persisted.anchor_ids)) == (
            first["credited"], first["anchor_ids"],
        )
        before = list(store.connection.iterdump())

        replay = attest_recall_usage(
            store, event.id, [CONTENT], trace_id=trace.id, context=CONTEXT,
        )
        assert replay == dict(first, replay=True)
        assert list(store.connection.iterdump()) == before
