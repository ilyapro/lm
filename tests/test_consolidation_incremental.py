"""The consolidation pass pays for what changed, and clusters exactly as before.

Two costs used to scale with the whole scope on every pass: re-encoding every
active trace (nodes carry no vector column any more) and scoring every trace
against every cluster in pure Python. The vector cache and the indexed
clustering remove both; these tests pin that neither changes the outcome.
"""

from __future__ import annotations

from array import array
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import random
import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from living_memory import consolidation, storage
from living_memory.chunking import chunk_text
from living_memory.consolidation import (
    _cluster_key,
    _cluster_prepared_reference,
    _cluster_traces_indexed,
    _significant_tokens,
    _trace_embeddings,
    memory_consolidate,
)
from living_memory.embeddings import LocalEmbeddingModel
from living_memory.models import Node
from living_memory.storage import MemoryStore

SCOPE = "project:inc"


def _node(index: int, content: str, scope: str = SCOPE) -> Node:
    return Node(id=f"n{index:05d}", level="trace", content=content, scope=scope)


def _synthetic(seed: int, count: int, dimensions: int = 24) -> list[tuple[Node, set[str], list[float] | None]]:
    """Topic-mixture traces: some near-duplicates, some token-only overlaps."""

    rng = random.Random(seed)
    topics = [[rng.gauss(0, 1) for _ in range(dimensions)] for _ in range(12)]
    vocab = [f"word{index}" for index in range(80)]
    prepared = []
    for index in range(count):
        topic = rng.randrange(len(topics))
        noise = rng.choice((0.05, 0.4, 1.5))
        vector = [value + rng.gauss(0, noise) for value in topics[topic]]
        words = set(rng.sample(vocab[topic * 5 : topic * 5 + 12], 4)) | set(rng.sample(vocab, 2))
        scope = SCOPE if index % 7 else "project:other"
        embedding = None if index % 11 == 0 else vector
        prepared.append((_node(index, " ".join(sorted(words)), scope), words, embedding))
    return prepared


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_indexed_clustering_matches_the_reference_loop(seed: int) -> None:
    prepared = _synthetic(seed, 400)
    reference = _cluster_prepared_reference(prepared)
    indexed = _cluster_traces_indexed(prepared, 24)

    assert [[trace.id for trace in cluster.traces] for cluster in indexed] == [
        [trace.id for trace in cluster.traces] for cluster in reference
    ]
    assert [cluster.strategy for cluster in indexed] == [c.strategy for c in reference]
    assert [_cluster_key(cluster) for cluster in indexed] == [_cluster_key(c) for c in reference]
    assert [cluster.embedding_count for cluster in indexed] == [
        cluster.embedding_count for cluster in reference
    ]
    for mine, theirs in zip(indexed, reference):
        if theirs.embedding_sum is None:
            assert mine.embedding_sum is None
        else:
            assert mine.embedding_sum == pytest.approx(theirs.embedding_sum, abs=1e-12)
    assert len({len(cluster.traces) for cluster in reference}) > 2  # not a trivial split


def test_token_only_traces_cluster_like_the_reference() -> None:
    prepared = [(node, tokens, None) for node, tokens, _ in _synthetic(9, 200)]
    reference = _cluster_prepared_reference(prepared)
    indexed = _cluster_traces_indexed(prepared, 0)
    assert [[t.id for t in c.traces] for c in indexed] == [
        [t.id for t in c.traces] for c in reference
    ]


class _CountingEncoder(LocalEmbeddingModel):
    def __init__(self) -> None:
        super().__init__(backend="hash")
        self.encoded: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.encoded.append(text)
        return super().embed(text)


@pytest.mark.parametrize("limit, reads", [(64, 2), (999, 1)])
def test_consolidation_reuses_whole_text_vectors(tmp_path: Path, limit: int, reads: int) -> None:
    encoder = _CountingEncoder()
    reference = LocalEmbeddingModel(backend="hash")
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        db = store.connection
        # Set the limit before SQLite can cache a prepared lookup.
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)
        traces = [
            store.append_trace(f"pier lamp inspection {i}\n\nsecond paragraph {i}", {"scope": SCOPE})
            for i in range(80)
        ]

        def run(misses: list[Node]) -> consolidation.ConsolidationResult:
            expected = {n.id: list(array("f", reference.embed(n.content))) for n in traces}
            encoder.encoded.clear()
            statements = []
            db.set_trace_callback(statements.append)
            try:
                with (
                    patch.object(consolidation, "LocalEmbeddingModel", return_value=encoder),
                    patch.object(consolidation, "_cluster_traces", wraps=consolidation._cluster_traces) as cluster,
                    patch.object(storage, "_content_fingerprint", wraps=storage._content_fingerprint) as fingerprint,
                ):
                    result = memory_consolidate(store, scope=SCOPE, min_cluster_size=100)
            finally:
                db.set_trace_callback(None)

            assert result.traces_considered == len(traces)
            vectors = cluster.call_args.kwargs["embeddings"]
            assert vectors == expected
            assert all(v.encoder_id == reference.encoder_id() for v in vectors.values())
            assert Counter(encoder.encoded) == Counter(n.content for n in misses)
            # One identity per source for both reads, plus an independent one at write time.
            counts = Counter(call.args[0] for call in fingerprint.call_args_list)
            assert {n.content: counts[n.content] for n in traces} == Counter(n.content for n in traces + misses)
            for table in ("node_chunk_embeddings", "consolidation_embeddings"):
                assert sum(f"FROM {table}" in sql and "node_id IN" in sql for sql in statements) == reads
            return result

        cold = run(traces)
        assert run([]) == cold

        single = store.append_trace("harbor tug roster", {"scope": SCOPE})
        store.replace_node_chunks(single.id, [(chunk_text(single.content)[0], reference.embed(single.content))])
        # A complete chunk takes precedence even when both tables have a hit.
        store.put_consolidation_embeddings([(single, [0.5, 0.5])], reference.encoder_id())
        late = store.append_trace("late entry\n\nsecond paragraph", {"scope": SCOPE})
        traces.extend([single, late])
        mixed = run([late])
        assert run([]) == mixed


def test_single_chunk_traces_reuse_node_chunk_embeddings_without_duplicating(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        seed_encoder = LocalEmbeddingModel(backend="hash")
        store.set_chunk_embedder(seed_encoder.embed_batch)
        for index in range(10):
            content = f"single chunk harbor check {index}"
            store.create_node(
                level="trace",
                content=content,
                embedding=seed_encoder.embed(content),
                context={"scope": SCOPE, "agent": "a"},
            )
        traces = store.list_nodes(level="trace", scope=SCOPE, limit=1000)
        for trace in traces:
            trace.embedding = None
        encoder = _CountingEncoder()
        vectors = _trace_embeddings(store, traces, encoder, nullcontext)
        assert encoder.encoded == []
        assert len(vectors) == 10
        for trace in traces:
            assert vectors[trace.id] == pytest.approx(seed_encoder.embed(trace.content), abs=1e-6)
            assert getattr(vectors[trace.id], "encoder_id", None) == encoder.encoder_id()
        # No duplicate rows should have been written to consolidation_embeddings.
        row_count = store.connection.execute(
            "SELECT COUNT(*) FROM consolidation_embeddings"
        ).fetchone()[0]
        assert row_count == 0


def test_cache_misses_on_a_different_encoder(tmp_path: Path) -> None:
    with MemoryStore(tmp_path / "memory.sqlite3") as store:
        node = store.append_trace("harbor tug roster", {"scope": SCOPE, "agent": "a"})
        node.embedding = None
        store.put_consolidation_embeddings([(node, [0.5, 0.5])], "hash:2")
        assert store.get_consolidation_embeddings([node], "hash:2") == {node.id: [0.5, 0.5]}
        assert store.get_consolidation_embeddings([node], "st:other:384") == {}


def test_guarded_pass_takes_the_guard_per_step_and_matches_the_unguarded_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")

    def seed(path: Path) -> MemoryStore:
        store = MemoryStore(path)
        for index in range(40):
            topic = ("ferry engine overhaul", "customs manifest audit")[index % 2]
            store.append_trace(f"{topic} step {index}", {"scope": SCOPE, "agent": f"a{index % 3}"})
        return store

    entries = 0

    class CountingGuard:
        def __enter__(self) -> None:
            nonlocal entries
            entries += 1

        def __exit__(self, *exc: Any) -> None:
            return None

    def members(store: MemoryStore, result: Any) -> list[list[str]]:
        return sorted(
            sorted(store.get_node(trace_id).content for trace_id in concept.source_traces)
            for concept in result.concepts_created
        )

    with seed(tmp_path / "plain.sqlite3") as plain, seed(tmp_path / "guarded.sqlite3") as guarded:
        unguarded = memory_consolidate(plain, scope=SCOPE, force=True)
        stepped = memory_consolidate(guarded, scope=SCOPE, force=True, guard=CountingGuard)
        # Ids differ between the two files (fresh ULIDs), so compare members
        # by content: the same traces must be promoted into the same concepts.
        assert members(guarded, stepped) == members(plain, unguarded)

    assert entries >= 4  # load, schemas, one per promoted cluster, decay
    assert stepped.clusters_considered == unguarded.clusters_considered
    assert len(stepped.concepts_created) == len(unguarded.concepts_created) >= 1


def test_indexed_groups_allocate_only_their_own_population(monkeypatch) -> None:
    prepared = _synthetic(17, 162)
    for index, (node, _, _) in enumerate(prepared):
        node.context["task_pattern"] = f"group-{index // 3}"
    capacities = []
    original = consolidation._ScopeIndex

    def allocate(capacity, dimensions):
        capacities.append(capacity)
        return original(capacity, dimensions)

    monkeypatch.setattr(consolidation, "_ScopeIndex", allocate)
    indexed = _cluster_traces_indexed(prepared, 24)
    reference = _cluster_prepared_reference(prepared)
    assert sum(capacities) == len(prepared)
    assert max(capacities) <= 3
    assert [[t.id for t in c.traces] for c in indexed] == [[t.id for t in c.traces] for c in reference]
