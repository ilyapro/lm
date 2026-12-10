"""Parity and batching regressions for vectorized RecallMap clustering and DF pre-warming."""

from __future__ import annotations

from math import inf, isclose, nextafter
import random
import sqlite3

import pytest

from living_memory import recall_map
from living_memory.chunking import TextChunk
from living_memory.embeddings import EncodedVector
from living_memory.models import Node
from living_memory.recall_map import (
    RecallMapBuilder,
    STAGE_EMBEDDING,
    _Group,
    _Member,
)
from living_memory.retrieval import RecallResult
from living_memory.storage import MemoryStore


SCOPE = "project:recall-map-vectorized"
CHUNK = TextChunk("sample", 0, 0, 1, 0, 6)


@pytest.fixture
def store(tmp_path):
    with MemoryStore(tmp_path / "recall_map_vec.sqlite3") as opened:
        yield opened


def _seed_background(store: MemoryStore, count: int = 80) -> None:
    for i in range(count):
        store.create_node(
            level="trace",
            content=f"common house server memory note background record {i}",
            context={"scope": "project:background"},
        )


def _attach_chunks(store: MemoryStore, node_id: str, vectors: list[EncodedVector]) -> None:
    store.replace_node_chunks(
        node_id,
        [
            (TextChunk(f"chunk-{idx}", idx, 0, 1, 0, 7), vec)
            for idx, vec in enumerate(vectors)
        ],
    )


def _random_unit(rng: random.Random, dims: int) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = sum(v * v for v in raw) ** 0.5
    return [v / norm for v in raw]


def _vectors_close(left: EncodedVector | None, right: EncodedVector | None) -> bool:
    if left is None or right is None:
        return left is right
    return (
        left.encoder_id == right.encoder_id
        and len(left) == len(right)
        and all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(left, right, strict=True))
    )


def test_node_vector_numpy_python_parity(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(20261211)
    cases: list[list[object]] = [
        [],
        [[1.0, 0.0]],  # plain list, not EncodedVector
        [EncodedVector([], "enc-a")],
        [EncodedVector([0.0, 0.0, 0.0], "enc-a")],
        [EncodedVector([3.0, 4.0], "enc-a")],
        [EncodedVector([1.0, 2.0, 3.0], "enc-a"), EncodedVector([3.0, 2.0, 1.0], "enc-a")],
        # Mixed encoder_id and width: only rows matching first usable EncodedVector survive.
        [
            [9.0, 9.0],
            EncodedVector([], "enc-empty"),
            EncodedVector([2.0, 0.0], "enc-a"),
            EncodedVector([0.0, 5.0], "enc-b"),
            EncodedVector([1.0, 1.0, 1.0], "enc-a"),
            EncodedVector([0.0, 2.0], "enc-a"),
        ],
        # Catastrophic cancellation must match Python compensated sum.
        [
            EncodedVector([2.0**54, 0.0], "enc-cancel"),
            EncodedVector([1.0, 0.0], "enc-cancel"),
            EncodedVector([-(2.0**54), 0.0], "enc-cancel"),
        ],
        # Realistic 384-dim multi-chunk node.
        [EncodedVector(_random_unit(rng, 384), "enc-384") for _ in range(5)],
        # Scaled non-unit 384-dim chunks.
        [
            EncodedVector([v * (idx + 1.5) for v in _random_unit(rng, 384)], "enc-384")
            for idx in range(4)
        ],
    ]

    builder = RecallMapBuilder(store)
    numpy_results = [builder._node_vector(case) for case in cases]  # type: ignore[arg-type]

    monkeypatch.setattr(recall_map, "_np", None)
    python_results = [builder._node_vector(case) for case in cases]  # type: ignore[arg-type]

    for idx, (np_vec, py_vec) in enumerate(zip(numpy_results, python_results, strict=True)):
        assert _vectors_close(np_vec, py_vec), f"mismatch on case {idx}: {np_vec} vs {py_vec}"


@pytest.mark.parametrize(
    "threshold",
    [
        nextafter(0.6, -inf),
        0.6,
        nextafter(0.6, inf),
        0.0,
        -0.5,
    ],
)
def test_embedding_membership_numpy_python_parity_mixed_spaces_and_edges(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float,
) -> None:
    # Include >32 distinct leaders to exercise matrix growth, plus mixed encoders,
    # mixed dimensions, exact cosine ties, non-unit vectors, zero vectors, missing vectors,
    # and duplicate member node_ids.
    reduced_map: dict[str, EncodedVector | None] = {
        "encA-0": EncodedVector([1.0, 0.0], "enc-a"),
        "encA-1": EncodedVector([0.0, 1.0], "enc-a"),
        # Exact tie between encA-0 and encA-1 (cosine = 1/sqrt(2) ~ 0.7071): must join encA-0.
        "encA-tie": EncodedVector([5.0, 5.0], "enc-a"),
        # Boundary cosine = 0.6 with encA-0, non-unit input [3, 4].
        "encA-boundary": EncodedVector([3.0, 4.0], "enc-a"),
        # Negative similarity with encA-0 (cosine = -1.0): must never join even when threshold <= 0.
        "encA-neg": EncodedVector([-1.0, 0.0], "enc-a"),
        # Zero vector: must stay singleton and never attract others.
        "encA-zero": EncodedVector([0.0, 0.0], "enc-a"),
        "encA-zero-2": EncodedVector([0.0, 0.0], "enc-a"),
        # Different encoder, identical coordinates: must NOT merge with encA-0.
        "encB-0": EncodedVector([1.0, 0.0], "enc-b"),
        "encB-1": EncodedVector([2.0, 0.0], "enc-b"),
        # Same encoder, different dimension: must NOT merge with encA-0.
        "encA-3d-0": EncodedVector([1.0, 0.0, 0.0], "enc-a"),
        "encA-3d-1": EncodedVector([0.9, 0.1, 0.0], "enc-a"),
        # Missing vector -> goes to rest.
        "missing": None,
    }
    # Add 40 orthogonal 40-dim vectors to exceed the initial leader buffer capacity (32).
    for axis in range(40):
        vec = [1.0 if i == axis else 0.0 for i in range(40)]
        reduced_map[f"orth-{axis:02}"] = EncodedVector(vec, "enc-orth")
    # Add a follower for the last orthogonal leader.
    reduced_map["orth-follow"] = EncodedVector(
        [1.0 if i == 39 else 0.0 for i in range(40)], "enc-orth"
    )

    member_ids = list(reduced_map) + ["encA-0"]  # trailing duplicate node_id
    members = [
        _Member(rank=idx, node=Node(node_id, "trace", f"note {node_id}"), topic=(STAGE_EMBEDDING,))
        for idx, node_id in enumerate(member_ids)
    ]

    for node_id in reduced_map:
        store.create_node(
            node_id=node_id,
            level="trace",
            content=f"content {node_id}",
            context={"scope": SCOPE},
        )
        if reduced_map[node_id] is not None:
            _attach_chunks(store, node_id, [reduced_map[node_id]])  # type: ignore[list-item]

    builder = RecallMapBuilder(store, cluster_cosine=threshold)
    # Bypass _node_vector normalization so non-unit and zero vectors reach leader clustering directly.
    monkeypatch.setattr(builder, "_node_vector", lambda chunks: chunks[0] if chunks else None)

    np_buckets, np_vectors, np_rest = builder._embedding_membership(members)

    monkeypatch.setattr(recall_map, "_np", None)
    py_buckets, py_vectors, py_rest = builder._embedding_membership(members)

    assert [[m.node.id for m in b] for b in np_buckets] == [
        [m.node.id for m in b] for b in py_buckets
    ]
    assert [m.node.id for m in np_rest] == [m.node.id for m in py_rest]
    assert list(np_vectors) == list(py_vectors)
    assert np_vectors == py_vectors


def test_embedding_membership_numpy_python_parity_random_384d(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(998877)
    centers_a = [_random_unit(rng, 384) for _ in range(12)]
    centers_b = [_random_unit(rng, 384) for _ in range(6)]

    members: list[_Member] = []
    for idx in range(72):
        use_a = idx % 3 != 0
        encoder = "enc-a" if use_a else "enc-b"
        base = centers_a[idx % len(centers_a)] if use_a else centers_b[idx % len(centers_b)]
        noise = _random_unit(rng, 384)
        mixed = [b + 0.65 * n for b, n in zip(base, noise, strict=True)]
        node = store.create_node(
            node_id=f"vec-{idx:03}",
            level="trace",
            content=f"vector topic {idx}",
            context={"scope": SCOPE},
        )
        _attach_chunks(store, node.id, [EncodedVector(mixed, encoder)])
        members.append(_Member(rank=idx, node=node, topic=(STAGE_EMBEDDING,)))

    builder = RecallMapBuilder(store)
    np_buckets, np_vectors, np_rest = builder._embedding_membership(members)

    monkeypatch.setattr(recall_map, "_np", None)
    py_buckets, py_vectors, py_rest = builder._embedding_membership(members)

    assert [[m.node.id for m in b] for b in np_buckets] == [
        [m.node.id for m in b] for b in py_buckets
    ]
    assert np_rest == py_rest == []
    assert list(np_vectors) == list(py_vectors)
    for node_id in np_vectors:
        assert _vectors_close(
            np_vectors[node_id],  # type: ignore[arg-type]
            py_vectors[node_id],  # type: ignore[arg-type]
        )


def test_medoid_numpy_python_parity_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(4242)

    def make_group(
        specs: list[tuple[int, str]],
        vectors: dict[str, list[float] | None],
    ) -> _Group:
        members = [
            _Member(rank=rank, node=Node(node_id, "trace", ""), topic=(STAGE_EMBEDDING,))
            for rank, node_id in specs
        ]
        return _Group(STAGE_EMBEDDING, (), "", "", members, vectors)  # type: ignore[arg-type]

    # 1. Realistic 32-member 384-dim cluster with a clear central vector.
    center = _random_unit(rng, 384)
    cluster_vecs: dict[str, list[float] | None] = {"center": center}
    cluster_specs = [(0, "center")]
    for i in range(1, 32):
        noise = _random_unit(rng, 384)
        # Scale by varying factors to also verify non-unit vectors in _medoid.
        scale = 0.5 + i * 0.25
        cluster_vecs[f"m-{i}"] = [scale * (c + 0.4 * n) for c, n in zip(center, noise, strict=True)]
        cluster_specs.append((i, f"m-{i}"))

    groups: list[_Group] = [
        # Single member.
        make_group([(5, "only")], {"only": [1.0, 0.0]}),
        # Two members (tie broken by lower rank).
        make_group([(7, "b"), (2, "a")], {"a": [1.0, 0.0], "b": [0.6, 0.8]}),
        # Exact tie among 3 symmetric members -> lowest rank wins.
        make_group(
            [(9, "x"), (4, "y"), (6, "z")],
            {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]},
        ),
        # 1-ULP lead from compensated sum.
        make_group(
            [(i, str(i)) for i in range(4)],
            {str(i): [1.0, slope * 1e-8] for i, slope in enumerate((4, 5, 5, 6))},
        ),
        # Duplicate node_ids with different ranks + missing vector member.
        make_group(
            [(8, "a"), (0, "missing"), (9, "b"), (3, "a"), (4, "c"), (7, "d")],
            {"a": [2.0, 0.0, 0.0], "b": [1.0, 1.0, 0.0], "c": [1.0, -1.0, 0.0], "d": [0.0, 0.0, 3.0]},
        ),
        # All identical node_ids -> empty off-id rows, lowest rank wins.
        make_group([(5, "dup"), (2, "dup"), (9, "dup")], {"dup": [1.0, 2.0]}),
        # Zero vectors mixed with non-zero vectors.
        make_group(
            [(1, "z1"), (2, "z2"), (3, "nz1"), (4, "nz2")],
            {"z1": [0.0, 0.0], "z2": [0.0, 0.0], "nz1": [1.0, 0.0], "nz2": [0.8, 0.6]},
        ),
        # Mixed vector dimensions -> falls back cleanly and matches Python.
        make_group(
            [(1, "d2"), (2, "d3"), (3, "d4")],
            {"d2": [1.0, 0.0], "d3": [1.0, 0.0, 0.0], "d4": [0.9, 0.1, 0.0, 0.0]},
        ),
        # None vector entry in vectors mapping.
        make_group(
            [(1, "n"), (2, "v1"), (3, "v2")],
            {"n": None, "v1": [1.0, 0.0], "v2": [0.8, 0.6]},
        ),
        # Large 384-dim cluster.
        make_group(cluster_specs, cluster_vecs),
    ]

    np_chosen = [RecallMapBuilder._medoid(group) for group in groups]

    monkeypatch.setattr(recall_map, "_np", None)
    py_chosen = [RecallMapBuilder._medoid(group) for group in groups]

    for idx, (np_member, py_member) in enumerate(zip(np_chosen, py_chosen, strict=True)):
        assert np_member is py_member, f"medoid mismatch on case {idx}: {np_member} vs {py_member}"


def test_batched_df_prewarm_reduces_calls_to_o1_with_identical_map(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_background(store, count=80)

    # Create 24 orthogonal embedding clusters (each with unique short rare terms).
    results: list[RecallResult] = []
    for idx in range(24):
        tag = f"{chr(ord('a') + idx // 26)}{chr(ord('a') + idx % 26)}"
        vec = [1.0 if axis == idx else 0.0 for axis in range(24)]
        node = store.create_node(
            node_id=f"emb-{idx:02}",
            level="trace",
            content=f"flux{tag} nova{tag} core{tag} common server observation",
            context={"scope": SCOPE},
        )
        _attach_chunks(store, node.id, [EncodedVector(vec, "enc-orth")])
        results.append(RecallResult(node=node, score=1.0 - idx * 0.01, vector_score=1.0))

    df_calls: list[list[str]] = []
    orig_df = store.term_document_frequencies

    def tracked_df(terms):
        df_calls.append(list(terms))
        return orig_df(terms)

    monkeypatch.setattr(store, "term_document_frequencies", tracked_df)

    builder = RecallMapBuilder(store)
    built_np = builder.build(results, scope=SCOPE, task="batched-df-test")
    assert built_np is not None
    assert len(built_np.clusters) >= 2
    # All 24 embedding buckets must be pre-warmed in O(1) DF round-trips instead of 24+.
    assert len(df_calls) == 1

    # Verify 100% identical wire output against pure-Python vector path.
    monkeypatch.setattr(recall_map, "_np", None)
    df_calls_py: list[list[str]] = []
    monkeypatch.setattr(
        store,
        "term_document_frequencies",
        lambda terms: (df_calls_py.append(list(terms)), orig_df(terms))[1],
    )
    built_py = RecallMapBuilder(store).build(results, scope=SCOPE, task="batched-df-test")
    assert built_py is not None
    assert built_np.to_dict() == built_py.to_dict()
    assert len(df_calls_py) == 1

    # Corpus memo must reset on the next build() so newly indexed corpus DF changes apply.
    for _ in range(90):
        store.create_node(
            level="trace",
            content="fluxaa novaaa coreaa",
            context={"scope": "project:background"},
        )
    monkeypatch.setattr(store, "term_document_frequencies", tracked_df)
    df_calls.clear()
    rebuilt = builder.build(results, scope=SCOPE, task="batched-df-test-fresh")
    assert rebuilt is not None
    assert len(df_calls) == 1
    assert rebuilt.to_dict() != built_np.to_dict()


def test_batched_df_prewarm_mixed_stages_and_operational_error_fallback(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_background(store, count=80)

    results: list[RecallResult] = []
    # Structural clusters (both deliverable and house-word needing enrichment).
    for idx, topic in enumerate(("server", "memory", "orbital-calibration", "glacier-survey")):
        tag = chr(ord("a") + idx)
        node = store.create_node(
            node_id=f"struct-{idx}",
            level="trace",
            content=f"zephyr{tag} barometer{tag} telemetry reading",
            context={"scope": SCOPE, "topic": topic},
        )
        results.append(RecallResult(node=node, score=1.0 - idx * 0.01, vector_score=1.0))

    # Path clusters (unconditionally enriched).
    for idx, subsystem in enumerate(("router", "planner", "storage", "metrics")):
        tag = chr(ord("a") + idx)
        node = store.create_node(
            node_id=f"path-{idx}",
            level="trace",
            content=f"cobalt{tag} lattice{tag} module details",
            context={"scope": SCOPE, "file": f"src/{subsystem}/core.py"},
        )
        results.append(RecallResult(node=node, score=0.9 - idx * 0.01, vector_score=1.0))

    # 12 orthogonal embedding clusters.
    for idx in range(12):
        tag = chr(ord("a") + idx)
        vec = [1.0 if axis == idx else 0.0 for axis in range(12)]
        node = store.create_node(
            node_id=f"mix-emb-{idx:02}",
            level="trace",
            content=f"aurora{tag} spectrometer{tag} calibration",
            context={"scope": SCOPE},
        )
        _attach_chunks(store, node.id, [EncodedVector(vec, "enc-mix")])
        results.append(RecallResult(node=node, score=0.8 - idx * 0.01, vector_score=1.0))

    # Normal run: O(1) DF round trips across 20 total buckets.
    normal_calls = 0
    orig_df = store.term_document_frequencies

    def count_df(terms):
        nonlocal normal_calls
        normal_calls += 1
        return orig_df(terms)

    monkeypatch.setattr(store, "term_document_frequencies", count_df)
    normal_map = RecallMapBuilder(store).build(results, scope=SCOPE, task="mixed-ok")
    assert normal_map is not None
    assert len(normal_map.clusters) >= 2
    # O(1) DF round trips across all 20 mixed buckets (1 initial batch + 1 for undeliverable structural enrichment).
    assert normal_calls <= 2

    # OperationalError run: _df_available flips to False on first error -> at most 1 call.
    error_calls = 0

    def fail_df(_terms):
        nonlocal error_calls
        error_calls += 1
        raise sqlite3.OperationalError("no such table: nodes_fts_vocab")

    monkeypatch.setattr(store, "term_document_frequencies", fail_df)
    builder = RecallMapBuilder(store)
    degraded = builder.build(results, scope=SCOPE, task="mixed-err")
    assert degraded is not None
    assert len(degraded.clusters) >= 2
    assert error_calls == 1

    # Next build resets _df_available = True and recovers cleanly.
    monkeypatch.setattr(store, "term_document_frequencies", orig_df)
    recovered = builder.build(results, scope=SCOPE, task="mixed-recovered")
    assert recovered is not None
    assert recovered.to_dict() == normal_map.to_dict()


def test_disambiguate_prewarms_colliding_groups_and_caches_unknown_terms(
    store: MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_background(store, count=80)

    # Create 8 stage-3 anchor groups that share a >40-char prefix so all 8 collide
    # in _disambiguate and require _ranked_terms().
    long_prefix = "shared deployment pipeline verification checklist "
    groups: list[_Group] = []
    for idx in range(8):
        tag = chr(ord("a") + idx)
        node = store.create_node(
            node_id=f"anc-node-{idx}",
            level="trace",
            content=f"quartz{tag} prism{tag} anchor note",
            context={"scope": SCOPE},
        )
        groups.append(
            _Group(
                stage="anchor",
                signature=("anchor", f"anc-{idx}"),
                label=f"{long_prefix}variant{tag}",
                ask_hint=f"{long_prefix}variant{tag}",
                members=[_Member(rank=idx, node=node, topic=("anchor", f"anc-{idx}"))],
            )
        )

    calls: list[list[str]] = []
    orig_df = store.term_document_frequencies

    def tracked(terms):
        calls.append(list(terms))
        return orig_df(terms)

    monkeypatch.setattr(store, "term_document_frequencies", tracked)
    builder = RecallMapBuilder(store)
    resolved = builder._disambiguate(groups)

    assert len({group.label for group in resolved}) == len(groups)
    assert len(calls) == 1

    # Non-single-token / unknown terms cache as 0 and do not cause repeat DB calls.
    calls.clear()
    first = builder._document_frequencies(["nonexistentxyz", "two words", "foo_bar", ""])
    second = builder._document_frequencies(["nonexistentxyz", "two words", "foo_bar", ""])
    assert first == {"nonexistentxyz": 0, "two words": 0, "foo_bar": 0, "": 0}
    assert second == first
    assert len(calls) == 1

