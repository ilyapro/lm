"""Incremental anchor corpora retain their base matrix and exact rank policy."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from living_memory import query_anchors as qa
from living_memory.embeddings import cosine_similarity
from living_memory.storage import pack_chunk_embedding


np = pytest.importorskip("numpy")


def prepared(rows, width, *, index_scopes=True):
    return qa._prepare_anchor_vectors(
        (
            (anchor_id, scope, width, pack_chunk_embedding(vector))
            for anchor_id, scope, vector in rows
        ),
        width,
        index_scopes=index_scopes,
    )


def expected_scopes(layout):
    scopes = {}
    for index, (_anchor_id, scope) in enumerate(layout):
        scopes.setdefault(scope, []).append(index)
    return {scope: np.asarray(indices, dtype=np.intp) for scope, indices in scopes.items()}


def assert_layout(corpus, layout):
    assert corpus.ids == tuple(anchor_id for anchor_id, _scope in layout)
    expected = expected_scopes(layout)
    assert corpus.by_scope.keys() == expected.keys()
    for scope in expected:
        np.testing.assert_array_equal(corpus.by_scope[scope], expected[scope])


def monolithic_rank(corpus, vector, scopes, min_similarity, limit):
    indices = corpus.select(scopes)
    matrix, norms, nonzero = corpus._dense_selection(indices)
    query = np.asarray(vector, dtype="<f4")
    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        return []
    scores = np.where(nonzero, (matrix @ query) / (norms * query_norm), 0.0)
    selected = range(len(corpus.ids))[indices] if isinstance(indices, slice) else indices
    candidates = [
        (corpus.ids[selected[index]], float(score))
        for index, score in enumerate(scores)
        if score >= min_similarity
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return candidates[:limit]


def test_single_row_mutations_preserve_base_snapshots_and_compact():
    rng = np.random.default_rng(7304)
    width = 16
    layout = [
        (f"a{index:04d}", ("global", "project:alpha", "project:beta")[index % 3])
        for index in range(1100)
    ]
    vectors = {
        anchor_id: rng.uniform(-1.0, 1.0, width).astype("<f4")
        for anchor_id, _scope in layout
    }
    corpus = prepared(
        [(anchor_id, scope, vectors[anchor_id]) for anchor_id, scope in layout], width,
    )
    original_base = corpus.matrix
    original_values = original_base.copy()
    snapshots = [(corpus, list(layout), corpus._dense_selection(slice(None))[0].copy())]
    compactions = 0

    for step in range(900):
        previous_matrix = corpus.matrix
        if step % 4 == 3:
            removed_id = f"x{step - 3:04d}"
            corpus = corpus.remove_ids({removed_id})
            layout = [item for item in layout if item[0] != removed_id]
        else:
            anchor_id = f"x{step:04d}"
            vector = rng.uniform(-1.0, 1.0, width).astype("<f4")
            if step == 80:
                vector = vectors["a0000"]
            vectors[anchor_id] = vector
            position = (0, len(layout) // 2, len(layout))[step % 3]
            scope = ("project:beta", "project:alpha", "global")[step % 3]
            layout.insert(position, (anchor_id, scope))
            corpus = corpus.extend(
                prepared([(anchor_id, scope, vector)], width), layout,
            )
        assert_layout(corpus, layout)
        if corpus.matrix is not previous_matrix:
            compactions += 1
        if step in (0, 100, 300, 511, 899):
            snapshots.append((corpus, list(layout), corpus._dense_selection(slice(None))[0].copy()))
        if step < 100:
            assert corpus.matrix is original_base

    assert compactions >= 1
    assert np.array_equal(original_base, original_values)
    for snapshot, snapshot_layout, snapshot_values in snapshots:
        assert_layout(snapshot, snapshot_layout)
        np.testing.assert_array_equal(
            snapshot._dense_selection(slice(None))[0], snapshot_values,
        )


def test_small_extend_and_remove_do_not_allocate_live_sized_matrix():
    width = 384
    row = np.ones(width, dtype="<f4")
    corpus = prepared(
        [(f"a{index:04d}", "global", row) for index in range(2048)], width,
    )
    base = corpus.matrix
    extended = corpus.extend(
        prepared([("x", "global", row)], width),
        [(f"a{index:04d}", "global") for index in range(2048)] + [("x", "global")],
    )
    assert extended.matrix is base
    assert extended._dense_selection(slice(None))[0].nbytes == 2049 * width * 4
    removed = extended.remove_ids({"a0100"})
    assert removed.matrix is base
    assert len(removed.ids) == 2048


def test_segmented_rank_matches_monolithic_boundaries_ties_and_zero_rows():
    rng = np.random.default_rng(91)
    width = 32
    layout = [
        (f"a{index:04d}", ("global", "project:alpha", "project:beta")[index % 3])
        for index in range(1200)
    ]
    rows = []
    for index, (anchor_id, scope) in enumerate(layout):
        vector = rng.uniform(-1.0, 1.0, width).astype("<f4")
        if index % 137 == 0:
            vector = np.zeros(width, dtype="<f4")
        rows.append((anchor_id, scope, vector))
    for index in range(8):
        rows[index] = (rows[index][0], rows[index][1], np.ones(width, dtype="<f4"))
    corpus = prepared(rows, width)
    for step in range(12):
        anchor_id = f"x{step}"
        vector = np.ones(width, dtype="<f4") if step < 3 else rng.uniform(-1, 1, width)
        position = (0, len(layout) // 2, len(layout))[step % 3]
        layout.insert(position, (anchor_id, "project:alpha"))
        corpus = corpus.extend(prepared([(anchor_id, "project:alpha", vector)], width), layout)
    corpus = corpus.remove_ids({"a0010", "a0500", "x5"})
    layout = [item for item in layout if item[0] not in {"a0010", "a0500", "x5"}]
    store = SimpleNamespace(query_anchor_corpus=lambda *_, **__: corpus)
    query = rng.uniform(-1.0, 1.0, width).astype("<f4").tolist()

    for scopes in (["global"], ["project:alpha", "global"],
                   ["project:beta", "global", "project:alpha"], None):
        reference = monolithic_rank(corpus, query, scopes, -1.0, 100)
        assert reference
        thresholds = {-1.0, 0.2}
        boundary_thresholds = set()
        for _anchor_id, score in reference[:8]:
            value = np.float32(score)
            boundary_thresholds.update((float(np.nextafter(value, np.float32(-np.inf))), score,
                                        float(np.nextafter(value, np.float32(np.inf)))))
        for threshold in thresholds | boundary_thresholds:
            for limit in (1, 5, 100):
                actual = qa._rank_anchors(
                    store, query, scopes, min_similarity=threshold, limit=limit,
                )
                expected = monolithic_rank(corpus, query, scopes, threshold, limit)
                assert [anchor_id for anchor_id, _score in actual] == [
                    anchor_id for anchor_id, _score in expected
                ]
                if threshold in boundary_thresholds:
                    assert actual == expected
                else:
                    np.testing.assert_allclose(
                        [score for _anchor_id, score in actual],
                        [score for _anchor_id, score in expected],
                        rtol=0.0, atol=qa._SCORE_BOUNDARY_EPSILON,
                    )
    assert qa._rank_anchors(store, [0.0] * width, None, min_similarity=-1.0, limit=100) == []


@pytest.mark.parametrize("batch", [2, 3, 4, 8, 16, 64])
def test_batch_extend_matches_independent_monolithic_reference(batch):
    base_layout = [(str(index), "global") for index in range(2048)]
    vectors = {anchor_id: np.asarray([1.0, 0.0], dtype="<f4") for anchor_id, _scope in base_layout}
    corpus = prepared(
        [(anchor_id, scope, vectors[anchor_id]) for anchor_id, scope in base_layout], 2,
    )
    base_matrix = corpus.matrix
    total = len(base_layout) + batch
    if batch == 2:
        positions = [0, 2]
    else:
        positions = [0, 2, *np.linspace(3, total - 2, batch - 3, dtype=int).tolist(), total - 1]
    additions = []
    for index, position in enumerate(positions):
        anchor_id = ("X", "Y")[index] if batch == 2 else f"x{index:02d}"
        scope = "global" if batch == 2 or index % 2 == 0 else "project:alpha"
        vector = (
            np.asarray(([0.0, 1.0] if index == 0 else [-1.0, 0.0]), dtype="<f4")
            if batch == 2 else np.asarray([float(index + 1), 1.0], dtype="<f4")
        )
        vectors[anchor_id] = vector
        additions.append((position, (anchor_id, scope, vector)))
    layout = list(base_layout)
    for position, (anchor_id, scope, _vector) in additions:
        layout.insert(position, (anchor_id, scope))
    extended = corpus.extend(
        prepared([(anchor_id, scope, vector) for _position, (anchor_id, scope, vector)
                  in reversed(additions)], 2),
        layout,
    )
    reference = prepared(
        [(anchor_id, scope, vectors[anchor_id]) for anchor_id, scope in layout], 2,
    )
    assert extended.matrix is base_matrix
    assert_layout(extended, layout)
    np.testing.assert_array_equal(extended._dense_selection(slice(None))[0], reference.matrix)
    np.testing.assert_array_equal(extended._dense_selection(slice(None))[1], reference.safe_norms)

    anchors = {
        anchor_id: SimpleNamespace(
            id=anchor_id, scope=scope, query=anchor_id, decayed=False, encoder_id=None,
        )
        for anchor_id, scope in layout
    }

    class Store:
        def __init__(self, selected):
            self.selected = selected

        def query_anchor_corpus(self, *_args, **_kwargs):
            return self.selected

        def get_query_anchor(self, anchor_id):
            return anchors[anchor_id]

    for scopes in (["global"], ["project:alpha", "global"], None):
        for limit in (1, 5, 100):
            assert qa._rank_anchors(
                Store(extended), [0.0, 1.0], scopes, min_similarity=-1.0, limit=limit,
            ) == qa._rank_anchors(
                Store(reference), [0.0, 1.0], scopes, min_similarity=-1.0, limit=limit,
            )
            assert qa.match_anchors(
                Store(extended), [0.0, 1.0], scopes, min_similarity=-1.0, limit=limit,
            ) == qa.match_anchors(
                Store(reference), [0.0, 1.0], scopes, min_similarity=-1.0, limit=limit,
            )


def test_pure_python_incremental_api_fallback(monkeypatch):
    width = 3
    rows = [
        ("a", "global", [1.0, 0.0, 0.0]),
        ("b", "project:alpha", [0.0, 0.0, 0.0]),
        ("c", "global", [0.5, math.sqrt(0.75), 0.0]),
    ]
    corpus = prepared(rows, width)
    monkeypatch.setattr(qa, "_np", None)
    corpus = corpus.extend(
        prepared([("d", "project:alpha", [1.0, 0.0, 0.0])], width),
        [("a", "global"), ("d", "project:alpha"), ("b", "project:alpha"), ("c", "global")],
    )
    corpus = corpus.remove_ids({"b"})
    expected = sorted(
        (
            (anchor_id, cosine_similarity([1.0, 0.0, 0.0], dict((r[0], r[2]) for r in rows)[anchor_id]))
            for anchor_id in ("a", "c")
        ),
        key=lambda item: (-item[1], item[0]),
    )
    store = SimpleNamespace(query_anchor_corpus=lambda *_, **__: corpus)
    assert qa._rank_anchors(
        store, [1.0, 0.0, 0.0], ["global"], min_similarity=-1.0, limit=5,
    ) == expected


def test_partial_layout_extend_reuses_base_matrix_and_matches_after_deferred_expansion():
    rng = np.random.default_rng(8801)
    width = 16
    tie = np.ones(width, dtype="<f4")
    # Interleaved layout: 1100 global (warmed), 12 project:small (pending), 120 project:large (pending).
    full_layout = []
    vectors = {}
    for index in range(1100):
        aid = f"g{index:04d}"
        full_layout.append((aid, "global"))
        vectors[aid] = tie.copy() if index < 3 else rng.uniform(-1.0, 1.0, width).astype("<f4")
        if index < 12:
            sid = f"s{index:04d}"
            full_layout.append((sid, "project:small"))
            vectors[sid] = rng.uniform(-1.0, 1.0, width).astype("<f4")
        if index < 120:
            lid = f"l{index:04d}"
            full_layout.append((lid, "project:large"))
            vectors[lid] = rng.uniform(-1.0, 1.0, width).astype("<f4")

    warm_layout = [item for item in full_layout if item[1] == "global"]
    corpus = prepared([(aid, sc, vectors[aid]) for aid, sc in warm_layout], width)
    base = corpus.matrix

    # Insert 3 warmed global rows (front, middle, back) into full_layout while other scopes stay pending.
    additions = [
        (0, "g_first", "global", tie.copy()),
        (len(full_layout) // 2, "g_mid", "global", rng.uniform(-1.0, 1.0, width).astype("<f4")),
        (len(full_layout) + 2, "g_last", "global", np.zeros(width, dtype="<f4")),
    ]
    for pos, aid, sc, vec in additions:
        full_layout.insert(pos, (aid, sc))
        vectors[aid] = vec

    corpus = corpus.extend(
        prepared([(aid, sc, vec) for _pos, aid, sc, vec in additions], width),
        full_layout,
    )
    assert corpus.matrix is base
    expected_warm = [item for item in full_layout if item[1] == "global"]
    assert_layout(corpus, expected_warm)

    # Expand small pending scope (<= 64 rows): still reuses base matrix.
    small_rows = [(aid, sc, vectors[aid]) for aid, sc in full_layout if sc == "project:small"]
    corpus = corpus.extend(prepared(small_rows, width), full_layout)
    assert corpus.matrix is base
    assert_layout(corpus, [item for item in full_layout if item[1] != "project:large"])

    # Expand large pending scope (> 64 rows): compacts into full scan order.
    large_rows = [(aid, sc, vectors[aid]) for aid, sc in full_layout if sc == "project:large"]
    corpus = corpus.extend(prepared(large_rows, width), full_layout)
    assert_layout(corpus, full_layout)

    reference = prepared([(aid, sc, vectors[aid]) for aid, sc in full_layout], width)
    np.testing.assert_array_equal(corpus._dense_selection(slice(None))[0], reference.matrix)
    store = SimpleNamespace(query_anchor_corpus=lambda *_, **__: corpus)
    ref_store = SimpleNamespace(query_anchor_corpus=lambda *_, **__: reference)
    query = tie.tolist()
    for scopes in (["global"], ["project:small", "global"], None):
        assert qa._rank_anchors(store, query, scopes, min_similarity=-1.0, limit=20) == (
            qa._rank_anchors(ref_store, query, scopes, min_similarity=-1.0, limit=20)
        )
