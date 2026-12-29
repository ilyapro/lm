"""Unit tests for compact shared tokenizer, direct Bert encoder, compact caches, and followup streaming."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
from types import SimpleNamespace

import pytest

from living_memory import chunking, embeddings, query_anchors, retrieval, storage
from living_memory.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    LocalEmbeddingModel,
    _CompactUnigramTokenizer,
    _DirectSafetensorsBertEncoder,
    _load_shared_tokenizer,
    _resolve_local_model_source,
    _try_load_direct_bert_encoder,
)
from living_memory.retrieval import _AnchorLayout, _BlockAccumulator
from living_memory.scope import resolve_scope
from living_memory.storage import MemoryStore, RecallWork, _ActiveNodeMeta


def _local_model_dir() -> Path | None:
    src = _resolve_local_model_source(DEFAULT_EMBEDDING_MODEL)
    if src is None:
        return None
    path = Path(src)
    return path if path.is_dir() and (path / "tokenizer.json").is_file() else None


def test_compact_unigram_tokenizer_matches_hf_tokenizers_ids_and_spans() -> None:
    model_dir = _local_model_dir()
    if model_dir is None:
        pytest.skip("local MiniLM snapshot not installed")
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError:
        pytest.skip("tokenizers package not installed")

    tok_file = model_dir / "tokenizer.json"
    compact = _load_shared_tokenizer(tok_file)
    assert isinstance(compact, _CompactUnigramTokenizer)

    ref = HFTokenizer.from_file(str(tok_file))
    ref.no_truncation()
    ref.no_padding()

    samples = [
        "",
        "   ",
        "\t\n  ",
        "AE LM architecture simplification bottlenecks overengineering dead code",
        "WoW Forever как передать сообщение куратору gameplay-supervisor через operator_inject.md",
        "  ﬁle  e\u0301 <mask>  test <s>foo</s> ",
        "foo<mask>bar",
        "foo  <mask>  bar",
        "<unk><pad><s></s>",
        "ＡＢＣ１２３ 🚀👨‍👩‍👧‍👦 café naïve résumé ёлка Ёлка",
        "hello\u00a0world\u200bzero\ufeffbom ellipsis…and…more",
        ("long repeating token stream привет мир " * 30).strip(),
    ]

    ref_model_tok = chunking.ModelTokenizer(ref, DEFAULT_EMBEDDING_MODEL)
    cmp_model_tok = chunking.ModelTokenizer(compact, DEFAULT_EMBEDDING_MODEL)

    for text in samples:
        r_enc = ref.encode(text, add_special_tokens=False)
        c_enc = compact.encode(text, add_special_tokens=False)
        assert c_enc.ids == r_enc.ids, f"id mismatch on {text!r}"
        assert cmp_model_tok.token_spans(text) == ref_model_tok.token_spans(text), (
            f"span mismatch on {text!r}"
        )


@pytest.fixture
def compact_tokenizer() -> _CompactUnigramTokenizer:
    model_dir = _local_model_dir()
    if model_dir is None:
        pytest.skip("local MiniLM snapshot not installed")
    tokenizer = _load_shared_tokenizer(model_dir / "tokenizer.json")
    assert isinstance(tokenizer, _CompactUnigramTokenizer)
    return tokenizer


def test_encoder_batch_matches_full_token_prefixes(compact_tokenizer) -> None:
    tok = compact_tokenizer
    texts = [
        "", " \t", "<pad>", "ﬁle  e\u0301 <mask>Ёлка<s>🚀</s>",
        "<s><unk><pad><mask>", "漢字\u00a0Ｆｏｏ " * 100, "unbroken" * 100,
    ]
    full = [tok.encode(text).ids for text in texts]
    assert tok.encode_for_encoder([]) == ([], [])
    for length in (-1, 0, 1, 2, 3, 4, 9, 128, None):
        budget = max(0, (tok.max_length if length is None else length) - 2)
        rows = [[tok.bos_id, *ids[:budget], tok.eos_id] for ids in full]
        width = max(map(len, rows))
        ids, masks = tok.encode_for_encoder(texts, max_length=length)
        assert ids == [row + [tok.pad_id] * (width - len(row)) for row in rows]
        assert masks == [[1] * len(row) + [0] * (width - len(row)) for row in rows]


def test_encoder_segments_only_needed_words_per_batch(compact_tokenizer, monkeypatch) -> None:
    tok = compact_tokenizer
    word = "encyclopaedia"
    size = len(tok.encode(word).ids)
    assert size > 1
    calls = []
    viterbi = type(tok)._viterbi

    def segment(self, piece):
        calls.append(piece)
        return viterbi(self, piece)

    monkeypatch.setattr(type(tok), "_viterbi", segment)
    texts = [word + " tail <mask> end", "ｅncyclopaedia suffix"]
    for _ in range(2):
        tok.encode_for_encoder(texts, max_length=2 + size)
        assert calls == ["▁" + word]
        calls.clear()
    tok.encode_for_encoder(["<mask> extra"], max_length=3)
    tok.encode_for_encoder(["extra"], max_length=2)
    assert not calls
    tok.encode_for_encoder(texts, max_length=3)
    assert calls == ["▁" + word]


def test_encoder_validates_segments_after_budget(compact_tokenizer, monkeypatch) -> None:
    for normalizer in (compact_tokenizer._precompiled, None):
        monkeypatch.setattr(compact_tokenizer, "_precompiled", normalizer)
        with pytest.raises(UnicodeEncodeError):
            compact_tokenizer.encode_for_encoder(["<mask> \udfff"], max_length=3)


def test_direct_bert_encoder_shares_compact_tokenizer_without_importing_transformers() -> None:
    model_dir = _local_model_dir()
    if model_dir is None:
        pytest.skip("local MiniLM snapshot not installed")

    env = dict(os.environ)
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "offline"
    env.pop("LIVING_MEMORY_CHUNK_TOKENIZER", None)

    code = (
        "import sys\n"
        "from living_memory import chunking\n"
        "from living_memory.embeddings import (\n"
        "    LocalEmbeddingModel, _CompactUnigramTokenizer, _DirectSafetensorsBertEncoder,\n"
        ")\n"
        "model = LocalEmbeddingModel()\n"
        "v1 = model.embed('hello привет architecture')\n"
        "v_batch = model.embed_batch(['hello привет architecture', 'short'])\n"
        "assert isinstance(model._model, _DirectSafetensorsBertEncoder)\n"
        "assert len(v1) == 384\n"
        "assert len(v_batch) == 2 and len(v_batch[0]) == 384\n"
        "assert 'transformers' not in sys.modules\n"
        "assert 'sentence_transformers' not in sys.modules\n"
        "tok = chunking.get_tokenizer(backend='model')\n"
        "assert isinstance(tok, chunking.ModelTokenizer)\n"
        "assert isinstance(tok._tokenizer, _CompactUnigramTokenizer)\n"
        "assert tok._tokenizer is model._model._tokenizer\n"
        "spans = tok.token_spans('hello привет architecture')\n"
        "assert len(spans) > 0\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_direct_bert_encoder_supports_st_v5_module_and_pooling_schema(tmp_path: Path) -> None:
    model_dir = _local_model_dir()
    if model_dir is None:
        pytest.skip("local MiniLM snapshot not installed")

    # Symlink weights/tokenizer/config from local snapshot, but write ST v5 modules & pooling schema.
    v5_dir = tmp_path / "minilm-v5"
    v5_dir.mkdir()
    (v5_dir / "1_Pooling").mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (v5_dir / name).symlink_to((model_dir / name).resolve())
    (v5_dir / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
    ]), encoding="utf-8")
    (v5_dir / "1_Pooling" / "config.json").write_text(json.dumps({
        "embedding_dimension": 384,
        "pooling_mode": "mean",
        "include_prompt": True,
    }), encoding="utf-8")
    (v5_dir / "sentence_bert_config.json").write_text(json.dumps({
        "transformer_task": "feature-extraction",
    }), encoding="utf-8")

    enc = _try_load_direct_bert_encoder(str(v5_dir))
    assert isinstance(enc, _DirectSafetensorsBertEncoder)
    assert enc.get_embedding_dimension() == 384
    vec = enc.encode("hello v5 pooling schema")
    assert len(vec) == 384


def test_direct_bert_encoder_defers_to_monkeypatched_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=object),
    )
    assert _try_load_direct_bert_encoder(str(tmp_path)) is None


def test_anchor_layout_compact_sequence_and_id_sharing() -> None:
    pairs = [
        ("a1", "project:alpha"),
        ("a2", "project:alpha"),
        ("a3", "project:beta"),
        ("a4", "project:alpha"),
    ]
    layout = _AnchorLayout.from_pairs(pairs)
    assert len(layout) == 4
    assert list(layout) == pairs
    assert layout[0] == ("a1", "project:alpha")
    assert layout[1:3] == pairs[1:3]
    assert layout.scope_at(2) == "project:beta"
    assert layout.unique_scopes() == {"project:alpha", "project:beta"}
    assert layout.index(("a3", "project:beta")) == 2
    with pytest.raises(ValueError):
        layout.index(("a3", "project:alpha"))

    # Full-corpus extend shares layout.ids directly (no duplicate tuple of ids).
    blob = (b"\x00\x00\x80\x3f") * 4
    prepared = query_anchors._prepare_anchor_vectors(
        [(aid, sc, 4, blob) for aid, sc in pairs], 4, index_scopes=True,
    )
    empty = query_anchors._PreparedAnchorVectors((), (), (), ())
    merged = empty.extend(prepared, layout)
    assert merged.ids is layout.ids


def test_slabbed_vector_builders_exact_size_and_values(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(_BlockAccumulator, "_SLAB_BYTES", 32)
    acc = _BlockAccumulator()
    expected = []
    for i in range(10):
        vec = np.asarray([float(i + 1), 0.5, -0.25, 2.0], dtype="<f4")
        expected.append(vec)
        acc.add(f"n{i // 2}", vec.tobytes(), f"c{i}", f"v{i // 2}")
    block = acc.freeze(4)
    assert block.row_count == 10
    assert block.rows.base is None  # exact-sized owning ndarray, zero bytearray slack
    assert np.array_equal(block.rows, np.vstack(expected))

    # Same check for _prepare_anchor_vectors
    rows = [(f"a{i}", "global", 4, expected[i].tobytes()) for i in range(10)]
    prep = query_anchors._prepare_anchor_vectors(rows, 4, index_scopes=True)
    assert prep.matrix.base is None
    assert np.array_equal(prep.matrix, np.vstack(expected))


def test_active_node_meta_compact_predicates_and_scope_interning() -> None:
    by_rowid = {
        1: ("n1", "project:a", 0.8, 0.5),
        2: ("n2", "global", 0.7, 0.2),
        3: ("n3", "project:b", 0.6, 0.1),
    }
    meta = _ActiveNodeMeta(
        by_rowid=by_rowid,
        rowid_by_id={"n1": 1, "n2": 2, "n3": 3},
        scope_by_id={"n1": "project:a", "n2": "global", "n3": "project:b"},
        scope_counts={"project:a": 1, "global": 1, "project:b": 1},
    )
    assert meta.has_scope("project:a")
    assert not meta.has_scope("project:missing")

    pred_all = meta.rowid_predicate(None)
    assert pred_all(1) and pred_all(2) and pred_all(3) and not pred_all(99)
    pred_one = meta.rowid_predicate(("project:a",))
    assert pred_one(1) and not pred_one(2) and not pred_one(3)
    pred_two = meta.rowid_predicate(("project:a", "global"))
    assert pred_two(1) and pred_two(2) and not pred_two(3)
    pred_empty = meta.rowid_predicate(())
    assert not pred_empty(1)

    plan_broad = resolve_scope()
    plan_a = resolve_scope(scope="project:a")
    allowed_broad = meta.allowed_ids(plan_broad)
    assert "n1" in allowed_broad and "n3" in allowed_broad and "missing" not in allowed_broad
    allowed_a = meta.allowed_ids(plan_a)
    assert "n1" in allowed_a and "n2" in allowed_a and "n3" not in allowed_a


def test_recall_work_followups_streams_without_materializing_all_delivery_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    with MemoryStore(tmp_path / "followups_mem.sqlite3") as store:
        work = RecallWork.resolve("project:mem", task="stream-test")
        body = "z" * 1495
        results = [{"node_id": f"node-{i:02d}", "delivery": {"content": body}} for i in range(10)]
        for k in range(200):
            store.record_recall_event(
                query=f"query-{k}",
                scope="project:mem",
                ambient_context={"task": "stream-test"},
                results=results,
            )

        tracemalloc.start()
        try:
            evidence = store.recall_work_followups(
                work, since="2000-01-01T00:00:00Z", medoid_ids=[],
            )
            _cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert evidence is not None
        assert len(evidence) == 200
        assert evidence[0]["node_ids"] == [f"node-{i:02d}" for i in range(10)]
        # Full materialization of 200 x 10 x 1495B bodies peaked at ~3.63 MB;
        # streaming keeps peak well under 1 MiB.
        assert peak < 1024 * 1024, f"expected peak < 1 MiB, got {peak}"
