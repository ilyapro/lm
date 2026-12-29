from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from living_memory.chunking import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    ENCODER_SPECIAL_TOKENS,
    MODEL_MAX_SEQ_LENGTH,
    TOKENIZER_ENV_VAR,
    HeuristicTokenizer,
    ModelTokenizer,
    TextChunk,
    TokenSpan,
    Tokenizer,
    chunk_text,
    count_tokens,
    get_tokenizer,
    reset_tokenizer_cache,
)
from living_memory.source_text import passage_spans


CATALOG_NOTE = """Для учебной выставки мастерская собирает каталог образцов ткани. У каждого лоскута есть карточка с номером, рисунком и названием красителя. Перед открытием смотритель раскладывает карточки по ящикам, сверяет номера с планом зала и отмечает пустые места в таблице shelf_map. Если на столе лежат два куска одного цвета, у них всё равно будут разные номера: один мог выгореть у окна, а другой всё время хранился в конверте.

В начале занятия ведущая достаёт карточку LX-42017 из секции B4 и просит найти парный образец по описанию плетения. На обороте оставлено место для наброска. Линию утка проводят синим карандашом, линию основы рисуют зелёным, а под рисунком записывают число пересечений на участке длиной 12 мм. Цвет карандаша относится только к схеме: сам лоскут можно описывать любыми словами, которые помогут следующей группе узнать его при другом освещении.

The catalog stores the drawer label in drawer_code and the visible pattern in weave_name. A visitor can search for a sample by either field. The printed guide uses short names because the labels must fit beside the fabric without covering the edges. For a card with two sketches, keep the first sketch on the front and place the second inside the folded sleeve.

В коробку для следующего занятия кладут пять вещей:
- Лупу с ручкой и шкалой, на которой хорошо видны деления от 1 до 8.
- Полоску серого картона для сравнения светлого края ткани с тёмной серединой.
- Прозрачную сетку grid_6x6, чтобы считать узелки, не оставляя следов на поверхности.
- Пустой конверт с полем sample_id для маленького фрагмента нити из учебного набора.
- Журнал, куда группа вписывает время осмотра и положение настольной лампы.

Когда карточку передают соседнему столу, учащиеся сначала читают только заголовок и пытаются отыскать материал на ощупь. Затем можно заглянуть под клапан и проверить рисунок. Если образец оказался другим, наблюдатель записывает, какой признак ввёл его в заблуждение. Для следующей попытки берут лоскут из того же ящика: так прежняя заметка пригодится даже в том случае, если два материала назывались одинаково, но заметно различались плотностью.

На экране каталог показывает не только общий план, но и отдельные детали. Поле zoom_level управляет масштабом, кнопка reset_view возвращает изображение к размеру карточки. Для показа на большом экране ведущая выбирает режим «пара» и закрепляет слева красную ткань из верхнего ряда. Справа открывается свободное место для второго снимка. Если перенести туда снимок из нижнего ряда, подписи должны остаться под своими образцами, даже когда группа поворачивает экран.

Each drawer has room for 24 sleeves arranged in two rows. Put a paper divider between the rows before closing the drawer. Write the range of sample numbers on the tab in pencil so it can be updated when the class adds another swatch. Keep the tab above the sleeves and fold it inward when the drawer goes back into the cabinet.

Последняя группа дня проверяет опись по порядку ящиков, а не по цветам. На месте каждого выданного образца должна лежать закладка с номером карточки. Закладку убирают только после того, как ткань вернулась в конверт, рисунок вложен под клапан и строка return_slot содержит номер полки. В конце смотритель делает чистую копию плана на завтра и оставляет рядом запасные карточки без номеров, чтобы новые образцы можно было внести до открытия выставки.
"""


@pytest.fixture()
def heuristic() -> HeuristicTokenizer:
    return HeuristicTokenizer()


@pytest.fixture(scope="module")
def model_tokenizer() -> Tokenizer:
    """The encoder's own tokenizer, skipping when it is not cached locally."""

    tokenizer = get_tokenizer(backend="model")
    if not isinstance(tokenizer, ModelTokenizer):
        pytest.skip("model tokenizer is not available locally")
    return tokenizer


def _assert_sane(
    chunks: list[TextChunk],
    text: str,
    window: int,
    tokenizer: Tokenizer | None = None,
) -> None:
    """Assert every invariant a chunk list must satisfy for any input."""

    total = len((tokenizer or HeuristicTokenizer()).token_spans(text))
    assert chunks, "a text with tokens must produce at least one chunk"
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].token_start == 0
    assert chunks[0].char_start == 0
    assert chunks[-1].token_end == total
    assert chunks[-1].char_end == len(text)

    covered: set[int] = set()
    characters: set[int] = set()
    for previous, chunk in zip([None, *chunks[:-1]], chunks, strict=True):
        assert chunk.text, "chunks must be non-empty"
        assert chunk.text == text[chunk.char_start : chunk.char_end]
        assert 0 < chunk.token_count <= window
        assert chunk.token_start < chunk.token_end
        if previous is not None:
            assert previous.token_start < chunk.token_start
            assert previous.token_end < chunk.token_end
            assert previous.char_start < chunk.char_start
            assert previous.char_end < chunk.char_end
            assert chunk.token_start <= previous.token_end, "coverage must not gap"
        covered.update(range(chunk.token_start, chunk.token_end))
        characters.update(range(chunk.char_start, chunk.char_end))
    assert covered == set(range(total)), "chunks must cover the whole token stream"
    assert all(char.isspace() or index in characters for index, char in enumerate(text))


def test_short_text_is_one_chunk_carrying_the_whole_input(
    heuristic: HeuristicTokenizer,
) -> None:
    text = "Короткая заметка про recall и его каналы.\n\n"

    chunks = chunk_text(text, tokenizer=heuristic)

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].token_start == 0
    assert chunks[0].token_end == count_tokens(text, tokenizer=heuristic)
    assert (chunks[0].char_start, chunks[0].char_end) == (0, len(text))


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t\n"])
def test_text_without_tokens_yields_no_chunks(
    text: str, heuristic: HeuristicTokenizer
) -> None:
    assert chunk_text(text, tokenizer=heuristic) == []


def test_blank_source_needs_no_tokenizer(monkeypatch):
    monkeypatch.setattr("living_memory.chunking.get_tokenizer", lambda: pytest.fail("tokenizer requested"))
    assert chunk_text("\xa0\u2003\u3000\x1c") == []


def test_cut_prefers_a_paragraph_break(heuristic: HeuristicTokenizer) -> None:
    first = "Alpha paragraph keeps talking about retrieval channels and weights here."
    second = "Beta paragraph starts a different topic about storage layout entirely."
    text = f"{first}\n\n{second}"
    boundary = count_tokens(first, tokenizer=heuristic)

    chunks = chunk_text(
        text, max_tokens=24, overlap_tokens=6, special_tokens=0, tokenizer=heuristic
    )

    assert len(chunks) > 1
    assert chunks[0].token_end == boundary
    assert chunks[0].text == first
    assert "Beta" not in chunks[0].text
    _assert_sane(chunks, text, window=24)


def test_cut_falls_back_to_a_sentence_break(heuristic: HeuristicTokenizer) -> None:
    sentences = [
        "Vector scores come from one embedding per node today.",
        "Chunking replaces that with several windows per node.",
        "Max pooling then folds chunk scores back into a node score.",
        "Weights were calibrated for the older distribution of scores.",
    ]
    text = " ".join(sentences)

    chunks = chunk_text(
        text, max_tokens=28, overlap_tokens=6, special_tokens=0, tokenizer=heuristic
    )

    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert chunk.text.endswith("."), chunk.text
    _assert_sane(chunks, text, window=28)


def test_russian_sentence_punctuation_is_respected(
    heuristic: HeuristicTokenizer,
) -> None:
    sentences = [
        "Первое предложение описывает векторный канал recall и его лимит.",
        "Второе предложение объясняет, почему хвост узла не виден модели!",
        "Третье предложение спрашивает, что делать с перекалибровкой весов?",
        "Четвёртое предложение задаёт срок выдачи карточек до 17:30.",
    ]
    text = " ".join(sentences)

    chunks = chunk_text(
        text, max_tokens=40, overlap_tokens=10, special_tokens=0, tokenizer=heuristic
    )

    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert chunk.text[-1] in ".!?", chunk.text
    assert "хвост" in " ".join(chunk.text for chunk in chunks)
    _assert_sane(chunks, text, window=40)


def test_oversized_single_sentence_is_hard_cut(heuristic: HeuristicTokenizer) -> None:
    text = " ".join(f"word{index}" for index in range(200)) + "."

    chunks = chunk_text(
        text, max_tokens=32, overlap_tokens=8, special_tokens=0, tokenizer=heuristic
    )

    assert len(chunks) > 4
    # No paragraph or sentence boundary exists inside, so the cuts are hard ones
    # that still fill the window rather than collapsing to tiny chunks.
    for chunk in chunks[:-1]:
        assert chunk.token_count >= 16
    _assert_sane(chunks, text, window=32)


def test_overlap_is_exact_when_no_boundary_exists(
    heuristic: HeuristicTokenizer,
) -> None:
    # One unbroken run of Cyrillic characters: no paragraph, sentence, or word
    # boundary anywhere, so every cut is a hard cut at the window edge.
    text = "щ" * 900

    chunks = chunk_text(
        text, max_tokens=32, overlap_tokens=8, special_tokens=0, tokenizer=heuristic
    )

    assert len(chunks) > 4
    overlaps = {
        chunks[index].token_end - chunks[index + 1].token_start
        for index in range(len(chunks) - 1)
    }
    assert overlaps == {8}
    assert {chunk.token_count for chunk in chunks[:-1]} == {32}
    _assert_sane(chunks, text, window=32)


@pytest.mark.parametrize("overlap_tokens", [0, 1, 8, 32])
def test_overlap_stays_within_the_requested_size(
    overlap_tokens: int, heuristic: HeuristicTokenizer
) -> None:
    chunks = chunk_text(
        CATALOG_NOTE,
        overlap_tokens=overlap_tokens,
        tokenizer=heuristic,
    )

    assert len(chunks) > 1
    paragraphs = passage_spans(CATALOG_NOTE)

    def paragraph_at(offset: int) -> int:
        return next(paragraph for start, end, paragraph in paragraphs if start <= offset < end)

    for index in range(len(chunks) - 1):
        overlap = chunks[index].token_end - chunks[index + 1].token_start
        assert 0 <= overlap <= overlap_tokens
        same_paragraph = paragraph_at(chunks[index].char_end - 1) == paragraph_at(chunks[index + 1].char_start)
        if not same_paragraph:
            assert overlap == 0
        elif overlap_tokens:
            # Snapping to a boundary may shrink the overlap, but never below half
            # of what was asked for.
            assert overlap >= max(1, overlap_tokens // 2)
    _assert_sane(
        chunks, CATALOG_NOTE, window=DEFAULT_MAX_TOKENS - ENCODER_SPECIAL_TOKENS
    )


@pytest.mark.parametrize("separator", ["\n\n", "\n \t\n", "\r\n\r\n", "\n\u2003\n"])
def test_short_paragraphs_remain_separate(separator, heuristic):
    first = "Build artifacts are disposable. Keep the release package elsewhere."
    second = "The registry certificate expired. Renew it before retrying."
    text = first + separator + second
    chunks = chunk_text(text, tokenizer=heuristic)

    assert count_tokens(text, tokenizer=heuristic) < 126
    assert [chunk.text for chunk in chunks] == [first, second]
    _assert_sane(chunks, text, window=126, tokenizer=heuristic)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_paragraph_boundaries_override_fill_tail_and_overlap(position, heuristic):
    short = "Do not restart the dashboard without explicit permission."
    long = " ".join(f"maintenance{index}" for index in range(70)) + "."
    paragraphs = [long, long]
    paragraphs.insert(position, short)
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, max_tokens=34, overlap_tokens=8, tokenizer=heuristic)

    assert [chunk.text for chunk in chunks if "dashboard" in chunk.text] == [short]
    source_paragraphs = passage_spans(text)
    for chunk in chunks:
        touched = {paragraph for start, end, paragraph in source_paragraphs
                   if start < chunk.char_end and chunk.char_start < end}
        assert len(touched) == 1
    _assert_sane(chunks, text, window=32, tokenizer=heuristic)


@pytest.mark.parametrize("continuation", ["\nDo not restart it.", " Do not restart it."])
def test_fitting_paragraph_keeps_sentences_and_negation_together(continuation, heuristic):
    text = "The deployment worker may restart automatically." + continuation
    assert [chunk.text for chunk in chunk_text(text, tokenizer=heuristic)] == [text]


def test_long_paragraph_uses_shared_passages_instead_of_soft_line_cuts(heuristic):
    lead = "The worker can restart after maintenance"
    text = lead + "\nonly if " + " ".join(f"condition{index}" for index in range(60))
    assert len(passage_spans(text)) == 1
    chunks = chunk_text(text, max_tokens=34, overlap_tokens=8, tokenizer=heuristic)
    assert chunks[0].text.startswith(lead + "\nonly if ")
    _assert_sane(chunks, text, window=32, tokenizer=heuristic)


@pytest.mark.parametrize(
    "text",
    [
        "Single short sentence.",
        "Одно короткое предложение без переносов",
        CATALOG_NOTE,
        CATALOG_NOTE.replace("\n\n", "\n"),
        "\n".join(f"- пункт {index} списка про retrieval" for index in range(60)),
        "щ" * 500,
        "  leading and trailing whitespace \n\n\n",
        "Mixed текст with английскими словами и punctuation!!! Ещё раз?.. Да.",
    ],
)
def test_chunks_cover_the_whole_token_stream(
    text: str, heuristic: HeuristicTokenizer
) -> None:
    chunks = chunk_text(
        text, max_tokens=34, overlap_tokens=8, special_tokens=2, tokenizer=heuristic
    )

    _assert_sane(chunks, text, window=32)


def test_chunking_is_deterministic(heuristic: HeuristicTokenizer) -> None:
    runs = [
        chunk_text(CATALOG_NOTE, tokenizer=HeuristicTokenizer()) for _ in range(3)
    ]

    assert runs[0] == runs[1] == runs[2]
    assert runs[0] == chunk_text(CATALOG_NOTE, tokenizer=heuristic)
    assert len({tuple(chunk.text for chunk in run) for run in runs}) == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": -5}, "max_tokens"),
        ({"max_tokens": 2, "special_tokens": 2}, "content window"),
        ({"special_tokens": -1}, "special_tokens"),
        ({"overlap_tokens": -1}, "overlap_tokens"),
        # overlap at or above the content window is the zero-advance hazard.
        ({"max_tokens": 32, "overlap_tokens": 30, "special_tokens": 2}, "advance"),
        ({"max_tokens": 32, "overlap_tokens": 99, "special_tokens": 0}, "advance"),
        ({"max_tokens": 128, "overlap_tokens": 126}, "advance"),
    ],
)
def test_invalid_arguments_are_rejected(
    kwargs: dict[str, int], message: str, heuristic: HeuristicTokenizer
) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_text(CATALOG_NOTE, tokenizer=heuristic, **kwargs)


def test_long_catalog_note_yields_a_plausible_chunk_count() -> None:
    assert len(CATALOG_NOTE) >= 3000

    chunks = chunk_text(CATALOG_NOTE)

    window = DEFAULT_MAX_TOKENS - ENCODER_SPECIAL_TOKENS
    total = count_tokens(CATALOG_NOTE)
    ideal = math.ceil((total - DEFAULT_OVERLAP_TOKENS) / (window - DEFAULT_OVERLAP_TOKENS))
    assert total > window, "the fixture must not fit in a single window"
    assert 3 <= math.ceil(total / window) <= len(chunks) <= 2 * ideal
    for chunk in chunks:
        assert chunk.token_count <= window


def test_module_imports_and_chunks_without_torch() -> None:
    """The suite runs without torch, so the module must not need it."""

    script = (
        "import sys\n"
        "from living_memory.chunking import chunk_text, get_tokenizer\n"
        "chunks = chunk_text('Проверка ' * 400)\n"
        "assert len(chunks) > 1, chunks\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'sentence_transformers' not in sys.modules, 'ST was imported'\n"
        "print(get_tokenizer().name)\n"
    )
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "heuristic"


def test_hash_embedding_backend_resolves_to_the_heuristic_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(TOKENIZER_ENV_VAR, raising=False)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    reset_tokenizer_cache()

    assert get_tokenizer().name == "heuristic"

    monkeypatch.setenv(TOKENIZER_ENV_VAR, "heuristic")
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "auto")
    reset_tokenizer_cache()

    assert get_tokenizer().name == "heuristic"
    reset_tokenizer_cache()


def test_unavailable_model_tokenizer_falls_back_to_the_heuristic_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(TOKENIZER_ENV_VAR, "model")
    for name in ("HOME", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(tmp_path / "st"))
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(tmp_path / "transformers"))
    reset_tokenizer_cache()

    tokenizer = get_tokenizer("no-such-model-anywhere")

    assert tokenizer.name == "heuristic"
    assert chunk_text(CATALOG_NOTE, tokenizer=tokenizer)
    reset_tokenizer_cache()


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ([], []),
        ([(0, 0), (3, 2)], []),
        ([(0, 1), (1, 2)], [TokenSpan(0, 1), TokenSpan(1, 2)]),
        (
            [(0, 0), (0, 1), (0, 1), (0, 3), (4, 2), (5, 6), (6, 6)],
            [TokenSpan(0, 1), TokenSpan(1, 3), TokenSpan(5, 6)],
        ),
        (
            [("-2", "3"), (1.9, 5.9), ("7", "9")],
            [TokenSpan(0, 3), TokenSpan(3, 5), TokenSpan(7, 9)],
        ),
    ],
)
def test_model_tokenizer_normalizes_offsets(offsets, expected) -> None:
    backing = SimpleNamespace(
        encode=lambda *args, **kwargs: SimpleNamespace(offsets=list(offsets))
    )
    tokenizer = ModelTokenizer(backing, "test")

    assert tokenizer.token_spans("text") == expected
    assert tokenizer.token_spans("text") == expected


@pytest.mark.parametrize(
    ("offset", "invalid"),
    [(("bad", None), "bad"), ((0, "bad"), "bad"), ((None, 4), None), ((0, None), None)],
)
def test_model_tokenizer_preserves_offset_conversion_errors(offset, invalid) -> None:
    backing = SimpleNamespace(
        encode=lambda *args, **kwargs: SimpleNamespace(offsets=[(0, 1), offset])
    )
    tokenizer = ModelTokenizer(backing, "test")
    with pytest.raises((TypeError, ValueError)) as expected:
        int(invalid)

    with pytest.raises(type(expected.value)) as actual:
        tokenizer.token_spans("text")

    assert str(actual.value) == str(expected.value)


def test_model_tokenizer_owns_offsets_and_returned_spans(
    model_tokenizer: Tokenizer,
) -> None:
    text = "one два e\u0301 你好 🙂"
    encoding = model_tokenizer._tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    original = encoding.offsets
    state = encoding.__getstate__()
    assert type(offsets) is list
    assert offsets is not original
    offsets[0] = (-1, -1)
    del offsets[1:]
    assert encoding.offsets == original
    assert encoding.__getstate__() == state

    # Reuse one real Encoding to expose any mutation of its backing state.
    tokenizer = ModelTokenizer(
        SimpleNamespace(encode=lambda *args, **kwargs: encoding), "test"
    )
    first = tokenizer.token_spans(text)
    second = tokenizer.token_spans(text)
    assert first == second
    assert first is not second
    assert first
    first.clear()
    assert tokenizer.token_spans(text) == second
    assert encoding.offsets == original
    assert encoding.__getstate__() == state


def test_model_tokenizer_counts_past_the_configured_sequence_limit(
    model_tokenizer: Tokenizer,
) -> None:
    """The model's tokenizer.json ships truncation at 128; counting must ignore it.

    Left enabled, every long text reports exactly 128 tokens, the chunker sees it
    as fitting one window, and the tail stays invisible — the bug chunking exists
    to remove.
    """

    long_text = CATALOG_NOTE

    total = count_tokens(long_text, tokenizer=model_tokenizer)

    assert total > MODEL_MAX_SEQ_LENGTH * 3, total
    assert model_tokenizer.name.startswith("model:")


def test_model_counts_standalone_ids_even_with_dense_source_offsets():
    calls = []

    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        calls.append(text)
        offsets = [(i, i + 1) for i in range(len(text))]
        if text.startswith("b"):
            offsets.insert(0, (0, 0))
        return SimpleNamespace(ids=list(range(len(offsets))), offsets=offsets)

    tokenizer = ModelTokenizer(SimpleNamespace(encode=encode), "test")

    def split(text):
        return chunk_text(text, tokenizer=tokenizer, max_tokens=5, overlap_tokens=2)

    assert [w.text for w in split("abc")] == ["abc"]
    assert calls == ["abc"]
    assert [w.text for w in split("abcd")] == ["abc", "d"]
    assert "bcd" in calls
    assert count_tokens("bcd", tokenizer=tokenizer) == 4
    with pytest.raises(ValueError, match="source span"):
        chunk_text("b", tokenizer=tokenizer, max_tokens=3, overlap_tokens=0)


@pytest.mark.parametrize("text", [
    CATALOG_NOTE,
    "1. two 👨‍👦 🐼 😀 🛠️ ready " * 12 + "remember final condition",
    "中文字符计算长度" * 100,
    "0123456789abcdef" * 100,
    "ﷺ" * 100 + " end",
    "  " + "e\u0301 A\u030a\u0301 ㍍ ﬁ " * 90 + " last  ",
])
@pytest.mark.parametrize("overlap", [0, DEFAULT_OVERLAP_TOKENS])
def test_model_windows_reach_the_encoder_intact(model_tokenizer, text, overlap):
    model = model_tokenizer._tokenizer
    chunks = chunk_text(text, tokenizer=model_tokenizer, overlap_tokens=overlap)
    _assert_sane(chunks, text, window=126, tokenizer=model_tokenizer)
    assert len(chunks) > 1
    for left, right in zip(chunks, chunks[1:]):
        assert left.token_end - right.token_start <= overlap
    for chunk in chunks:
        full = model.encode(chunk.text, add_special_tokens=True)
        assert len(full.ids) <= MODEL_MAX_SEQ_LENGTH
        assert count_tokens(chunk.text, tokenizer=model_tokenizer) == len(full.ids) - ENCODER_SPECIAL_TOKENS
        if hasattr(model, "encode_for_encoder"):
            sent, _ = model.encode_for_encoder([chunk.text], max_length=MODEL_MAX_SEQ_LENGTH)
            assert sent == [full.ids]


def test_normalized_seams_preserve_words_and_paragraphs(model_tokenizer):
    words = "A\u030a\u0301 e\u0301 " * 140
    paragraphs = [words.rstrip(), "\u200bSecond", "<mask> third"]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, tokenizer=model_tokenizer, overlap_tokens=0)
    assert [w.text for w in chunks[-2:]] == paragraphs[1:]
    assert " ".join(w.text for w in chunks[:-2]) == paragraphs[0]
    model = model_tokenizer._tokenizer
    ids = [i for w in chunks for i in model.encode(w.text, add_special_tokens=False).ids]
    assert ids == model.encode(text, add_special_tokens=False).ids


def test_heuristic_tokenizer_approximates_the_model_tokenizer(
    model_tokenizer: Tokenizer, heuristic: HeuristicTokenizer
) -> None:
    """Check the approximation on mixed prose. Other inputs can exceed it."""

    real = count_tokens(CATALOG_NOTE, tokenizer=model_tokenizer)
    estimated = count_tokens(CATALOG_NOTE, tokenizer=heuristic)

    assert 0.9 <= estimated / real <= 1.35, (estimated, real)
