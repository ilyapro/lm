"""Deterministic, boundary-aware text chunking for embedding windows.

The recall encoder is ``paraphrase-multilingual-MiniLM-L12-v2`` configured with
``max_seq_length = 128``. Search windows cover the source within that budget,
using the paragraph and passage boundaries shared by derivation and delivery.
This module only splits text; it never embeds, stores, or retrieves anything.

The model tokenizer counts untruncated content IDs, reserving two sequence
slots for the encoder. Source spans locate cuts, but several IDs may share one
character and a slice can tokenize differently on its own. The heuristic
fallback only estimates the budget and cannot guarantee a fit in MiniLM.

Chunking is deterministic for a given (text, arguments, tokenizer). Switching
tokenizer backends changes token counts and therefore chunk boundaries, so a
pipeline must use the same backend when it backfills and when it queries.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
from typing import Protocol

# Package-internal reuse, on purpose: the chunker must agree with the encoder
# about where the model lives on disk and about what counts as "no real encoder
# is in play", so both facts come from embeddings.py instead of being restated.
from living_memory.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    _CompactUnigramTokenizer,
    _HASH_BACKENDS as _EMBEDDING_HASH_BACKENDS,
    _load_shared_tokenizer,
    _resolve_local_model_source,
)
from living_memory.source_text import passage_spans


MODEL_MAX_SEQ_LENGTH = 128
"""``max_seq_length`` the encoder is configured with (verified live)."""

ENCODER_SPECIAL_TOKENS = 2
"""Sequence slots the encoder spends on ``<s>``/``</s>`` around the content."""

DEFAULT_MAX_TOKENS = MODEL_MAX_SEQ_LENGTH
DEFAULT_OVERLAP_TOKENS = 32

TOKENIZER_ENV_VAR = "LIVING_MEMORY_CHUNK_TOKENIZER"

_LOG = logging.getLogger(__name__)
_WARNED: set[str] = set()

_HEURISTIC_BACKENDS = frozenset({"heuristic", "fallback", "hash", "none"}) | frozenset(
    _EMBEDDING_HASH_BACKENDS
)
_MODEL_BACKENDS = frozenset({"model", "real", "encoder", "sentence-transformers"})

# Within an oversized paragraph, prefer a passage boundary when it fills at
# least half a window. Paragraph boundaries themselves are unconditional.
_MIN_FILL_RATIO = 0.5

# How many tokens a hard cut may give up to land on a word start instead of in
# the middle of a word — roughly the length of one long word in subwords.
_HARD_CUT_WORD_SLACK = 6

_TOKENIZER_CACHE: dict[tuple[str, str], "Tokenizer"] = {}

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_OVERLAP_TOKENS",
    "ENCODER_SPECIAL_TOKENS",
    "HeuristicTokenizer",
    "MODEL_MAX_SEQ_LENGTH",
    "ModelTokenizer",
    "TOKENIZER_ENV_VAR",
    "TextChunk",
    "TokenSpan",
    "Tokenizer",
    "chunk_text",
    "count_tokens",
    "get_tokenizer",
    "is_blank",
    "reset_tokenizer_cache",
]


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """Half-open character range ``[start, end)`` covered by one token."""

    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TextChunk:
    """One embedding window cut out of a larger text.

    ``token_start`` and ``token_end`` index the non-overlapping spans returned
    by ``token_spans`` on the whole input. Their difference measures source
    coverage. Use ``count_tokens`` on ``text`` for the standalone length.
    ``text`` is exactly ``source[char_start:char_end]``.
    """

    text: str
    chunk_index: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int

    @property
    def token_count(self) -> int:
        """Number of source spans, independent of standalone encoding length."""

        return self.token_end - self.token_start


class Tokenizer(Protocol):
    """Minimal tokenizer contract the chunker needs: named, span-producing."""

    @property
    def name(self) -> str:
        """Stable identifier of the tokenization used, for provenance."""

    def token_spans(self, text: str) -> list[TokenSpan]:
        """Return non-empty, non-overlapping, ascending token spans."""


class HeuristicTokenizer:
    """Torch-free approximation of the model's SentencePiece tokenizer.

    Words are split into fixed-size character pieces and each punctuation
    character counts as one token. This estimate can be high or low,
    especially on unfamiliar scripts, symbols and unbroken runs.
    """

    #: Characters per token inside a run of ASCII letters, digits, underscores.
    latin_chars_per_token = 4
    #: Characters per token in every other script (Cyrillic averages ~3).
    other_chars_per_token = 3

    _UNIT_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

    @property
    def name(self) -> str:
        return "heuristic"

    def token_spans(self, text: str) -> list[TokenSpan]:
        spans: list[TokenSpan] = []
        for match in self._UNIT_RE.finditer(text):
            unit = match.group()
            start = match.start()
            if not (unit[0].isalnum() or unit[0] == "_"):
                spans.append(TokenSpan(start, match.end()))
                continue
            size = (
                self.latin_chars_per_token
                if _is_ascii_word(unit)
                else self.other_chars_per_token
            )
            for offset in range(0, len(unit), size):
                spans.append(
                    TokenSpan(start + offset, start + min(offset + size, len(unit)))
                )
        return spans


class ModelTokenizer:
    """The encoder's own tokenizer, wrapped to yield character spans."""

    __slots__ = ("_tokenizer", "_name")

    def __init__(self, tokenizer: object, model_name: str) -> None:
        self._tokenizer = tokenizer
        self._name = f"model:{model_name}"

    @property
    def name(self) -> str:
        return self._name

    def token_spans(self, text: str) -> list[TokenSpan]:
        return self._spans(self._encode(text).offsets)

    def _encode(self, text: str):
        return self._tokenizer.encode(text, add_special_tokens=False)  # type: ignore[attr-defined]

    def _window_tokens(
        self, text: str,
    ) -> tuple[list[TokenSpan], list[int], Callable[[str], int]]:
        if isinstance(self._tokenizer, _CompactUnigramTokenizer):
            encoding, count = self._tokenizer.encode_for_windows(text)
        else:
            encoding = self._encode(text)

            def count(part: str) -> int:
                return len(self._encode(part).ids)

        positions = []
        spans = self._spans(encoding.offsets, positions)
        positions.append(len(encoding.ids))
        return spans, positions, count

    @staticmethod
    def _spans(spans, positions: list[int] | None = None) -> list[TokenSpan]:
        # Encoding.offsets is a detached list; writes never overtake reads.
        cursor = 0
        written = 0
        for index, (start, end) in enumerate(spans):
            # Normalizers can emit empty or out-of-order offsets; force the
            # stream to stay non-empty and ascending so spans stay usable.
            start = max(int(start), cursor)
            end = int(end)
            if end <= start:
                continue
            if positions is not None:
                positions.append(index)
            spans[written] = TokenSpan(start, end)
            written += 1
            cursor = end
        del spans[written:]
        return spans


def get_tokenizer(
    model_name: str = DEFAULT_EMBEDDING_MODEL, *, backend: str | None = None
) -> Tokenizer:
    """Return the tokenizer to count with, caching one instance per resolution.

    Resolution order: an explicit ``backend`` argument, then
    ``LIVING_MEMORY_CHUNK_TOKENIZER``, then — when the configured embedding
    backend is a hash backend, so no real encoder is in play — the heuristic
    tokenizer, and otherwise the model tokenizer with a heuristic fallback.
    """

    resolved = _effective_backend(backend)
    key = (model_name, resolved)
    cached = _TOKENIZER_CACHE.get(key)
    if cached is None:
        cached = _build_tokenizer(model_name, resolved)
        _TOKENIZER_CACHE[key] = cached
    return cached


def reset_tokenizer_cache() -> None:
    """Drop cached tokenizers so environment changes take effect."""

    _TOKENIZER_CACHE.clear()


def count_tokens(text: str, *, tokenizer: Tokenizer | None = None) -> int:
    """Count standalone content IDs with the model, or estimate them otherwise."""

    active = tokenizer if tokenizer is not None else get_tokenizer()
    if isinstance(active, ModelTokenizer):
        return len(active._encode(text).ids)
    return len(active.token_spans(text))


def is_blank(text: str) -> bool:
    """Empty and whitespace-only sources have no search windows."""
    return not text or text.isspace()


def chunk_text(
    text: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    special_tokens: int = ENCODER_SPECIAL_TOKENS,
    tokenizer: Tokenizer | None = None,
) -> list[TextChunk]:
    """Split ``text`` into overlapping, boundary-aware embedding windows.

    ``max_tokens`` is the encoder's whole sequence budget and ``special_tokens``
    is the part of it the encoder spends on ``<s>``/``</s>``, so each chunk holds
    at most ``max_tokens - special_tokens`` content IDs with the model tokenizer.
    Overlap is measured in the source tokenization. Other tokenizers estimate
    the budget from their spans.

    Paragraphs use the same source boundaries as derivation and delivery. Packing
    and overlap never cross them, even when adjacent paragraphs fit one window.
    Within a long paragraph, cuts prefer a conservative passage boundary that
    fills at least half a window, then a word start, then a hard token cut.
    A single paragraph that fits comes back as one chunk carrying the entire
    input, trailing whitespace included. Windows are search evidence, not
    standalone statements; delivery resolves their coordinates in the source.

    Tokenless input yields no chunks. Only whitespace may be omitted at
    seams. The first and last chunks retain the input's outer whitespace.

    Raises:
        ValueError: for an invalid budget or overlap, or if even one source
            span cannot fit the requested content budget.
    """

    window = _validated_window(max_tokens, overlap_tokens, special_tokens)
    if is_blank(text):
        return []
    active = tokenizer if tokenizer is not None else get_tokenizer()
    if isinstance(active, ModelTokenizer):
        tokens, positions, count = active._window_tokens(text)
    else:
        tokens = active.token_spans(text)
        positions = range(len(tokens) + 1)
        count = None
    if not tokens:
        return []

    breaks = _break_indices(text, tokens)
    if not breaks.paragraph and positions[-1] <= window:
        return [TextChunk(text, 0, 0, len(tokens), 0, len(text))]

    chunks: list[TextChunk] = []

    def fit(cursor: int, covered: int, end: int) -> TextChunk | None:
        # Raw ID positions include repeated offsets. They predict a cut,
        # but only the exact standalone slice can confirm it.
        limit = bisect_right(positions, positions[cursor] + window, cursor, end + 1) - 1
        limit = max(cursor + 1, limit)
        char_start = breaks.starts[cursor]
        while limit > covered:
            cut = limit if limit == end else _choose_cut(cursor, covered, limit, breaks)
            char_end = len(text)
            if cut < len(tokens):
                # Normalization can leave combining marks outside offsets.
                last = tokens[cut - 1].end
                char_end = last + len(text[last:breaks.starts[cut]].rstrip())
            part = text[char_start:char_end]
            size = count(part) if count else cut - cursor
            if size <= window:
                return TextChunk(part, len(chunks), cursor, cut, char_start, char_end)
            limit = cut - 1
        return None

    boundaries = (0, *breaks.paragraph, len(tokens))
    for start, end in zip(boundaries, boundaries[1:]):
        cursor = covered = start
        while covered < end:
            chunk = fit(cursor, covered, end)
            if chunk is None:
                # The overlap can consume the budget after re-tokenization.
                if cursor == covered:
                    raise ValueError("one source span exceeds the content window")
                cursor = covered
                continue
            chunks.append(chunk)
            covered = chunk.token_end
            overlap = covered - bisect_left(positions, positions[covered] - overlap_tokens)
            cursor = _next_cursor(cursor, covered, overlap, breaks)
    return chunks


@dataclass(frozen=True, slots=True)
class _Breaks:
    """Token indices at which a new structural unit starts.

    ``sentence`` includes every ``paragraph`` index, and ``word`` includes every
    token that opens a word, so the three form a strongest-to-weakest ladder the
    cut and overlap logic can walk down.
    """

    starts: list[int]
    paragraph: tuple[int, ...]
    sentence: tuple[int, ...]
    word: tuple[int, ...]


def _validated_window(max_tokens: int, overlap_tokens: int, special_tokens: int) -> int:
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if special_tokens < 0:
        raise ValueError(f"special_tokens must be >= 0, got {special_tokens}")
    window = max_tokens - special_tokens
    if window < 1:
        raise ValueError(
            "max_tokens must exceed special_tokens to leave a content window, "
            f"got max_tokens={max_tokens} special_tokens={special_tokens}"
        )
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens must be >= 0, got {overlap_tokens}")
    if overlap_tokens >= window:
        raise ValueError(
            "overlap_tokens must be smaller than the content window "
            f"(max_tokens - special_tokens = {window}) or windows would never "
            f"advance, got overlap_tokens={overlap_tokens}"
        )
    return window


def _break_indices(text: str, tokens: Sequence[TokenSpan]) -> _Breaks:
    starts = [span.start for span in tokens]
    starts[0] = 0
    limit = len(tokens)
    paragraph: set[int] = set()
    sentence: set[int] = set()
    previous_paragraph = None
    for start, _end, paragraph_id in passage_spans(text):
        # A special token can own leading whitespace. Conversely a
        # normalized-away prefix can precede the first offset.
        index = bisect_right(tokens, start, key=lambda span: span.end)
        if 0 < index < limit:
            sentence.add(index)
            if paragraph_id != previous_paragraph and index not in paragraph:
                paragraph.add(index)
                starts[index] = start
        previous_paragraph = paragraph_id
    word = tuple(
        index
        for index in range(1, limit)
        if text[starts[index] - 1 : starts[index]].isspace()
    )
    return _Breaks(
        starts=starts,
        paragraph=tuple(sorted(paragraph)),
        sentence=tuple(sorted(sentence)),
        word=word,
    )


def _choose_cut(cursor: int, covered: int, limit: int, breaks: _Breaks) -> int:
    min_fill = max(1, int((limit - cursor) * _MIN_FILL_RATIO))
    lowest = max(covered + 1, cursor + min_fill)
    cut = _largest_in_range(breaks.sentence, lowest, limit)
    if cut is not None:
        return cut

    # Prefer a nearby word boundary.
    slack = max(1, min(_HARD_CUT_WORD_SLACK, (limit - cursor) // 4))
    snapped = _largest_in_range(breaks.word, max(limit - slack, lowest), limit)
    if snapped is not None:
        return snapped
    return limit


def _next_cursor(cursor: int, cut: int, overlap_tokens: int, breaks: _Breaks) -> int:
    if overlap_tokens <= 0:
        return cut
    target = max(cut - overlap_tokens, cursor + 1)
    # Start the next window on a sentence boundary when one sits in the front half
    # of the overlap, else at least on a word start, so the overlap stays close to
    # what was asked for when word alignment is possible.
    upper = cut - max(1, overlap_tokens // 2)
    if upper >= target:
        for candidates in (breaks.sentence, breaks.word):
            snapped = _smallest_in_range(candidates, target, upper)
            if snapped is not None and snapped > cursor:
                return snapped
    return target


def _largest_in_range(values: Sequence[int], low: int, high: int) -> int | None:
    index = bisect_right(values, high) - 1
    if index >= 0 and values[index] >= low:
        return values[index]
    return None


def _smallest_in_range(values: Sequence[int], low: int, high: int) -> int | None:
    index = bisect_left(values, low)
    if index < len(values) and values[index] <= high:
        return values[index]
    return None


def _is_ascii_word(unit: str) -> bool:
    return all(
        ("a" <= char <= "z") or ("A" <= char <= "Z") or char.isdigit() or char == "_"
        for char in unit
    )


def _effective_backend(backend: str | None) -> str:
    configured = (backend or os.environ.get(TOKENIZER_ENV_VAR) or "").strip().lower()
    if configured:
        return configured
    embedding_backend = (
        os.environ.get("LIVING_MEMORY_EMBEDDING_BACKEND") or ""
    ).strip().lower()
    if embedding_backend in _EMBEDDING_HASH_BACKENDS:
        return "heuristic"
    return "auto"


def _build_tokenizer(model_name: str, resolved: str) -> Tokenizer:
    if resolved in _HEURISTIC_BACKENDS:
        return HeuristicTokenizer()
    tokenizer = _load_model_tokenizer(model_name)
    if tokenizer is not None:
        return tokenizer
    if resolved in _MODEL_BACKENDS:
        _warn_once(
            f"model:{model_name}",
            f"{TOKENIZER_ENV_VAR}={resolved} asked for the model tokenizer of "
            f"{model_name!r}, which is not available locally",
        )
    return HeuristicTokenizer()


def _load_model_tokenizer(model_name: str) -> Tokenizer | None:
    source = _resolve_local_model_source(model_name)
    if source is None:
        return None
    tokenizer_file = _find_tokenizer_file(Path(source))
    if tokenizer_file is None:
        return None

    backing = _load_shared_tokenizer(tokenizer_file)
    if backing is None:
        _warn_once(f"load:{tokenizer_file}", f"could not load {tokenizer_file}")
        return None
    return ModelTokenizer(backing, model_name)


def _find_tokenizer_file(root: Path) -> Path | None:
    if root.is_file():
        return root
    candidates = [root / "tokenizer.json", *sorted(root.glob("*/tokenizer.json"))]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    _LOG.warning("%s; chunking with the heuristic token counter instead", message)
