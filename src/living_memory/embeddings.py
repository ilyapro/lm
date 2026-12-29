"""Multilingual embeddings and Unicode-aware tokenization for recall."""

from __future__ import annotations

import array
import base64
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
from functools import cache, lru_cache, wraps
import gc
from hashlib import blake2b
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
from threading import RLock
from typing import Any


DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSIONS = 384
DEFAULT_EMBEDDING_CPU_THREADS = 2
DEFAULT_EMBEDDING_INTEROP_THREADS = 1
_EMBEDDING_THREADS_ENV_VAR = "LIVING_MEMORY_EMBEDDING_THREADS"
_EMBEDDING_INTEROP_THREADS_ENV_VARS = (
    "LIVING_MEMORY_EMBEDDING_INTEROP_THREADS",
    "TORCH_NUM_INTEROP_THREADS",
)
_OPERATOR_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
_DEFAULT_THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)

_LOG = logging.getLogger(__name__)
_WARNED_FALLBACKS: set[str] = set()

_ENGLISH_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "so",
    "that",
    "the",
    "their",
    "then",
    "there",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_RUSSIAN_STOP_WORDS = {
    "а",
    "без",
    "бы",
    "в",
    "во",
    "для",
    "до",
    "его",
    "ее",
    "если",
    "же",
    "за",
    "и",
    "из",
    "или",
    "им",
    "их",
    "к",
    "как",
    "ко",
    "ли",
    "на",
    "не",
    "но",
    "о",
    "об",
    "от",
    "по",
    "под",
    "при",
    "с",
    "со",
    "так",
    "то",
    "у",
    "уже",
    "что",
    "это",
    "этот",
    "эти",
    "эту",
}

_STOP_WORDS = _ENGLISH_STOP_WORDS | _RUSSIAN_STOP_WORDS
# Conditions and negation distinguish source applicability. Their English
# counterparts already survive the ordinary stop-word filter.
_EVIDENCE_STOP_WORDS = _STOP_WORDS - {"без", "до", "если", "не", "при"}

# Inflections, translations and equivalent spellings share one evidence term.
_SPELLINGS = {
    "auth": "authentication",
    "authenticate": "authentication",
    "authenticated": "authentication",
    "authenticating": "authentication",
    "authorization": "authorization",
    "authorize": "authorization",
    "signin": "login",
    "sign": "sign",
    "logged": "logging",
    "logging": "logging",
    "db": "database",
    "postgres": "postgresql",
    "PostgreSQL": "postgresql",
    "sqlite": "sqlite",
    "MySQL": "mysql",
    "migration": "migration",
    "migrations": "migration",
    "deploy": "deployment",
    "deployed": "deployment",
    "deploying": "deployment",
    "release": "release",
    "released": "release",
    "outage": "outage",
    "incident": "incident",
    "failure": "failure",
    "failed": "failure",
    "failing": "failure",
    "fail": "failure",
    "broken": "broken",
    "bug": "bug",
    "error": "failure",
    "exception": "exception",
    "fault": "fault",
    "problem": "problem",
    "issue": "issue",
    "rootcause": "cause",
    "reason": "cause",
    "because": "because",
    "caused": "cause",
    "causing": "cause",
    "requires": "require",
    "required": "require",
    "needed": "require",
    "needs": "require",
    "dependency": "dependency",
    "depends": "dependency",
    "absent": "missing",
    "missing": "missing",
    "latency": "latency",
    "timeout": "timeout",
    "timeouts": "timeout",
    "slowdown": "slow",
    "cache": "cache",
    "cached": "cache",
    "caching": "cache",
    "config": "configuration",
    "cfg": "configuration",
    "setting": "configuration",
    "settings": "configuration",
    "env": "environment",
    "prod": "production",
    "production": "production",
    "staging": "staging",
    "test": "test",
    "tests": "test",
    "аутентификация": "authentication",
    "аутентификации": "authentication",
    "авторизация": "authorization",
    "авторизации": "authorization",
    "вход": "login",
    "входа": "login",
    "логин": "login",
    "база": "database",
    "базы": "database",
    "базе": "database",
    "базу": "database",
    "бд": "database",
    "данных": "data",
    "данные": "data",
    "данными": "data",
    "миграция": "migration",
    "миграции": "migration",
    "миграцию": "migration",
    "схема": "schema",
    "схемы": "schema",
    "развертывание": "deployment",
    "развертывания": "deployment",
    "развертывании": "deployment",
    "деплой": "deployment",
    "деплоя": "deployment",
    "релиз": "release",
    "релиза": "release",
    "ошибка": "failure",
    "ошибки": "failure",
    "ошибку": "failure",
    "ошибкой": "failure",
    "сбой": "failure",
    "сбоя": "failure",
    "сбоем": "failure",
    "упал": "failure",
    "упала": "failure",
    "упало": "failure",
    "падает": "failure",
    "падение": "failure",
    "проблема": "problem",
    "проблемы": "problem",
    "причина": "cause",
    "причины": "cause",
    "потому": "because",
    "зависимость": "dependency",
    "зависимости": "dependency",
    "требует": "require",
    "нужен": "require",
    "нужна": "require",
    "нужно": "require",
    "отсутствует": "missing",
    "отсутствовала": "missing",
    "отсутствовал": "missing",
    "отсутствовало": "missing",
    "таймаут": "timeout",
    "задержка": "latency",
    "медленно": "slow",
    "кеш": "cache",
    "кэша": "cache",
    "конфигурация": "configuration",
    "конфигурации": "configuration",
    "конфигурацию": "configuration",
    "настройка": "configuration",
    "настройки": "configuration",
    "окружение": "environment",
    "продакшен": "production",
    "тест": "test",
    "теста": "test",
    "тесты": "test",
}
_TERM_FORMS = {form.lower(): term for form, term in _SPELLINGS.items()}

# A specific source also supports a question about its broader category.
# Neither a sibling nor the category alone identifies the specific term.
_CATEGORIES = {
    "postgresql": "database",
    "sqlite": "database",
    "mysql": "database",
    "outage": "incident",
}

# Discovery and the persisted hash space also group related concepts.
_SEARCH_FEATURES = {
    **_CATEGORIES,
    "authorization": "authentication",
    "sign": "login",
    "logging": "login",
    "migration": "schema",
    "release": "deployment",
    "broken": "failure",
    "bug": "failure",
    "exception": "failure",
    "fault": "failure",
    "problem": "failure",
    "issue": "failure",
    "because": "cause",
    "dependency": "require",
    "timeout": "slow",
    "latency": "slow",
}


def _search_features(forms: dict[str, str]) -> dict[str, str]:
    return {form: _SEARCH_FEATURES.get(term, term) for form, term in forms.items()}


_SYNONYMS = _search_features(_TERM_FORMS)

# Conventional mixed-case spellings are single words within identifiers.
_MIXED_CASE = tuple(form for form in _SPELLINGS if not form.islower())
_MIXED_WORD = re.compile(r"(?<![^\W_])(?:" + "|".join(_MIXED_CASE) + r")(?![^\W_])")


def _evidence_text(text: str) -> str:
    for form in _MIXED_CASE:
        if form in text:
            return _MIXED_WORD.sub(lambda match: match[0].lower(), text)
    return text


_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_CAMEL_CASE_RE = re.compile(r"([a-z])([A-Z])")

# ---------------------------------------------------------------------------
# Russian light stemmer (Snowball-Russian endings) for Cyrillic tokens.
# ---------------------------------------------------------------------------
#
# ``_stem`` used to suffix-strip ASCII tokens only, so a Cyrillic word was
# matched purely as its surface form: "миграция" / "миграцию" / "миграций"
# were three unrelated tokens for IDF containment, schema-trigger overlap and
# the BM25 query expansion. The stemmer below folds the inflections of one
# lemma onto one token. It is the Snowball Russian algorithm (perfective
# gerund, adjectival = adjective [+ participle], reflexive, verb, noun endings
# searched in RV; trailing "и"; derivational "-ость/-ост" in R2; superlative
# "-ейш/-айш"-style endings, "нн" undoubling and a trailing "ь"), with two
# guards that keep short words intact: tokens of three characters or fewer
# are never stemmed (the same floor the ASCII branch has) and a stem shorter
# than ``_RU_MIN_STEM`` characters is rejected in favour of the surface form.
#
# Only tokens made entirely of Russian letters are eligible. Anything else --
# Latin, digits, mixed-script identifiers, other Cyrillic alphabets -- takes
# exactly the path it took before, which is what keeps every non-Cyrillic
# input byte-identical to the previous tokenizer (pinned by
# tests/test_tokenize_cyrillic.py against a fixture generated from it).
#
# The switch ``LM_TOKENIZE_CYRILLIC_STEM`` (``on`` by default; ``off``, ``0``,
# ``false``, ``no`` or ``disabled`` restore the surface-form behaviour) is
# read once per process and cached; ``reset_cyrillic_stem_cache`` re-reads it
# so tests and benchmarks can flip it.
#
# The BM25 index (``nodes_fts``) is FTS5 ``unicode61`` and does not stem, so a
# stem such as "миграц" is never an index token. ``cyrillic_prefix_terms``
# turns the Russian content words of a query into FTS5 prefix terms
# (``миграц*``) that ``retrieval._expanded_query`` appends and
# ``storage._fts_query`` emits as ``"миграц"*``; the index itself is untouched.

CYRILLIC_STEM_ENV_VAR = "LM_TOKENIZE_CYRILLIC_STEM"
_CYRILLIC_STEM_OFF_VALUES = frozenset({"off", "0", "false", "no", "disabled"})
_CYRILLIC_STEM_ENABLED: bool | None = None

_RU_VOWELS = frozenset("аеиоуыэюя")
_RU_LETTERS = frozenset("абвгдежзийклмнопрстуфхцчшщъыьэюяё")
_RU_MIN_STEM = 3
#: Shortest stem that may become an FTS5 prefix term. A three-letter Cyrillic
#: prefix ("рев*" from "ревью", "цел*" from "цели", "дан*" from "данных")
#: covers a wide slice of the vocabulary and, measured on the retrieval
#: harness, pushed relevant nodes down more often than it lifted them; four
#: letters keeps the prefix specific to the lemma. A word whose stem is
#: shorter keeps matching exactly as before (its surface form stays in the
#: raw query).
_RU_MIN_PREFIX = 4


def _ru_endings(*groups: tuple[tuple[str, ...], bool]) -> tuple[tuple[str, bool], ...]:
    """Endings as ``(suffix, needs_a_or_ya)`` pairs, longest first.

    Snowball's ``among`` takes the longest suffix that fits inside the region
    and then applies that suffix's condition; a failed condition fails the
    whole step rather than falling back to a shorter suffix. Sorting once here
    lets ``_ru_longest`` reproduce that with a single scan.
    """

    flat = [(suffix, guarded) for suffixes, guarded in groups for suffix in suffixes]
    return tuple(sorted(flat, key=lambda item: -len(item[0])))


_RU_PERFECTIVE_GERUND = _ru_endings(
    (("в", "вши", "вшись"), True),
    (("ив", "ивши", "ившись", "ыв", "ывши", "ывшись"), False),
)
_RU_ADJECTIVE = _ru_endings(
    (
        (
            "ее", "ие", "ые", "ое", "ими", "ыми", "ей", "ий", "ый", "ой", "ем", "им",
            "ым", "ом", "его", "ого", "ему", "ому", "их", "ых", "ую", "юю", "ая", "яя",
            "ою", "ею",
        ),
        False,
    ),
)
_RU_PARTICIPLE = _ru_endings(
    (("ем", "нн", "вш", "ющ", "щ"), True),
    (("ивш", "ывш", "ующ"), False),
)
_RU_REFLEXIVE = _ru_endings((("ся", "сь"), False))
_RU_VERB = _ru_endings(
    (
        (
            "ла", "на", "ете", "йте", "ли", "й", "л", "ем", "н", "ло", "но", "ет", "ют",
            "ны", "ть", "ешь", "нно",
        ),
        True,
    ),
    (
        (
            "ила", "ыла", "ена", "ейте", "уйте", "ите", "или", "ыли", "ей", "уй", "ил",
            "ыл", "им", "ым", "ен", "ило", "ыло", "ено", "ят", "ует", "уют", "ит", "ыт",
            "ены", "ить", "ыть", "ишь", "ую", "ю",
        ),
        False,
    ),
)
_RU_NOUN = _ru_endings(
    (
        (
            "а", "ев", "ов", "ие", "ье", "е", "иями", "ями", "ами", "еи", "ии", "и", "ией",
            "ей", "ой", "ий", "й", "иям", "ям", "ием", "ем", "ам", "ом", "о", "у", "ах",
            "иях", "ях", "ы", "ь", "ию", "ью", "ю", "ия", "ья", "я",
        ),
        False,
    ),
)
_RU_SUPERLATIVE = _ru_endings((("ейш", "ейше", "айш", "айше"), False))
_RU_DERIVATIONAL = _ru_endings((("ост", "ость"), False))


def cyrillic_stem_enabled() -> bool:
    """Whether Cyrillic tokens are stemmed (``LM_TOKENIZE_CYRILLIC_STEM``)."""

    global _CYRILLIC_STEM_ENABLED
    if _CYRILLIC_STEM_ENABLED is None:
        raw = os.environ.get(CYRILLIC_STEM_ENV_VAR, "on").strip().lower()
        _CYRILLIC_STEM_ENABLED = raw not in _CYRILLIC_STEM_OFF_VALUES
    return _CYRILLIC_STEM_ENABLED


def reset_cyrillic_stem_cache() -> None:
    """Forget the cached Cyrillic policy and canonical token results."""

    global _CYRILLIC_STEM_ENABLED
    _CYRILLIC_STEM_ENABLED = None
    _canonical_token_cached.cache_clear()


def _is_russian_token(token: str) -> bool:
    return bool(token) and all(char in _RU_LETTERS for char in token)


def _ru_regions(word: str) -> tuple[int, int]:
    """``(RV, R2)`` start offsets in the Snowball sense.

    RV is the region after the first vowel; R1 the region after the first
    non-vowel that follows a vowel; R2 the same construction inside R1. R1 is
    only needed to derive R2. A region that does not exist starts at the end
    of the word, so nothing can be matched inside it.
    """

    length = len(word)
    rv = length
    for index, char in enumerate(word):
        if char in _RU_VOWELS:
            rv = index + 1
            break
    r1 = length
    for index in range(1, length):
        if word[index] not in _RU_VOWELS and word[index - 1] in _RU_VOWELS:
            r1 = index + 1
            break
    r2 = length
    for index in range(r1 + 1, length):
        if word[index] not in _RU_VOWELS and word[index - 1] in _RU_VOWELS:
            r2 = index + 1
            break
    return rv, r2


def _ru_longest(word: str, endings: tuple[tuple[str, bool], ...], region: int) -> tuple[str, bool] | None:
    """Longest ending that lies entirely inside ``word[region:]``."""

    for suffix, guarded in endings:
        if word.endswith(suffix) and len(word) - len(suffix) >= region:
            return suffix, guarded
    return None


def _ru_strip(word: str, endings: tuple[tuple[str, bool], ...], region: int) -> str | None:
    """Remove the longest fitting ending; ``None`` when the step fails.

    A guarded ending (Snowball's group 1) must be preceded by "а" or "я" and
    that letter must itself lie inside the region; otherwise the step fails
    without trying a shorter ending, exactly like the ``among`` it mirrors.
    """

    found = _ru_longest(word, endings, region)
    if found is None:
        return None
    suffix, guarded = found
    cut = len(word) - len(suffix)
    if guarded and (cut - 1 < region or word[cut - 1] not in ("а", "я")):
        return None
    return word[:cut]


def _stem_russian(token: str) -> str:
    """Snowball Russian stem of a lowercase, all-Cyrillic token."""

    word = token.replace("ё", "е")
    rv, r2 = _ru_regions(word)
    if rv >= len(word):
        return token

    stripped = _ru_strip(word, _RU_PERFECTIVE_GERUND, rv)
    if stripped is not None:
        word = stripped
    else:
        stripped = _ru_strip(word, _RU_REFLEXIVE, rv)
        if stripped is not None:
            word = stripped
        stripped = _ru_strip(word, _RU_ADJECTIVE, rv)
        if stripped is not None:
            word = stripped
            stripped = _ru_strip(word, _RU_PARTICIPLE, rv)
            if stripped is not None:
                word = stripped
        else:
            stripped = _ru_strip(word, _RU_VERB, rv)
            if stripped is None:
                stripped = _ru_strip(word, _RU_NOUN, rv)
            if stripped is not None:
                word = stripped

    if word.endswith("и") and len(word) - 1 >= rv:
        word = word[:-1]

    stripped = _ru_strip(word, _RU_DERIVATIONAL, r2)
    if stripped is not None:
        word = stripped

    if word.endswith("нн") and len(word) - 1 >= rv:
        word = word[:-1]
    else:
        stripped = _ru_strip(word, _RU_SUPERLATIVE, rv)
        if stripped is not None:
            word = stripped
            if word.endswith("нн") and len(word) - 1 >= rv:
                word = word[:-1]
        elif word.endswith("ь") and len(word) - 1 >= rv:
            word = word[:-1]

    if len(word) < _RU_MIN_STEM:
        return token
    return word


def _build_cyrillic_stem_synonyms() -> dict[str, str]:
    """Stem -> canonical token for every Cyrillic ``_TERM_FORMS`` key.

    A direct ``_TERM_FORMS`` hit still wins (``_canonical_token`` looks the
    surface form up first), so this only adds the inflections the table does
    not list: "базой" stems to "баз", the stem of the listed "база"/"базы"/
    "базе"/"базу", and reaches "database" through this map. A stem two keys
    disagree about is left unmapped, and keys in ``_CYRILLIC_STEM_SYNONYM_SKIP``
    are excluded because their stem is a common unrelated word.
    """

    derived: dict[str, str] = {}
    conflicts: set[str] = set()
    for key, value in _TERM_FORMS.items():
        if key in _CYRILLIC_STEM_SYNONYM_SKIP or not _is_russian_token(key):
            continue
        stem = _stem_russian(key) if len(key) > 3 else key
        if stem in _TERM_FORMS:
            continue
        previous = derived.get(stem)
        if previous is not None and previous != value:
            conflicts.add(stem)
        derived.setdefault(stem, value)
    for stem in conflicts:
        derived.pop(stem, None)
    return derived


#: Cyrillic synonym keys whose stem is a common unrelated word: "потому" stems
#: to "пот", which is also the stem of "потом" ("later"), so a derived
#: "пот" -> "cause" entry would relabel every "потом".
_CYRILLIC_STEM_SYNONYM_SKIP = frozenset({"потому"})
_CYRILLIC_STEM_FORMS = _build_cyrillic_stem_synonyms()
_CYRILLIC_STEM_SYNONYMS = _search_features(_CYRILLIC_STEM_FORMS)


def cyrillic_prefix_terms(text: str) -> list[str]:
    """FTS5 prefix terms (``стем*``) for the Russian content words of ``text``.

    One term per distinct stem, in order of first appearance, for every
    all-Cyrillic word of more than three letters that is not a stop word and
    whose stem has at least ``_RU_MIN_PREFIX`` (four) letters. A word spelled with
    "ё" yields a second term in the original spelling, because ``unicode61``
    keeps "ё" and "е" distinct while the stemmer folds them. Empty when
    Cyrillic stemming is off, which leaves the BM25 query exactly as before.
    """

    if not cyrillic_stem_enabled():
        return []
    separated = _CAMEL_CASE_RE.sub(r"\1 \2", text)
    separated = separated.replace("_", " ").replace("-", " ").replace("/", " ").replace(".", " ")
    terms: dict[str, None] = {}
    for raw in _TOKEN_RE.findall(separated.lower()):
        folded = raw.replace("ё", "е")
        if len(folded) <= 3 or folded in _STOP_WORDS or not _is_russian_token(folded):
            continue
        stem = _stem_russian(folded)
        if len(stem) < _RU_MIN_PREFIX:
            continue
        terms.setdefault(f"{stem}*")
        if "ё" in raw:
            spelled = raw[: len(stem)]
            if spelled != stem:
                terms.setdefault(f"{spelled}*")
    return list(terms)


def fts_prefix_term_allowed(term: str) -> bool:
    """Whether ``storage._fts_query`` may emit ``term`` as an FTS5 prefix term."""

    return cyrillic_stem_enabled() and _is_russian_token(term)


_HASH_BACKENDS = {"hash", "fallback", "local-hash"}
_ONLINE_BACKENDS = {"online", "remote", "download", "network"}
_OFFLINE_ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_SHARED_TOKENIZER_CACHE: dict[str, Any] = {}
# Cached backends are shared across model instances. Protect load, inference and
# fallback together; no store lock is acquired while this guard is held.
_ENCODER_LOCK = RLock()


_WS_NONEMPTY_RE = re.compile(r"\S+")


class _CompactEncoding:
    """Minimal encoding result matching ``tokenizers.Encoding`` fields used here."""

    __slots__ = ("ids", "_offsets")

    def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.ids = ids
        self._offsets = tuple(offsets)

    @property
    def offsets(self) -> list[tuple[int, int]]:
        return list(self._offsets)

    def __getstate__(self) -> tuple[list[int], tuple[tuple[int, int], ...]]:
        return (self.ids, self._offsets)


class _CompactUnigramTokenizer:
    """Exact SentencePiece Unigram tokenizer backed by a flat sorted UTF-8 table.

    HuggingFace ``tokenizers`` expands a 250k-piece SentencePiece Unigram model
    into a ~288 MiB Double-Array Trie per loaded instance. Keeping the exact
    vocabulary in a flat sorted UTF-8 buffer with 32-bit offsets/ids and a
    256-entry first-byte range table uses ~10 MiB total, shares one instance
    between the encoder and chunker, and preserves exact token IDs and offsets.
    """

    __slots__ = (
        "_precompiled",
        "_blob",
        "_offsets",
        "_tids",
        "_scores",
        "_first_lo",
        "_first_hi",
        "_unk_id",
        "_unk_score",
        "_max_char_len",
        "_added_map",
        "_added_re",
        "bos_id",
        "eos_id",
        "pad_id",
        "max_length",
    )

    def __init__(
        self,
        *,
        precompiled: Any | None,
        blob: bytes,
        offsets: array.array,
        tids: array.array,
        scores: array.array,
        first_lo: list[int],
        first_hi: list[int],
        unk_id: int,
        unk_score: float,
        max_char_len: int,
        added_map: dict[str, int],
        added_re: re.Pattern[str] | None,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        max_length: int,
    ) -> None:
        self._precompiled = precompiled
        self._blob = blob
        self._offsets = offsets
        self._tids = tids
        self._scores = scores
        self._first_lo = first_lo
        self._first_hi = first_hi
        self._unk_id = unk_id
        self._unk_score = unk_score
        self._max_char_len = max_char_len
        self._added_map = added_map
        self._added_re = added_re
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.max_length = max_length

    def _normalize_str(self, text: str) -> str:
        return self._precompiled.normalize_str(text) if self._precompiled is not None else text

    def _viterbi(self, piece: str) -> list[tuple[int, int, int]]:
        n = len(piece)
        if n == 0:
            return []
        piece_bytes = piece.encode("utf-8")
        if len(piece_bytes) == n:
            c2b = None
        else:
            c2b = [0] * (n + 1)
            pos = 0
            for idx, ch in enumerate(piece):
                pos += len(ch.encode("utf-8"))
                c2b[idx + 1] = pos

        blob = self._blob
        offsets = self._offsets
        tids = self._tids
        scores = self._scores
        first_lo = self._first_lo
        first_hi = self._first_hi
        unk_id = self._unk_id
        unk_score = self._unk_score
        max_char_len = self._max_char_len

        neg_inf = -1e30
        best = [neg_inf] * (n + 1)
        back_pos = [0] * (n + 1)
        back_id = [unk_id] * (n + 1)
        best[0] = 0.0

        for i in range(n):
            base = best[i]
            if base <= neg_inf:
                continue
            found = False
            lim = n if i + max_char_len > n else i + max_char_len
            bi = i if c2b is None else c2b[i]
            b0 = piece_bytes[bi]
            lo = first_lo[b0]
            hi = first_hi[b0]
            if lo < hi:
                for j in range(i + 1, lim + 1):
                    bj = j if c2b is None else c2b[j]
                    key = piece_bytes[bi:bj]
                    l = lo
                    r = hi
                    while l < r:
                        m = (l + r) >> 1
                        if blob[offsets[m] : offsets[m + 1]] < key:
                            l = m + 1
                        else:
                            r = m
                    lo = l
                    if lo >= hi:
                        break
                    cand = blob[offsets[lo] : offsets[lo + 1]]
                    if cand == key:
                        found = True
                        sc = base + scores[lo]
                        if sc > best[j]:
                            best[j] = sc
                            back_pos[j] = i
                            back_id[j] = tids[lo]
                    elif not cand.startswith(key):
                        break
            if not found:
                sc = base + unk_score
                if sc > best[i + 1]:
                    best[i + 1] = sc
                    back_pos[i + 1] = i
                    back_id[i + 1] = unk_id

        out: list[tuple[int, int, int]] = []
        pos = n
        while pos > 0:
            prev = back_pos[pos]
            out.append((back_id[pos], prev, pos))
            pos = prev
        out.reverse()
        merged: list[tuple[int, int, int]] = []
        for tid, s, e in out:
            if tid == unk_id and merged and merged[-1][0] == unk_id:
                merged[-1] = (unk_id, merged[-1][1], e)
            else:
                merged.append((tid, s, e))
        return merged

    def _encode_core(
        self, text: str, *, need_offsets: bool, limit: int | None = None,
        split_word: Callable[[str], list[tuple[int, int, int]]] | None = None,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        segment = split_word or self._viterbi
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        if not text:
            return ids, offs

        def emit_segment(seg: str, seg_offset: int) -> None:
            if not seg:
                return
            norm = self._normalize_str(seg)
            # Validate every segment, including text after an added token.
            # Without a normalizer, Viterbi normally checks UTF-8 itself.
            if limit is not None and self._precompiled is None:
                norm.encode("utf-8")
            if len(ids) == limit:
                return
            # Use the normalizer's own source alignment. Replaying normalization
            # one character at a time loses context for combining sequences.
            alignment = None
            if need_offsets and norm != seg:
                from tokenizers import PreTokenizedString, Regex
                from tokenizers.pre_tokenizers import Split

                aligned = PreTokenizedString(seg)
                aligned.normalize(self._precompiled.normalize)
                Split(Regex(r"[\s\S]"), "isolated").pre_tokenize(aligned)
                alignment = [offset for _, offset, _ in aligned.get_splits()]

            for match in _WS_NONEMPTY_RE.finditer(norm):
                for tid, s, e in segment("\u2581" + match.group()):
                    ids.append(tid)
                    if need_offsets:
                        # A standalone metaspace shares the first character.
                        start = match.start() + max(0, s - 1)
                        end = match.start() + max(1, e - 1)
                        if alignment is not None:
                            start, end = alignment[start][0], alignment[end - 1][1]
                        offs.append((seg_offset + start, seg_offset + end))
                    if len(ids) == limit:
                        return

        if self._added_re is None:
            emit_segment(text, 0)
        else:
            pos = 0
            added_map = self._added_map
            for match in self._added_re.finditer(text):
                if match.start() > pos:
                    emit_segment(text[pos : match.start()], pos)
                tid = added_map[match.group().strip()]
                if len(ids) != limit:
                    ids.append(tid)
                    if need_offsets:
                        offs.append((match.start(), match.end()))
                pos = match.end()
            if pos < len(text):
                emit_segment(text[pos:], pos)
        return ids, offs

    def encode(self, text: str, add_special_tokens: bool = False) -> _CompactEncoding:
        ids, offs = self._encode_core(text, need_offsets=True)
        if add_special_tokens:
            ids = [self.bos_id, *ids, self.eos_id]
            offs = [(0, 0), *offs, (0, 0)]
        return _CompactEncoding(ids=ids, offsets=offs)

    def encode_for_windows(self, text: str) -> tuple[_CompactEncoding, Callable[[str], int]]:
        # Share only identical normalized words within this split. Each slice
        # still tokenizes independently, including new fragments at both ends.
        split_word = cache(self._viterbi)
        ids, offsets = self._encode_core(text, need_offsets=True, split_word=split_word)

        def count(part: str) -> int:
            ids, _ = self._encode_core(part, need_offsets=False, split_word=split_word)
            return len(ids)

        return _CompactEncoding(ids, offsets), count

    def encode_for_encoder(
        self, texts: Sequence[str], *, max_length: int | None = None
    ) -> tuple[list[list[int]], list[list[int]]]:
        limit = self.max_length if max_length is None else int(max_length)
        content_limit = max(0, limit - 2)
        seqs: list[list[int]] = []
        longest = 0
        cached = cache(self._viterbi) if len(texts) > 1 else self._viterbi

        def split_word(piece: str) -> list[tuple[int, int, int]]:
            # A boundary word can be arbitrarily large. Segment it whole,
            # but retain only vocabulary-sized words for the batch.
            if len(piece) > self._max_char_len:
                return self._viterbi(piece)
            return cached(piece)

        for text in texts:
            core_ids, _ = self._encode_core(
                text, need_offsets=False, limit=content_limit, split_word=split_word,
            )
            seq = [self.bos_id, *core_ids, self.eos_id]
            seqs.append(seq)
            if len(seq) > longest:
                longest = len(seq)
        input_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        pad_id = self.pad_id
        for seq in seqs:
            pad_len = longest - len(seq)
            if pad_len:
                input_ids.append(seq + [pad_id] * pad_len)
                attention_masks.append([1] * len(seq) + [0] * pad_len)
            else:
                input_ids.append(seq)
                attention_masks.append([1] * len(seq))
        return input_ids, attention_masks


def _build_compact_unigram_tokenizer(tokenizer_file: Path) -> _CompactUnigramTokenizer | None:
    """Parse ``tokenizer.json`` into a compact Unigram tokenizer when schema matches."""

    try:
        data = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    model = data.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "Unigram"
        or model.get("byte_fallback")
        or not isinstance(model.get("vocab"), list)
        or not model["vocab"]
    ):
        return None
    unk_id = model.get("unk_id")
    if not isinstance(unk_id, int) or unk_id < 0 or unk_id >= len(model["vocab"]):
        return None

    pre_tok = data.get("pre_tokenizer")
    if not isinstance(pre_tok, dict) or pre_tok.get("type") != "Sequence":
        return None
    pre_steps = pre_tok.get("pretokenizers")
    if not isinstance(pre_steps, list) or len(pre_steps) != 2:
        return None
    if (
        not isinstance(pre_steps[0], dict)
        or pre_steps[0].get("type") != "WhitespaceSplit"
        or not isinstance(pre_steps[1], dict)
        or pre_steps[1].get("type") != "Metaspace"
        or pre_steps[1].get("replacement") != "\u2581"
        or not (
            pre_steps[1].get("add_prefix_space") is True
            or pre_steps[1].get("prepend_scheme") == "always"
        )
    ):
        return None

    norm_cfg = data.get("normalizer")
    precompiled: Any | None = None
    if norm_cfg is not None:
        if not isinstance(norm_cfg, dict) or norm_cfg.get("type") != "Precompiled":
            return None
        charsmap_b64 = norm_cfg.get("precompiled_charsmap")
        if not isinstance(charsmap_b64, str):
            return None
        try:
            from tokenizers.normalizers import Precompiled
            precompiled = Precompiled(base64.b64decode(charsmap_b64))
        except Exception:
            return None

    post_proc = data.get("post_processor")
    bos_id, eos_id = 0, 2
    if isinstance(post_proc, dict) and post_proc.get("type") == "TemplateProcessing":
        single = post_proc.get("single")
        special = post_proc.get("special_tokens")
        if (
            not isinstance(single, list)
            or len(single) != 3
            or not isinstance(special, dict)
            or "SpecialToken" not in single[0]
            or "Sequence" not in single[1]
            or "SpecialToken" not in single[2]
        ):
            return None
        bos_key = single[0]["SpecialToken"].get("id")
        eos_key = single[2]["SpecialToken"].get("id")
        try:
            bos_id = int(special[bos_key]["ids"][0])
            eos_id = int(special[eos_key]["ids"][0])
        except Exception:
            return None
    elif post_proc is not None:
        return None

    pad_cfg = data.get("padding")
    pad_id = int(pad_cfg["pad_id"]) if isinstance(pad_cfg, dict) and "pad_id" in pad_cfg else 1
    trunc_cfg = data.get("truncation")
    max_length = (
        int(trunc_cfg["max_length"])
        if isinstance(trunc_cfg, dict) and isinstance(trunc_cfg.get("max_length"), int)
        else 128
    )

    added_tokens = data.get("added_tokens") or []
    added_map: dict[str, int] = {}
    added_pats: list[str] = []
    if isinstance(added_tokens, list):
        valid_added = [
            a for a in added_tokens
            if isinstance(a, dict) and isinstance(a.get("content"), str) and isinstance(a.get("id"), int)
        ]
        for a in sorted(valid_added, key=lambda x: -len(x["content"])):
            if a.get("single_word"):
                return None
            added_map[a["content"]] = int(a["id"])
            esc = re.escape(a["content"])
            if a.get("lstrip"):
                esc = r"\s*" + esc
            if a.get("rstrip"):
                esc = esc + r"\s*"
            added_pats.append(f"({esc})")
    added_re = re.compile("|".join(added_pats)) if added_pats else None

    vocab_list = model["vocab"]
    entries = sorted((str(p).encode("utf-8"), idx, float(s)) for idx, (p, s) in enumerate(vocab_list))
    min_score = min(sc for _, _, sc in entries)
    max_char_len = max(len(str(p)) for p, _ in vocab_list)

    blob_buf = bytearray()
    offsets = array.array("I", [0])
    tids = array.array("I")
    scores = array.array("d")
    for pb, idx, sc in entries:
        blob_buf.extend(pb)
        offsets.append(len(blob_buf))
        tids.append(idx)
        scores.append(sc)
    blob = bytes(blob_buf)
    n_vocab = len(tids)

    first_lo = [n_vocab] * 256
    first_hi = [0] * 256
    for idx in range(n_vocab):
        s = offsets[idx]
        e = offsets[idx + 1]
        if s < e:
            b0 = blob[s]
            if first_lo[b0] == n_vocab:
                first_lo[b0] = idx
            first_hi[b0] = idx + 1

    del data, vocab_list, entries, blob_buf
    gc.collect()
    trim_process_heap()

    return _CompactUnigramTokenizer(
        precompiled=precompiled,
        blob=blob,
        offsets=offsets,
        tids=tids,
        scores=scores,
        first_lo=first_lo,
        first_hi=first_hi,
        unk_id=unk_id,
        unk_score=min_score - 10.0,
        max_char_len=max_char_len,
        added_map=added_map,
        added_re=added_re,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        max_length=max_length,
    )


def _load_shared_tokenizer(tokenizer_file: Path) -> Any | None:
    """Return a shared, compact tokenizer for ``tokenizer_file`` (never duplicated)."""

    try:
        cache_key = str(tokenizer_file.resolve())
    except OSError:
        cache_key = str(tokenizer_file)

    with _ENCODER_LOCK:
        if cache_key in _SHARED_TOKENIZER_CACHE:
            return _SHARED_TOKENIZER_CACHE[cache_key]

        compact = _build_compact_unigram_tokenizer(tokenizer_file)
        if compact is not None:
            _SHARED_TOKENIZER_CACHE[cache_key] = compact
            return compact

        try:
            from tokenizers import Tokenizer as HuggingFaceTokenizer
        except ImportError:
            return None
        try:
            backing = HuggingFaceTokenizer.from_file(str(tokenizer_file))
        except Exception:
            return None
        for disable in ("no_truncation", "no_padding"):
            method = getattr(backing, disable, None)
            if callable(method):
                method()
        _SHARED_TOKENIZER_CACHE[cache_key] = backing
        trim_process_heap()
        return backing


class _DirectSafetensorsBertEncoder:
    """Minimal exact Bert+MeanPooling encoder backed by mmap'd ``model.safetensors``.

    Avoids importing ``transformers`` and ``sentence_transformers`` (~145 MiB
    anonymous RAM) and reuses ``_CompactUnigramTokenizer`` (~10 MiB vs 288 MiB),
    producing bit-for-bit identical L2-normalized mean-pooled embeddings.
    """

    def __init__(
        self,
        *,
        torch_mod: Any,
        safe_handle: Any,
        tensors: dict[str, Any],
        tokenizer: _CompactUnigramTokenizer,
        num_layers: int,
        num_heads: int,
        hidden_size: int,
        layer_norm_eps: float,
        max_seq_length: int,
    ) -> None:
        self._torch = torch_mod
        self._safe_handle = safe_handle
        self._tensors = tensors
        self._tokenizer = tokenizer
        self._num_layers = num_layers
        self._num_heads = num_heads
        self._hidden_size = hidden_size
        self._head_dim = hidden_size // num_heads
        self._scaling = self._head_dim ** -0.5
        self._layer_norm_eps = layer_norm_eps
        self._max_seq_length = max_seq_length

    def get_embedding_dimension(self) -> int:
        return self._hidden_size

    def get_sentence_embedding_dimension(self) -> int:
        return self._hidden_size

    def _encode_batch(self, texts: Sequence[str], *, normalize_embeddings: bool) -> Any:
        torch = self._torch
        F = torch.nn.functional
        T = self._tensors
        hidden = self._hidden_size
        num_heads = self._num_heads
        head_dim = self._head_dim
        ln_eps = self._layer_norm_eps
        scaling = self._scaling

        ids_list, mask_list = self._tokenizer.encode_for_encoder(
            texts, max_length=self._max_seq_length
        )
        input_ids = torch.tensor(ids_list, dtype=torch.long)
        attention_mask = torch.tensor(mask_list, dtype=torch.long)
        bsz, seqlen = input_ids.shape
        pos_ids = torch.arange(seqlen, dtype=torch.long).unsqueeze(0)
        tt_ids = torch.zeros_like(input_ids)

        with torch.no_grad():
            x = F.embedding(input_ids, T["embeddings.word_embeddings.weight"])
            x = x + F.embedding(tt_ids, T["embeddings.token_type_embeddings.weight"])
            x = x + F.embedding(pos_ids, T["embeddings.position_embeddings.weight"])
            x = F.layer_norm(
                x, (hidden,), T["embeddings.LayerNorm.weight"], T["embeddings.LayerNorm.bias"], ln_eps
            )
            if bsz > 1 and not bool(attention_mask.all()):
                attn_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            else:
                attn_mask = None
            for i in range(self._num_layers):
                p = f"encoder.layer.{i}."
                q = F.linear(x, T[p + "attention.self.query.weight"], T[p + "attention.self.query.bias"])
                k = F.linear(x, T[p + "attention.self.key.weight"], T[p + "attention.self.key.bias"])
                v = F.linear(x, T[p + "attention.self.value.weight"], T[p + "attention.self.value.bias"])
                q = q.view(bsz, seqlen, num_heads, head_dim).transpose(1, 2)
                k = k.view(bsz, seqlen, num_heads, head_dim).transpose(1, 2)
                v = v.view(bsz, seqlen, num_heads, head_dim).transpose(1, 2)
                attn = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scaling
                )
                attn = attn.transpose(1, 2).contiguous().reshape(bsz, seqlen, hidden).contiguous()
                attn = F.linear(
                    attn, T[p + "attention.output.dense.weight"], T[p + "attention.output.dense.bias"]
                )
                x = F.layer_norm(
                    attn + x,
                    (hidden,),
                    T[p + "attention.output.LayerNorm.weight"],
                    T[p + "attention.output.LayerNorm.bias"],
                    ln_eps,
                )
                ff = F.linear(x, T[p + "intermediate.dense.weight"], T[p + "intermediate.dense.bias"])
                ff = F.gelu(ff)
                ff = F.linear(ff, T[p + "output.dense.weight"], T[p + "output.dense.bias"])
                x = F.layer_norm(
                    ff + x,
                    (hidden,),
                    T[p + "output.LayerNorm.weight"],
                    T[p + "output.LayerNorm.bias"],
                    ln_eps,
                )
            mask_exp = attention_mask.unsqueeze(-1).expand(x.size()).to(dtype=x.dtype)
            pooled = torch.sum(x * mask_exp, 1) / torch.clamp(mask_exp.sum(1), min=1e-9)
            if normalize_embeddings:
                pooled = F.normalize(pooled, p=2, dim=1)
            return pooled.numpy()

    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 32,
    ) -> Any:
        if isinstance(sentences, str):
            return self._encode_batch([sentences], normalize_embeddings=normalize_embeddings)[0]
        texts = list(sentences)
        if not texts:
            return []
        if len(texts) <= batch_size:
            return self._encode_batch(texts, normalize_embeddings=normalize_embeddings)
        import numpy as np

        parts = [
            self._encode_batch(texts[i : i + batch_size], normalize_embeddings=normalize_embeddings)
            for i in range(0, len(texts), batch_size)
        ]
        return np.vstack(parts)


def _try_load_direct_bert_encoder(model_source: str) -> _DirectSafetensorsBertEncoder | None:
    """Load a standard Bert+MeanPooling safetensors snapshot without transformers."""

    st_mod = sys.modules.get("sentence_transformers")
    if st_mod is not None and getattr(st_mod, "__file__", None) is None:
        return None

    root = Path(model_source)
    if not root.is_dir():
        return None
    config_file = root / "config.json"
    weights_file = root / "model.safetensors"
    tokenizer_file = root / "tokenizer.json"
    modules_file = root / "modules.json"
    if not (
        config_file.is_file()
        and weights_file.is_file()
        and tokenizer_file.is_file()
        and modules_file.is_file()
    ):
        return None

    try:
        cfg = json.loads(config_file.read_text(encoding="utf-8"))
        modules = json.loads(modules_file.read_text(encoding="utf-8"))
    except Exception:
        return None

    if (
        not isinstance(cfg, dict)
        or cfg.get("model_type") != "bert"
        or cfg.get("hidden_act") != "gelu"
        or cfg.get("position_embedding_type", "absolute") != "absolute"
    ):
        return None
    num_layers = int(cfg.get("num_hidden_layers") or 0)
    num_heads = int(cfg.get("num_attention_heads") or 0)
    hidden_size = int(cfg.get("hidden_size") or 0)
    if num_layers <= 0 or num_heads <= 0 or hidden_size <= 0 or hidden_size % num_heads != 0:
        return None
    layer_norm_eps = float(cfg.get("layer_norm_eps", 1e-12))

    _TRANSFORMER_MODULE_TYPES = {
        "sentence_transformers.models.Transformer",
        "sentence_transformers.base.modules.transformer.Transformer",
    }
    _POOLING_MODULE_TYPES = {
        "sentence_transformers.models.Pooling",
        "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
    }
    if (
        not isinstance(modules, list)
        or len(modules) != 2
        or modules[0].get("type") not in _TRANSFORMER_MODULE_TYPES
        or modules[0].get("path") != ""
        or modules[1].get("type") not in _POOLING_MODULE_TYPES
    ):
        return None
    pool_cfg_file = root / str(modules[1].get("path") or "") / "config.json"
    if not pool_cfg_file.is_file():
        return None
    try:
        pool_cfg = json.loads(pool_cfg_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(pool_cfg, dict):
        return None
    is_mean_v5 = pool_cfg.get("pooling_mode") == "mean"
    is_mean_legacy = bool(pool_cfg.get("pooling_mode_mean_tokens")) and not any(
        pool_cfg.get(k)
        for k in (
            "pooling_mode_cls_token",
            "pooling_mode_max_tokens",
            "pooling_mode_mean_sqrt_len_tokens",
            "pooling_mode_weightedmean_tokens",
            "pooling_mode_lasttoken",
        )
    )
    if not (is_mean_v5 or is_mean_legacy):
        return None

    tokenizer = _load_shared_tokenizer(tokenizer_file)
    if not isinstance(tokenizer, _CompactUnigramTokenizer):
        return None

    max_seq_length = tokenizer.max_length
    sb_cfg_file = root / "sentence_bert_config.json"
    if sb_cfg_file.is_file():
        try:
            sb_cfg = json.loads(sb_cfg_file.read_text(encoding="utf-8"))
            if isinstance(sb_cfg, dict):
                if sb_cfg.get("do_lower_case"):
                    return None
                if isinstance(sb_cfg.get("max_seq_length"), int) and sb_cfg["max_seq_length"] > 0:
                    max_seq_length = int(sb_cfg["max_seq_length"])
        except Exception:
            return None

    configure_default_cpu_thread_env()
    try:
        import torch
        from safetensors import safe_open
    except ImportError:
        return None

    _configure_embedding_cpu_threads()
    try:
        safe_handle = safe_open(str(weights_file), framework="pt", device="cpu")
        available = set(safe_handle.keys())
        required = {
            "embeddings.word_embeddings.weight",
            "embeddings.position_embeddings.weight",
            "embeddings.token_type_embeddings.weight",
            "embeddings.LayerNorm.weight",
            "embeddings.LayerNorm.bias",
        }
        for i in range(num_layers):
            p = f"encoder.layer.{i}."
            required.update((
                p + "attention.self.query.weight",
                p + "attention.self.query.bias",
                p + "attention.self.key.weight",
                p + "attention.self.key.bias",
                p + "attention.self.value.weight",
                p + "attention.self.value.bias",
                p + "attention.output.dense.weight",
                p + "attention.output.dense.bias",
                p + "attention.output.LayerNorm.weight",
                p + "attention.output.LayerNorm.bias",
                p + "intermediate.dense.weight",
                p + "intermediate.dense.bias",
                p + "output.dense.weight",
                p + "output.dense.bias",
                p + "output.LayerNorm.weight",
                p + "output.LayerNorm.bias",
            ))
        if not required.issubset(available):
            return None
        tensors = {k: safe_handle.get_tensor(k) for k in required}
    except Exception:
        return None

    return _DirectSafetensorsBertEncoder(
        torch_mod=torch,
        safe_handle=safe_handle,
        tensors=tensors,
        tokenizer=tokenizer,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_size=hidden_size,
        layer_norm_eps=layer_norm_eps,
        max_seq_length=max_seq_length,
    )


def _serialized_encoder(method):
    @wraps(method)
    def guarded(*args, **kwargs):
        with _ENCODER_LOCK:
            return method(*args, **kwargs)
    return guarded


class EncodedVector(list[float]):
    """An embedding and the encoder space that produced its coordinates."""

    def __init__(self, values: Iterable[float], encoder_id: str):
        super().__init__(values)
        self.encoder_id = encoder_id


def copy_vector(values: Iterable[float]) -> list[float]:
    if isinstance(values, EncodedVector):
        return EncodedVector(values, values.encoder_id)
    return list(values)


class LocalEmbeddingModel:
    """Lazy local sentence-transformers encoder with a deterministic fallback.

    The public class name is kept for compatibility with existing callers. It
    loads a configured sentence-transformers model only when it resolves to a
    local path or existing local cache. Missing dependencies, uncached model
    names, or load failures fall back to a Unicode-aware hashed encoder without
    network access.
    """

    def __init__(
        self,
        dimensions: int | None = None,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        backend: str | None = None,
    ) -> None:
        if dimensions is not None and dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = int(dimensions or EMBEDDING_DIMENSIONS)
        self.model_name = model_name
        configured_backend = backend or os.environ.get("LIVING_MEMORY_EMBEDDING_BACKEND") or "auto"
        self._backend = configured_backend.lower()
        self._model: Any | None = None
        self._load_attempted = False

    @_serialized_encoder
    def embed(self, text: str) -> list[float]:
        model = self._sentence_transformer()
        if model is None:
            return EncodedVector(_embed_hash(text, self.dimensions), f"hash:{self.dimensions}")

        try:
            vector = _encode_sentence_transformer(model, text)
        except Exception as exc:  # pragma: no cover - depends on optional backend behavior
            self._warn_fallback("sentence-transformers encode failed", exc)
            self._model = None
            self._backend = "hash"
            return EncodedVector(_embed_hash(text, self.dimensions), f"hash:{self.dimensions}")

        return self._normalize_embedding(vector)

    @_serialized_encoder
    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed one operation's texts in order, using the encoder's batch size.

        An empty batch does not load the model. Backends that reject batches
        use the scalar path, including its transition to hash on encode failure.
        """

        if not texts:
            return []
        model = self._sentence_transformer()
        if model is not None:
            try:
                vectors = _encode_sentence_transformer(model, list(texts))
            except Exception:
                _LOG.debug("batch encode unavailable; using scalar encoding", exc_info=True)
            else:
                for index, vector in enumerate(vectors):
                    vectors[index] = self._normalize_embedding(vector)
                return vectors
        return [self.embed(text) for text in texts]

    def _normalize_embedding(self, vector: list[float]) -> list[float]:
        if vector:
            self.dimensions = len(vector)
            values = _normalize(vector)
        else:
            values = [0.0] * self.dimensions
        return EncodedVector(values, f"st:{self.model_name}:{self.dimensions}")

    @_serialized_encoder
    def warmup(self) -> None:
        """Pre-load the underlying model to avoid latency on the first query."""
        self._sentence_transformer()

    @_serialized_encoder
    def encoder_id(self) -> str:
        """Name the encoder ``embed`` uses right now, for keying cached vectors.

        The model name alone is not enough: an unavailable model silently
        falls back to the hashed encoder, whose vectors mean something else.
        """

        if self._sentence_transformer() is None:
            return f"hash:{self.dimensions}"
        return f"st:{self.model_name}:{self.dimensions}"

    @_serialized_encoder
    def _sentence_transformer(self) -> Any | None:
        if self._backend in _HASH_BACKENDS:
            return None
            
        cache_key = (self.model_name, self._backend)
        if cache_key in _MODEL_CACHE:
            self._model = _MODEL_CACHE[cache_key]
            self._load_attempted = True
            dimension = _model_embedding_dimension(self._model)
            if dimension:
                self.dimensions = dimension
            return self._model

        if self._load_attempted:
            return self._model

        self._load_attempted = True
        model_source = self.model_name
        enforce_offline = self._backend not in _ONLINE_BACKENDS
        if enforce_offline:
            local_source = _resolve_local_model_source(self.model_name)
            if local_source is None:
                if _sentence_transformers_installed():
                    _LOG.debug(
                        "embedding model %r is not present locally; using hash-based fallback",
                        self.model_name,
                    )
                else:
                    self._warn_fallback("sentence-transformers is not installed")
                return None
            model_source = local_source

        configure_non_tty_progress_bars()
        direct = _try_load_direct_bert_encoder(model_source)
        if direct is not None:
            self._model = direct
            dimension = _model_embedding_dimension(self._model)
            if dimension:
                self.dimensions = dimension
            _MODEL_CACHE[cache_key] = self._model
            trim_process_heap()
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            self._warn_fallback("sentence-transformers is not installed", exc)
            return None

        configure_non_tty_progress_bars()
        _configure_embedding_cpu_threads()
        try:
            if enforce_offline:
                with _offline_model_loading():
                    self._model = SentenceTransformer(model_source)
            else:
                self._model = SentenceTransformer(model_source)
            dimension = _model_embedding_dimension(self._model)
            if dimension:
                self.dimensions = dimension
            _MODEL_CACHE[cache_key] = self._model
            trim_process_heap()
        except Exception as exc:  # pragma: no cover - depends on local model cache/network
            self._warn_fallback(f"could not load embedding model {model_source!r}", exc)
            self._model = None
        return self._model

    def _warn_fallback(self, reason: str, exc: BaseException | None = None) -> None:
        key = f"{self.model_name}:{reason}"
        if key in _WARNED_FALLBACKS:
            return
        _WARNED_FALLBACKS.add(key)
        if exc is None:
            _LOG.warning("%s; using hash-based multilingual fallback embeddings", reason)
            return
        _LOG.warning(
            "%s; using hash-based multilingual fallback embeddings",
            reason,
            exc_info=(type(exc), exc, exc.__traceback__),
        )


def _stderr_is_tty() -> bool:
    stream = sys.stderr
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except Exception:
        return False


def configure_non_tty_progress_bars() -> bool:
    """Suppress HuggingFace/transformers/tqdm progress bars when stderr is not a TTY.

    Prevents carriage-return progress output (such as ``Loading weights:``) from
    being stored as binary blobs in systemd journald or non-interactive logs,
    while preserving interactive terminal bars and explicit operator env overrides.
    Returns True when non-TTY suppression is active.
    """

    if _stderr_is_tty():
        return False
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1":
        hf_utils = sys.modules.get("huggingface_hub.utils")
        disable_hf = getattr(hf_utils, "disable_progress_bars", None)
        if callable(disable_hf):
            try:
                disable_hf()
            except Exception:
                pass
        t_logging = sys.modules.get("transformers.utils.logging")
        disable_t = getattr(t_logging, "disable_progress_bar", None)
        if callable(disable_t):
            try:
                disable_t()
            except Exception:
                pass
    return True


def _parse_positive_thread_count(raw: str) -> int | None:
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


_MALLOC_TRIM_FN: Any = None
_MALLOC_TRIM_INITIALIZED = False
_BLAS_THREADS_CONFIGURED = False
_APPLIED_DEFAULT_THREAD_ENV: dict[str, str] = {}


def trim_process_heap() -> None:
    """Return freed glibc heap arenas to the OS on Linux after bulk allocations."""

    global _MALLOC_TRIM_FN, _MALLOC_TRIM_INITIALIZED
    if sys.platform != "linux":
        return
    if not _MALLOC_TRIM_INITIALIZED:
        _MALLOC_TRIM_INITIALIZED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _MALLOC_TRIM_FN = fn
        except OSError:
            _MALLOC_TRIM_FN = None
    if _MALLOC_TRIM_FN is not None:
        try:
            _MALLOC_TRIM_FN(0)
        except Exception:
            pass


def _has_operator_thread_env() -> bool:
    for name in _OPERATOR_THREAD_ENV_VARS:
        value = (os.environ.get(name) or "").strip()
        if value and _APPLIED_DEFAULT_THREAD_ENV.get(name) != value:
            return True
    return False


def _resolve_cpu_thread_policy(*, warn_invalid: bool = True) -> tuple[int | None, bool]:
    """Return ``(explicit_threads, operator_managed)`` for CPU thread bounding."""

    raw_override = os.environ.get(_EMBEDDING_THREADS_ENV_VAR)
    if raw_override is not None and raw_override.strip():
        requested = _parse_positive_thread_count(raw_override.strip())
        if requested is not None:
            return requested, False
        if warn_invalid:
            _LOG.warning(
                "ignoring invalid %s=%r; applying default CPU thread policy",
                _EMBEDDING_THREADS_ENV_VAR,
                raw_override,
            )
    if _has_operator_thread_env():
        return None, True
    return None, False


def configure_default_cpu_thread_env() -> int | None:
    """Seed BLAS/OpenMP thread-count env defaults before importing NumPy or PyTorch.

    OpenBLAS spawns ``nproc`` worker pthreads at ``import numpy`` time if
    ``OPENBLAS_NUM_THREADS`` / ``OMP_NUM_THREADS`` are unset; later runtime calls
    such as ``threadpoolctl`` only lower active concurrency without reaping those
    pthreads. Setting defaults here before NumPy/PyTorch load avoids both the
    excess threads and per-thread glibc malloc arenas, while leaving any explicit
    operator thread variables untouched.
    """

    explicit, operator_managed = _resolve_cpu_thread_policy(warn_invalid=False)
    if operator_managed:
        return None
    target = explicit if explicit is not None else DEFAULT_EMBEDDING_CPU_THREADS
    target_str = str(target)
    for name in _DEFAULT_THREAD_ENV_VARS:
        if not (os.environ.get(name) or "").strip():
            os.environ[name] = target_str
            _APPLIED_DEFAULT_THREAD_ENV[name] = target_str
    return target


def _resolve_interop_thread_override(*, warn_invalid: bool = True) -> int | None:
    for env_var in _EMBEDDING_INTEROP_THREADS_ENV_VARS:
        raw = os.environ.get(env_var)
        if raw is None or not raw.strip():
            continue
        requested = _parse_positive_thread_count(raw.strip())
        if requested is not None:
            return requested
        if warn_invalid:
            _LOG.warning(
                "ignoring invalid %s=%r; applying default inter-op thread bound (%d)",
                env_var,
                raw,
                DEFAULT_EMBEDDING_INTEROP_THREADS,
            )
        return None
    return None


def _configure_torch_interop_threads(torch: Any, *, warn_invalid: bool = True) -> None:
    """Bound PyTorch inter-op parallelism (which ignores OMP_NUM_THREADS)."""

    set_interop = getattr(torch, "set_num_interop_threads", None)
    if not callable(set_interop):
        return
    get_interop = getattr(torch, "get_num_interop_threads", None)
    current = int(get_interop()) if callable(get_interop) else None
    requested = _resolve_interop_thread_override(warn_invalid=warn_invalid)
    if requested is not None:
        target = requested
    elif current is not None:
        target = min(current, DEFAULT_EMBEDDING_INTEROP_THREADS)
    else:
        target = DEFAULT_EMBEDDING_INTEROP_THREADS
    if target > 0 and (current is None or target != current):
        try:
            set_interop(target)
        except RuntimeError:
            # PyTorch forbids changing inter-op threads once already configured
            # or after parallel work has started; treat as a benign no-op.
            pass


def _configure_blas_cpu_threads(
    *, explicit: int | None = None, operator_managed: bool = False, force: bool = False,
) -> None:
    """Cap NumPy/OpenBLAS thread pools under the same policy as PyTorch threads.

    Prevents 16-thread OpenBLAS pthread spin-barrier convoying on small per-scope
    chunk/anchor matrix-vector products without overriding explicit operator env vars.
    """

    global _BLAS_THREADS_CONFIGURED
    if _BLAS_THREADS_CONFIGURED and not force:
        return
    if not force:
        explicit, operator_managed = _resolve_cpu_thread_policy(warn_invalid=False)
    if operator_managed:
        _BLAS_THREADS_CONFIGURED = True
        return
    try:
        import threadpoolctl  # type: ignore[import-not-found]
    except ImportError:
        _BLAS_THREADS_CONFIGURED = True
        return
    try:
        controller = threadpoolctl.ThreadpoolController()
        for lib in controller.lib_controllers:
            if lib.user_api != "blas":
                continue
            current = int(lib.num_threads)
            target = explicit if explicit is not None else min(current, DEFAULT_EMBEDDING_CPU_THREADS)
            if target > 0 and target != current:
                lib.set_num_threads(target)
        _BLAS_THREADS_CONFIGURED = True
    except Exception:
        return


def _configure_embedding_cpu_threads() -> None:
    """Bound PyTorch intra-op/inter-op and BLAS CPU threads before loading a local encoder.

    Respects explicit ``LIVING_MEMORY_EMBEDDING_THREADS`` or operator OpenMP/BLAS
    thread variables for intra-op threads and ``LIVING_MEMORY_EMBEDDING_INTEROP_THREADS`` /
    ``TORCH_NUM_INTEROP_THREADS`` for PyTorch inter-op threads; otherwise caps
    defaults to ``DEFAULT_EMBEDDING_CPU_THREADS`` (2) and
    ``DEFAULT_EMBEDDING_INTEROP_THREADS`` (1).
    """

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure_default_cpu_thread_env()

    torch = sys.modules.get("torch")
    if torch is None:
        if getattr(sys.modules.get("sentence_transformers"), "__file__", None) is None:
            return
        try:
            import torch as imported_torch
        except ImportError:
            return
        torch = imported_torch

    _configure_torch_interop_threads(torch, warn_invalid=True)

    requested, operator_managed = _resolve_cpu_thread_policy(warn_invalid=True)
    if requested is not None:
        torch.set_num_threads(requested)
        _configure_blas_cpu_threads(explicit=requested, operator_managed=False, force=True)
        return

    if operator_managed:
        return

    current = int(torch.get_num_threads())
    target = min(current, DEFAULT_EMBEDDING_CPU_THREADS)
    if target > 0 and target != current:
        torch.set_num_threads(target)
    _configure_blas_cpu_threads(explicit=None, operator_managed=False, force=True)


def _model_embedding_dimension(model: Any) -> int | None:
    getter = getattr(model, "get_embedding_dimension", None)
    if not callable(getter):
        getter = getattr(model, "get_sentence_embedding_dimension", None)
    if not callable(getter):
        return None
    dimension = getter()
    return int(dimension) if dimension else None


def _sentence_transformers_installed() -> bool:
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except (ImportError, ValueError):
        return "sentence_transformers" in sys.modules


def _resolve_local_model_source(model_name: str) -> str | None:
    model_path = Path(model_name).expanduser()
    if model_path.exists():
        return str(model_path)
    if _looks_like_path(model_name):
        return None

    return _cached_sentence_transformer_path(model_name) or _cached_huggingface_snapshot(model_name)


def _looks_like_path(model_name: str) -> bool:
    if model_name.startswith(("~", ".")):
        return True
    if os.path.isabs(model_name):
        return True
    if os.altsep is not None and os.altsep in model_name:
        return True
    if os.sep in model_name:
        return len([part for part in model_name.split(os.sep) if part]) > 2
    return False


def _cached_sentence_transformer_path(model_name: str) -> str | None:
    candidates: list[Path] = []
    cache_root = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
    cache_roots = [Path(cache_root).expanduser()] if cache_root else []
    cache_roots.append(Path.home() / ".cache" / "torch" / "sentence_transformers")

    names = {
        model_name,
        model_name.replace("/", "_"),
        model_name.split("/")[-1],
    }
    if "/" not in model_name:
        names.add(f"sentence-transformers_{model_name}")

    for root in cache_roots:
        for name in names:
            candidates.append(root / name)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _cached_huggingface_snapshot(model_name: str) -> str | None:
    for repo_id in _candidate_repo_ids(model_name):
        for hub_cache in _huggingface_cache_roots():
            model_cache = hub_cache / f"models--{repo_id.replace('/', '--')}"
            snapshot = _snapshot_from_refs(model_cache) or _newest_snapshot(model_cache)
            if snapshot is not None:
                return str(snapshot)
    return None


def _candidate_repo_ids(model_name: str) -> list[str]:
    repo_ids = [model_name]
    if "/" not in model_name:
        repo_ids.append(f"sentence-transformers/{model_name}")
    return repo_ids


def _huggingface_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_var in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(env_var)
        if value:
            roots.append(Path(value).expanduser())

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    roots.append(hf_home / "hub")

    unique_roots: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            unique_roots.append(root)
            seen.add(root)
    return unique_roots


def _snapshot_from_refs(model_cache: Path) -> Path | None:
    refs_dir = model_cache / "refs"
    for ref_name in ("main", "master"):
        ref_file = refs_dir / ref_name
        if not ref_file.exists():
            continue
        revision = ref_file.read_text(encoding="utf-8").strip()
        snapshot = model_cache / "snapshots" / revision
        if snapshot.exists():
            return snapshot
    return None


def _newest_snapshot(model_cache: Path) -> Path | None:
    snapshots_dir = model_cache / "snapshots"
    if not snapshots_dir.exists():
        return None

    snapshots = [path for path in snapshots_dir.iterdir() if path.is_dir()]
    if not snapshots:
        return None
    return max(snapshots, key=lambda path: path.stat().st_mtime)


@contextmanager
def _offline_model_loading() -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in _OFFLINE_ENV_VARS}
    for name in _OFFLINE_ENV_VARS:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def tokenize(text: str, *, evidence: bool = False, retain_details: bool = False) -> list[str]:
    """Normalize Unicode terms with shared splitting, synonyms and stemming.

    Evidence keeps specific terms, numbers and conditions. Search projects
    those terms onto shared features only after canonicalization.
    Anchor discovery retains numbers and conditions with ``retain_details``
    while using the same feature projection as the compact hash tokenizer.
    Both modes reuse bounded, immutable canonical results keyed by effective
    Cyrillic policy; text bodies and output lists are never cached.
    """

    if evidence:
        text = _evidence_text(text)
    terms = _canonical_tokens(_raw_tokens(text), retain_details=evidence or retain_details)
    if evidence:
        return list(terms)
    return [_SEARCH_FEATURES.get(term, term) for term in terms]


def surface_words(text: str) -> list[str]:
    """Ordered spellings for literal matches and adjacent word pairs."""
    return [word.casefold() for word in _TOKEN_RE.findall(text.replace("_", " "))]


def trigger_title(text: str, *, cyrillic: bool | None = None) -> tuple[str, ...]:
    """Keep ordered operands and direction words, even when search skips them."""
    return tuple(
        word if word in _EVIDENCE_STOP_WORDS else
        _canonical_token(word) if cyrillic is None else _canonical_token_for_policy(word, cyrillic)
        for word in _raw_tokens(_evidence_text(text))
    )


def distinct_evidence_tokens(text: str, *, cyrillic: bool | None = None) -> set[str]:
    """Canonical evidence terms, processing each distinct surface form once."""
    forms = set(_raw_tokens(_evidence_text(text)))
    return set(_canonical_tokens(forms, retain_details=True, cyrillic=cyrillic))


def _raw_tokens(text: str) -> list[str]:
    separated = _CAMEL_CASE_RE.sub(r"\1 \2", text)
    separated = separated.replace("_", " ").replace("-", " ").replace("/", " ").replace(".", " ")
    normalized = separated.lower().replace("ё", "е")
    return _TOKEN_RE.findall(normalized)


def _canonical_tokens(
    raw_tokens: Iterable[str],
    *,
    retain_details: bool,
    cyrillic: bool | None = None,
) -> Iterator[str]:
    stop_words = _EVIDENCE_STOP_WORDS if retain_details else _STOP_WORDS
    canonical_fn = _canonical_token
    if canonical_fn is _DEFAULT_CANONICAL_TOKEN:
        if cyrillic is None:
            cyrillic = cyrillic_stem_enabled()
        cached = _canonical_token_cached
        uncached = cached.__wrapped__
        max_len = _CANONICAL_TOKEN_MAX_LENGTH
        for token in raw_tokens:
            if token in stop_words or (not retain_details and token.isdigit()):
                continue
            canonical = cached(token, cyrillic) if len(token) <= max_len else uncached(token, cyrillic)
            if canonical and canonical not in stop_words:
                yield canonical
        return
    for token in raw_tokens:
        if token in stop_words or (not retain_details and token.isdigit()):
            continue
        canonical = canonical_fn(token)
        if canonical and canonical not in stop_words:
            yield canonical


def _filter_content_terms(raw_terms: Iterable[str], *, min_length: int = 1) -> list[str]:
    """Keep unstemmed lowercase word terms accepted by default ``tokenize``."""
    stop_words = _STOP_WORDS
    cyrillic = cyrillic_stem_enabled()
    cached = _canonical_token_cached
    uncached = cached.__wrapped__
    max_len = _CANONICAL_TOKEN_MAX_LENGTH
    kept: list[str] = []
    for raw in raw_terms:
        if len(raw) < min_length:
            continue
        norm = raw.replace("ё", "е") if "ё" in raw else raw
        if norm in stop_words or norm.isdigit():
            continue
        canonical = cached(norm, cyrillic) if len(norm) <= max_len else uncached(norm, cyrillic)
        if canonical and canonical not in stop_words:
            kept.append(raw)
    return kept


def repair_search_terms(query: str) -> str:
    """Surface forms of the fallback encoder's features for source discovery."""
    tokens = set(tokenize(query))
    return " ".join(form for form, canonical in _SYNONYMS.items() if canonical in tokens)


def cosine_similarity(left: Iterable[float] | None, right: Iterable[float] | None) -> float:
    """Compute cosine similarity for two embedding vectors."""

    if left is None or right is None:
        return 0.0

    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for left_value, right_value in zip(left, right, strict=False):
        left_float = float(left_value)
        right_float = float(right_value)
        dot += left_float * right_float
        left_norm += left_float * left_float
        right_norm += right_float * right_float

    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def _encode_sentence_transformer(
    model: Any, text: str | list[str]
) -> list[float] | list[list[float]]:
    try:
        vector = model.encode(text, normalize_embeddings=True)
    except TypeError:
        vector = model.encode(text)
    values = vector.tolist() if hasattr(vector, "tolist") else vector
    if isinstance(text, list):
        if len(values) != len(text):
            raise ValueError("batch encoder must return one vector per text")
        return [[float(value) for value in row] for row in values]
    if values and isinstance(values[0], list):
        values = values[0]
    return [float(value) for value in values]


def _embed_hash(text: str, dimensions: int) -> list[float]:
    tokens = tokenize(text)
    if not tokens:
        return [0.0] * dimensions

    vector = [0.0] * dimensions
    for token in tokens:
        _add_feature(vector, f"tok:{token}", 1.0)
        stem = _stem(token)
        if stem != token:
            _add_feature(vector, f"stem:{stem}", 0.55)

    for left, right in zip(tokens, tokens[1:]):
        _add_feature(vector, f"bi:{left}:{right}", 0.6)

    compact = "".join(tokens)
    if len(compact) >= 4:
        for size in (3, 4):
            for index in range(max(0, len(compact) - size + 1)):
                _add_feature(vector, f"char:{compact[index:index + size]}", 0.08)

    return _normalize(vector)


# Bound retained token text as well as entry count. Longer identifiers still
# normalize in full, but do not occupy the process-local reuse cache.
_CANONICAL_TOKEN_MAX_LENGTH = 128


def _canonical_token_for_policy(token: str, cyrillic: bool) -> str:
    if len(token) <= _CANONICAL_TOKEN_MAX_LENGTH:
        return _canonical_token_cached(token, cyrillic)
    return _canonical_token_cached.__wrapped__(token, cyrillic)


def _canonical_token(token: str) -> str:
    return _canonical_token_for_policy(token, cyrillic_stem_enabled())


_DEFAULT_CANONICAL_TOKEN = _canonical_token


@lru_cache(maxsize=16384)
def _canonical_token_cached(token: str, cyrillic: bool) -> str:
    """Canonical form under an explicit policy, independent of environment."""

    direct = _TERM_FORMS.get(token)
    if direct is not None:
        return direct
    stemmed = _stem(token, cyrillic=cyrillic)
    canonical = _TERM_FORMS.get(stemmed)
    if canonical is None and cyrillic:
        canonical = _CYRILLIC_STEM_FORMS.get(stemmed)
    return stemmed if canonical is None else canonical


def _stem(token: str, *, cyrillic: bool | None = None) -> str:
    if len(token) <= 3:
        return token
    if _is_latin_token(token):
        for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                return token[: -len(suffix)]
        return token
    if cyrillic is None:
        cyrillic = cyrillic_stem_enabled()
    if cyrillic and _is_russian_token(token):
        return _stem_russian(token)
    return token


def _is_latin_token(token: str) -> bool:
    return all(("a" <= char <= "z") or char.isdigit() for char in token)


def _add_feature(vector: list[float], feature: str, weight: float) -> None:
    digest = blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    bucket = value % len(vector)
    sign = 1.0 if (value >> 63) == 0 else -1.0
    vector[bucket] += sign * weight


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0.0:
        return vector
    return [value / norm for value in vector]
