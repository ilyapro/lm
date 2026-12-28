"""Regression tests for query-targeted lexical matching and zero-copy broad vector scoring."""

from __future__ import annotations

from math import sqrt
import pytest

from fixture_vectors import FIXTURE_SPACE, fixture_vector
from living_memory import embeddings, retrieval
from living_memory.retrieval import MemoryRecallService, _LexicalMatcher, _lexical_support, _lexical_terms
from living_memory.scope import ScopePlan, resolve_scope
from living_memory.storage import MemoryStore, pack_chunk_embedding
from test_retrieval_chunk_maxpool import put_chunks


def _reference_lexical_support(query_terms: set[str], content: str) -> float:
    if not query_terms or not content:
        return 0.0
    return len(query_terms.intersection(_lexical_terms(content))) / len(query_terms)


def _reference_matched_terms(query_terms: set[str], content: str) -> set[str]:
    if not query_terms or not content:
        return set()
    return set(query_terms.intersection(_lexical_terms(content)))


_CORPUS_BODIES = [
    "",
    "   ",
    "the and or in of и в на",
    "если не готово без до при миграции базы данных",
    "Ёлка елка ЁЖ ёлка-тест миграциями схемой сбоем ошибкой",
    "camelCaseIdentifier HTTPServerError auTh mySchema databaseSchema TraceInspectorPanel",
    "src/living_memory/retrieval.py HTTP_429 issue-7319 _collect_bm25 foo_bar_baz _foo_bar",
    "auth authenticate authenticating authorization authoring database data db postgres postgresql sqlite",
    "fail failure failed failing error exception bug outage incident timeout latency slow",
    "foo-Straße Straße İstanbul İ_test İndex aΣ.b ΑΒΣ Σσς 中文 Δelta-7 ǰ-test",
    "базой база базы базе базу бд кэша кеш развертывании деплоя релиза таймаут задержкой",
    "подтверждено пользователей окружение продакшен настройка конфигурацией тестирование",
    "a-foo_bar --foo_bar foo_bar-- foo_bar-a foo_bar_ a__b -foo_bar foo_bar-",
    "_foo __foo a-_collect_bm25 a__collect_bm25 _collect_bm25 a-b-c a.b/c",
    "123 429 v2 x86_64-linux-gnu 01M9GF3MNGVBBD8Z8075WEM7G5",
    "mixed-script abcдеф тест123 recall_map_v2_абв1",
]

_CORPUS_QUERIES = [
    "",
    "the and и в",
    "data database",
    "auth authentication authorization",
    "fail failure bug error ошибка сбой падение",
    "база данных бд миграция схема",
    "если не готово без при",
    "ёлка ёлка-тест елка",
    "camel case identifier httpserver error schema",
    "src/living_memory/retrieval.py HTTP_429 issue-7319",
    "foo_bar a__b _foo __foo _collect_bm25 b-c a.b",
    "foo-strasse strasse istanbul aς",
    "кэш конфигурация деплой таймаут",
    "123 429 01M9GF3MNGVBBD8Z8075WEM7G5",
    "abcдеф тест123 recall_map_v2_абв1",
    "подтверждение пользователь настройка",
]


@pytest.mark.parametrize("stemming", ["on", "off"])
def test_lexical_matcher_exact_parity_across_corpus_and_policy(monkeypatch, stemming):
    monkeypatch.setenv(embeddings.CYRILLIC_STEM_ENV_VAR, stemming)
    embeddings.reset_cyrillic_stem_cache()
    try:
        for query in _CORPUS_QUERIES:
            query_terms = _lexical_terms(query)
            matcher = _LexicalMatcher(query_terms)
            for body in _CORPUS_BODIES:
                assert matcher.matched_terms(body) == _reference_matched_terms(query_terms, body), (
                    f"stemming={stemming} query={query!r} body={body!r}"
                )
                expected_support = _reference_lexical_support(query_terms, body)
                assert matcher.support(body) == expected_support
                assert _lexical_support(query_terms, body) == expected_support
    finally:
        embeddings.reset_cyrillic_stem_cache()


def test_lexical_matcher_shared_prefix_does_not_exit_early():
    # "data" is a strict prefix of "database"; matching "data" first must not
    # stop scanning before "database" appears later in the same body.
    query_terms = _lexical_terms("data database")
    matcher = _LexicalMatcher(query_terms)
    assert matcher.matched_terms("raw data precedes database") == {"data", "database"}
    assert matcher.support("raw data precedes database") == 1.0
    assert matcher.matched_terms("only raw data here") == {"data"}
    assert matcher.support("only raw data here") == 0.5
    assert matcher.matched_terms("only database here") == {"database"}
    assert matcher.support("only database here") == 0.5

    # Same for Russian stem subsumption ("баз" prefix covers both "баз" and "database").
    embeddings.reset_cyrillic_stem_cache()
    ru_terms = {"баз", "database"}
    ru_matcher = _LexicalMatcher(ru_terms)
    assert ru_matcher.matched_terms("база и базой") == {"database"}
    assert ru_matcher.matched_terms("база и postgres") == {"database"}


def test_lexical_matcher_prepares_each_minimal_prefix_once(monkeypatch):
    terms = _lexical_terms("alpha alphabet alphanumeric beta betamax data database ёлка")
    calls = []
    canonical = retrieval._canonical_token_for_policy

    def counted(token, cyrillic):
        calls.append(token)
        return canonical(token, cyrillic)

    monkeypatch.setattr(retrieval, "_canonical_token_for_policy", counted)
    matcher = _LexicalMatcher(terms)
    assert calls.count("alpha") == calls.count("beta") == calls.count("data") == 1
    assert not {"alphabet", "alphanumeric", "betamax", "database"}.intersection(calls)
    assert len(calls) == len(set(calls))
    for body in ("alpha alphabet alphanumeric beta betamax data db", "ёлка data database beta"):
        assert matcher.matched_terms(body) == _reference_matched_terms(terms, body)


def test_lexical_matcher_handles_arbitrary_manual_query_terms():
    # Callers may pass arbitrary sets to _lexical_support, including stop words,
    # uppercase strings, spaces, punctuation, or empty strings.
    weird_terms = {"", "the", "Foo", "foo bar", "a!b", "database", "ёлка", "foo_bar"}
    matcher = _LexicalMatcher(weird_terms)
    for body in ("", "the Foo foo bar a!b postgres ёлка foo_bar", "db foo_bar_baz", "İ postgres"):
        assert matcher.matched_terms(body) == _reference_matched_terms(weird_terms, body)
        assert matcher.support(body) == _reference_lexical_support(weird_terms, body)


def test_lexical_matcher_camelcase_interior_split_and_unicode_fallback():
    # "auTh" splits into ["au", "th"], so prefix "auth" must not match it,
    # while a later real "auth" token must still be found.
    matcher = _LexicalMatcher({"authentication"})
    assert matcher.matched_terms("auTh") == set()
    assert matcher.matched_terms("auTh then auth") == {"authentication"}
    assert matcher.matched_terms("aBab") == set()

    # Length-changing lower() (İ -> i\u0307) and Greek final-sigma separator (aΣ.b)
    # must match reference _lexical_terms exactly via fallback.
    istanbul_terms = _lexical_terms("İstanbul")
    assert _LexicalMatcher(istanbul_terms).matched_terms("Visit İstanbul today") == istanbul_terms

    sigma_terms = _lexical_terms("aΣ.b")
    assert _LexicalMatcher(sigma_terms).matched_terms("prefix aΣ.b suffix") == sigma_terms


def test_lexical_matcher_fast_path_skips_full_body_tokenization(monkeypatch):
    # On normal ASCII/RU bodies, _LexicalMatcher must not invoke distinct_evidence_tokens.
    called = []
    original = retrieval.distinct_evidence_tokens

    def spy(text):
        called.append(text)
        return original(text)

    query_terms = _lexical_terms("database migration retrieval.py")
    matcher = _LexicalMatcher(query_terms)
    monkeypatch.setattr(retrieval, "distinct_evidence_tokens", spy)
    assert matcher.support("PostgreSQL schema migration in src/living_memory/retrieval.py") > 0.0
    assert matcher.support("Совсем другой документ без совпадений по теме") == 0.0
    assert called == []

    # Length-changing Unicode (İ) still falls back safely.
    assert matcher.support("İstanbul postgres") > 0.0
    assert called == ["İstanbul postgres"]


class _UnitEncoder:
    def embed(self, text):
        return fixture_vector([1.0, 0.0, 0.0])


def _add_node(store, node_id, scope, vector=(1.0, 0.0, 0.0)):
    return store.create_node(
        node_id=node_id,
        level="trace",
        content=f"Public specimen {node_id}",
        context={"scope": scope},
        embedding=fixture_vector(vector),
    )


def test_broad_vector_scoring_is_zero_copy_and_allocates_no_corpus_matrix(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    with MemoryStore(tmp_path / "zero_copy.sqlite3") as store:
        with store.transaction():
            for i in range(60):
                scope = ("global", "project:alpha", "project:beta", "project:gamma")[i % 4]
                node = _add_node(store, f"n-{i:03}", scope)
                put_chunks(store, node.id, [[1.0, 0.0, 0.0], [0.8, 0.6, 0.0]])
        service = MemoryRecallService(store, embedder=_UnitEncoder())
        plan = resolve_scope(store=store)

        # Warm the per-scope caches and gather plan once.
        warm_blocks = service._chunk_blocks(plan, 3, FIXTURE_SPACE)
        assert len(warm_blocks) == 1
        assert warm_blocks[0].rows is None
        assert warm_blocks[0].gather_plan is not None
        assert service._chunk_gathers[3].template.rows is None

        # On a warm broad recall, no 2-D (row_count, dim) matrix may be allocated.
        allocations_2d = []
        orig_empty = np.empty

        def spy_empty(shape, *args, **kwargs):
            if isinstance(shape, tuple) and len(shape) == 2:
                allocations_2d.append(shape)
            return orig_empty(shape, *args, **kwargs)

        monkeypatch.setattr(np, "empty", spy_empty)
        discovery, lexical = service._vector_winners(
            [1.0, 0.0, 0.0], plan, FIXTURE_SPACE, 20, {"n-059"},
        )
        assert allocations_2d == []
        assert len(discovery) == 20
        assert [item[2] for item in sorted(discovery, reverse=True)] == [f"n-{i:03}" for i in range(20)]
        assert [item[2] for item in lexical] == ["n-059"]


def test_zero_copy_broad_tie_breaking_normalization_and_scope_invalidation(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    with MemoryStore(tmp_path / "broad_invariants.sqlite3") as store:
        # Interleaved scopes with exact ties and non-unit vectors in one scope.
        for i in range(12):
            scope = ("project:beta", "global", "project:alpha")[i % 3]
            vec = (3.0, 4.0, 0.0) if i == 5 else (0.6, 0.8, 0.0)
            node = _add_node(store, f"item-{i:02}", scope, vector=vec)
            put_chunks(store, node.id, [list(vec), [0.0, 1.0, 0.0]])

        service = MemoryRecallService(store, embedder=_UnitEncoder())
        plan = resolve_scope(store=store)
        query = [0.6, 0.8, 0.0]

        # Shared needs_normalization must normalize ALL scopes because item-05 has norm 5.0.
        block, = service._chunk_blocks(plan, 3, FIXTURE_SPACE)
        assert block.needs_normalization
        assert block.rows is None
        discovery, _ = service._vector_winners(query, plan, FIXTURE_SPACE, 5, set())
        ordered = sorted(discovery, reverse=True)
        # All 12 items tie at cosine 1.0 after normalization; exact global node_id order wins.
        assert [item[2] for item in ordered] == [f"item-{i:02}" for i in range(5)]
        assert all(item[0] == pytest.approx(1.0 - retrieval.LENGTH_BIAS_LOG2_COEFFICIENT) for item in ordered)

        # Updating item-05 (in project:alpha) invalidates _chunk_gathers[3] and reloads only project:alpha.
        old_layout = service._chunk_gathers[3]
        alpha_block = service._chunk_index["project:alpha"]
        beta_block = service._chunk_index["project:beta"]
        global_block = service._chunk_index["global"]
        with store.transaction():
            store.connection.execute(
                "UPDATE node_chunk_embeddings SET embedding=? WHERE node_id='item-05'",
                (pack_chunk_embedding([0.0, 1.0, 0.0]),),
            )
        reloaded_block, = service._chunk_blocks(plan, 3, FIXTURE_SPACE)
        assert service._chunk_gathers[3] is not old_layout
        assert service._chunk_index["project:alpha"] is not alpha_block
        assert service._chunk_index["project:beta"] is beta_block
        assert service._chunk_index["global"] is global_block
        assert not reloaded_block.needs_normalization

        # Verify monkeypatch intercept on service._chunk_blocks still runs on broad path.
        intercepted = []
        orig_blocks = service._chunk_blocks

        def spy_blocks(*args):
            result = orig_blocks(*args)
            intercepted.append(len(result))
            return result

        monkeypatch.setattr(service, "_chunk_blocks", spy_blocks)
        candidates = {}
        service._collect_vector(query, plan, candidates, max_results=2, encoder_id=FIXTURE_SPACE)
        assert intercepted == [1]
        assert "item-00" in candidates
