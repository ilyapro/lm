"""Bounded canonical reuse preserves tokenizer consumers and policy changes."""

import gc
import tracemalloc

import pytest

from living_memory import embeddings as e
from living_memory import recall_map, retrieval
from living_memory.scope import ScopePlan
from living_memory.storage import MemoryStore


@pytest.fixture(autouse=True)
def reset_policy(monkeypatch):
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "on")
    e.reset_cyrillic_stem_cache()
    yield
    e.reset_cyrillic_stem_cache()


def test_default_and_evidence_share_results_without_sharing_output_lists():
    text = "HTTP_429 если не готово users users базой ошибки"
    default = ["http", "готов", "user", "user", "database", "failure"]
    evidence = ["http", "429", "есл", "не", "готов", "user", "user", "database", "failure"]
    first = e.tokenize(text)
    assert first == default
    assert e._canonical_token_cached.cache_info().misses == 5
    assert e.tokenize(text, evidence=True) == evidence
    assert e._canonical_token_cached.cache_info().misses == 8
    first.clear()
    assert e.tokenize(text) == default
    assert e.tokenize(text, evidence=True) == evidence
    assert e._canonical_token_cached.cache_info().misses == 8


@pytest.mark.parametrize("switch", ["on", "off"])
def test_reuse_preserves_tokens_and_default_embedding_features(monkeypatch, switch):
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
    e.reset_cyrillic_stem_cache()
    text = " ".join(e._SYNONYMS) + " базой пользователей HTTP_429 если не готово users users"
    tokens = [e.tokenize(text, evidence=mode) for mode in (False, True)]
    vector = e._embed_hash(text, 128)
    normalize = e._canonical_token_cached.__wrapped__
    with monkeypatch.context() as patch:
        patch.setattr(e, "_canonical_token", lambda token: normalize(token, e.cyrillic_stem_enabled()))
        assert [e.tokenize(text, evidence=mode) for mode in (False, True)] == tokens
        assert e._embed_hash(text, 128) == vector


def test_policy_reset_releases_results_and_applies_each_transition(monkeypatch):
    for switch, expected in [("on", "пользовател"), ("off", "пользователей"), ("on", "пользовател")]:
        monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
        e.reset_cyrillic_stem_cache()
        assert e._canonical_token_cached.cache_info().currsize == 0
        assert e.tokenize("пользователей пользователей") == [expected, expected]
        monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "off" if switch == "on" else "on")
        assert e.tokenize("пользователей") == [expected]
        assert e._canonical_token_cached.cache_info().misses == 1


def test_cached_normalization_uses_only_its_explicit_policy(monkeypatch):
    # An in-flight call may finish after reset. Its policy stays in its key,
    # so it cannot supply the result of a later call under another policy.
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "off")
    assert e._canonical_token_cached("базой", True) == "database"
    assert e._canonical_token_cached("базой", False) == "базой"
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "on")
    e.reset_cyrillic_stem_cache()
    assert e._canonical_token_cached("базой", False) == "базой"
    assert e.tokenize("базой") == ["database"]


def test_entry_bound_evicts_without_changing_results():
    cache = e._canonical_token_cached
    limit = cache.cache_info().maxsize
    assert limit is not None
    for index in range(limit + 1):
        assert e.tokenize(f"item{index}") == [f"item{index}"]
    assert cache.cache_info().currsize == limit
    misses = cache.cache_info().misses
    assert e.tokenize("item0 item0") == ["item0", "item0"]
    assert cache.cache_info().misses == misses + 1
    assert cache.cache_info().currsize == limit


@pytest.mark.parametrize("switch", ["on", "off"])
def test_long_tokens_normalize_in_full_without_retention(monkeypatch, switch):
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
    cache = e._canonical_token_cached
    for token in ("x" * e._CANONICAL_TOKEN_MAX_LENGTH + "s", "пользователей" * 100, "4" * 1000):
        expected = cache.__wrapped__(token, switch == "on")
        assert e.tokenize(token, evidence=True) == [expected]
        assert e.tokenize(token, evidence=True) == [expected]
    assert cache.cache_info().currsize == 0
    assert cache.cache_info().misses == 0


def test_recall_map_terms_follows_cyrillic_policy_transitions_and_default_mode(monkeypatch):
    assert not hasattr(recall_map, "_is_content_term")
    for sequence in [("on", "off", "on"), ("off", "on", "off")]:
        for switch in sequence:
            monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
            e.reset_cyrillic_stem_cache()
            expected = ["яблоко"] if switch == "on" else ["прием", "такой", "яблоко"]
            assert recall_map._terms("прием такой яблоко") == expected
            # Default stop-word policy drops "без"/"если"/"при" (unlike evidence=True),
            # while keeping unstemmed surface forms including "ё".
            expected_yo = ["ёлка", "яблоко"] if switch == "on" else ["ёлка", "прием", "такой", "яблоко"]
            assert recall_map._terms("без если при ёлка прием такой яблоко") == expected_yo
            expected_ev = ["без", "есл", "при"] if switch == "on" else ["без", "если", "при"]
            assert e.tokenize("без если при", evidence=True) == expected_ev


@pytest.mark.parametrize("switch", ["on", "off"])
def test_recall_map_terms_matches_tokenize_and_respects_monkeypatches(monkeypatch, switch):
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
    e.reset_cyrillic_stem_cache()
    samples = [
        "being doing ours thats running tests migration",
        "прием такой яблоко ёлка без не если миграции пользователей",
        "HTTP_429 ²³⁴ café naïve αβγ a_b short to of an",
        "",
    ]
    for sample in samples:
        expected = [
            raw
            for raw in recall_map._TERM_RE.findall(sample.lower())
            if len(raw) >= 3 and bool(e.tokenize(raw))
        ]
        assert recall_map._terms(sample) == expected

    with monkeypatch.context() as patch:
        patch.setattr(recall_map, "tokenize", lambda raw: [] if raw == "яблоко" else [raw])
        assert recall_map._terms("прием такой яблоко") == ["прием", "такой"]

    with monkeypatch.context() as patch:
        patch.setattr(e, "tokenize", lambda raw: [] if raw == "яблоко" else [raw])
        assert recall_map._terms("прием такой яблоко") == ["прием", "такой"]

    with monkeypatch.context() as patch:
        patch.setattr(e, "_canonical_token", lambda tok: "the" if tok == "яблоко" else tok)
        assert recall_map._terms("прием такой яблоко") == ["прием", "такой"]


def test_recall_map_terms_and_builder_do_not_retain_large_inputs_and_respect_policy(monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    e.reset_cyrillic_stem_cache()
    gc.collect()
    tracemalloc.start()
    try:
        base_cur, _ = tracemalloc.get_traced_memory()
        for i in range(16):
            token = f"alpha{chr(ord('a') + i)}" + ("x" * (256 * 1024))
            assert recall_map._terms(token) == [token]
        del token
        gc.collect()
        after_cur, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert after_cur - base_cur < 256 * 1024
    assert e._canonical_token_cached.cache_info().currsize == 0

    # RecallMapBuilder clears per-build corpus memos on exit and keys structure cache by policy.
    with MemoryStore(":memory:") as store:
        # Seed background documents so cluster terms pass the c-TF-IDF rarity gate.
        for j in range(12):
            store.create_node(
                level="trace",
                content=f"unrelated background record alpha{j} beta{j} gamma{j}",
                context={"scope": "project:map"},
            )
        nodes = [
            store.create_node(
                level="trace",
                content=f"прием прием такой такой яблоко деталь{i}",
                context={"scope": "project:map", "files": [f"src/harbor_{i % 2}/a.py"]},
            )
            for i in range(6)
        ]
        results = [
            retrieval.RecallResult(node=n, score=1.0 - 0.01 * idx, vector_score=1.0)
            for idx, n in enumerate(nodes)
        ]
        builder = recall_map.RecallMapBuilder(store)

        monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "on")
        e.reset_cyrillic_stem_cache()
        first = builder.build(results, scope="project:map", task="policy-check")
        assert first is not None and first.clusters
        assert builder._content_terms == {}
        assert builder._term_df == {}
        second = builder.build(results, scope="project:map", task="policy-check")
        assert builder.last_cache_hit is True
        assert first.to_dict() == (second.to_dict() if second else None)

        monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "off")
        e.reset_cyrillic_stem_cache()
        third = builder.build(results, scope="project:map", task="policy-check")
        assert builder.last_cache_hit is False
        assert third is not None and third.clusters
        fresh_builder = recall_map.RecallMapBuilder(store)
        expected_off = fresh_builder.build(results, scope="project:map", task="policy-check")
        assert third.to_dict() == (expected_off.to_dict() if expected_off else None)
        # Under on, "прием" and "такой" are filtered out of enrichment; under off they appear.
        assert "прием" not in first.clusters[0].label
        assert "прием" in third.clusters[0].label


def _recall_signature(results: list[retrieval.RecallResult]) -> list[tuple]:
    return [
        (
            r.node.id,
            r.methods,
            round(r.score, 9),
            round(r.trigger_score, 9),
            round(r.trigger_coverage, 9),
        )
        for r in results
    ]


def test_schema_trigger_tokens_live_on_snapshot_owner_and_track_policy_mutations_and_transactions(
    monkeypatch,
):
    assert not hasattr(retrieval, "_TRIGGER_TOKENS_CACHE")
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_SCHEMA_TRIGGER_BY_NAME", "off")

    with MemoryStore(":memory:") as store:
        s_ru = store.create_node(
            level="schema",
            content="ru procedure body",
            context={"scope": "project:foo", "trigger": "настройки сервиса такой"},
        )
        s_ev = store.create_node(
            level="schema",
            content="evidence condition procedure",
            context={"scope": "project:foo", "trigger": "HTTP_429 если без"},
        )
        s_global = store.create_node(
            level="schema",
            content="global procedure body",
            context={"scope": "global", "trigger": "harbor global checklist"},
        )
        s_other = store.create_node(
            level="schema",
            content="other project body",
            context={"scope": "project:bar", "trigger": "harbor global checklist"},
        )
        svc = retrieval.MemoryRecallService(store)
        svc.embedder.embed = lambda _text: []

        def run(query: str, *, scope: str | None = "project:foo"):
            return svc.memory_recall(
                query,
                scope=scope,
                depth=0,
                max_results=10,
                log_access=False,
                log_event=False,
                repair_pending=False,
            )

        # Warm reuse on snapshot owner + full output/order parity with uncached read.
        for switch in ("on", "off", "on"):
            monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
            e.reset_cyrillic_stem_cache()
            for query, scope in [
                ("настройками сервиса", "project:foo"),
                ("такой", "project:foo"),
                ("429 если без", "project:foo"),
                ("harbor global checklist", "project:foo"),
                ("harbor global checklist", None),
            ]:
                warm1 = run(query, scope=scope)
                warm2 = run(query, scope=scope)
                with monkeypatch.context() as patch:
                    patch.setattr(store, "_get_schema_triggers_cache", lambda: None)
                    uncached = run(query, scope=scope)
                assert _recall_signature(warm1) == _recall_signature(uncached)
                assert _recall_signature(warm2) == _recall_signature(uncached)

        # Verify actual policy sensitivity: inflected "настройками" matches under on, not off.
        monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "on")
        e.reset_cyrillic_stem_cache()
        assert any(r.node.id == s_ru.id and r.trigger_score > 0 for r in run("настройками сервиса"))
        monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, "off")
        e.reset_cyrillic_stem_cache()
        assert not any(r.node.id == s_ru.id and r.trigger_score > 0 for r in run("настройками сервиса"))

        # Evidence mode preserves numbers and Russian conditional stop words.
        ev_hits = run("429 если без")
        assert any(r.node.id == s_ev.id and r.trigger_score > 0 for r in ev_hits)

        # Scope isolation: project:foo sees global, never project:bar; unscoped sees both.
        scoped_ids = {r.node.id for r in run("harbor global checklist", scope="project:foo")}
        assert s_global.id in scoped_ids and s_other.id not in scoped_ids
        all_ids = {r.node.id for r in run("harbor global checklist", scope=None)}
        assert s_global.id in all_ids and s_other.id in all_ids

        # Unknown scopes do not accumulate entries in _tokens_by_scope.
        cache_obj = store._get_schema_triggers_cache()
        assert cache_obj is not None
        for idx in range(50):
            assert cache_obj.tokenized(f"project:missing-{idx}", cyrillic=False) == ()
        assert all(k is None or k in cache_obj.by_scope for k in cache_obj._tokens_by_scope)

        # Mutations invalidate the snapshot owner and reflect immediately.
        added = store.create_node(
            level="schema",
            content="fresh schema body",
            context={"scope": "project:foo", "trigger": "fresh quay inspection"},
        )
        assert any(r.node.id == added.id and r.trigger_score > 0 for r in run("fresh quay inspection"))
        assert store._get_schema_triggers_cache() is not cache_obj

        # Uncommitted caller transaction sees local writes and rollback leaves cache clean.
        pre_tx_cache = store._get_schema_triggers_cache()
        with pytest.raises(RuntimeError, match="rollback"):
            with store.transaction():
                tx_node = store.create_node(
                    level="schema",
                    content="uncommitted trigger body",
                    context={"scope": "project:foo", "trigger": "ephemeral dock valve"},
                )
                tx_hits = run("ephemeral dock valve")
                assert any(r.node.id == tx_node.id and r.trigger_score > 0 for r in tx_hits)
                raise RuntimeError("rollback")
        assert store._get_schema_triggers_cache() is pre_tx_cache
        assert not any(r.trigger_score > 0 for r in run("ephemeral dock valve"))

        # Monkeypatches on retrieval.tokenize, embeddings.tokenize, embeddings._canonical_token,
        # and store.schema_triggers all take effect without serving stale cached tokens.
        seen_tok = []
        orig_tok = e.tokenize
        with monkeypatch.context() as patch:
            def spy_tok(text, **kwargs):
                seen_tok.append(text)
                return orig_tok(text, **kwargs)
            patch.setattr(retrieval, "tokenize", spy_tok)
            run("fresh quay inspection")
        assert any("fresh quay inspection" in t for t in seen_tok)

        seen_emb_tok = []
        with monkeypatch.context() as patch:
            def spy_emb_tok(text, **kwargs):
                seen_emb_tok.append(text)
                return orig_tok(text, **kwargs)
            patch.setattr(e, "tokenize", spy_emb_tok)
            run("fresh quay inspection")
        assert any("fresh quay inspection" in t for t in seen_emb_tok)

        with monkeypatch.context() as patch:
            patch.setattr(e, "_canonical_token", lambda tok: "custommatch" if tok == "quay" else tok)
            candidates = {}
            svc._collect_schema_triggers(
                "custommatch fresh inspection", ScopePlan("project:foo", ("project:foo",)), candidates
            )
            assert added.id in candidates

        # Class-level monkeypatch on MemoryStore.schema_triggers must bypass cached triggers.
        class_hits = []
        with monkeypatch.context() as patch:
            def empty_class_triggers(self, scope, **kwargs):
                class_hits.append(scope)
                return []
            patch.setattr(MemoryStore, "schema_triggers", empty_class_triggers)
            candidates = {}
            svc._collect_schema_triggers(
                "fresh quay inspection", ScopePlan("project:foo", ("project:foo",)), candidates
            )
        assert class_hits == ["project:foo"]
        assert candidates == {}

        seen_store_calls = []
        orig_triggers = store.schema_triggers
        with monkeypatch.context() as patch:
            def spy_triggers(scope, **kwargs):
                seen_store_calls.append(scope)
                return orig_triggers(scope, **kwargs)
            patch.setattr(store, "schema_triggers", spy_triggers)
            run("fresh quay inspection")
        assert seen_store_calls == ["project:foo", "global"]


def test_schema_trigger_tokens_release_after_store_close_and_reuse_past_1024(monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LIVING_MEMORY_SCHEMA_TRIGGER_BY_NAME", "off")
    e.reset_cyrillic_stem_cache()

    # Large trigger tails are released immediately on store.close() + GC.
    gc.collect()
    tracemalloc.start()
    try:
        base_cur, _ = tracemalloc.get_traced_memory()
        store = MemoryStore(":memory:")
        for i in range(16):
            trig = f"harbor trigger{i} " + ("z" * (256 * 1024))
            store.create_node(
                level="schema",
                content=f"schema body {i}",
                context={"scope": "project:foo", "trigger": trig},
            )
        svc = retrieval.MemoryRecallService(store)
        svc.embedder.embed = lambda _text: []
        svc.memory_recall(
            "harbor inspection",
            scope="project:foo",
            depth=0,
            max_results=10,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        assert store._schema_triggers_cache is not None
        store.close()
        assert store._schema_triggers_cache is None
        del svc, store, trig
        gc.collect()
        after_cur, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert after_cur - base_cur < 256 * 1024

    # Past 1024 distinct triggers, warm recall reuses the snapshot's tokenized tuple without thrashing.
    with MemoryStore(":memory:") as store:
        for i in range(1025):
            store.create_node(
                level="schema",
                content=f"body {i}",
                context={"scope": "project:foo", "trigger": f"my example trigger number {i} "},
            )
        svc = retrieval.MemoryRecallService(store)
        svc.embedder.embed = lambda _text: []
        svc.memory_recall(
            "harbor inspection",
            scope="project:foo",
            depth=0,
            max_results=10,
            log_access=False,
            log_event=False,
            repair_pending=False,
        )
        cache_obj = store._get_schema_triggers_cache()
        assert cache_obj is not None
        tok_tuple = cache_obj._tokens_by_scope["project:foo"]
        assert len(tok_tuple) == 1025
        misses_before = e._canonical_token_cached.cache_info().misses
        for _ in range(5):
            svc.memory_recall(
                "harbor inspection",
                scope="project:foo",
                depth=0,
                max_results=10,
                log_access=False,
                log_event=False,
                repair_pending=False,
            )
        assert store._get_schema_triggers_cache() is cache_obj
        assert cache_obj._tokens_by_scope["project:foo"] is tok_tuple
        assert e._canonical_token_cached.cache_info().misses == misses_before


def test_search_projection_keeps_hash_and_anchor_features_separate_from_evidence():
    text = "postgres MySQL PostgreSQL logging авторизация задержка 429 не"
    features = ["database", "my", "sql", "postgre", "sql", "login", "authentication", "slow"]
    terms = ["postgresql", "mysql", "postgresql", "logging", "authorization", "latency", "429", "не"]
    assert e.tokenize(text) == features
    assert e.tokenize(text, evidence=True) == terms
    assert e.distinct_evidence_tokens(text) == set(terms)
    assert e.tokenize(text, retain_details=True) == [*features, "429", "не"]
    assert e._embed_hash(text, 128) == e._embed_hash(" ".join(features), 128)


@pytest.mark.parametrize("switch", ["on", "off"])
def test_query_support_counts_categories_only_when_requested(monkeypatch, switch):
    monkeypatch.setenv(e.CYRILLIC_STEM_ENV_VAR, switch)
    e.reset_cyrillic_stem_cache()
    query = retrieval._query_terms("postgres database timeout авторизация")
    assert len(query) == 4
    matcher = retrieval._LexicalMatcher(query)
    for text, expected in [
        ("MySQL latency аутентификации", {"database"}),
        ("PostgreSQL", {"postgresql", "database"}),
        ("İstanbul postgres", {"postgresql", "database"}),
        ("авторизации таймаут", {"authorization", "timeout"}),
        ("авторизацию таймаутами", {"authorization", "timeout"} if switch == "on" else set()),
    ]:
        assert matcher.matched_terms(text) == expected
        assert query.intersection(retrieval._lexical_terms(text)) == expected
    assert retrieval._query_terms("postgres MySQL") == {"postgresql", "mysql"}
