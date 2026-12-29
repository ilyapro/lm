"""Source qualification uses current text even when FTS competition changes."""

from dataclasses import replace
import math

import pytest

from fixture_vectors import fixture_vector
from living_memory.delivery import DeliveryHistory, shape_recall_results
from living_memory.embeddings import tokenize
from living_memory.models import Node
from living_memory.recall_map import RecallMapBuilder
from living_memory.retrieval import MemoryRecallService, RecallResult, _expanded_query
from living_memory.score_gate import gate_score, passes_gate, trigger_gate_score
from living_memory.storage import MemoryStore


SCOPE = "project:lexical-support"
QUERY = "Which database snapshot should be restored after a failed migration?"
TEXTS = {
    "target": "Database migration rollback: restore the verified snapshot before restarting the deployment worker.",
    "botanical": "Botanical observation: violet plants grow beside the amber pond.",
    "picnic": "The database team schedules a picnic beside the lake after the maintenance window.",
    "competitor": "Database snapshot should be restored after a failed migration.",
}


class FrozenEncoder:
    def __init__(self, query, scores=None):
        self.query = query
        self.scores = scores or {}

    def embed(self, text):
        cosine = 1.0 if text == self.query else self.scores.get(text, 0.0)
        return fixture_vector([cosine, math.sqrt(1 - cosine**2)])

    def embed_batch(self, texts):
        return [self.embed(text) for text in texts]


@pytest.fixture(autouse=True)
def policy(monkeypatch):
    monkeypatch.setenv("LM_RECALL_MIN_SCORE", "0.35")
    monkeypatch.setenv("LM_RECALL_GATE_FORM", "drop")
    monkeypatch.setenv("LIVING_MEMORY_CHUNK_TOKENIZER", "regex")
    monkeypatch.delenv("LM_RECALL_SCHEMA_TRIGGER", raising=False)


def add(store, encoder, name, content, **kwargs):
    return store.create_node(level="trace", node_id=name, content=content,
                             context={"scope": SCOPE}, embedding=encoder.embed(content), **kwargs)


def snapshot(store, service, query, depth=0):
    delivered = service.memory_recall(query, scope=SCOPE, depth=depth, max_results=5,
                                      log_access=False, log_event=False)
    relevance = service.last_query_relevance
    by_id = {r.node_id: r for r in relevance.ranked}
    pool, _ = RecallMapBuilder(store)._pool(relevance.ranked, relevance=relevance)
    return {
        "results": by_id,
        "scores": {key: gate_score(r, relevance.demotions, plan=relevance.plan,
                                   causal_mode=relevance.causal_mode) for key, r in by_id.items()},
        "qualified": relevance.eligible_ids(),
        "mapped": {member.node.id for member in pool},
        "delivered": {r.node_id: r.withheld for r in delivered},
        "fts": [node.id for node, _ in store.search_content(_expanded_query(query), scope=SCOPE, limit=40)],
    }


@pytest.mark.parametrize("form", ["drop", "stub"])
def test_fts_competition_changes_order_without_changing_source_qualification(tmp_path, monkeypatch, form):
    monkeypatch.setenv("LM_RECALL_GATE_FORM", form)
    encoder = FrozenEncoder(QUERY, {TEXTS["target"]: 0.7666788101196289,
                                   TEXTS["picnic"]: 0.25728386640548706,
                                   TEXTS["botanical"]: 0.11858166754245758})
    with MemoryStore(tmp_path / "competition.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        for name in ("target", "botanical", "picnic"):
            add(store, encoder, name, TEXTS[name])
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        before = snapshot(store, service, QUERY)
        add(store, encoder, "competitor", TEXTS["competitor"])
        after = snapshot(store, service, QUERY)
        assert before["fts"].index("picnic") == 1
        assert after["fts"].index("picnic") == 2
        for name in ("target", "picnic"):
            left, right = (arm["results"][name] for arm in (before, after))
            assert left.node.content == right.node.content
            assert left.lexical_score == right.lexical_score > 0
            assert left.bm25_score == right.bm25_score == left.lexical_score
            assert left.vector_score == right.vector_score
            assert left.score == right.score
            assert before["scores"][name] == after["scores"][name]
        for arm in (before, after):
            assert "target" in arm["qualified"] & arm["mapped"]
            assert "picnic" not in arm["qualified"] | arm["mapped"]
            assert arm["delivered"]["picnic"] == "below_threshold"
            assert arm["delivered"]["target"] is None


@pytest.mark.parametrize("form", ["drop", "stub"])
@pytest.mark.parametrize("coverage", [6, 7, 8])
def test_stronger_match_keeps_incoming_support_in_delivery_and_map(tmp_path, monkeypatch, form, coverage):
    monkeypatch.setenv("LM_RECALL_GATE_FORM", form)
    terms = "alpha beta gamma delta epsilon zeta eta theta kappa sigma".split()
    query = " ".join(terms)
    encoder = FrozenEncoder(query)
    content = " ".join(terms[:coverage]) + " constraint"
    with MemoryStore(tmp_path / "roots.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        add(store, encoder, "root", " ".join(terms[:8]) + " record")
        add(store, encoder, "leaf", content)
        store.create_connection("root", "leaf", "requires")
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        arm = snapshot(store, service, query, depth=1)
        leaf = arm["results"]["leaf"]
        assert leaf.lexical_score == coverage / 10
        assert leaf.vector_score == 0
        assert leaf.source_graph_score == pytest.approx(0.68)
        assert arm["scores"]["leaf"] == pytest.approx(0.45 * coverage / 10 + 0.204)
        assert arm["delivered"]["leaf"] is None
        assert "leaf" in arm["mapped"]
        if coverage >= 7:
            assert leaf.graph_score == 0
            assert not leaf.path


@pytest.mark.parametrize("form", ["drop", "stub"])
def test_only_genuine_relation_delivers_the_body_or_a_residual_medoid(tmp_path, monkeypatch, form):
    monkeypatch.setenv("LM_RECALL_GATE_FORM", form)
    query = "alpha beta gamma delta epsilon zeta eta theta kappa sigma"
    encoder = FrozenEncoder(query)
    content = "alpha beta gamma delta epsilon zeta eta constraint"
    with MemoryStore(tmp_path / "delivery.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        add(store, encoder, "root", "alpha beta gamma delta epsilon zeta eta theta record")
        add(store, encoder, "leaf", content)
        # Give the map a corpus in which the leaf's label is distinctive.
        for i in range(12):
            add(store, encoder, f"other-{i}", f"botanical observation {i}")
        store.create_connection("root", "leaf", "related", metadata={"basis": "co_access"})
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)

        def recall(limit):
            return service.memory_recall(query, scope=SCOPE, depth=1, max_results=limit,
                                         log_access=False, log_event=False)

        for supported in (False, True):
            if supported:
                store.create_connection("root", "leaf", "requires")
            shaped = shape_recall_results(
                recall(2), view="knowledge", delivery_history=DeliveryHistory(),
                snippet_max_chars=1200, context_value_max_chars=160, session_dedup=False,
            )
            leaf = next(row for row in shaped if row["id"] == "leaf")
            assert leaf["content"] == (content if supported else "")
            assert leaf["delivery"] == ("full" if supported else "below_threshold")
            assert [r.node_id for r in recall(1)] == ["root"]
            mapped = RecallMapBuilder(store).build(service.last_residual, relevance=service.last_query_relevance)
            assert [group.medoid.node_id for group in mapped.clusters] == (["leaf"] if supported else [])


def test_weak_incoming_relation_preserves_only_an_independent_seed_claim(tmp_path, monkeypatch):
    import living_memory.retrieval as retrieval

    query = "alpha beta gamma delta"
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "weak.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        add(store, encoder, "root", query)
        add(store, encoder, "leaf", "alpha beta gamma")
        store.create_connection("root", "leaf", "requires", weight=0.01)
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        direct = snapshot(store, service, query)
        shared = snapshot(store, service, query, depth=1)
        monkeypatch.setattr(retrieval, "GRAPH_SEED_LIMIT", 1)
        neighbor = snapshot(store, service, query, depth=1)
        for arm in (shared, neighbor):
            assert arm["results"]["leaf"].source_graph_score == pytest.approx(0.0085)
        assert shared["scores"]["leaf"] == direct["scores"]["leaf"] == pytest.approx(0.36)
        assert shared["delivered"]["leaf"] is None
        assert neighbor["delivered"]["leaf"] == "below_threshold"


@pytest.mark.parametrize("depth", [2, "causal"])
def test_genuine_relation_activation_survives_fts_competition(tmp_path, depth):
    query = "alpha beta gamma delta"
    encoder = FrozenEncoder(query, {"opaque leaf": 0.6, "opaque tail": 0.1})
    with MemoryStore(tmp_path / "graph.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        for name, text in (("root", query + " inspection record"), ("leaf", "opaque leaf"), ("tail", "opaque tail")):
            add(store, encoder, name, text)
        store.create_connection("root", "leaf", "requires")
        store.create_connection("leaf", "tail", "requires")
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        before = snapshot(store, service, query, depth)
        add(store, encoder, "competitor", query + " alpha beta gamma delta")
        after = snapshot(store, service, query, depth)
        assert before["fts"].index("root") < after["fts"].index("root")
        assert before["results"]["root"].bm25_score == after["results"]["root"].bm25_score == 1
        for name in ("leaf", "tail"):
            assert before["results"][name].graph_score == after["results"][name].graph_score > 0
            assert before["results"][name].source_graph_score == after["results"][name].source_graph_score > 0
            assert before["scores"][name] == after["scores"][name]
            assert (name in before["qualified"]) == (name in after["qualified"])
        assert after["results"]["leaf"].source_graph_score == pytest.approx(0.85)
        assert after["results"]["tail"].source_graph_score == pytest.approx(0.85**2 * 0.72)
        if depth == "causal":
            assert "leaf" in before["qualified"] & after["qualified"]


def test_source_seed_bound_does_not_use_fts_tie_order(tmp_path, monkeypatch):
    import living_memory.retrieval as retrieval

    monkeypatch.setattr(retrieval, "GRAPH_SEED_LIMIT", 1)
    query = "quartz pressure"
    encoder = FrozenEncoder(query, {"opaque leaf": 0.1})
    with MemoryStore(tmp_path / "seeds.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        add(store, encoder, "a-root", "quartz pressure with an extended inspection description")
        add(store, encoder, "leaf", "opaque leaf")
        store.create_connection("a-root", "leaf", "requires")
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        before = snapshot(store, service, query, depth=1)
        # Both sources have complete coverage. FTS prefers the short
        # competitor; both graph seed selections break ties by source identity.
        add(store, encoder, "z-competitor", query + " quartz pressure")
        after = snapshot(store, service, query, depth=1)
        # The leaf remains independently found through its frozen vector.
        assert after["fts"][0] == "z-competitor"
        leaf = after["results"]["leaf"]
        assert leaf.graph_score == before["results"]["leaf"].graph_score == pytest.approx(0.85)
        assert leaf.source_graph_score == before["results"]["leaf"].source_graph_score == pytest.approx(0.85)
        assert before["scores"]["leaf"] == after["scores"]["leaf"]


@pytest.mark.parametrize("query,text,coverage", [
    ("the", "the record", 0),
    (" ".join(f"term{i}" for i in range(30)), "term0", 1 / 30),
])
def test_discovery_seed_floor_does_not_create_source_activation(tmp_path, query, text, coverage):
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "floor.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        add(store, encoder, "root", text)
        add(store, encoder, "leaf", "opaque leaf")
        store.create_connection("root", "leaf", "requires")
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        arm = snapshot(store, service, query, depth=1)
        leaf = arm["results"]["leaf"]
        assert leaf.graph_score == pytest.approx(0.05 * 0.85)
        assert leaf.source_graph_score == pytest.approx(coverage * 0.85)
        assert leaf.withheld is None  # ranked evidence is independent of selection
        assert arm["delivered"]["leaf"] == "below_threshold"


@pytest.mark.parametrize("query,source,other", [
    ("HTTP_429", "Return HTTP_429 after throttling.", "Return HTTP_503 during downtime."),
    ("_collect_bm25", "The _collect_bm25 function expands the query.", "The collect function reads a stream."),
    ("7319", "Ticket 7319 records the procedure.", "Ticket 7320 records another procedure."),
    ("quartz pressure", "Inspect quartz pressure before release.", "Inspect quartz colour before release."),
])
def test_lexical_only_identifiers_and_source_coverage_remain_available(tmp_path, query, source, other):
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "identifier.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        add(store, encoder, "source", source)
        add(store, encoder, "other", other)
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        arm = snapshot(store, service, query)
        found = arm["results"]["source"]
        assert found.vector_score == 0
        assert found.lexical_score == 1
        assert arm["delivered"]["source"] is None
        assert "source" in arm["mapped"]
        assert "other" not in arm["qualified"]


@pytest.mark.parametrize("mode", ["", "name"])
@pytest.mark.parametrize("trigger,query", [("HTTP_429_RETRY", "HTTP_503_ABORT"), ("если не готово", "готово")])
def test_trigger_matching_keeps_identifier_and_condition_terms(tmp_path, monkeypatch, mode, trigger, query):
    monkeypatch.setenv("LM_RECALL_SCHEMA_TRIGGER", mode)
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "trigger.sqlite3", chunk_embedder=encoder.embed_batch) as store:
        schema = store.create_node(level="schema", node_id="schema", content=trigger,
                                   context={"scope": SCOPE, "trigger": trigger},
                                   embedding=encoder.embed(trigger))
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        arm = snapshot(store, service, query)
        found = arm["results"][schema.id]
        assert found.trigger_score == 0
        # Term coverage is not an entailment or polarity classifier.
        # An exact name remains available with both trigger policies.
        encoder.query = trigger
        positive = snapshot(store, service, trigger)
        assert positive["delivered"][schema.id] is None


def test_discovery_fields_cannot_substitute_for_missing_source_evidence():
    node = Node(id="source", level="schema", content="source", scope=SCOPE)
    result = RecallResult(node, score=1, bm25_score=1, graph_score=1.5,
                          trigger_score=0.975, trigger_coverage=0.6)
    for rank in (0, 0.1, 0.5, 1):
        changed = replace(result, bm25_score=rank)
        assert gate_score(changed) == gate_score(result)
        assert trigger_gate_score(changed) == trigger_gate_score(result)
    unsupported = replace(result, trigger_score=0)
    assert gate_score(unsupported) == 0
    assert not passes_gate(unsupported, 0.35)
    assert "429" in tokenize("HTTP_429", evidence=True)
    assert len(set(tokenize("если не готово", evidence=True))) == 3


@pytest.mark.parametrize("mode", ["", "name"])
@pytest.mark.parametrize("query,other", [
    ("postgres", "mysql"), ("sqlite", "PostgreSQL"), ("authentication", "authorization"),
    ("logging", "login"), ("timeout", "latency"), ("релиз", "развертывание"),
    ("миграция", "схема"), ("bug", "exception"), ("авторизация", "аутентификация"),
])
def test_associations_cannot_qualify_sources_or_name_a_competing_recipe(
    tmp_path, monkeypatch, mode, query, other,
):
    monkeypatch.setenv("LM_RECALL_SCHEMA_TRIGGER", mode)
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "specific.db", chunk_embedder=encoder.embed_batch) as store:
        # The task admits both rivals even in name mode with zero cosine.
        for level in ("schema", "trace"):
            text = f"{level} instructions for {other} only"
            store.create_node(level=level, node_id=level, content=text, embedding=encoder.embed(text),
                              context={"scope": SCOPE, "trigger": other, "task": query})
        add(store, encoder, "exact", f"Instructions for {query}.")
        service = MemoryRecallService(store, embedder=encoder, anchor_seeding=False)
        for cached in (True, True, False):
            if not cached:
                monkeypatch.setattr(store, "_get_schema_triggers_cache", lambda: None)
            arm = snapshot(store, service, query)
            assert arm["qualified"] == {"exact"}
            assert arm["delivered"] == {
                "exact": None, "schema": "below_threshold", "trace": "below_threshold",
            }
            for key in ("schema", "trace"):
                rival = arm["results"][key]
                assert rival.bm25_score == 1
                assert rival.lexical_score == rival.trigger_score == rival.vector_score == 0
            first, = service.memory_recall(query, scope=SCOPE, depth=0, max_results=1, log_access=False)
            assert first.node_id == "exact" and first.withheld is None


@pytest.mark.parametrize("mode", ["", "name"])
@pytest.mark.parametrize("query,source,named", [
    ("postgres", "PostgreSQL", True), ("postgresql", "postgres", True),
    ("DB", "database", True), ("database", "MySQL", False),
    ("база", "sqlite", False), ("authorization", "авторизацию", True),
])
def test_lexical_discovery_distinguishes_an_alias_from_a_category(
    tmp_path, monkeypatch, mode, query, source, named,
):
    monkeypatch.setenv("LM_RECALL_SCHEMA_TRIGGER", mode)
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "aliases.db", chunk_embedder=encoder.embed_batch) as store:
        text = f"Instructions for {source}."
        store.create_node(level="schema", node_id="recipe", content=text, embedding=encoder.embed(text),
                          context={"scope": SCOPE, "trigger": source})
        arm = snapshot(store, MemoryRecallService(store, embedder=encoder, anchor_seeding=False), query)
        assert arm["delivered"] == {"recipe": None}
        result = arm["results"]["recipe"]
        assert result.vector_score == 0 and result.lexical_score == 1
        assert result.trigger_score == float(named)


@pytest.mark.parametrize("mode", ["", "name"])
@pytest.mark.parametrize("query,trigger,named", [
    ("json_to_yaml", "yaml_to_json", False),
    ("compress then sign", "sign then compress", False),
    ("copy A to B", "copy B to A", False),
    ("transfer to vault", "transfer from vault", False),
    ("lock unlock lock", "lock unlock", False),
    ("не открывать затем закрыть", "открывать затем не закрыть", False),
    ("restore 12 from 15", "restore 15 from 12", False),
    ("postgresToDB", "PostgreSQL to database", True),
    ("HTTP_429_retry", "HTTP 429 retry", True),
    ("lock unlock lock", "lock_unlock_lock", True),
])
def test_trigger_priority_requires_the_ordered_title(tmp_path, monkeypatch, mode, query, trigger, named):
    monkeypatch.setenv("LM_RECALL_SCHEMA_TRIGGER", mode)
    body = "Consult the manual."
    exact = f"Instructions for {query}."
    # A trigger floor alone would also beat the stronger combined match.
    encoder = FrozenEncoder(query, {body: 0.6, exact: 0.2})
    with MemoryStore(tmp_path / "order.db", chunk_embedder=encoder.embed_batch) as store:
        store.create_node(level="schema", node_id="recipe", content=body,
                          context={"scope": "global", "trigger": trigger}, embedding=encoder.embed(body))
        store.create_node(level="trace", node_id="exact", content=exact,
                          context={"scope": "global"}, embedding=encoder.embed(exact))
        service = MemoryRecallService(store, embedder=encoder)
        for cached in (True, True, False):
            if not cached:
                monkeypatch.setattr(store, "_get_schema_triggers_cache", lambda: None)
            first, = service.memory_recall(query, scope="global", depth=0, max_results=1, log_access=False)
            recipe = next(r for r in service.last_query_relevance.ranked if r.node_id == "recipe")
            assert first.node_id == ("recipe" if named else "exact")
            assert first.withheld is None
            assert recipe.trigger_score == float(named or not mode)
            assert recipe.trigger_coverage == float(named and not mode)
            assert recipe.lexical_score == recipe.bm25_score == float(named and mode == "name")


def test_reordered_instruction_remains_available_without_content_support(tmp_path):
    query = "warehouse keys"
    encoder = FrozenEncoder(query)
    with MemoryStore(tmp_path / "available.db", chunk_embedder=encoder.embed_batch) as store:
        store.create_node(level="schema", node_id="recipe", content="Ask the duty officer.",
                          context={"scope": SCOPE, "trigger": "keys for warehouse"})
        service = MemoryRecallService(store, embedder=encoder)
        arm = snapshot(store, service, query)
        assert arm["delivered"] == {"recipe": None}
        assert arm["results"]["recipe"].score == 0
        add(store, encoder, "exact", "Warehouse keys are at reception.")
        assert list(snapshot(store, service, query)["delivered"]) == ["exact", "recipe"]
