"""The deterministic recall-map cascade, stage by stage.

Each stage is exercised on a pool that can only reach *it* — a structural-key
pool, a path-only pool, an anchor-covered pool, an embedding-only pool — so a
stage that silently stopped working cannot be covered up by the one below it.
A mixed pool then pins precedence: a node carrying both a structural key and a
file list is a structural cluster member, never a path one.

Three properties matter as much as the stages and get their own tests. The map
is *deterministic*: identical input builds a byte-identical map, whether the
second build recomputes or is served from cache. It does not *degenerate*: a
pool holding three distinct structural keys must come back as three clusters,
because a map that collapses everything into one generic label costs channel
budget and answers nothing. And it is *stable*: the same key returns the same
labels until the corpus moves, at which point the revision probe — not a timer
— invalidates it.

Every scenario runs against a *corpus*, not a handful of nodes — see
:func:`seed_corpus`. The delivery gate is a corpus statistic, so on a store of
four notes it has nothing to measure and degrades; a fixture that never gave it
a corpus would pin the degraded branch and call it the rule.

``normalize_key`` is pinned against ``consolidation._normalize_trigger``;
the chunk revision probe is checked against actual table changes.
"""

from __future__ import annotations

from copy import deepcopy
import json
import random
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from living_memory import recall_map, storage
from living_memory.chunking import TextChunk
from living_memory.embeddings import EncodedVector
from living_memory.grounding import token_set
from living_memory.health_audit import ReadOnlyAuditStore
from living_memory.models import Node
from living_memory.recall_map import (
    ASK_HINT_MAX_TOKENS,
    FILTER_JOURNAL_LABEL_CHARS,
    FILTER_JOURNAL_NAMES,
    LABEL_GATE_MIN_IC,
    MAX_CLUSTERS,
    MAX_INSTRUCTIONS_CHARS,
    MAX_LABEL_CHARS,
    MAX_RESPONSE_CHARS,
    MEDOID_EXAMPLE_CHARS,
    MIN_CLUSTERS,
    MIN_MEDOID_EXAMPLE_CHARS,
    POOL_GATE_REASON_CODES,
    POOL_USEFULNESS_FLOOR_ENV,
    POOL_USEFULNESS_GATE_ENV,
    SELECTION_REASON_CODES,
    STAGE_ANCHOR,
    STAGE_EMBEDDING,
    STAGE_PATH,
    STAGE_STRUCTURAL,
    RecallMapBuilder,
    _echoes,
    _payload_size,
    cache_key,
    normalize_key,
)
from living_memory.retrieval import RecallResult
from living_memory.storage import MemoryStore, pack_chunk_embedding, recall_fingerprint

SCOPE = "project:lm"

#: Documents the fixture store carries before a test writes anything.
#:
#: Derived, not picked. The gate scores a label's best terms by
#: ``log((N + 1) / (1 + df))`` against a floor of :data:`LABEL_GATE_MIN_IC`, so
#: the corpus size decides what the gate *can* say. Below ``2 * e**2 - 1 = 13.8``
#: documents even a two-word label of terms the corpus has never seen fails the
#: floor, and above ``e**4 - 1 = 53.6`` a single such word starts clearing it.
#: Anywhere between, and every test here sits between with room for the dozen
#: nodes a scenario adds, the fixture pins exactly the property under test:
#: **one generic word never passes, two distinguishing ones always do.**
CORPUS_DOCUMENTS = 32

#: Vocabulary the scenarios below never use, so seeding a corpus moves no
#: label's document frequency.
_CORPUS_FILLER = "quarterly ledger reconciliation entry"


def seed_corpus(store: MemoryStore, count: int = CORPUS_DOCUMENTS) -> None:
    """Give the delivery gate a corpus to measure rarity against.

    These nodes never enter a pool. They exist only in the FTS index, which is
    where ``_deliverable`` reads document frequencies from, and they are what
    makes "generic" a statement about a corpus rather than about four notes.
    """

    for index in range(count):
        store.create_node(
            level="trace",
            content=f"{_CORPUS_FILLER} {index}",
            context={"scope": SCOPE},
        )


@pytest.fixture()
def bare_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A store with no corpus at all: the gate's degraded branch lives here."""

    with MemoryStore(tmp_path / "recall-map-bare.sqlite3") as opened:
        yield opened


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with MemoryStore(tmp_path / "recall-map.sqlite3") as opened:
        seed_corpus(opened)
        yield opened


def make_node(
    store: MemoryStore, content: str, context: dict | None = None, **extra
) -> Node:
    payload = {"scope": SCOPE}
    payload.update(context or {})
    payload.update(extra)
    return store.create_node(level="trace", content=content, context=payload)


def payload_chars(built) -> int:
    """The map's real size on the wire, journal block included."""

    return len(json.dumps(built.to_dict(), ensure_ascii=False, separators=(",", ":")))


def payload_bytes(built) -> bytes:
    return json.dumps(
        built.to_dict(), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def pool(nodes) -> list[RecallResult]:
    """Rank the nodes best-first, the shape ``last_residual`` hands over."""

    return [
        RecallResult(node=node, score=1.0 - index * 0.01, vector_score=1.0)
        for index, node in enumerate(nodes)
    ]


def chunk_of(text: str) -> TextChunk:
    return TextChunk(
        text=text,
        chunk_index=0,
        token_start=0,
        token_end=1,
        char_start=0,
        char_end=len(text),
    )


# ----------------------------------------------------------------------
# Stage 1 — structural context keys
# ----------------------------------------------------------------------


def test_structural_keys_label_their_own_clusters(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This test owns cascade membership, not response fitting.
    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 10_000)
    nodes = [
        make_node(store, "ritual step one", {"procedure_id": "session-bootstrap"}),
        make_node(store, "ritual step two", {"procedure_id": "session-bootstrap"}),
        make_node(store, "the fix that cost a day", {"lesson_kind": "root_cause"}),
        make_node(store, "about latency budgets", {"topic": "latency_budget"}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="anything")

    assert built is not None
    assert {cluster.stage for cluster in built.clusters} == {STAGE_STRUCTURAL}
    labels = {cluster.label: cluster.count for cluster in built.clusters}
    assert labels == {
        "session bootstrap": 2,
        "root cause": 1,
        "latency budget": 1,
    }
    # The key value itself is the label, and it is also a way to ask.
    biggest = built.clusters[0]
    assert biggest.label == "session bootstrap"
    assert biggest.ask_hint == "session bootstrap"
    assert biggest.plan_item == "if session bootstrap, lookup medoid+map_event_id"
    assert biggest.medoid.node_id == nodes[0].id  # highest-ranked, no vectors here
    assert biggest.medoid.example == "ritual step one"


def test_field_precedence_is_fixed_within_the_structural_stage(store: MemoryStore) -> None:
    """``procedure_id`` outranks every other key on the same node."""

    node = make_node(
        store,
        "carries three keys at once",
        {"procedure_id": "recall-ritual", "lesson_kind": "root_cause", "topic": "recall"},
    )

    built = RecallMapBuilder(store).build(pool([node]), scope=SCOPE)

    assert built is not None
    assert [cluster.label for cluster in built.clusters] == ["recall ritual"]


def test_unreadable_task_pattern_takes_its_label_from_the_medoid(store: MemoryStore) -> None:
    """A hash groups perfectly and names nothing, so the medoid names it."""

    digest = "a3f19c8e77b204d5"
    nodes = [
        make_node(store, "postsession extraction writes attestations", {"task_pattern": digest}),
        make_node(store, "postsession extraction runs offline", {"task_pattern": digest}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    (cluster,) = built.clusters
    assert cluster.count == 2
    assert digest not in cluster.label
    assert cluster.label == "postsession extraction writes"


def test_readable_task_pattern_keeps_its_own_wording(store: MemoryStore) -> None:
    nodes = [
        make_node(store, "a", {"task_pattern": "per-role/recast-execution"}),
        make_node(store, "b", {"task_pattern": "per-role/recast-execution"}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert [cluster.label for cluster in built.clusters] == ["per role recast execution"]


# ----------------------------------------------------------------------
# Stage 2 — path collapse
# ----------------------------------------------------------------------


def test_paths_collapse_to_subsystems(store: MemoryStore) -> None:
    """The subsystem is the head of the label, never the whole of it.

    A directory is where the files happen to live, not what the cluster is
    about, and the field measured what a bare directory reads like on the
    wire: ``public (73)``. So the subsystem keeps its place and the bucket's
    own most distinguishing terms are appended to it.
    """

    nodes = [
        make_node(store, "extraction phase", {"files": ["src/living_memory/postsession/extract.py"]}),
        make_node(store, "attestation phase", {"files": ["src/living_memory/postsession/attest.py"]}),
        make_node(store, "report phase", {"files": ["src/living_memory/postsession/report.py"]}),
        make_node(store, "the field runner", {"files": ["scripts/postsession_field_run.py"]}),
        make_node(store, "a store change", {"files": ["src/living_memory/storage.py"]}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert {cluster.stage for cluster in built.clusters} == {STAGE_PATH}
    assert {cluster.label: cluster.count for cluster in built.clusters} == {
        "postsession phase attestation": 3,
        "scripts field runner": 1,
    }
    # The lowest-ranked row gives way so the delivered rows can carry a real
    # gist; size no longer lets it jump the higher residual hit.
    assert built.dropped == 1
    # Every delivered path label is multi-word and still starts at the
    # subsystem, which is what makes it findable by someone who knows the tree.
    for cluster in built.clusters:
        assert len(cluster.label.split()) >= 2
        assert len(cluster.label) <= MAX_LABEL_CHARS
    # The ask-hint does *not* follow the label to three tokens: it carries the
    # head plus at most one term, so a later query needs exactly the evidence
    # it needed before the labels got richer.
    for cluster in built.clusters:
        assert len(cluster.ask_hint.split()) <= max(
            ASK_HINT_MAX_TOKENS, len(cluster.label.split(" ", 1)[0].split())
        )
        assert cluster.label.startswith(cluster.ask_hint.split()[0])


def test_subsystem_collapse_handles_absolute_paths_and_line_refs(store: MemoryStore) -> None:
    nodes = [
        make_node(
            store,
            "the migration rewrites checkpoints",
            {"files": ["/home/u/p/lm/src/living_memory/postsession/a.py"]},
        ),
        make_node(
            store,
            "the migration replays checkpoints",
            {"files": ["src/living_memory/postsession/b.py:1426-1434"]},
        ),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert [c.count for c in built.clusters] == [2]
    # Both spellings of the path collapsed onto one subsystem, which is still
    # the head of the label the enrichment built on top of it.
    assert built.clusters[0].label.startswith("postsession ")


def test_summarized_file_context_is_not_mistaken_for_a_path(store: MemoryStore) -> None:
    """The delivery diet rewrites long lists as ``{"count": n, "chars": m}``."""

    node = make_node(store, "content with no usable path", {"files": {"count": 4, "chars": 196}})

    built = RecallMapBuilder(store).build(pool([node]), scope=SCOPE)

    assert built is None or all(cluster.stage != STAGE_PATH for cluster in built.clusters)


# ----------------------------------------------------------------------
# Stage 3 — query anchors
# ----------------------------------------------------------------------


def seed_anchor(store: MemoryStore, query: str, targets, *, weight: float = 0.5):
    anchor = store.insert_query_anchor(
        scope=SCOPE,
        query=query,
        fingerprint=recall_fingerprint(query, SCOPE),
        embedding=[1.0, 0.0, 0.0],
    )
    for target in targets:
        store.upsert_query_anchor_edge(anchor.id, target.id, weight=weight)
    return anchor


def test_anchor_query_becomes_both_label_and_ask_hint(store: MemoryStore) -> None:
    covered = [
        make_node(store, "the alt-bundle recipe"),
        make_node(store, "the alt-bundle pitfall"),
    ]
    other = [make_node(store, "how the merge gate picks targets")]
    seed_anchor(store, "как собрать alt-бандл", covered)
    seed_anchor(store, "how does the merge gate pick tests", other)

    built = RecallMapBuilder(store).build(pool(covered + other), scope=SCOPE)

    assert built is not None
    assert {cluster.stage for cluster in built.clusters} == {STAGE_ANCHOR}
    labels = {cluster.label: cluster.count for cluster in built.clusters}
    assert labels == {"как собрать alt-бандл": 2, "how does the merge gate pick tests": 1}
    # The hint is the past query verbatim: a proven way to ask, not a guess.
    for cluster in built.clusters:
        assert cluster.ask_hint == cluster.label


def test_plan_points_to_the_medoid_even_when_the_anchor_is_cut(store: MemoryStore) -> None:
    node = make_node(store, "Inspect the saved snapshot before deleting the original.")
    query = """verify pilot's "release snapshot" before removing the archived copy from storage today"""
    seed_anchor(store, query, [node])

    built = RecallMapBuilder(store).build(pool([node]), scope=SCOPE)

    assert built is not None
    cluster, = built.clusters
    assert cluster.ask_hint == query[:recall_map.MAX_ASK_HINT_CHARS - 1].rstrip() + "…"
    assert cluster.label.endswith("…")
    assert cluster.plan_item == f"if {cluster.label}, lookup medoid+map_event_id"


def test_heaviest_edge_wins_and_decayed_anchors_do_not_label(store: MemoryStore) -> None:
    node = make_node(store, "covered twice")
    seed_anchor(store, "the weak question", [node], weight=0.2)
    seed_anchor(store, "the strong question", [node], weight=0.9)
    dead = seed_anchor(store, "the retired question", [node], weight=1.0)
    store.decay_query_anchor(dead.id, "manual")

    built = RecallMapBuilder(store).build(pool([node]), scope=SCOPE)

    assert built is not None
    assert [cluster.label for cluster in built.clusters] == ["the strong question"]


# ----------------------------------------------------------------------
# Stage 4 — chunk-embedding fallback with c-TF-IDF labels
# ----------------------------------------------------------------------


def embed(store: MemoryStore, node: Node, vector: list[float]) -> None:
    store.replace_node_chunks(node.id, [(chunk_of(node.content), EncodedVector(vector, "fixture"))])


def test_embedding_fallback_clusters_and_labels_by_ctfidf(bare_store: MemoryStore) -> None:
    # The corpus noise is the point of this test, so it is built here rather
    # than taken from the fixture: every document says "memory server", which
    # is what makes those two words house vocabulary the label must not use.
    store = bare_store
    for index in range(CORPUS_DOCUMENTS):
        make_node(store, f"the memory server records a recall event number {index}")

    deploy = [
        make_node(store, "the memory server rollout uses a canary namespace"),
        make_node(store, "the memory server rollout waits for the canary to settle"),
        make_node(store, "rollout of the memory server needs a canary check"),
    ]
    vacuum = [
        make_node(store, "the memory server sqlite file needs an occasional vacuum"),
        make_node(store, "vacuum the sqlite file when the memory server has churned"),
    ]
    for node in deploy:
        embed(store, node, [1.0, 0.05, 0.0])
    for node in vacuum:
        embed(store, node, [0.0, 0.05, 1.0])

    built = RecallMapBuilder(store).build(pool(deploy + vacuum), scope=SCOPE)

    assert built is not None
    assert {cluster.stage for cluster in built.clusters} == {STAGE_EMBEDDING}
    assert [cluster.count for cluster in built.clusters] == [3, 2]

    labels = [cluster.label for cluster in built.clusters]
    # Rare-in-corpus terms win; "memory" and "server" are in every document.
    assert "canary" in labels[0] and "rollout" in labels[0]
    assert "vacuum" in labels[1] and "sqlite" in labels[1]
    for label in labels:
        assert "memory" not in label and "server" not in label


def test_medoid_preserves_a_one_ulp_lead():
    members = [
        recall_map._Member(i, Node(str(i), "trace", ""), (STAGE_EMBEDDING,))
        for i in range(4)
    ]
    vectors = {str(i): [1.0, slope * 1e-8] for i, slope in enumerate((4, 5, 5, 6))}
    group = recall_map._Group(STAGE_EMBEDDING, (), "", "", members, vectors)
    # Ordered sum gives the last row a mean one ulp above 1.0. Repeated
    # float addition rounds all four means to 1.0 and chooses the first rank.
    assert RecallMapBuilder._medoid(group) is members[3]


@pytest.mark.parametrize("cap", [3, 200])
def test_medoid_reuses_pairs_and_preserves_each_ordered_row(monkeypatch, cap):
    monkeypatch.setattr(recall_map, "_np", None)
    monkeypatch.setattr(recall_map, "MAX_POOL_NODES", cap)
    ids = ("a", "missing", "b", "a", "c", "d")
    members = [
        recall_map._Member(rank, Node(key, "trace", ""), (STAGE_EMBEDDING,))
        for key, rank in zip(ids, (8, 0, 9, 3, 4, 7), strict=True)
    ]
    # Both occurrences of "a" tie for the best mean. The later one has better rank.
    vectors = {"a": [1.0, 0.0, 0.0], "b": [1.0, 1.0, 0.0],
               "c": [1.0, -1.0, 0.0], "d": [0.0, 0.0, 1.0]}
    group = recall_map._Group(STAGE_EMBEDDING, (), "", "", members, vectors)
    present = [key for key in ids if key in vectors]
    cosine = recall_map.cosine_similarity
    expected = [[cosine(vectors[key], vectors[other]) for other in present if key != other]
                for key in present]
    calls = 0
    rows = []

    def counted(left, right):
        nonlocal calls
        calls += 1
        return cosine(left, right)

    def observe_sum(values):
        rows.append(list(values))
        return sum(rows[-1])

    monkeypatch.setattr(recall_map, "cosine_similarity", counted)
    monkeypatch.setattr(recall_map, "sum", observe_sum, raising=False)
    assert RecallMapBuilder._medoid(group) is members[3]
    assert rows == expected
    shared = sum(a != b for i, a in enumerate(present[:cap]) for b in present[i + 1:cap])
    assert calls == sum(map(len, expected)) - shared


def test_embedding_medoid_is_the_most_central_member(store: MemoryStore) -> None:
    """With vectors in play the medoid is maximal mean similarity, not rank."""

    outlier = make_node(store, "an outlying note about caching")
    centre = make_node(store, "a central note about caching")
    partner = make_node(store, "another note about caching")
    embed(store, outlier, [1.0, 0.9, 0.0])
    embed(store, centre, [1.0, 0.0, 0.0])
    embed(store, partner, [1.0, 0.05, 0.0])

    built = RecallMapBuilder(store).build(pool([outlier, centre, partner]), scope=SCOPE)

    assert built is not None
    (cluster,) = built.clusters
    assert cluster.count == 3
    assert cluster.medoid.node_id == partner.id
    assert cluster.medoid.node_id != outlier.id  # rank order would have said this


def test_unembeddable_nodes_are_left_out_rather_than_guessed(store: MemoryStore) -> None:
    node = make_node(store, "no structural key, no path, no anchor, no chunks")

    built = RecallMapBuilder(store).build(pool([node]), scope=SCOPE)

    assert built is not None
    assert built.clusters == ()
    assert built.pool_size == 1
    assert built.to_dict()["sel"] == {
        "v": "r1",
        "n": 1,
        "e": 1,
        "x": [0, 0, 0, 0, 0, 0, 0],
        "o": 0,
    }


# ----------------------------------------------------------------------
# Precedence across stages
# ----------------------------------------------------------------------


def test_structural_key_beats_a_path_on_the_same_node(store: MemoryStore) -> None:
    nodes = [
        make_node(
            store,
            "extraction writes the attestation",
            {"procedure_id": "postsession-extraction", "files": ["src/living_memory/x.py"]},
        ),
        make_node(store, "a delivery change", {"files": ["src/living_memory/delivery/shape.py"]}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    by_stage = {cluster.stage: cluster for cluster in built.clusters}
    assert set(by_stage) == {STAGE_STRUCTURAL, STAGE_PATH}
    assert by_stage[STAGE_STRUCTURAL].member_ids == (nodes[0].id,)
    assert by_stage[STAGE_PATH].member_ids == (nodes[1].id,)


def test_a_path_beats_an_anchor_on_the_same_node(store: MemoryStore) -> None:
    both = make_node(store, "a store change", {"files": ["src/living_memory/storage.py"]})
    anchored = make_node(store, "no path at all")
    seed_anchor(store, "how does the store migrate", [both, anchored])

    built = RecallMapBuilder(store).build(pool([both, anchored]), scope=SCOPE)

    assert built is not None
    by_stage = {cluster.stage: cluster for cluster in built.clusters}
    assert by_stage[STAGE_PATH].member_ids == (both.id,)
    assert by_stage[STAGE_ANCHOR].member_ids == (anchored.id,)


def test_an_anchor_beats_the_embedding_fallback_on_the_same_node(store: MemoryStore) -> None:
    both = make_node(store, "covered by an anchor and embedded too")
    loose = make_node(store, "only embedded")
    embed(store, both, [1.0, 0.0, 0.0])
    embed(store, loose, [1.0, 0.0, 0.0])
    seed_anchor(store, "which nodes carry chunks", [both])

    built = RecallMapBuilder(store).build(pool([both, loose]), scope=SCOPE)

    assert built is not None
    by_stage = {cluster.stage: cluster for cluster in built.clusters}
    assert by_stage[STAGE_ANCHOR].member_ids == (both.id,)
    assert by_stage[STAGE_EMBEDDING].member_ids == (loose.id,)


def test_mixed_pool_reaches_every_stage(monkeypatch: pytest.MonkeyPatch, store: MemoryStore) -> None:
    """All four stages fire on one pool; the response budget only trims them.

    The budget is lifted here on purpose. One serialized cluster costs 88
    characters of JSON keys before any content, so a four-stage map with real
    labels does not fit :data:`MAX_RESPONSE_CHARS` — which is the documented
    behaviour pinned by ``test_map_is_capped_in_clusters_and_in_characters``,
    and would otherwise hide whether the cascade ran at all.
    """

    structural = [
        make_node(
            store,
            "extraction writes the attestation",
            {"procedure_id": "postsession-extraction", "files": ["src/living_memory/x.py"]},
        ),
        make_node(store, "extraction runs offline", {"procedure_id": "postsession-extraction"}),
    ]
    paths = [
        make_node(store, "a delivery change", {"files": ["src/living_memory/delivery/shape.py"]}),
        make_node(store, "another delivery change", {"files": ["src/living_memory/delivery/diet.py"]}),
    ]
    anchored = [make_node(store, "the anchored leftover")]
    seed_anchor(store, "what did we decide about anchors", anchored)
    embedded = [
        make_node(store, "a leftover about pyproject packaging wheels"),
        make_node(store, "another leftover about pyproject packaging wheels"),
    ]
    for node in embedded:
        embed(store, node, [0.0, 1.0, 0.0])

    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 10_000)
    candidates = pool(structural + paths + anchored + embedded)
    original = deepcopy(candidates)
    builder = RecallMapBuilder(store)
    for hit in (False, True):
        with (
            patch.object(recall_map, "_structural_key", wraps=recall_map._structural_key) as structural_key,
            patch.object(recall_map, "_node_subsystem", wraps=recall_map._node_subsystem) as subsystem,
        ):
            built = builder.build(candidates, scope=SCOPE, task="mixed")
        assert builder.last_cache_hit is hit
        assert [call.args[0].id for call in structural_key.call_args_list] == [
            result.node.id for result in candidates
        ]
        assert [call.args[0].id for call in subsystem.call_args_list] == [
            node.id for node in paths + anchored + embedded
        ]
        assert candidates == original
        if not hit:
            cold = built.to_dict()
        else:
            assert built.to_dict() == cold

    assert built is not None
    by_stage = {cluster.stage: cluster for cluster in built.clusters}
    assert set(by_stage) == {STAGE_STRUCTURAL, STAGE_PATH, STAGE_ANCHOR, STAGE_EMBEDDING}
    # The node carrying both a procedure_id and a path is claimed by stage 1.
    assert by_stage[STAGE_STRUCTURAL].count == 2
    assert structural[0].id in by_stage[STAGE_STRUCTURAL].member_ids
    assert structural[0].id not in by_stage[STAGE_PATH].member_ids
    assert by_stage[STAGE_PATH].label.startswith("delivery ")
    assert by_stage[STAGE_ANCHOR].label == "what did we decide about anchors"
    assert built.covered == 7
    assert built.dropped == 0
    assert built.withheld == 0
    # Nothing was filtered, so the conditional cluster journal stays absent;
    # mandatory member-selection accounting is a separate additive sibling.
    assert "filtered" not in built.to_dict()


# ----------------------------------------------------------------------
# Determinism and the degenerate-map guard
# ----------------------------------------------------------------------


def test_two_builds_of_the_same_pool_are_identical(store: MemoryStore) -> None:
    nodes = [
        make_node(store, "alpha", {"procedure_id": "alpha-ritual"}),
        make_node(store, "beta", {"files": ["src/living_memory/postsession/b.py"]}),
        make_node(store, "gamma", {"procedure_id": "alpha-ritual"}),
        make_node(store, "delta", {"topic": "delta_topic"}),
    ]
    candidates = pool(nodes)

    # Same builder: the second build is served from the structure cache.
    builder = RecallMapBuilder(store)
    first = builder.build(candidates, scope=SCOPE, task="determinism")
    assert builder.last_cache_hit is False
    second = builder.build(candidates, scope=SCOPE, task="determinism")
    assert builder.last_cache_hit is True

    # Fresh builder: the second build recomputes the whole cascade.
    third = RecallMapBuilder(store).build(candidates, scope=SCOPE, task="determinism")

    assert first == second == third
    assert first is not None
    assert first.to_dict() == third.to_dict()
    assert first.render_compact() == third.render_compact()


def test_equal_cluster_scores_use_unique_best_original_ordinal(
    store: MemoryStore,
) -> None:
    beta = make_node(store, "beta", {"procedure_id": "beta-ritual"})
    alpha = make_node(store, "alpha", {"procedure_id": "alpha-ritual"})

    built = RecallMapBuilder(store).build(
        pool([beta, alpha]), scope=SCOPE
    )

    assert built is not None
    assert [cluster.label for cluster in built.clusters] == [
        "beta ritual",
        "alpha ritual",
    ]


@pytest.mark.parametrize("contexts", [
    ({"type": "root-cause"}, {"lesson_kind": "root_cause"}),
    ({"lesson_kind": "root_cause"}, {"lesson_kind": "root-cause"}),
    ({"type": "root_cause"}, {"lesson_kind": "root_cause"}),
])
def test_structural_keys_that_normalize_alike_still_get_distinct_labels(
    store: MemoryStore, contexts,
) -> None:
    nodes = [
        make_node(store, "a note about the failing deploy", contexts[0]),
        make_node(store, "a note about the filling disk", contexts[1]),
    ]

    builder = RecallMapBuilder(store)
    built = builder.build(pool(nodes), scope=SCOPE, task="raw-identity")
    warm = builder.build(pool(nodes), scope=SCOPE, task="raw-identity")
    assert builder.last_cache_hit
    assert warm.to_dict() == built.to_dict()

    assert built is not None
    labels = [cluster.label for cluster in built.clusters]
    assert labels == ["root cause deploy", "root cause"]
    assert [cluster.count for cluster in built.clusters] == [1, 1]
    # Not merged: each keeps its own member, and its own way to ask.
    assert [cluster.member_ids for cluster in built.clusters] == [
        (nodes[0].id,),
        (nodes[1].id,),
    ]
    # The *label* took the distinguishing term; the ask-hint did not follow it
    # there. A third token is where ``_echoes`` starts demanding two shared
    # tokens instead of one, so a hint that tracked the whole label would
    # tighten the curtail rule as a side effect of a naming fix.
    assert built.clusters[0].ask_hint == "root cause"
    assert len(built.clusters[0].ask_hint.split()) <= ASK_HINT_MAX_TOKENS


def test_vector_regions_sharing_their_top_terms_still_get_distinct_labels(
    store: MemoryStore,
) -> None:
    """Two regions, one vocabulary: the label must name the difference.

    Contents differ only by a trailing digit, which the term extractor drops,
    so both clusters rank exactly the same terms — the collision the c-TF-IDF
    stage can genuinely produce.
    """

    nodes = [make_node(store, f"recall path note caching {index}") for index in range(4)]
    embed(store, nodes[0], [1.0, 0.0, 0.0])
    embed(store, nodes[1], [1.0, 0.02, 0.0])
    embed(store, nodes[2], [0.0, 0.0, 1.0])
    embed(store, nodes[3], [0.0, 0.02, 1.0])

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    labels = [cluster.label for cluster in built.clusters]
    assert labels == ["caching note path", "caching note path recall"]
    assert [cluster.count for cluster in built.clusters] == [2, 2]
    # Extended with a real term, not renumbered into meaninglessness.
    assert "#" not in labels[1]
    assert built.clusters[1].member_ids == (nodes[2].id, nodes[3].id)


def test_anchor_queries_sharing_a_long_prefix_stay_distinguishable(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uniqueness is decided on the label the reader actually sees.

    Anchors work *because* one operator's questions share a house style, so two
    anchor queries agreeing for their first forty characters is the expected
    case, not a pathological one.
    """

    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 10_000)
    first = make_node(store, "a")
    second = make_node(store, "s")
    prefix = "what did retrieval weights decide about "
    seed_anchor(store, prefix + "august", [first])
    seed_anchor(store, prefix + "september", [second])

    built = RecallMapBuilder(store).build(pool([first, second]), scope=SCOPE)

    assert built is not None
    labels = [cluster.label for cluster in built.clusters]
    assert len(labels) == len(set(labels)) == 2
    assert all(len(label) <= MAX_LABEL_CHARS for label in labels)
    # The ask-hint is the anchor's own wording, untouched by disambiguation.
    hints = sorted(cluster.ask_hint for cluster in built.clusters)
    assert hints == [
        "what did retrieval weights decide about august",
        "what did retrieval weights decide about september",
    ]


@pytest.mark.parametrize("fail_collision_read", [False, True])
def test_build_selects_terms_once_only_for_groups_needing_them(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, fail_collision_read: bool,
) -> None:
    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 10_000)
    structural = make_node(store, "unused content", topic="glacier-survey")
    rescue = make_node(store, "alpine yellow", topic="ledger")
    path = make_node(store, "garden fork", file="src/router/core.py")
    prefix = "shared deployment pipeline verification checklist "
    anchors = []
    for word, month in (("zeppelin", "august"), ("barometer", "september")):
        node = make_node(store, word)
        anchors.append((seed_anchor(store, prefix + month, [node]).id, node))
    first, second = [node for _, node in sorted(anchors)]
    text = "ledger ledger ledger cobalt cobalt orbit orbit prism prism quartz"
    left, right = make_node(store, text, agent="left"), make_node(store, text, agent="right")
    embed(store, left, [1.0, 0.0])
    embed(store, right, [0.0, 1.0])
    results = pool([structural, rescue, path, first, second, left, right])

    batches = []
    read = store.term_document_frequencies

    def frequencies(terms):
        batches.append(terms)
        if fail_collision_read and second.content in terms:
            raise sqlite3.OperationalError("vocabulary unavailable")
        return read(terms)

    monkeypatch.setattr(store, "term_document_frequencies", frequencies)
    builder = RecallMapBuilder(store, max_clusters=len(results))
    with (
        patch.object(builder, "_bucket_term_candidates", wraps=builder._bucket_term_candidates) as select,
        patch.object(recall_map, "_terms", wraps=recall_map._terms) as extract,
    ):
        built = builder.build(results, scope=SCOPE, task="mixed")
        assert built is not None
        labels = {cluster.medoid.node_id: cluster.label for cluster in built.clusters}
        assert labels[left.id] == "cobalt orbit prism"
        # A failed later batch switches even previously ranked groups to TF.
        suffix = "ledger" if fail_collision_read else "quartz"
        assert labels[right.id] == f"cobalt orbit prism {suffix}"
        assert sorted(call.args[0][0].node.id for call in select.call_args_list) == sorted([
            path.id, left.id, right.id, rescue.id, second.id,
        ])
        assert [call.args[0] for call in extract.call_args_list].count(text) == 1
        assert first.content not in {term for batch in batches for term in batch}
        assert batches[1:3] == [["alpine", "yellow"], [second.content]]
        select.reset_mock()
        warm = builder.build(results, scope=SCOPE, task="mixed")
        assert builder.last_cache_hit
        assert warm == built
        select.assert_not_called()


@pytest.mark.parametrize("row_type", [list, tuple])
def test_a_cached_build_agrees_with_a_cold_one_on_embedding_clusters(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, row_type,
) -> None:
    """Warm stage 4 revalidates vectors and recomputes the same medoid."""

    outlier = make_node(store, "an outlying note about caching layers")
    centre = make_node(store, "a central note about caching layers")
    partner = make_node(store, "another note about caching layers")
    inputs = []

    def retain(values):
        row = row_type(values)
        inputs.append((row, tuple(row)))
        return row

    unpack = storage.unpack_chunk_embedding
    monkeypatch.setattr(storage, "unpack_chunk_embedding", lambda *args: retain(unpack(*args)))
    for node, vector in zip(
        (outlier, centre, partner), ([1.0, 0.9, 0.0], [1.0, 0.0, 0.0], [1.0, 0.05, 0.0]),
    ):
        embed(store, node, vector)
    candidates = pool([outlier, centre, partner])

    builder = RecallMapBuilder(store)
    cold = builder.build(candidates, scope=SCOPE, task="medoid")
    warm = builder.build(candidates, scope=SCOPE, task="medoid")

    assert builder.last_cache_hit is True
    assert cold == warm
    assert cold is not None
    assert len(cold.clusters) == 1
    assert cold.clusters[0].member_ids == (outlier.id, centre.id, partner.id)
    assert cold.clusters[0].medoid.node_id == partner.id  # not the top-ranked one
    assert inputs and all(tuple(row) == original for row, original in inputs)


def test_warm_embedding_map_skips_new_labels_but_refreshes_vectors_and_gate(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    nodes = [
        make_node(store, "orbital telemetry calibration sensor satellite spectrum"),
        make_node(store, "orbital telemetry drift sensor satellite alignment"),
        make_node(store, "orchard harvest irrigation fruits pruning rainfall"),
    ]
    for node, vector in zip(nodes, ([1.0, 0.0], [1.0, 0.0], [0.0, 1.0])):
        embed(store, node, vector)
    candidates = pool(nodes)
    builder = RecallMapBuilder(store)
    cold = builder.build(candidates, scope=SCOPE, task="warm-labels")
    assert cold is not None and len(cold.clusters) == 2
    labels = [cluster.label for cluster in cold.clusters]
    assert "orbital" in labels[0] and "harvest" in labels[1]

    def unexpected_label_work(_members):
        pytest.fail("A warm hit must not construct or rank new label terms")

    vector_reads = []
    node_vector = builder._node_vector

    def read_vector(chunks):
        vector_reads.append(len(chunks))
        return node_vector(chunks)

    df_requests = []
    frequencies = store.term_document_frequencies

    def read_frequencies(terms):
        df_requests.extend(terms)
        return frequencies(terms)

    monkeypatch.setattr(builder, "_ctfidf_label", unexpected_label_work)
    monkeypatch.setattr(builder, "_ranked_terms", unexpected_label_work)
    monkeypatch.setattr(builder, "_node_vector", read_vector)
    monkeypatch.setattr(store, "term_document_frequencies", read_frequencies)
    warm = builder.build(candidates, scope=SCOPE, task="warm-labels")

    assert builder.last_cache_hit and warm is not None
    assert payload_bytes(warm) == payload_bytes(cold)
    assert vector_reads == [1] * len(nodes)
    gate_terms = {term for label in labels for term in recall_map._terms(label)}
    assert set(df_requests) == gate_terms
    assert len(df_requests) == len(gate_terms)

    # FTS-only corpus changes leave the template revision alone. The retained
    # labels must still pass the current corpus gate on every warm build.
    revision = store.recall_map_revision()
    for _ in range(CORPUS_DOCUMENTS):
        make_node(store, " ".join(labels))
    assert store.recall_map_revision() == revision
    vector_reads.clear()
    df_requests.clear()
    gated = builder.build(candidates, scope=SCOPE, task="warm-labels")

    assert builder.last_cache_hit and gated is not None
    assert gated.clusters == () and gated.withheld == 2
    assert vector_reads == [1] * len(nodes)
    assert set(df_requests) == gate_terms


def test_warm_embedding_medoid_uses_current_windows(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    nodes = [
        make_node(store, "outlying orbital telemetry calibration"),
        make_node(store, "central orbital telemetry calibration"),
        make_node(store, "nearby orbital telemetry calibration"),
    ]
    for node, vector in zip(nodes, ([1.0, 0.9], [1.0, 0.0], [1.0, 0.05])):
        embed(store, node, vector)
    for node, near in zip(nodes[1:], (0.03, 0.02)):
        chunks = store.list_node_chunks(node.id)
        extra = TextChunk(node.content, 1, 0, 1, 0, len(node.content))
        store.replace_node_chunks(node.id, [
            (chunk_of(node.content), EncodedVector(chunks[0].embedding, "fixture")),
            (extra, EncodedVector([1.0, near], "fixture")),
        ])
    candidates = pool(nodes)
    builder = RecallMapBuilder(store)
    cold = builder.build(candidates, scope=SCOPE, task="fresh-medoid")
    assert cold is not None and cold.clusters[0].medoid.node_id == nodes[2].id

    with store.connection:
        store.connection.execute(
            "UPDATE node_chunk_embeddings SET content_fingerprint='stale' WHERE chunk_index=0 AND node_id IN (?, ?)",
            (nodes[1].id, nodes[2].id),
        )
    refreshed = builder.build(candidates, scope=SCOPE, task="fresh-medoid")
    assert not builder.last_cache_hit and refreshed is not None
    assert refreshed.clusters[0].medoid.node_id == nodes[1].id
    assert refreshed.clusters[0].label == cold.clusters[0].label
    assert refreshed.clusters[0].ask_hint == cold.clusters[0].ask_hint

    def unexpected_label_work(_members):
        pytest.fail("Unchanged membership must retain its label and hint")

    monkeypatch.setattr(builder, "_ctfidf_label", unexpected_label_work)
    warm = builder.build(candidates, scope=SCOPE, task="fresh-medoid")
    assert builder.last_cache_hit and warm is not None
    assert payload_bytes(warm) == payload_bytes(refreshed)


@pytest.mark.parametrize("fresh_vector", [None, [1.0, 0.0, 0.0]])
def test_warm_embedding_vector_refusal_rebuilds_with_real_labels(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch, fresh_vector
) -> None:
    nodes = [
        make_node(store, "orbital telemetry calibration"),
        make_node(store, "orbital telemetry alignment"),
    ]
    for node in nodes:
        embed(store, node, [1.0, 0.0])
    candidates = pool(nodes)
    builder = RecallMapBuilder(store)
    first = builder.build(candidates, scope=SCOPE, task="vector-refusal")
    assert first is not None and len(first.clusters) == 1

    labels = []
    label = builder._ctfidf_label

    def make_label(members):
        built = label(members)
        labels.append(built)
        return built

    monkeypatch.setattr(builder, "_ctfidf_label", make_label)
    if fresh_vector is None:
        store.delete_node_chunks(nodes[1].id)
    else:
        embed(store, nodes[1], fresh_vector)
    rebuilt = builder.build(candidates, scope=SCOPE, task="vector-refusal")
    cold = RecallMapBuilder(store).build(candidates, scope=SCOPE, task="vector-refusal")

    assert not builder.last_cache_hit
    assert rebuilt is not None and cold is not None
    assert payload_bytes(rebuilt) == payload_bytes(cold)
    assert labels == [cluster.label for cluster in cold.clusters]
    assert all("orbital" in label for label in labels)
    assert len(labels) == (1 if fresh_vector is None else 2)


def test_relevance_reorder_invalidates_a_greedy_embedding_template(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    left = make_node(store, "left vector deployment evidence")
    right = make_node(store, "right vector rollback evidence")
    bridge = make_node(store, "bridge vector transition evidence")
    embed(store, left, [1.0, 0.0])
    embed(store, right, [0.0, 1.0])
    embed(store, bridge, [1.0, 1.0])
    candidates = pool([left, right, bridge])
    builder = RecallMapBuilder(store)
    first = builder.build(
        candidates, scope=SCOPE, task="embedding-order"
    )

    assert first is not None
    assert [cluster.count for cluster in first.clusters] == [2, 1]

    labels = []
    label = builder._ctfidf_label

    def make_label(members):
        built = label(members)
        labels.append(built)
        return built

    monkeypatch.setattr(builder, "_ctfidf_label", make_label)
    candidates = pool([bridge, left, right])
    rebuilt = builder.build(
        candidates, scope=SCOPE, task="embedding-order"
    )
    cold = RecallMapBuilder(store).build(
        candidates, scope=SCOPE, task="embedding-order"
    )

    assert builder.last_cache_hit is False
    assert rebuilt is not None and cold is not None
    assert [cluster.count for cluster in rebuilt.clusters] == [3]
    assert payload_bytes(rebuilt) == payload_bytes(cold)
    assert labels == [cluster.label for cluster in cold.clusters]


def test_distinct_structural_keys_do_not_collapse_into_one_cluster(store: MemoryStore) -> None:
    """The degenerate-map guard: three keys must stay three clusters."""

    nodes = [
        make_node(store, "one", {"procedure_id": "alpha-ritual"}),
        make_node(store, "two", {"procedure_id": "beta-ritual"}),
        make_node(store, "three", {"procedure_id": "gamma-ritual"}),
        make_node(store, "four", {"procedure_id": "gamma-ritual"}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert len(built.clusters) == 3
    assert {cluster.label for cluster in built.clusters} == {
        "alpha ritual",
        "beta ritual",
        "gamma ritual",
    }
    assert sum(cluster.count for cluster in built.clusters) == 4


# ----------------------------------------------------------------------
# Caps
# ----------------------------------------------------------------------


def test_map_is_capped_in_clusters_and_in_characters(store: MemoryStore) -> None:
    nodes = [
        make_node(
            store,
            f"a long note about subsystem {index}: " + "content that runs on and on " * 8,
            {"topic": f"subsystem-{index}-work"},
        )
        for index in range(12)
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert len(built.clusters) <= MAX_CLUSTERS
    assert payload_chars(built) <= MAX_RESPONSE_CHARS
    assert len(built.render_compact()) <= MAX_INSTRUCTIONS_CHARS
    assert built.render_compact().startswith("memory also holds: ")
    assert built.to_dict()["pool"] == 12
    assert list(built.to_dict()["clusters"][0]) == [
        "label",
        "count",
        "medoid",
        "ask_hint",
        "plan_item",
    ]
    # Twelve keys, at most six clusters, and the budget takes more: what was
    # dropped is reported rather than passed off as everything memory holds.
    assert built.dropped == 12 - len(built.clusters)
    assert built.to_dict()["more"] == built.dropped


def test_examples_are_preserved_before_a_cluster_is_dropped(store: MemoryStore) -> None:
    """Two affordable clusters retain informative bounded examples."""

    long_tail = "content that runs on and on " * 6
    nodes = [
        make_node(store, f"note {index}: {long_tail}", {"topic": f"area-{name}"})
        for index, name in enumerate(("alpha", "beta"))
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert len(built.clusters) == 2
    assert built.dropped == 0
    assert payload_chars(built) <= MAX_RESPONSE_CHARS
    # Every example survived, bounded rather than discarded.
    examples = [cluster.medoid.example for cluster in built.clusters]
    assert all(example.endswith("…") for example in examples)
    assert all(
        MIN_MEDOID_EXAMPLE_CHARS <= len(example) <= MEDOID_EXAMPLE_CHARS
        for example in examples
    )


def _rich_gist_pool(store: MemoryStore) -> list[Node]:
    """A deterministic pool whose labels and medoids make the 700-char cap bind."""

    topics = (
        "cobalt-handoff",
        "saffron-checkpoint",
        "indigo-attestation",
        "marble-retention",
        "quartz-snapshot",
        "willow-recovery",
        "zephyr-latency",
        "ember-consumption",
    )
    return [
        make_node(
            store,
            f"{topic} preserves a detailed operational account: "
            + "plain material for the medoid example " * 8,
            {"topic": topic},
        )
        for topic in topics
    ]


def test_every_delivered_cluster_carries_an_informative_example(
    store: MemoryStore,
) -> None:
    built = RecallMapBuilder(store).build(
        pool(_rich_gist_pool(store)), scope=SCOPE, task="gist-present"
    )

    assert built is not None
    assert len(built.clusters) == MIN_CLUSTERS
    assert all(
        len(cluster.medoid.example) >= MIN_MEDOID_EXAMPLE_CHARS
        for cluster in built.clusters
    )
    assert all(cluster.medoid.example.endswith("…") for cluster in built.clusters)


@pytest.mark.parametrize("contents", [
    tuple(topic + (' 雪  "\\\x01 tail…' * 15) for topic in ("sqlite backup", "dns authority")),
    ("short", "x" * (MIN_MEDOID_EXAMPLE_CHARS - 2) + " tail" * 20),
])
def test_example_width_uses_the_serialized_shortened_text(store, monkeypatch, contents):
    candidates = pool([
        make_node(store, content, topic=topic)
        for topic, content in zip(("sqlite backup", "dns authority"), contents, strict=True)
    ])
    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 10_000)
    builder = RecallMapBuilder(store)
    with patch.object(recall_map, "_payload_size", wraps=_payload_size) as measure:
        full = builder.build(candidates, scope=SCOPE).to_dict()
    measure.assert_called_once()
    assert len(full["clusters"]) == 2
    examples = [cluster["medoid"]["example"] for cluster in full["clusters"]]

    # Enumerate feasible wire forms independently of the fitter's search.
    forms = {}
    for width in range(MIN_MEDOID_EXAMPLE_CHARS, MEDOID_EXAMPLE_CHARS + 1):
        payload = {**full, "clusters": []}
        for row, text in zip(full["clusters"], examples, strict=True):
            medoid = {**row["medoid"], "example": recall_map._shorten(text, width)}
            payload["clusters"].append({**row, "medoid": medoid})
        if all(len(row["medoid"]["example"]) >= min(MIN_MEDOID_EXAMPLE_CHARS, len(text))
               for row, text in zip(payload["clusters"], examples, strict=True)):
            size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            forms[size] = payload

    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", min(forms) - 1)
    assert not builder.build(candidates, scope=SCOPE).clusters

    for budget in range(min(forms), max(forms) + 1):
        monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", budget)
        expected = forms[max(size for size in forms if size <= budget)]
        assert builder.build(candidates, scope=SCOPE).to_dict() == expected


def test_unaffordable_examples_stop_at_the_informative_floor(store, monkeypatch):
    builder = RecallMapBuilder(store)
    candidates = pool([
        make_node(store, "x" * MEDOID_EXAMPLE_CHARS, topic="sqlite backup"),
        make_node(store, "y" * MEDOID_EXAMPLE_CHARS, topic="dns authority"),
    ])
    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 10_000)
    full = builder.build(candidates, scope=SCOPE)
    assert len(full.clusters) == 2
    monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", 1)
    with patch.object(recall_map, "_truncate", wraps=recall_map._truncate) as truncate:
        assert not builder._fit(list(full.clusters), payload_chars(full))
    assert truncate.call_count <= len(full.clusters)
    assert all(call.args[1] >= MIN_MEDOID_EXAMPLE_CHARS for call in truncate.call_args_list)


def test_example_budget_reflows_from_scratch_after_cluster_drops(
    store: MemoryStore,
) -> None:
    candidates = pool(_rich_gist_pool(store))

    reflowed = RecallMapBuilder(store).build(candidates, scope=SCOPE, task="reflow")
    direct = RecallMapBuilder(store, max_clusters=MIN_CLUSTERS).build(
        candidates, scope=SCOPE, task="reflow"
    )

    assert reflowed is not None and direct is not None
    assert reflowed.dropped == direct.dropped == len(candidates) - MIN_CLUSTERS
    assert reflowed.to_dict() == direct.to_dict()
    assert all(cluster.medoid.example for cluster in reflowed.clusters)
    journal = reflowed.to_dict()["filtered"]
    assert journal["dropped"] == reflowed.dropped
    assert journal.get("names_omitted", 0) + len(journal.get("names", [])) == (
        reflowed.dropped
    )


def test_rich_pool_uses_nearly_the_whole_response_budget(store: MemoryStore) -> None:
    built = RecallMapBuilder(store).build(
        pool(_rich_gist_pool(store)), scope=SCOPE, task="budget-utilization"
    )

    assert built is not None
    unused = MAX_RESPONSE_CHARS - payload_chars(built)
    assert 0 <= unused < len(built.clusters)


def test_selector_samples_yield_before_existing_cluster_content(
    store: MemoryStore,
) -> None:
    header = {
        "path": "src/generated.py",
        "kind": "source",
        "language": "python",
        "sha256": "a" * 64,
        "chunk": "1/1",
        "lines": "1-20",
    }
    ballast = make_node(store, "[file-chunk] " + json.dumps(header))
    built = RecallMapBuilder(store).build(
        pool([ballast, *_rich_gist_pool(store)]),
        scope=SCOPE,
        task="selector-budget",
    )

    assert built is not None
    payload = built.to_dict()
    assert payload_chars(built) <= MAX_RESPONSE_CHARS
    assert len(payload["clusters"]) == MIN_CLUSTERS
    assert payload["sel"]["x"] == [0, 0, 1, 0, 0, 0, 0]
    assert payload["sel"]["o"] == 1
    assert "q" not in payload["sel"]


def test_gist_floor_fitting_is_deterministic_cold_and_warm(store: MemoryStore) -> None:
    candidates = pool(_rich_gist_pool(store))
    warm_builder = RecallMapBuilder(store)

    first = warm_builder.build(candidates, scope=SCOPE, task="gist-determinism")
    second = warm_builder.build(candidates, scope=SCOPE, task="gist-determinism")
    cold = RecallMapBuilder(store).build(
        candidates, scope=SCOPE, task="gist-determinism"
    )

    assert first is not None and second is not None and cold is not None
    assert warm_builder.last_cache_hit is True
    assert first.to_dict() == second.to_dict() == cold.to_dict()


def test_a_map_that_cannot_afford_the_gist_floor_is_journal_only(
    store: MemoryStore,
) -> None:
    """Long proven hints do not buy breadth by shipping sub-floor gists."""

    nodes = [
        make_node(
            store,
            f"medoid {index} carries enough explanatory material " + "detail " * 16,
        )
        for index in range(2)
    ]
    for index, node in enumerate(nodes):
        seed_anchor(
            store,
            " ".join(
                [
                    f"anchor{index}",
                    "production",
                    "equivalence",
                    "verification",
                    "boundary",
                    "evidence",
                    "handoff",
                    "protocol",
                ]
            ),
            [node],
        )

    builder = RecallMapBuilder(store)
    built = builder.build(pool(nodes), scope=SCOPE, task="unaffordable-floor")

    assert built is not None
    assert built.clusters == ()
    assert built.dropped == 2
    assert built.withheld == 0
    assert built.render_compact() == ""
    assert payload_chars(built) <= MAX_RESPONSE_CHARS
    assert built.to_dict()["filtered"] == {
        "withheld": 0,
        "dropped": 2,
        "names": [
            ["d", "anchor0 production equi…", 1],
            ["d", "anchor1 production equi…", 1],
        ],
    }
    assert builder.last_curtailment.offers == 0


def test_a_map_with_nothing_to_say_is_no_map_at_all(store: MemoryStore) -> None:
    assert RecallMapBuilder(store).build([], scope=SCOPE) is None


def test_plan_items_are_transferable_todo_lines(store: MemoryStore) -> None:
    nodes = [
        make_node(store, "one", {"topic": "deploy-recipe"}),
        make_node(store, "two", {"topic": "deploy-recipe"}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE)

    assert built is not None
    assert built.plan_items() == ["if deploy recipe, lookup medoid+map_event_id"]


# ----------------------------------------------------------------------
# Cache: same key, same structure, until the corpus moves
# ----------------------------------------------------------------------


def test_cached_structure_survives_a_changed_pool_and_refreshes_counts(
    store: MemoryStore,
) -> None:
    nodes = [
        make_node(store, "alpha one", {"procedure_id": "alpha-ritual"}),
        make_node(store, "alpha two", {"procedure_id": "alpha-ritual"}),
        make_node(store, "alpha three", {"procedure_id": "alpha-ritual"}),
        make_node(store, "beta one", {"procedure_id": "beta-ritual"}),
    ]
    builder = RecallMapBuilder(store)

    first = builder.build(pool(nodes), scope=SCOPE, task="postsession extraction")
    assert first is not None
    assert builder.last_cache_hit is False

    # A later recall for the same task surfaces a different slice of the pool.
    second = builder.build(pool(nodes[1:]), scope=SCOPE, task="postsession extraction")
    assert second is not None
    assert builder.last_cache_hit is True
    assert builder.cache_size == 1  # the two task spellings fold to one key

    # Same labels in the same order; counts follow the pool in hand.
    assert [c.label for c in first.clusters] == [c.label for c in second.clusters]
    assert [c.ask_hint for c in first.clusters] == [c.ask_hint for c in second.clusters]
    assert [c.count for c in first.clusters] == [3, 1]
    assert [c.count for c in second.clusters] == [2, 1]


def test_cached_structure_refreshes_order_from_the_current_residual(
    store: MemoryStore,
) -> None:
    alpha = make_node(store, "alpha head", {"procedure_id": "alpha-ritual"})
    beta = [
        make_node(store, "beta head", {"procedure_id": "beta-ritual"}),
        make_node(store, "beta tail", {"procedure_id": "beta-ritual"}),
    ]
    builder = RecallMapBuilder(store)

    first = builder.build(
        pool([alpha, *beta]), scope=SCOPE, task="rank-refresh"
    )
    assert first is not None
    assert builder.last_cache_hit is False

    second_candidates = pool([beta[0], alpha, beta[1]])
    second = builder.build(second_candidates, scope=SCOPE, task="rank-refresh")
    assert second is not None
    assert builder.last_cache_hit is True

    # The templates retain their labels, hints and medoid choices, but their
    # presentation order follows this call's ranks: beta moves from ranks 1/2
    # (mass 5/6) to ranks 0/2 (mass 4/3).
    assert [cluster.label for cluster in first.clusters] == [
        "alpha ritual",
        "beta ritual",
    ]
    assert [cluster.label for cluster in second.clusters] == [
        "beta ritual",
        "alpha ritual",
    ]
    first_structure = {
        cluster.label: (cluster.ask_hint, cluster.medoid.node_id)
        for cluster in first.clusters
    }
    second_structure = {
        cluster.label: (cluster.ask_hint, cluster.medoid.node_id)
        for cluster in second.clusters
    }
    assert first_structure == second_structure
    assert {cluster.label: cluster.count for cluster in second.clusters} == {
        "alpha ritual": 1,
        "beta ritual": 2,
    }

    cold = RecallMapBuilder(store).build(
        second_candidates, scope=SCOPE, task="rank-refresh"
    )
    assert cold is not None
    assert [cluster.label for cluster in cold.clusters] == [
        cluster.label for cluster in second.clusters
    ]


def test_cached_build_recomputes_query_selection_every_time(store):
    alpha = make_node(store, "alpha", {"procedure_id": "alpha-ritual"})
    beta = make_node(store, "beta", {"procedure_id": "beta-ritual"})
    builder = RecallMapBuilder(store)
    first = builder.build(pool([alpha, beta]), scope=SCOPE, task="fresh-query")
    candidates = [RecallResult(node=alpha, score=0.0), *pool([beta])]
    warm = builder.build(candidates, scope=SCOPE, task="fresh-query")
    fresh = RecallMapBuilder(store).build(candidates, scope=SCOPE, task="fresh-query")
    assert first and first.pool_size == 2
    assert builder.last_cache_hit
    assert warm and fresh and payload_bytes(warm) == payload_bytes(fresh)
    assert warm.pool_size == 1
    assert [c.label for c in warm.clusters] == ["beta ritual"]
    assert warm.to_dict()["sel"]["x"] == [0, 0, 0, 0, 0, 1, 0]


@pytest.mark.parametrize("before, after, cache_hit", [
    ({"lesson_kind": "root-cause"}, {"lesson_kind": "root_cause"}, False),
    ({"lesson_kind": "root-cause"}, {"type": "root-cause"}, False),
    ({"files": ["src/root-cause/a.py"]}, {"files": ["src/root_cause/a.py"]}, False),
    ({"files": ["src/root_cause/a.py"]},
     {"topic": "root_cause", "files": ["src/root_cause/a.py"]}, False),
    ({"topic": "root_cause"}, {"files": ["src/root_cause/a.py"]}, False),
    ({"topic": "alpha_ritual"}, {"topic": "beta_ritual"}, True),
])
def test_cached_topics_follow_current_context(store, before, after, cache_hit):
    changed = make_node(store, "orbital telemetry calibration", before)
    stable = make_node(store, "orchard harvest rotation", {"topic": "beta_ritual"})
    candidates = pool([changed, stable])
    builder = RecallMapBuilder(store)
    first = builder.build(candidates, scope=SCOPE, task="current-context")
    assert builder.build(candidates, scope=SCOPE, task="current-context") == first
    assert builder.last_cache_hit
    revision = store.recall_map_revision()

    changed.context = {"scope": SCOPE, **after}
    original = deepcopy(candidates)
    current = builder.build(candidates, scope=SCOPE, task="current-context")
    assert builder.last_cache_hit is cache_hit
    assert store.recall_map_revision() == revision
    cold = RecallMapBuilder(store).build(candidates, scope=SCOPE, task="current-context")
    assert current.to_dict() == cold.to_dict()
    assert builder.build(candidates, scope=SCOPE, task="current-context").to_dict() == current.to_dict()
    assert builder.last_cache_hit
    assert candidates == original


@pytest.mark.parametrize("stage", [STAGE_ANCHOR, STAGE_EMBEDDING])
def test_cached_later_stages_match_member_ids_without_a_topic_template(store, stage):
    node = make_node(store, "orbital telemetry calibration")
    if stage == STAGE_ANCHOR:
        seed_anchor(store, "orbital telemetry calibration", [node])
    else:
        embed(store, node, [1.0, 0.0])
    builder = RecallMapBuilder(store)
    first = builder.build(pool([node]), scope=SCOPE, task="later-stage")
    assert [cluster.stage for cluster in first.clusters] == [stage]

    node.context["procedure_id"] = "fresh structural topic"
    warm = builder.build(pool([node]), scope=SCOPE, task="later-stage")
    assert builder.last_cache_hit
    assert warm.to_dict() == first.to_dict()

    newcomer = make_node(store, "another telemetry note", {"procedure_id": "fresh structural topic"})
    candidates = pool([node, newcomer])
    rebuilt = builder.build(candidates, scope=SCOPE, task="later-stage")
    assert not builder.last_cache_hit
    cold = RecallMapBuilder(store).build(candidates, scope=SCOPE, task="later-stage")
    assert rebuilt.to_dict() == cold.to_dict()
    assert [cluster.stage for cluster in rebuilt.clusters] == [STAGE_STRUCTURAL]
    assert rebuilt.clusters[0].member_ids == (node.id, newcomer.id)


def test_a_different_key_does_not_share_a_structure(store: MemoryStore) -> None:
    nodes = [make_node(store, "one", {"procedure_id": "alpha-ritual"})]
    builder = RecallMapBuilder(store)

    builder.build(pool(nodes), scope=SCOPE, task="first task")
    builder.build(pool(nodes), scope=SCOPE, task="second task")

    assert builder.last_cache_hit is False
    assert builder.cache_size == 2
    assert cache_key(SCOPE, task="first task") != cache_key(SCOPE, task="second task")


def test_corpus_movement_invalidates_the_cache_without_a_timer(store: MemoryStore) -> None:
    nodes = [
        make_node(store, "one about caching layers", {"procedure_id": "alpha-ritual"}),
        make_node(store, "two about caching layers", {"procedure_id": "alpha-ritual"}),
    ]
    builder = RecallMapBuilder(store)
    candidates = pool(nodes)

    builder.build(candidates, scope=SCOPE, task="caching")
    builder.build(candidates, scope=SCOPE, task="caching")
    assert builder.last_cache_hit is True

    # Writing a chunk moves the chunk-table revision, which is exactly what the
    # cached structure was validated against.
    embed(store, nodes[0], [1.0, 0.0, 0.0])

    builder.build(candidates, scope=SCOPE, task="caching")
    assert builder.last_cache_hit is False


def test_anchor_movement_invalidates_the_cache(store: MemoryStore) -> None:
    nodes = [make_node(store, "one", {"procedure_id": "alpha-ritual"})]
    builder = RecallMapBuilder(store)
    candidates = pool(nodes)

    builder.build(candidates, scope=SCOPE, task="anchors")
    builder.build(candidates, scope=SCOPE, task="anchors")
    assert builder.last_cache_hit is True

    seed_anchor(store, "a brand new question", nodes)

    builder.build(candidates, scope=SCOPE, task="anchors")
    assert builder.last_cache_hit is False


def test_cache_refuses_to_describe_a_pool_it_no_longer_covers(store: MemoryStore) -> None:
    """Stability is worth having only while it is stability about this pool."""

    first_pool = [
        make_node(store, "alpha one", {"procedure_id": "alpha-ritual"}),
        make_node(store, "alpha two", {"procedure_id": "alpha-ritual"}),
    ]
    builder = RecallMapBuilder(store)
    builder.build(pool(first_pool), scope=SCOPE, task="drift")

    second_pool = [
        make_node(store, "omega one", {"procedure_id": "omega-ritual"}),
        make_node(store, "omega two", {"procedure_id": "omega-ritual"}),
        make_node(store, "omega three", {"procedure_id": "omega-ritual"}),
    ]
    rebuilt = builder.build(pool(second_pool), scope=SCOPE, task="drift")

    assert builder.last_cache_hit is False
    assert rebuilt is not None
    assert [cluster.label for cluster in rebuilt.clusters] == ["omega ritual"]


def test_cached_structural_template_admits_a_node_it_never_saw(store: MemoryStore) -> None:
    """Stages 1 and 2 re-derive membership; they do not replay an id list."""

    seen = [
        make_node(store, "alpha one", {"procedure_id": "alpha-ritual"}),
        make_node(store, "alpha two", {"procedure_id": "alpha-ritual"}),
    ]
    builder = RecallMapBuilder(store)
    builder.build(pool(seen), scope=SCOPE, task="admit")

    newcomer = make_node(store, "alpha three", {"procedure_id": "alpha-ritual"})
    refitted = builder.build(pool([*seen, newcomer]), scope=SCOPE, task="admit")

    assert builder.last_cache_hit is True
    assert refitted is not None
    assert [cluster.count for cluster in refitted.clusters] == [3]
    assert newcomer.id in refitted.clusters[0].member_ids


def test_cached_path_template_cannot_steal_a_new_structural_cluster(
    store: MemoryStore,
) -> None:
    """Cache recount preserves the cascade's structural-before-path rule."""

    path_context = {"files": ["src/living_memory/recall_map.py"]}
    path_nodes = [
        make_node(store, f"path cache evidence {index}", path_context)
        for index in range(4)
    ]
    builder = RecallMapBuilder(store)
    first = builder.build(pool(path_nodes), scope=SCOPE, task="stage-precedence")
    assert first is not None
    assert builder.last_cache_hit is False
    assert {cluster.stage for cluster in first.clusters} == {STAGE_PATH}

    newcomer = make_node(
        store,
        "a structural lesson with the same file path",
        {**path_context, "lesson_kind": "production-equivalence-gap"},
    )
    rebuilt = builder.build(
        pool([*path_nodes, newcomer]), scope=SCOPE, task="stage-precedence"
    )

    # A path-only cached shape is not allowed to absorb the new stage-1
    # signature. Rebuilding recovers the name rather than silently omitting or
    # renaming the node after ``living_memory``.
    assert builder.last_cache_hit is False
    assert rebuilt is not None
    by_stage = {cluster.stage: cluster for cluster in rebuilt.clusters}
    assert newcomer.id in by_stage[STAGE_STRUCTURAL].member_ids
    assert newcomer.id not in by_stage[STAGE_PATH].member_ids


# ----------------------------------------------------------------------
# The delivery gate: a corpus statistic, and what it withholds
# ----------------------------------------------------------------------


def house_corpus(store: MemoryStore, word: str, count: int = CORPUS_DOCUMENTS) -> None:
    """A corpus whose every document carries ``word``: its house vocabulary."""

    for index in range(count):
        make_node(store, f"{word} routine {index} about scheduled maintenance")


def test_a_cluster_the_cascade_could_not_name_is_withheld(bare_store: MemoryStore) -> None:
    """Silence is cheaper than a row nobody can act on.

    ``widget`` is in every document of this corpus, so a cluster named after it
    says nothing that distinguishes it from the corpus — and a row like that
    costs a slot of a channel with a handful of them.
    """

    store = bare_store
    house_corpus(store, "widget")
    nodes = [
        make_node(store, f"widget upkeep {index}", {"topic": "widget"})
        for index in range(3)
    ]
    nodes.append(
        make_node(store, "the sealed holdout attestation", {"topic": "sealed-holdout"})
    )

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="gate")

    assert built is not None
    # The house word never reaches the wire, under any spelling and under no
    # catch-all label: it is removed, not renamed.
    assert [cluster.label for cluster in built.clusters] == ["sealed holdout"]
    assert all("widget" not in cluster.label for cluster in built.clusters)
    assert built.withheld == 1
    # ``covered`` still counts only what was delivered, and ``more`` still
    # means only what the budget dropped.
    assert built.covered == 1
    assert built.dropped == 0


def test_the_gate_is_a_corpus_statistic_not_a_word_list(
    bare_store: MemoryStore, tmp_path: Path
) -> None:
    """Two corpora, the same two labels, opposite verdicts.

    This is the property an enumerated blacklist cannot have, and it is the
    whole reason the gate is a statistic. Nothing in ``recall_map`` names
    ``widget`` or ``шестерёнка``. Each corpus withholds whichever of the two
    labels is built from *its own* house word and delivers the other, so the
    rule that was placed on one field corpus transfers to a corpus whose house
    vocabulary is different words — in a different script.
    """

    def verdicts(store: MemoryStore, house: str) -> set[str]:
        house_corpus(store, house)
        # Content that offers the enrichment nothing the key does not already
        # say, so each cluster reaches the gate on its key's own two words and
        # the verdict is the gate's alone.
        nodes = [
            make_node(store, f"widget cadence {index}", {"topic": "widget-cadence"})
            for index in range(2)
        ]
        nodes += [
            make_node(store, f"шестерёнка tempo {index}", {"topic": "шестерёнка-tempo"})
            for index in range(2)
        ]
        built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="transfer")
        return {cluster.label for cluster in built.clusters} if built else set()

    latin = verdicts(bare_store, "widget")
    with MemoryStore(tmp_path / "other-corpus.sqlite3") as other:
        cyrillic = verdicts(other, "шестерёнка")

    assert latin == {"шестерёнка tempo"}
    assert cyrillic == {"widget cadence"}


def test_no_observed_label_is_written_into_the_module() -> None:
    """The gate may not become a lookup table of what the field happened to show.

    Docstrings quote the field's degenerate labels because that is the evidence
    for the rule; *code* that compared against them would be a blacklist wearing
    a threshold, and would not transfer to the next corpus. So the check is on
    the module's real string constants, with every docstring removed first.
    """

    import ast

    source = (
        Path(__file__).resolve().parents[1] / "src" / "living_memory" / "recall_map.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]

    literals = {
        node.value.lower()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    observed = {"public", "test", "mmo", "server", "tools", "camera", "showcase"}
    # The one legitimate overlap is the path-container list stage 2 reads
    # directory names against, which predates this rule and decides where a
    # subsystem *starts*, not whether a label may be delivered.
    assert literals & observed <= recall_map._PATH_ROOT_SEGMENTS, sorted(
        (literals & observed) - recall_map._PATH_ROOT_SEGMENTS
    )


def test_a_pool_the_gate_empties_is_journaled_without_counting_an_offer(
    bare_store: MemoryStore,
) -> None:
    """A fully withheld pool persists why it is silent, without curtail cost."""

    store = bare_store
    house_corpus(store, "widget")
    nodes = [
        make_node(store, f"widget upkeep {index}", {"topic": "widget"})
        for index in range(3)
    ]

    builder = RecallMapBuilder(store)
    built = builder.build(pool(nodes), scope=SCOPE, task="silent")
    assert built is not None
    assert built.clusters == ()
    assert built.render_compact() == ""
    assert built.to_dict() == {
        "clusters": [],
        "pool": 3,
        "covered": 0,
        "filtered": {
            "withheld": 1,
            "dropped": 0,
            "names": [["w", "widget upkeep", 3]],
        },
        "sel": {
            "v": "r1",
            "n": 3,
            "e": 3,
            "x": [0, 0, 0, 0, 0, 0, 0],
            "o": 0,
        },
    }

    event = store.record_recall_event(
        query="what else is here",
        scope=SCOPE,
        ambient_context={"task": "silent"},
        recall_map=built.to_dict(),
    )
    (persisted,) = store.recent_recall_map_history(scope=SCOPE, task="silent")
    assert persisted["id"] == event.id
    assert persisted["recall_map"] == built.to_dict()

    # Journal-only payloads are observable but not offers: a key that keeps
    # going quiet never curtails itself into a collapse it cannot leave.
    for _ in range(4):
        again = builder.build(pool(nodes), scope=SCOPE, task="silent")
        assert again is not None and again.clusters == ()
    assert builder.last_curtailment.offers == 0


def test_without_corpus_statistics_the_gate_degrades_to_two_terms(
    bare_store: MemoryStore,
) -> None:
    """A store where "generic" is undefined admits a weak label rather than none.

    The empty store has no document frequencies to measure against, so the
    ``ic`` scale would call every label maximally rare or maximally common
    depending on which way the missing index is read. Withholding everything on
    a missing index is the worse failure, so what is left is the structural
    half of the predicate: two distinct content terms.
    """

    store = bare_store
    only = make_node(store, "the note", {"topic": "sealed-holdout"})

    builder = RecallMapBuilder(store)
    assert builder._document_count() <= 1
    assert builder._deliverable("sealed holdout") is True
    assert builder._deliverable("widget") is False
    assert builder._deliverable("") is False

    built = builder.build(pool([only]), scope=SCOPE, task="degraded")
    assert built is not None
    assert [cluster.label for cluster in built.clusters] == ["sealed holdout"]


def test_a_store_that_cannot_answer_the_index_still_builds_a_map(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old schema is not a reason to go quiet."""

    def unavailable(*_args, **_kwargs):
        raise sqlite3.OperationalError("no such table: nodes_fts_vocab")

    monkeypatch.setattr(type(store), "term_document_frequencies", unavailable)

    nodes = [
        make_node(store, "the first note", {"topic": "sealed-holdout"}),
        make_node(store, "the second note", {"topic": "sealed-holdout"}),
    ]
    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="old-store")

    assert built is not None
    assert [cluster.label for cluster in built.clusters] == ["sealed holdout"]


def test_a_house_word_structural_key_is_enriched_rather_than_lost(
    bare_store: MemoryStore,
) -> None:
    """Stage 1 gets the same rescue stage 2 gets, and only when it needs it.

    Six of the fifty-five ``server`` clusters in the field window were
    structural, not path: a stored key whose value is one house word is exactly
    as undeliverable as a bare directory segment. A key that already says
    something is left exactly alone.
    """

    store = bare_store
    house_corpus(store, "widget")
    generic = [
        make_node(store, "widget rotation drills the arm", {"procedure_id": "widget"}),
        make_node(store, "widget rotation seals the arm", {"procedure_id": "widget"}),
    ]
    specific = [
        make_node(store, "the ledger reconciles", {"procedure_id": "sealed-holdout-drill"}),
    ]

    built = RecallMapBuilder(store).build(
        pool(generic + specific), scope=SCOPE, task="structural-enrichment"
    )

    assert built is not None
    by_count = {cluster.count: cluster for cluster in built.clusters}
    enriched = by_count[2]
    assert enriched.label.startswith("widget ")
    assert len(enriched.label.split()) >= 2
    # Rescued rather than withheld: enrichment runs first, the gate is the net.
    assert built.withheld == 0
    # And the key that already said something keeps its own wording.
    assert by_count[1].label == "sealed holdout drill"
    assert by_count[1].ask_hint == "sealed holdout drill"


def test_enriched_ask_hints_still_clear_the_curtail_echo(bare_store: MemoryStore) -> None:
    """Richer labels must not tighten a pre-registered rule as a side effect.

    ``_echoes`` needs ``ceil(n/2)`` shared tokens for an ``n``-token phrasing,
    so one and two tokens ask for the same evidence and three asks for more.
    The enriched hint's tokens are a *superset* of the bare subsystem's, and it
    is still at most two tokens, so a query that cleared the old phrasing
    clears the new one by construction.
    """

    store = bare_store
    house_corpus(store, "widget")
    nodes = [
        make_node(
            store,
            f"the ledger reconciles checkpoint {index}",
            {"files": [f"src/living_memory/postsession/step{index}.py"]},
        )
        for index in range(3)
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="echo")

    assert built is not None
    (cluster,) = built.clusters
    bare = frozenset({"postsession"})
    enriched = token_set(cluster.ask_hint)
    assert len(cluster.ask_hint.split()) <= ASK_HINT_MAX_TOKENS
    assert bare <= enriched
    # Every query that used to clear the bare subsystem still clears the hint.
    for query in ("what did postsession decide", "postsession"):
        assert _echoes(bare, token_set(query))
        assert _echoes(enriched, token_set(query))


# ----------------------------------------------------------------------
# The filter journal: caps are allowed, being quiet about them is not
# ----------------------------------------------------------------------


def test_withheld_and_dropped_clusters_are_journaled_by_name_and_count(
    bare_store: MemoryStore,
) -> None:
    """Both filters report, and they report separately.

    "The memory had nothing to say" and "the channel was full" are opposite
    findings that both look like a short map from the outside, so the payload
    carries one number for each and never folds them together.
    """

    store = bare_store
    house_corpus(store, "widget")
    nodes: list[Node] = []
    for index in range(3):  # withheld: named after the corpus's house word
        nodes.append(make_node(store, f"widget upkeep {index}", {"topic": "widget"}))
    for index in range(8):  # deliverable, and more than the caps can carry
        nodes.append(
            make_node(
                store,
                f"sealed holdout attestation {index}: " + "material that runs on " * 8,
                {"topic": f"holdout-a{index}"},
            )
        )

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="journal")

    assert built is not None
    payload = built.to_dict()
    block = payload["filtered"]

    assert block["withheld"] == 1
    assert block["dropped"] == built.dropped > 0
    # ``dropped`` mirrors ``more`` so the block is self-contained; ``more``
    # itself keeps its exact old meaning and gains nothing from the gate.
    assert block["dropped"] == payload["more"]
    assert built.covered == sum(c["count"] for c in payload["clusters"])

    names = block["names"]
    assert 0 < len(names) <= FILTER_JOURNAL_NAMES
    # The gate's refusal leads, under the *enriched* name: stage 1 tried to
    # rescue the cluster and the terms it had to offer were house vocabulary
    # too, which is the case the gate exists for. Enrichment is the rescue, the
    # gate is the net, and the net reports what it caught.
    assert names[0] == ["w", "widget upkeep", 3]
    for tag, label, count in names:
        assert tag in ("w", "d")
        assert len(label) <= FILTER_JOURNAL_LABEL_CHARS
        assert count > 0
    # Names are convenience and give way to the budget; the count of what went
    # unnamed does not.
    assert block.get("names_omitted", 0) == block["withheld"] + block["dropped"] - len(names)
    assert block["names_omitted"] > 0


def test_filter_names_follow_the_delivery_boundary_on_repeated_builds(store, monkeypatch):
    nodes = _rich_gist_pool(store)
    for topic in (
        "journal evidence topic alpha",
        "journal evidence topics beta",
        "zebra project",
        "zebra project",
    ):
        nodes.append(make_node(store, f"{topic} {len(nodes)}", topic=topic))
    builder = RecallMapBuilder(store, max_clusters=2)
    monkeypatch.setattr(
        builder, "_deliverable", lambda label: not label.startswith(("journal", "zebra"))
    )

    # The space at the cut disappears, reversing the raw labels' sort order.
    withheld = [
        ["w", "zebra project", 2],
        ["w", "journal evidence topics…", 1],
        ["w", "journal evidence topic…", 1],
    ]
    for budget, kept, first_drop in (
        (2000, 2, "indigo attestation"),
        (400, 0, "cobalt handoff"),
        (2000, 2, "indigo attestation"),
    ):
        monkeypatch.setattr(recall_map, "MAX_RESPONSE_CHARS", budget)
        built = builder.build(pool(nodes), scope=SCOPE, task="filter")
        assert len(built.clusters) == kept
        assert built.to_dict()["filtered"] == {
            "withheld": 3,
            "dropped": 8 - kept,
            "names": [*withheld, ["d", first_drop, 1]],
            "names_omitted": 7 - kept,
        }


def test_a_filtered_cluster_never_appears_among_the_delivered_ones(
    bare_store: MemoryStore,
) -> None:
    """The hard rule the additive shape rests on.

    ``_delivered_items`` is paranoid about the *shape* of a cluster and not at
    all about extra ones, so a journal row inside ``clusters`` would be read as
    a delivered item by the curtail probe and as a novelty-consuming hint by
    the ae probe — on a cluster nobody was ever offered.
    """

    store = bare_store
    house_corpus(store, "widget")
    nodes = [make_node(store, f"widget upkeep {index}", {"topic": "widget"}) for index in range(2)]
    nodes.append(make_node(store, "the ledger reconciles", {"topic": "sealed-holdout"}))

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="never-inside")

    assert built is not None
    payload = built.to_dict()
    assert payload["filtered"]["withheld"] == 1
    assert len(payload["clusters"]) == 1
    for cluster in payload["clusters"]:
        assert set(cluster) == {"label", "count", "medoid", "ask_hint", "plan_item"}
        assert "widget" not in cluster["label"]
    assert built.render_compact() == "memory also holds: sealed holdout(1)"


def test_the_journal_block_is_absent_when_nothing_was_filtered(store: MemoryStore) -> None:
    """An unfiltered map adds only the mandatory selector accounting."""

    nodes = [
        make_node(store, "the first note", {"topic": "sealed-holdout"}),
        make_node(store, "the second note", {"topic": "anchor-bench-rotation"}),
    ]

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="unfiltered")

    assert built is not None
    assert built.withheld == 0 and built.dropped == 0
    assert list(built.to_dict()) == ["clusters", "pool", "covered", "sel"]


def test_the_journal_is_inside_the_response_budget(bare_store: MemoryStore) -> None:
    """The journal spends the same 700 characters the examples do."""

    store = bare_store
    house_corpus(store, "widget")
    nodes: list[Node] = [
        make_node(store, f"widget upkeep {index}", {"topic": f"widget-{'ab'[index % 2]}"})
        for index in range(4)
    ]
    for index in range(8):
        nodes.append(
            make_node(
                store,
                f"sealed holdout attestation {index}: " + "material that runs on " * 12,
                {"topic": f"sealed-holdout-chapter-{'ab'[index % 2]}{index}"},
            )
        )

    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="budget")

    assert built is not None
    assert "filtered" in built.to_dict()
    assert payload_chars(built) <= MAX_RESPONSE_CHARS
    assert len(built.render_compact()) <= MAX_INSTRUCTIONS_CHARS


def test_the_journal_survives_persistence_and_read_back(bare_store: MemoryStore) -> None:
    """The additive fields are what the field measurement will actually read."""

    store = bare_store
    house_corpus(store, "widget")
    nodes = [
        make_node(store, "the ledger reconciles", {"topic": "sealed-holdout"}),
        make_node(store, "widget maintenance", {"topic": "widget"}),
    ]
    built = RecallMapBuilder(store).build(pool(nodes), scope=SCOPE, task="persisted")
    assert built is not None
    assert built.withheld == 1

    event = store.record_recall_event(
        query="what else is here",
        scope=SCOPE,
        ambient_context={"task": "persisted"},
        recall_map=built.to_dict(),
    )
    (row,) = store.recent_recall_map_history(scope=SCOPE, task="persisted")
    assert row["id"] == event.id
    assert row["recall_map"] == built.to_dict()
    assert row["recall_map"]["filtered"] == {
        "withheld": 1,
        "dropped": 0,
        "names": [["w", "widget maintenance", 1]],
    }


def test_the_journal_changes_nothing_for_the_consumers_that_read_the_payload() -> None:
    """Additive means additive: every downstream reader is bit-identical.

    Checked against the two consumers this repository owns — the curtail
    probe's ``_delivered_items`` and the instructions channel's
    ``compose_map_section`` — because the third (the ae probe) reads the same
    ``clusters`` entries and reaching it would mean editing another repo.
    """

    from living_memory.instructions_map import _clusters_of, compose_map_section
    from living_memory.recall_map import _delivered_items

    plain = {
        "clusters": [
            {
                "label": "sealed holdout drill",
                "count": 4,
                "medoid": {"node_id": "01MEDOID", "example": "the note"},
                "ask_hint": "sealed holdout",
                "plan_item": "if sealed holdout drill, lookup medoid+map_event_id",
            }
        ],
        "pool": 40,
        "covered": 4,
        "more": 2,
    }
    journaled = {
        **plain,
        "filtered": {
            "withheld": 9,
            "dropped": 2,
            "names": [["w", "widget", 7], ["d", "anchor bench", 3]],
            "names_omitted": 5,
        },
    }

    assert _delivered_items(journaled) == _delivered_items(plain)
    assert _clusters_of(journaled) == _clusters_of(plain)
    rows = [{"recall_map": plain}], [{"recall_map": journaled}]
    assert compose_map_section(rows[1]) == compose_map_section(rows[0])
    assert compose_map_section(rows[0]) != ""


# ----------------------------------------------------------------------
# The mirrors, and the LLM-free contract
# ----------------------------------------------------------------------


def test_normalize_key_mirrors_consolidation_normalize_trigger() -> None:
    from living_memory.consolidation import _normalize_trigger

    for value in (
        "postsession-extraction",
        "per_role/recast-execution",
        "  Mixed_Case-Slug  ",
        "already words",
        "a3f19c8e77b204d5",
    ):
        assert normalize_key(value) == _normalize_trigger(value)


def test_chunk_revision_tracks_insert_and_delete(store: MemoryStore) -> None:
    node = make_node(store, "content that will gain a chunk")
    empty = store.recall_map_revision()

    embed(store, node, [1.0, 0.0, 0.0])
    populated = store.recall_map_revision()
    assert populated != empty
    assert store.recall_map_revision() == populated
    assert store.delete_node_chunks(node.id) == 1
    assert store.recall_map_revision() not in (empty, populated)


@pytest.fixture(params=[False, True], ids=["same-connection", "second-connection"])
def revision_writer(store, request):
    if request.param:
        with MemoryStore(store.db_path) as writer:
            yield writer
    else:
        yield store


@pytest.mark.parametrize("mutation", ["vector", "reinsert", "scope", "decay"])
def test_map_revision_follows_committed_chunks_and_membership(store, revision_writer, mutation):
    nodes = [
        make_node(store, "orbital telemetry measurements"),
        make_node(store, "orbital telemetry calibration"),
        make_node(store, "orchard harvest schedule", {"scope": "project:orchard"}),
    ]
    for node, vector in zip(nodes, ([1.0, 0.0], [1.0, 0.0], [0.0, 1.0])):
        embed(store, node, vector)
    builder = RecallMapBuilder(store)

    def build(current):
        live = [store.get_node(node.id) for node in nodes]
        return current.build(pool([node for node in live if not node.decayed]),
                             scope=SCOPE, task="corpus-membership")

    original = build(builder)
    assert original and len(original.clusters) == 2
    assert build(builder) == original and builder.last_cache_hit
    before = store.recall_map_revision()
    writer = revision_writer
    target = nodes[-1]
    with writer.connection:
        if mutation == "vector":
            writer.connection.execute(
                "UPDATE node_chunk_embeddings SET embedding = ? WHERE node_id = ?",
                (pack_chunk_embedding([1.0, 0.0]), target.id),
            )
        elif mutation == "reinsert":
            row = writer.connection.execute(
                "SELECT * FROM node_chunk_embeddings WHERE node_id = ?", (target.id,),
            ).fetchone()
            writer.connection.execute("DELETE FROM node_chunk_embeddings WHERE id = ?", (row["id"],))
            writer.connection.execute(
                f"INSERT INTO node_chunk_embeddings VALUES ({','.join('?' for _ in row)})", tuple(row),
            )
        elif mutation == "scope":
            writer.update_node(target.id, context={"scope": SCOPE})
        else:
            writer.connection.execute("UPDATE nodes SET decayed = 1 WHERE id = ?", (target.id,))

    assert store.recall_map_revision() != before
    changed = build(builder)
    assert changed and not builder.last_cache_hit
    assert changed == build(RecallMapBuilder(store))
    if mutation == "vector":
        assert len(changed.clusters) == 1
    elif mutation == "decay":
        assert changed.pool_size == 2
        with writer.connection:
            writer.connection.execute("UPDATE nodes SET decayed = 0 WHERE id = ?", (target.id,))
        revived = build(builder)
        assert not builder.last_cache_hit
        assert revived == original == build(RecallMapBuilder(store))
    else:
        assert changed == original


def test_bookkeeping_preserves_map_identity_without_scanning_chunks(store, revision_writer):
    node = make_node(store, "orbital telemetry calibration")
    embed(store, node, [1.0, 0.0])
    builder = RecallMapBuilder(store)
    candidates = pool([node])
    original = builder.build(candidates, scope=SCOPE, task="bookkeeping")
    before = store.recall_map_revision()
    revision_writer.record_access(node.id)
    statements = []
    store.connection.set_trace_callback(statements.append)
    try:
        after = store.recall_map_revision()
        warm = builder.build(candidates, scope=SCOPE, task="bookkeeping")
    finally:
        store.connection.set_trace_callback(None)
    assert before == after
    assert original == warm and builder.last_cache_hit
    assert any("chunk_scope_revision" in sql for sql in statements)
    assert not any(
        "node_chunk_embeddings" in sql.lower()
        and ("count(" in sql.lower() or "max(" in sql.lower())
        for sql in statements
    )
    assert warm == RecallMapBuilder(store).build(candidates, scope=SCOPE, task="bookkeeping")


@pytest.mark.parametrize("mutation,retains_template", [
    ("bookkeeping", True), ("chunkless", True), ("chunk", False), ("anchor", False),
])
def test_filtered_key_preserves_revision_sensitive_eviction(
    store, monkeypatch, mutation, retains_template,
):
    monkeypatch.setattr(recall_map, "MAX_CACHE_ENTRIES", 2)
    left = make_node(store, "a note about the failing deploy", {"type": "root-cause"})
    right = make_node(store, "a note about the filling disk", {"lesson_kind": "root_cause"})
    filtered = [RecallResult(node=left, score=0.0)]
    builder = RecallMapBuilder(store)

    def build(key, candidates):
        return builder.build(candidates, scope=SCOPE, task=key).to_dict()

    empty = build("filtered", filtered)
    if mutation == "bookkeeping":
        store.record_access(left.id)
    elif mutation == "chunkless":
        make_node(store, "a different source")
    elif mutation == "chunk":
        embed(store, right, [1.0, 0.0])
    else:
        store.connection.execute("UPDATE metadata SET value = value + 1 WHERE key = 'query_anchor_revision'")
        store.connection.commit()
    offered = build("positive", pool([left, right]))
    assert offered["clusters"][0]["label"] == "root cause deploy"
    assert build("filtered", filtered) == empty
    assert build("pressure", filtered) == empty
    returned = build("positive", pool([left]))
    assert builder.last_cache_hit is retains_template
    assert returned["clusters"][0]["label"] == ("root cause deploy" if retains_template else "root cause")


def test_transactional_filtered_key_leaves_positive_template_in_place(store):
    left = make_node(store, "a note about the failing deploy", {"type": "root-cause"})
    right = make_node(store, "a note about the filling disk", {"lesson_kind": "root_cause"})
    builder = RecallMapBuilder(store)
    builder.build(pool([left, right]), scope=SCOPE, task="positive")
    store.connection.execute("BEGIN")
    builder.build([RecallResult(node=left, score=0.0)], scope=SCOPE, task="positive")
    store.connection.rollback()
    returned = builder.build(pool([left]), scope=SCOPE, task="positive")
    assert builder.last_cache_hit and returned.clusters[0].label == "root cause deploy"


@pytest.mark.parametrize("filtered", [False, True], ids=["clusters", "empty-selection"])
def test_map_never_retains_transactional_structure(store, filtered):
    nodes = [make_node(store, "orbital telemetry calibration"),
             make_node(store, "orchard harvest schedule")]
    for node, vector in zip(nodes, ([1.0, 0.0], [0.0, 1.0])):
        embed(store, node, vector)
    candidates = [RecallResult(node=node, score=0.0) for node in nodes] if filtered else pool(nodes)

    def build(current):
        return current.build(candidates, scope=SCOPE, task="transaction")

    builder = RecallMapBuilder(store)
    original = build(builder)
    assert original is not None
    assert build(builder) == original
    assert builder.last_cache_hit is (not filtered)
    committed = store.recall_map_revision()
    cached = dict(builder._cache)
    store.connection.execute("BEGIN")
    assert store.recall_map_revision() is None
    assert build(builder) == original and not builder.last_cache_hit
    store.connection.execute(
        "UPDATE node_chunk_embeddings SET embedding = ? WHERE node_id = ?",
        (pack_chunk_embedding([1.0, 0.0]), nodes[1].id),
    )
    transient_revision = store.chunk_corpus_revisions()
    transient = build(builder)
    assert transient == build(RecallMapBuilder(store)) and not builder.last_cache_hit
    assert build(builder) == transient and not builder.last_cache_hit
    assert builder._cache == cached
    store.connection.rollback()
    assert store.recall_map_revision() == committed
    assert build(builder) == original == build(RecallMapBuilder(store))
    assert builder.last_cache_hit is (not filtered)

    # A different committed vector can reuse the rolled-back counter value.
    with store.connection:
        store.connection.execute(
            "UPDATE node_chunk_embeddings SET embedding = ? WHERE node_id = ?",
            (pack_chunk_embedding([0.0, 1.0]), nodes[0].id),
        )
    assert store.chunk_corpus_revisions() == transient_revision
    assert build(builder) == build(RecallMapBuilder(store)) and not builder.last_cache_hit


def test_scope_only_format_keeps_map_identity_across_writable_upgrade(store):
    node = make_node(store, "orbital telemetry calibration")
    embed(store, node, [1.0, 0.0])
    with store.connection:
        store.connection.execute("UPDATE metadata SET value = '4' WHERE key = 'chunk_scope_revision_format'")
        store.connection.execute("DELETE FROM metadata WHERE key = 'map_chunk_revision'")
    with ReadOnlyAuditStore.open_path(store.db_path) as reader:
        before = reader.recall_map_revision()
        assert before is not None
        make_node(store, "pending repair")
        assert reader.recall_map_revision() == before
        embed(store, node, [0.0, 1.0])
        changed = reader.recall_map_revision()
        assert changed > before
        scopes = reader.chunk_corpus_revisions()
        pending = reader.pending_chunk_revision()
        with MemoryStore(store.db_path) as upgraded:
            assert reader.recall_map_revision() == changed
            assert reader.chunk_corpus_revisions() == scopes
            assert reader.pending_chunk_revision() == pending
            embed(upgraded, node, [1.0, 0.0])
            assert reader.recall_map_revision() > changed


@pytest.mark.parametrize("missing", ["chunk_scope_revision_format", "chunk-format", "map_chunk_revision", "query_anchor_revision"])
@pytest.mark.parametrize("filtered", [False, True], ids=["clusters", "empty-selection"])
def test_legacy_read_only_map_rebuilds_without_reusable_identity(store, missing, filtered):
    node = make_node(store, "orbital telemetry calibration")
    embed(store, node, [1.0, 0.0])
    if missing == "chunk-format":
        with store.connection:
            store.connection.execute(
                "UPDATE metadata SET value = 'unsupported' WHERE key = 'chunk_scope_revision_format'"
            )
    else:
        with store.connection:
            store.connection.execute("DELETE FROM metadata WHERE key = ?", (missing,))
    candidates = [RecallResult(node=node, score=0.0)] if filtered else pool([node])
    with ReadOnlyAuditStore.open_path(store.db_path) as reader:
        builder = RecallMapBuilder(reader)
        assert reader.recall_map_revision() is None
        for _ in range(2):
            warm = builder.build(candidates, scope=SCOPE, task="legacy")
            fresh = RecallMapBuilder(reader).build(candidates, scope=SCOPE, task="legacy")
            assert warm is not None and warm == fresh
            assert bool(warm.clusters) is not filtered
            assert not builder.last_cache_hit and builder.cache_size == 0
        assert reader.connection.total_changes == 0


def test_module_imports_nothing_that_calls_a_model_or_the_network() -> None:
    """The recall path may not grow an LLM or a socket by accident."""

    source = (
        Path(__file__).resolve().parents[1] / "src" / "living_memory" / "recall_map.py"
    ).read_text(encoding="utf-8")
    imports = [
        line.strip()
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "living_memory" not in line
    ]
    assert imports  # the scan found something to check
    forbidden = (
        "anthropic",
        "openai",
        "httpx",
        "requests",
        "urllib",
        "socket",
        "http",
        "aiohttp",
        "sentence_transformers",
        "transformers",
        "torch",
    )
    for line in imports:
        assert not any(name in line for name in forbidden), line
    # The one local import that could pull a model in is not taken.
    assert "LocalEmbeddingModel" not in source


# ----------------------------------------------------------------------
# The frozen `sel` wire contract, guarded on the wire itself
# ----------------------------------------------------------------------
#
# `tests/test_recall_map_pool.py` guards the same contract one layer down, on
# the tuples and on `_SelectionLedger.freeze`. These guard what a *reader*
# actually receives: the `sel` block of `to_dict()`, which is what the server
# persists into `recall_events.recall_map`.
#
# A build is the only place the two halves meet -- a ledger that trims
# correctly still says nothing if the payload is assembled from somewhere else
# -- so these are end-to-end on purpose, and they cost one small store each.


@pytest.fixture(autouse=True)
def _valves_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep query and usefulness settings independent of the host shell."""

    for name in (
        POOL_USEFULNESS_GATE_ENV,
        POOL_USEFULNESS_FLOOR_ENV,
        "LM_RECALL_MIN_SCORE",
    ):
        monkeypatch.delenv(name, raising=False)


def _rated_node(
    store: MemoryStore, content: str, key: str, usefulness: float
) -> Node:
    """A pool member carrying an explicit usefulness verdict.

    ``make_node`` folds its extras into ``context``; the usefulness gate reads
    ``stats``, so these rows are built directly.
    """

    return store.create_node(
        level="trace",
        content=content,
        context={"scope": SCOPE, "procedure_id": key},
        stats={"usefulness_score": usefulness},
    )


def _two_cluster_pool(store: MemoryStore) -> list[Node]:
    """Two structural clusters, enough to clear :data:`MIN_CLUSTERS`."""

    return [
        _rated_node(store, "alpha ritual step one", "alpha-ritual", 0.9),
        _rated_node(store, "alpha ritual step two", "alpha-ritual", 0.9),
        _rated_node(store, "beta ritual step one", "beta-ritual", 0.9),
        _rated_node(store, "beta ritual step two", "beta-ritual", 0.9),
    ]


def test_sel_contract_an_unarmed_build_puts_exactly_seven_counts_on_the_wire(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seven counts is the signature of a server with no gate armed.

    The field diagnosis rests on it: ``sel.x`` of width seven in the recorded
    events is *how* we know neither valve is charged in production. That
    inference holds only while an unarmed build cannot emit any other width,
    so the width is the assertion and the counts are incidental to it.
    """

    built = RecallMapBuilder(store).build(
        pool(_two_cluster_pool(store)),
        scope=SCOPE,
        task="sel-width-unarmed",
    )

    assert built is not None
    sel = built.to_dict()["sel"]
    assert len(sel["x"]) == len(SELECTION_REASON_CODES) == 7
    assert sel["x"] == [0, 0, 0, 0, 0, 0, 0]
    assert sel["n"] == sel["e"] + sum(sel["x"]) == 4
    # The version tag travels with the vector; a width change without one
    # would be the unannounced break this guard exists to catch.
    assert sel["v"] == "r1"


def test_sel_contract_wire_counts_sit_at_their_frozen_positions(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sel.x` is read by index, so the index is the contract.

    The expected vector below is written out with its offsets hardcoded,
    exactly as a reader of a stored event hardcodes them, and then the offsets
    are checked against the tuple. Move ``fc`` or ``lr`` and the two halves
    disagree -- which is the failure, and it is not an arithmetic one.
    """

    header = json.dumps(
        {
            "path": "src/generated.py",
            "kind": "source",
            "language": "python",
            "sha256": "b" * 64,
            "chunk": "1/1",
            "lines": "1-20",
        }
    )
    ballast = make_node(store, "[file-chunk] " + header)
    unrelated = make_node(store, "a node without current query evidence")
    kept = _two_cluster_pool(store)

    built = RecallMapBuilder(store).build(
        [*pool([ballast]), RecallResult(node=unrelated, score=0.0), *pool(kept)],
        scope=SCOPE,
        task="sel-positions",
    )

    assert built is not None
    counts = built.to_dict()["sel"]["x"]
    assert counts == [0, 0, 1, 0, 0, 1, 0]
    #        index:   0  1  2  3  4  5  6
    assert SELECTION_REASON_CODES[2] == "fc"  # the file-chunk ballast row
    assert SELECTION_REASON_CODES[5] == "lr"  # the row without query evidence
    assert sum(counts) == 2


def test_sel_contract_only_an_armed_gate_widens_the_wire_vector(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same store, same residual, same history -- only a valve moves.

    Width seven means "unarmed" only if arming is what produces width eight,
    and the frozen prefix has to survive the extension unchanged: that is the
    whole content of calling the ``sel`` contract additive.
    """

    hub = _rated_node(
        store, "alpha ritual the map keeps re-offering", "alpha-ritual", 0.078
    )
    candidates = pool([hub, *_two_cluster_pool(store)])

    unarmed = RecallMapBuilder(store).build(
        candidates, scope=SCOPE, task="sel-arming"
    )
    assert unarmed is not None
    unarmed_sel = unarmed.to_dict()["sel"]
    assert len(unarmed_sel["x"]) == 7
    assert unarmed_sel["x"] == [0, 0, 0, 0, 0, 0, 0]
    assert unarmed_sel["e"] == 5

    monkeypatch.setenv(POOL_USEFULNESS_GATE_ENV, "on")
    monkeypatch.setenv(POOL_USEFULNESS_FLOOR_ENV, "0.25")
    armed = RecallMapBuilder(store).build(
        candidates, scope=SCOPE, task="sel-arming"
    )
    assert armed is not None
    armed_sel = armed.to_dict()["sel"]

    assert len(armed_sel["x"]) == 8
    assert armed_sel["x"] == [0, 0, 0, 0, 0, 0, 0, 1]
    assert armed_sel["x"][:7] == unarmed_sel["x"]
    assert POOL_GATE_REASON_CODES[0] == "uf"
    assert armed_sel["e"] == 4
    assert armed_sel["n"] == unarmed_sel["n"] == 5
    # The vector got wider and nothing else about how it is read changed.
    assert armed_sel["v"] == unarmed_sel["v"] == "r1"
    assert armed_sel["n"] == armed_sel["e"] + sum(armed_sel["x"])
