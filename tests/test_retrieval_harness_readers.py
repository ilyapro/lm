"""Qualification survives postsession harness adapters."""

from __future__ import annotations

from dataclasses import replace

import pytest

from living_memory import retrieval_harness as harness
from living_memory.postsession.counterfactual import _as_replay_results
from living_memory.postsession.usage_metric import _replay_results


@pytest.fixture
def runs() -> list[harness.HarnessRun]:
    item = harness.GoldsetItem(
        query_id="reference", query="checkpoint cursor", scope="project:fixture",
        ambient_context=None, depth=1, max_results=5, relevant_node_ids=("source",),
        stratum="content_grounded", tail=False, source_event_id=None,
        provenance={"recorded_created_at": "2026-01-01T00:00:00Z"},
    )
    result = harness.HarnessResult(
        node_id="source", rank=1, level="trace", scope="project:fixture", score=0.9,
        bm25_score=1.0, vector_score=0.9, graph_score=0.0, trigger_score=0.0,
        methods=("bm25", "vector"), withheld="below_threshold",
    )
    return [
        harness.HarnessRun(item=item, results=(result,)),
        harness.HarnessRun(
            item=replace(item, query_id="qualified"),
            results=(replace(result, withheld=None),),
        ),
    ]


def test_postsession_adapters_preserve_the_source_verdict(runs) -> None:
    for run in runs:
        expected = run.results[0].withheld
        assert _as_replay_results(run)[0].withheld == expected
        assert _replay_results([result.to_dict() for result in run.results])[0].withheld == expected
