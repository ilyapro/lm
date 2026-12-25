"""Persisted pool measurements remain optional on curtailed recall maps."""
from __future__ import annotations

from pathlib import Path

import pytest

from living_memory.storage import MemoryStore


@pytest.mark.parametrize("decay", [False, True])
def test_recall_residual_preserves_unmeasured_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decay: bool) -> None:
    import os

    from living_memory.config import MemoryConfig
    from living_memory.recall_map import CURTAIL_STREAK, RecallMapBuilder
    from living_memory.retrieval import MemoryRecallService

    for key in os.environ:
        if key.startswith("LM_MAP_"):
            monkeypatch.delenv(key, raising=False)
    if decay:
        monkeypatch.setenv("LM_MAP_CURTAIL_DECAY", "1")
    scope, task = "project:test", "skip-pool"
    config = MemoryConfig(db_path=tmp_path / "recall.sqlite3", embedding_model="hash")
    with MemoryStore(config) as store:
        for index in range(15):
            store.create_node(level="trace", content=f"database migration rollback {index}", context={"scope": scope})
        for index in range(CURTAIL_STREAK):
            store.record_recall_event(
                query="unrelated housekeeping", scope=scope, ambient_context={"task": task},
                recall_map={"clusters": [{"label": "orchard inspection", "count": 1,
                                          "medoid": {"node_id": f"absent-{index}"}}],
                            "pool": 1, "covered": 1},
            )
        if decay:
            store.record_recall_event(
                query="unrelated housekeeping", scope=scope, ambient_context={"task": task},
                recall_map={"clusters": [], "covered": 0, "curtailed": True,
                            "streak": CURTAIL_STREAK, "pd": "0123456789abcdef"},
            )
        service = MemoryRecallService(store)
        selected = service.memory_recall(
            "database migration rollback", scope=scope, max_results=3,
            ambient_context={"task": task},
        )
        assert len(selected) == 3 and service.last_residual
        built = RecallMapBuilder(store).build(service.last_residual, scope=scope, task=task)
        assert built is not None and built.pool_size is None and built.selection is None
        payload = built.to_dict()
        assert payload == {"clusters": [], "covered": 0, "curtailed": True,
                           "streak": CURTAIL_STREAK + int(decay)}
        store.attach_recall_map(service.last_recall_event_id, payload)
    with MemoryStore(config) as reopened:
        assert reopened.recent_recall_map_history()[0]["recall_map"] == payload
