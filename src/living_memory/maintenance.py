"""Explicit maintenance commands for Living Memory stores."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import sqlite3
import sys

from living_memory.config import MemoryConfig, load_config
from living_memory.health_audit import open_read_only_store
from living_memory.models import RetrievalPolicyFloors, RetrievalWeights
from living_memory.scope import scope_family
from living_memory.storage import (
    DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH,
    DEFAULT_DECAYED_CONNECTION_PURGE_BATCH,
    DEFAULT_INCREMENTAL_VACUUM_PAGES,
    DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH,
    DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH,
    RECALL_TELEMETRY_PRUNE_KEYS,
    MemoryStore,
    _weights_from_row,
)

_WEIGHT_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class RetrievalFloorChange:
    """Audited before/after reseat for one persisted retrieval-weight row."""

    scope: str
    family: str
    floor: RetrievalPolicyFloors | None
    before: RetrievalWeights
    after: RetrievalWeights

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "family": self.family,
            "floor": asdict(self.floor) if self.floor is not None else None,
            "before": _weights_to_dict(self.before),
            "after": _weights_to_dict(self.after),
        }


def reseat_retrieval_floors(
    store: MemoryStore,
    *,
    apply: bool = False,
) -> list[RetrievalFloorChange]:
    """Reseat persisted retrieval weights through the shared storage floor policy.

    Dry-run mode is the default: callers get the full audit list and no rows are
    written. Apply mode writes only rows whose before/after weights differ.
    """

    if not apply:
        return retrieval_floor_changes(store)

    scopes = store.connection.execute("SELECT scope FROM retrieval_weights ORDER BY scope").fetchall()
    changes: list[RetrievalFloorChange] = []
    for (scope,) in scopes:
        with store.transaction(immediate=True):
            row = store.connection.execute(
                "SELECT * FROM retrieval_weights WHERE scope = ?", (scope,),
            ).fetchone()
            if row is None:
                continue
            change = _floor_change(store, _weights_from_row(row))
            if change is None:
                continue
            saved = store.set_retrieval_weights(scope, **_weights_to_dict(change.after))
        changes.append(replace(change, after=saved))
    return changes


def retrieval_floor_changes(store: MemoryStore) -> list[RetrievalFloorChange]:
    """Preview persisted weight rows and their evidence in one read snapshot."""
    with store.read_snapshot():
        # Validate the evidence schema even when there are no weight rows.
        store.connection.execute("SELECT id, scope, decayed FROM nodes LIMIT 0")
        store.connection.execute(
            "SELECT source_id, target_id, type, metadata FROM connections LIMIT 0"
        )
        rows = store.connection.execute(
            """
            SELECT scope, bm25, vector, graph, learning_rate, updated_at
            FROM retrieval_weights ORDER BY scope
            """
        )
        return [
            change for row in rows
            if (change := _floor_change(store, _weights_from_row(row))) is not None
        ]


def _floor_change(store: MemoryStore, before: RetrievalWeights) -> RetrievalFloorChange | None:
    after = store.apply_retrieval_weight_floors(before.scope, before)
    if not _weights_differ(before, after):
        return None
    family = scope_family(before.scope)
    return RetrievalFloorChange(
        scope=before.scope,
        family=family,
        floor=store.config.retrieval_policy_floors.get(family),
        before=before,
        after=after,
    )


def stale_session_retrieval_weights(
    store: MemoryStore,
    *,
    max_age_days: float | None = None,
    limit: int | None = None,
    now: datetime | None = None,
) -> list[RetrievalWeights]:
    """Preview stale node-less ``session:*`` retrieval weights in one read snapshot."""

    with store.read_snapshot():
        store.connection.execute("SELECT scope FROM nodes LIMIT 0")
        store.connection.execute("SELECT scope, updated_at FROM retrieval_weights LIMIT 0")
        return store.list_stale_session_retrieval_weights(
            max_age_days=max_age_days,
            limit=limit,
            now=now,
        )


def prune_stale_session_retrieval_weights(
    store: MemoryStore,
    *,
    max_age_days: float | None = None,
    limit: int | None = None,
    batch_size: int = DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH,
    now: datetime | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or prune stale node-less ``session:*`` retrieval-weight rows.

    Dry-run mode is the default and performs zero writes. Apply mode drains in
    bounded batches using :meth:`MemoryStore.prune_stale_session_retrieval_weights`.
    """

    effective_ttl = (
        store.config.session_retrieval_weight_ttl_days
        if max_age_days is None
        else float(max_age_days)
    )
    if not apply:
        candidates = stale_session_retrieval_weights(
            store, max_age_days=effective_ttl, limit=limit, now=now,
        )
        return {
            "mode": "dry-run",
            "applied": False,
            "max_age_days": effective_ttl,
            "affected_count": len(candidates),
            "scopes": [item.scope for item in candidates],
        }

    step_limit = int(batch_size)
    if step_limit < 1:
        raise ValueError("batch_size must be positive")
    remaining = None if limit is None else int(limit)
    if remaining is not None and remaining < 1:
        raise ValueError("limit must be positive")

    deleted_total = 0
    batches = 0
    while True:
        chunk_limit = step_limit if remaining is None else min(step_limit, remaining)
        if chunk_limit < 1:
            break
        deleted = store.prune_stale_session_retrieval_weights(
            max_age_days=effective_ttl,
            limit=chunk_limit,
            now=now,
        )
        if deleted == 0:
            break
        batches += 1
        deleted_total += deleted
        if remaining is not None:
            remaining -= deleted
            if remaining <= 0:
                break
        if deleted < chunk_limit:
            break

    return {
        "mode": "apply",
        "applied": True,
        "max_age_days": effective_ttl,
        "affected_count": deleted_total,
        "batches": batches,
    }


def prune_recall_telemetry(
    store: MemoryStore,
    *,
    max_age_days: float | None = None,
    limit: int | None = None,
    batch_size: int = DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH,
    now: datetime | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or prune/compact expired recall telemetry in bounded batches.

    Dry-run mode is the default and performs zero writes. Apply mode drains in
    bounded batches using :meth:`MemoryStore.prune_recall_telemetry`.
    """

    effective_ttl = (
        store.config.recall_telemetry_retention_days
        if max_age_days is None
        else float(max_age_days)
    )
    if not apply:
        with store.read_snapshot():
            summary = store.recall_telemetry_prune_summary(
                max_age_days=effective_ttl, now=now,
            )
        return {
            "mode": "dry-run",
            "applied": False,
            "max_age_days": effective_ttl,
            "cutoff": summary["cutoff"],
            "counts": summary["counts"],
            "affected_count": summary["total_affected"],
        }

    step_limit = int(batch_size)
    if step_limit < 1:
        raise ValueError("batch_size must be positive")
    remaining = None if limit is None else int(limit)
    if remaining is not None and remaining < 1:
        raise ValueError("limit must be positive")

    totals: dict[str, int] = {key: 0 for key in RECALL_TELEMETRY_PRUNE_KEYS}
    batches = 0
    while True:
        chunk_limit = step_limit if remaining is None else min(step_limit, remaining)
        if chunk_limit < 1:
            break
        step = store.prune_recall_telemetry(
            max_age_days=effective_ttl,
            limit=chunk_limit,
            now=now,
        )
        step_total = sum(step.values())
        if step_total == 0:
            break
        batches += 1
        for key, value in step.items():
            totals[key] = totals.get(key, 0) + value
        if remaining is not None:
            remaining -= step_total
            if remaining <= 0:
                break

    return {
        "mode": "apply",
        "applied": True,
        "max_age_days": effective_ttl,
        "counts": totals,
        "affected_count": sum(totals.values()),
        "batches": batches,
    }


def prune_decayed_connections(
    store: MemoryStore,
    *,
    limit: int | None = None,
    batch_size: int = DEFAULT_DECAYED_CONNECTION_PURGE_BATCH,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or purge dead non-correction connections touching decayed nodes.

    Dry-run mode is the default and performs zero writes. Apply mode drains in
    bounded batches using :meth:`MemoryStore.purge_decayed_connections`,
    strictly preserving ``supersedes`` and provenance edges.
    """

    if not apply:
        with store.read_snapshot():
            count = store.count_decayed_connections()
        return {
            "mode": "dry-run",
            "applied": False,
            "affected_count": count,
        }

    step_limit = int(batch_size)
    if step_limit < 1:
        raise ValueError("batch_size must be positive")
    remaining = None if limit is None else int(limit)
    if remaining is not None and remaining < 1:
        raise ValueError("limit must be positive")

    deleted_total = 0
    batches = 0
    while True:
        chunk_limit = step_limit if remaining is None else min(step_limit, remaining)
        if chunk_limit < 1:
            break
        deleted = store.purge_decayed_connections(limit=chunk_limit)
        if deleted == 0:
            break
        batches += 1
        deleted_total += deleted
        if remaining is not None:
            remaining -= deleted
            if remaining <= 0:
                break
        if deleted < chunk_limit:
            break

    return {
        "mode": "apply",
        "applied": True,
        "affected_count": deleted_total,
        "batches": batches,
    }


def compact_consolidation_embeddings(
    store: MemoryStore,
    *,
    limit: int | None = None,
    batch_size: int = DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH,
    vacuum_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or compact ``consolidation_embeddings`` (drop single-chunk duplicates, repack float64->float32).

    Dry-run mode is the default and performs zero writes. Apply mode drains in
    bounded batches using :meth:`MemoryStore.compact_consolidation_embeddings`
    and reclaims freed pages cooperatively via ``incremental_vacuum`` when
    ``auto_vacuum = 2``.
    """

    if not apply:
        with store.read_snapshot():
            summary = store.consolidation_embedding_compaction_summary()
            vacuum_status = store.storage_vacuum_status()
        return {
            "mode": "dry-run",
            "applied": False,
            **summary,
            "vacuum_status": vacuum_status,
        }

    step_limit = int(batch_size)
    if step_limit < 1:
        raise ValueError("batch_size must be positive")
    remaining = None if limit is None else int(limit)
    if remaining is not None and remaining < 1:
        raise ValueError("limit must be positive")
    vac_step_pages = int(vacuum_pages)
    if vac_step_pages < 1:
        raise ValueError("vacuum_pages must be positive")

    deleted_redundant = 0
    repacked_float32 = 0
    batches = 0
    while True:
        chunk_limit = step_limit if remaining is None else min(step_limit, remaining)
        if chunk_limit < 1:
            break
        step = store.compact_consolidation_embeddings(limit=chunk_limit)
        step_total = step["deleted_redundant"] + step["repacked_float32"]
        if step_total == 0:
            break
        batches += 1
        deleted_redundant += step["deleted_redundant"]
        repacked_float32 += step["repacked_float32"]
        if remaining is not None:
            remaining -= step_total
            if remaining <= 0:
                break
        if step_total < chunk_limit:
            break

    vacuum_freed_pages = 0
    vacuum_batches = 0
    vac_status = store.storage_vacuum_status()
    if (
        (deleted_redundant > 0 or repacked_float32 > 0)
        and vac_status["auto_vacuum"] == 2
        and vac_status["freelist_count"] > 0
    ):
        while True:
            vac_step = store.incremental_vacuum(pages=vac_step_pages)
            freed = int(vac_step["freed_pages"])
            if freed == 0:
                break
            vacuum_batches += 1
            vacuum_freed_pages += freed
            if vac_step["freelist_after"] <= 0:
                break
        vac_status = store.storage_vacuum_status()

    return {
        "mode": "apply",
        "applied": True,
        "deleted_redundant": deleted_redundant,
        "repacked_float32": repacked_float32,
        "affected_count": deleted_redundant + repacked_float32,
        "batches": batches,
        "vacuum": {
            "freed_pages": vacuum_freed_pages,
            "freed_bytes": vacuum_freed_pages * vac_status["page_size"],
            "batches": vacuum_batches,
            "status": vac_status,
        },
    }


def migrate_nodes_fts_external_content(
    store: MemoryStore,
    *,
    vacuum_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    max_vacuum_pages: int | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or migrate ``nodes_fts`` to external-content FTS5 (``content='nodes'``).

    Dry-run mode is the default and performs zero writes. Apply mode atomically
    recreates ``nodes_fts``, ``nodes_fts_vocab``, and triggers, runs ``rebuild``
    and ``integrity-check``, and cooperatively reclaims freed pages via
    ``incremental_vacuum`` when ``auto_vacuum = 2``.
    """

    if not apply:
        with store.read_snapshot():
            status = store.nodes_fts_status()
            vacuum_status = store.storage_vacuum_status()
        return {
            "mode": "dry-run",
            "applied": False,
            "migrated": False,
            "status": status,
            "vacuum_status": vacuum_status,
        }

    result = store.migrate_nodes_fts_external_content(
        vacuum_pages=vacuum_pages,
        max_vacuum_pages=max_vacuum_pages,
    )
    return {
        "mode": "apply",
        "applied": True,
        **result,
    }


def migrate_connections_type_index(
    store: MemoryStore,
    *,
    vacuum_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    max_vacuum_pages: int | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or migrate ``idx_connections_type`` to a partial index (``WHERE type != 'related'``).

    Dry-run mode is the default and performs zero writes. Apply mode atomically
    replaces ``idx_connections_type`` with the partial index and cooperatively
    reclaims freed pages via ``incremental_vacuum`` when ``auto_vacuum = 2``.
    """

    if not apply:
        with store.read_snapshot():
            status = store.connections_index_status()
            vacuum_status = store.storage_vacuum_status()
        return {
            "mode": "dry-run",
            "applied": False,
            "migrated": False,
            "status": status,
            "vacuum_status": vacuum_status,
        }

    result = store.migrate_connections_type_index(
        vacuum_pages=vacuum_pages,
        max_vacuum_pages=max_vacuum_pages,
    )
    return {
        "mode": "apply",
        "applied": True,
        **result,
    }


def vacuum_database(
    store: MemoryStore,
    *,
    full: bool = False,
    pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    max_pages: int | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit or reclaim SQLite freelist pages via incremental or full VACUUM.

    Dry-run mode is the default and performs zero writes. In incremental mode,
    reclaims pages in bounded ``PRAGMA incremental_vacuum(pages)`` steps when
    the database has ``auto_vacuum = 2`` (INCREMENTAL). In full mode (``full=True``),
    switches ``auto_vacuum`` to ``INCREMENTAL`` and runs ``VACUUM`` for one-time
    compaction and mode migration.
    """

    step_pages = int(pages)
    if step_pages < 1:
        raise ValueError("pages must be positive")
    remaining = None if max_pages is None else int(max_pages)
    if remaining is not None and remaining < 1:
        raise ValueError("max_pages must be positive")

    action = "full" if full else "incremental"
    if not apply:
        with store.read_snapshot():
            status = store.storage_vacuum_status()
        reclaimable_pages = (
            status["freelist_count"]
            if (full or status["auto_vacuum"] == 2)
            else 0
        )
        return {
            "mode": "dry-run",
            "applied": False,
            "vacuum_mode": action,
            "status": status,
            "reclaimable_pages": reclaimable_pages,
            "reclaimable_bytes": reclaimable_pages * status["page_size"],
            "needs_full_vacuum_for_incremental": status["auto_vacuum"] != 2,
        }

    if full:
        result = store.vacuum_store(enable_incremental=True)
        return {
            "mode": "apply",
            "applied": True,
            "vacuum_mode": "full",
            **result,
        }

    before = store.storage_vacuum_status()
    if before["auto_vacuum"] != 2:
        raise ValueError(
            f"database auto_vacuum is {before['auto_vacuum_mode']} ({before['auto_vacuum']}); "
            "run with --full --apply to enable INCREMENTAL and compact"
        )

    freed_total = 0
    batches = 0
    while True:
        chunk_pages = step_pages if remaining is None else min(step_pages, remaining)
        if chunk_pages < 1:
            break
        step = store.incremental_vacuum(pages=chunk_pages)
        freed = int(step["freed_pages"])
        if freed == 0:
            break
        batches += 1
        freed_total += freed
        if remaining is not None:
            remaining -= freed
            if remaining <= 0:
                break
        if step["freelist_after"] <= 0:
            break

    after = store.storage_vacuum_status()
    return {
        "mode": "apply",
        "applied": True,
        "vacuum_mode": "incremental",
        "before": before,
        "after": after,
        "freed_pages": freed_total,
        "freed_bytes": freed_total * after["page_size"],
        "batches": batches,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "reseat-floors":
        return _run_reseat_floors(args)
    if args.command == "prune-session-weights":
        return _run_prune_session_weights(args)
    if args.command == "prune-recall-telemetry":
        return _run_prune_recall_telemetry(args)
    if args.command == "prune-decayed-connections":
        return _run_prune_decayed_connections(args)
    if args.command == "compact-consolidation-embeddings":
        return _run_compact_consolidation_embeddings(args)
    if args.command == "migrate-fts":
        return _run_migrate_fts(args)
    if args.command == "migrate-connections-index":
        return _run_migrate_connections_index(args)
    if args.command == "vacuum":
        return _run_vacuum(args)
    parser.error("missing command")
    return 2


def _run_reseat_floors(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            changes = reseat_retrieval_floors(store, apply=args.apply)
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"reseat-floors: {exc}", file=sys.stderr)
        return 2
    payload = {
        "command": "reseat-floors",
        "mode": "apply" if args.apply else "dry-run",
        "applied": bool(args.apply),
        "affected_count": len(changes),
        "changes": [change.to_dict() for change in changes],
    }
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_prune_session_weights(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = prune_stale_session_retrieval_weights(
                store,
                max_age_days=args.max_age_days,
                limit=args.limit,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"prune-session-weights: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "prune-session-weights", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_prune_recall_telemetry(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = prune_recall_telemetry(
                store,
                max_age_days=args.max_age_days,
                limit=args.limit,
                batch_size=args.batch_size,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"prune-recall-telemetry: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "prune-recall-telemetry", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_prune_decayed_connections(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = prune_decayed_connections(
                store,
                limit=args.limit,
                batch_size=args.batch_size,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"prune-decayed-connections: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "prune-decayed-connections", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_compact_consolidation_embeddings(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = compact_consolidation_embeddings(
                store,
                limit=args.limit,
                batch_size=args.batch_size,
                vacuum_pages=args.vacuum_pages,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"compact-consolidation-embeddings: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "compact-consolidation-embeddings", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_migrate_fts(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = migrate_nodes_fts_external_content(
                store,
                vacuum_pages=args.vacuum_pages,
                max_vacuum_pages=args.max_vacuum_pages,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        print(f"migrate-fts: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "migrate-fts", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_migrate_connections_index(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = migrate_connections_type_index(
                store,
                vacuum_pages=args.vacuum_pages,
                max_vacuum_pages=args.max_vacuum_pages,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        print(f"migrate-connections-index: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "migrate-connections-index", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _run_vacuum(args: Any) -> int:
    try:
        config = _resolve_config(db_path=args.db or args.sqlite_file, config_path=args.config)
        store = (
            MemoryStore(config)
            if args.apply
            else open_read_only_store(config.db_path, config=config)
        )
        with store:
            result = vacuum_database(
                store,
                full=bool(args.full),
                pages=args.pages,
                max_pages=args.max_pages,
                apply=args.apply,
            )
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        print(f"vacuum: {exc}", file=sys.stderr)
        return 2
    payload = {"command": "vacuum", **result}
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))
    return 0


def _resolve_config(
    *,
    db_path: str | Path | None,
    config_path: str | Path | None,
) -> MemoryConfig:
    config = load_config(config_path) if config_path is not None else MemoryConfig()
    if db_path is not None:
        config = replace(config, db_path=Path(db_path))
    return config


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Run explicit Living Memory maintenance commands.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    reseat = subcommands.add_parser(
        "reseat-floors",
        help="Audit or apply retrieval-weight floor reseats for persisted rows.",
    )
    reseat.add_argument(
        "sqlite_file",
        nargs="?",
        help="SQLite database file. Defaults to the configured path.",
    )
    reseat.add_argument(
        "--db",
        dest="db",
        help="SQLite database file. Overrides the optional positional path.",
    )
    reseat.add_argument("--config", help="Optional TOML config path.")
    mode = reseat.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit an existing database read-only, without initialization or migration (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Write the audited before/after reseats to the SQLite store.",
    )

    prune = subcommands.add_parser(
        "prune-session-weights",
        help="Audit or prune stale node-less session:* retrieval-weight rows.",
    )
    prune.add_argument(
        "sqlite_file",
        nargs="?",
        help="SQLite database file. Defaults to the configured path.",
    )
    prune.add_argument(
        "--db",
        dest="db",
        help="SQLite database file. Overrides the optional positional path.",
    )
    prune.add_argument("--config", help="Optional TOML config path.")
    prune.add_argument(
        "--max-age-days",
        type=float,
        default=None,
        help="Retention TTL in days (defaults to config; <= 0 disables pruning).",
    )
    prune.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of rows to preview or delete.",
    )
    prune_mode = prune.add_mutually_exclusive_group()
    prune_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit an existing database read-only, without initialization or migration (default).",
    )
    prune_mode.add_argument(
        "--apply",
        action="store_true",
        help="Delete eligible stale session:* retrieval-weight rows in bounded batches.",
    )

    telemetry = subcommands.add_parser(
        "prune-recall-telemetry",
        help="Audit or prune/compact expired recall telemetry outside active windows.",
    )
    telemetry.add_argument("sqlite_file", nargs="?", help="SQLite database file. Defaults to the configured path.")
    telemetry.add_argument("--db", dest="db", help="SQLite database file. Overrides the optional positional path.")
    telemetry.add_argument("--config", help="Optional TOML config path.")
    telemetry.add_argument(
        "--max-age-days",
        type=float,
        default=None,
        help="Retention TTL in days (defaults to config; <= 0 disables pruning).",
    )
    telemetry.add_argument("--limit", type=int, default=None, help="Optional maximum number of rows to affect.")
    telemetry.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH,
        help="Maximum rows processed per write transaction batch.",
    )
    telemetry_mode = telemetry.add_mutually_exclusive_group()
    telemetry_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit an existing database read-only, without initialization or migration (default).",
    )
    telemetry_mode.add_argument(
        "--apply",
        action="store_true",
        help="Prune and compact expired recall telemetry in bounded batches.",
    )

    dead_conns = subcommands.add_parser(
        "prune-decayed-connections",
        help="Audit or purge dead non-correction connections touching decayed nodes.",
    )
    dead_conns.add_argument("sqlite_file", nargs="?", help="SQLite database file. Defaults to the configured path.")
    dead_conns.add_argument("--db", dest="db", help="SQLite database file. Overrides the optional positional path.")
    dead_conns.add_argument("--config", help="Optional TOML config path.")
    dead_conns.add_argument("--limit", type=int, default=None, help="Optional maximum number of edges to delete.")
    dead_conns.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_DECAYED_CONNECTION_PURGE_BATCH,
        help="Maximum edges deleted per write transaction batch.",
    )
    dead_conns_mode = dead_conns.add_mutually_exclusive_group()
    dead_conns_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit an existing database read-only, without initialization or migration (default).",
    )
    dead_conns_mode.add_argument(
        "--apply",
        action="store_true",
        help="Delete eligible dead non-correction connections in bounded batches.",
    )

    compact_ce = subcommands.add_parser(
        "compact-consolidation-embeddings",
        help="Audit or compact consolidation_embeddings (drop redundant single-chunk rows, repack float64->float32).",
    )
    compact_ce.add_argument("sqlite_file", nargs="?", help="SQLite database file. Defaults to the configured path.")
    compact_ce.add_argument("--db", dest="db", help="SQLite database file. Overrides the optional positional path.")
    compact_ce.add_argument("--config", help="Optional TOML config path.")
    compact_ce.add_argument("--limit", type=int, default=None, help="Optional maximum number of rows to affect.")
    compact_ce.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH,
        help="Maximum rows processed per write transaction batch.",
    )
    compact_ce.add_argument(
        "--vacuum-pages",
        type=int,
        default=DEFAULT_INCREMENTAL_VACUUM_PAGES,
        help="Maximum freelist pages reclaimed per incremental_vacuum step after compaction.",
    )
    compact_ce_mode = compact_ce.add_mutually_exclusive_group()
    compact_ce_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit an existing database read-only, without initialization or migration (default).",
    )
    compact_ce_mode.add_argument(
        "--apply",
        action="store_true",
        help="Compact consolidation_embeddings in bounded batches and reclaim freelist pages.",
    )

    migrate_fts = subcommands.add_parser(
        "migrate-fts",
        help="Audit or migrate nodes_fts to external-content FTS5 (content='nodes', content_rowid='rowid').",
    )
    migrate_fts.add_argument("sqlite_file", nargs="?", help="SQLite database file. Defaults to the configured path.")
    migrate_fts.add_argument("--db", dest="db", help="SQLite database file. Overrides the optional positional path.")
    migrate_fts.add_argument("--config", help="Optional TOML config path.")
    migrate_fts.add_argument(
        "--vacuum-pages",
        type=int,
        default=DEFAULT_INCREMENTAL_VACUUM_PAGES,
        help="Maximum freelist pages reclaimed per incremental_vacuum step after migration.",
    )
    migrate_fts.add_argument(
        "--max-vacuum-pages",
        type=int,
        default=None,
        help="Optional overall cap on freelist pages reclaimed after migration.",
    )
    migrate_fts_mode = migrate_fts.add_mutually_exclusive_group()
    migrate_fts_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit nodes_fts schema read-only, without writes or rebuild (default).",
    )
    migrate_fts_mode.add_argument(
        "--apply",
        action="store_true",
        help="Atomically recreate nodes_fts as external-content FTS5, rebuild, verify integrity-check, and reclaim pages.",
    )

    migrate_conn_idx = subcommands.add_parser(
        "migrate-connections-index",
        help="Audit or migrate idx_connections_type to a partial index (WHERE type != 'related').",
    )
    migrate_conn_idx.add_argument(
        "sqlite_file", nargs="?", help="SQLite database file. Defaults to the configured path."
    )
    migrate_conn_idx.add_argument(
        "--db", dest="db", help="SQLite database file. Overrides the optional positional path."
    )
    migrate_conn_idx.add_argument("--config", help="Optional TOML config path.")
    migrate_conn_idx.add_argument(
        "--vacuum-pages",
        type=int,
        default=DEFAULT_INCREMENTAL_VACUUM_PAGES,
        help="Maximum freelist pages reclaimed per incremental_vacuum step after migration.",
    )
    migrate_conn_idx.add_argument(
        "--max-vacuum-pages",
        type=int,
        default=None,
        help="Optional overall cap on freelist pages reclaimed after migration.",
    )
    migrate_conn_idx_mode = migrate_conn_idx.add_mutually_exclusive_group()
    migrate_conn_idx_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit idx_connections_type read-only, without writes or rebuild (default).",
    )
    migrate_conn_idx_mode.add_argument(
        "--apply",
        action="store_true",
        help="Atomically replace idx_connections_type with a partial index and reclaim freed pages.",
    )

    vac = subcommands.add_parser(
        "vacuum",
        help="Audit or reclaim SQLite freelist pages via incremental vacuum or one-time full VACUUM.",
    )
    vac.add_argument("sqlite_file", nargs="?", help="SQLite database file. Defaults to the configured path.")
    vac.add_argument("--db", dest="db", help="SQLite database file. Overrides the optional positional path.")
    vac.add_argument("--config", help="Optional TOML config path.")
    vac_kind = vac.add_mutually_exclusive_group()
    vac_kind.add_argument(
        "--incremental",
        action="store_true",
        help="Reclaim freelist pages cooperatively via PRAGMA incremental_vacuum(N) (default).",
    )
    vac_kind.add_argument(
        "--full",
        action="store_true",
        help="Switch auto_vacuum to INCREMENTAL and run VACUUM for one-time compaction.",
    )
    vac.add_argument(
        "--pages",
        type=int,
        default=DEFAULT_INCREMENTAL_VACUUM_PAGES,
        help="Maximum freelist pages reclaimed per incremental_vacuum step.",
    )
    vac.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional overall cap on freelist pages reclaimed in incremental mode.",
    )
    vac_mode = vac.add_mutually_exclusive_group()
    vac_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit freelist and auto_vacuum state read-only without writes (default).",
    )
    vac_mode.add_argument(
        "--apply",
        action="store_true",
        help="Execute incremental_vacuum steps or one-time INCREMENTAL + VACUUM.",
    )
    return parser


def _weights_differ(before: RetrievalWeights, after: RetrievalWeights) -> bool:
    return (
        abs(before.bm25 - after.bm25) > _WEIGHT_EPSILON
        or abs(before.vector - after.vector) > _WEIGHT_EPSILON
        or abs(before.graph - after.graph) > _WEIGHT_EPSILON
        or abs(before.learning_rate - after.learning_rate) > _WEIGHT_EPSILON
    )


def _weights_to_dict(weights: RetrievalWeights) -> dict[str, float]:
    return {
        "bm25": weights.bm25,
        "vector": weights.vector,
        "graph": weights.graph,
        "learning_rate": weights.learning_rate,
    }


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
