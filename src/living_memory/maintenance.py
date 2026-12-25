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
    DEFAULT_DECAYED_CONNECTION_PURGE_BATCH,
    DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH,
    DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH,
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

    totals: dict[str, int] = {
        "recall_delivery_history": 0,
        "recall_history_result_nodes": 0,
        "recall_history_events": 0,
        "recall_map_observations": 0,
        "recall_feedback_marks": 0,
        "recall_events_compacted": 0,
        "recall_events_deleted": 0,
    }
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
