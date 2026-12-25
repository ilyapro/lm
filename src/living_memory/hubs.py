"""Global hub suppression: nodes marked ``irrelevant`` across many questions.

Goal recall-precision. A node that agents marked ``irrelevant`` for several
DIFFERENT questions and never confirmed as useful is demoted for every query;
the first positive evidence lifts the demotion. ``MemoryRecallService`` merges
the returned multipliers with the query-relative ones
(``living_memory.irrelevance``) by taking the stronger (smaller) multiplier per
node, inside ``rank_candidates``.

The rule
--------
* **Valve.** ``LM_HUB_SUPPRESSION_FACTOR`` is the multiplier, a float in
  ``[0, 1)``. Unset, unparsable, non-finite or out of range means off:
  :func:`hub_demotions` returns ``{}`` before touching the store, so ranking
  is byte-identical to a build without this module. ``LM_HUB_MIN_QUERIES``
  (default 3, integers >= 1) is the number of distinct questions needed.
* **Distinct questions.** Only accepted ``irrelevant`` rows of
  ``recall_feedback_marks`` count. Each is keyed by the query anchor of the
  recall event it was passed on, resolved the way
  ``query_anchors.resolve_query_anchor`` resolves identity: exact
  ``(normalize_scope(scope), recall_fingerprint(query, scope))`` in
  ``query_anchors``; otherwise the whitespace-collapsed query in its scope.
  Historical similarity-based anchor associations do not establish identity. Repeats of one question therefore
  count once however often they are marked.
* **Positive evidence lifts.** An accepted ``used`` mark at any time, or a
  ``recall_credit_ledger`` row with ``basis='grounded'`` or a
  ``recall_explicit_credit`` row for the node credited at or after the node's
  first accepted ``irrelevant`` mark. Credit that predates every complaint
  does not protect a node that later became noise; one credit after the first
  complaint does. A lookup records a read, not evidence of usefulness.

Every read tolerates absent tables (pre-feedback, pre-v7 or read-only
snapshots): a missing marks table means no hubs, a missing credit or anchor
table means that evidence or that identity stage is simply absent.

Cost
----
The inputs are append-only (nothing in LM deletes from them), so the hub set
is cached on the store keyed by ``MAX(rowid)`` of ``recall_feedback_marks``,
``recall_credit_ledger``, ``recall_explicit_credit`` and ``query_anchors``
(four index-only lookups). Each full recount reads the current exact anchor
identities in one statement, without vectors, and shares that observation
across events. This identity map lives only for the call. Marks and credit
grow on almost every recall, so a changed key does not mean a recount:
positive evidence in the appended rows lifts its
hubs immediately, and a recount (the only way a node becomes a hub) runs at
most once per ``HUB_REFRESH_SECONDS`` and only when new irrelevant marks
arrived.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
import os
import sqlite3
import time
from typing import Any

from living_memory.scope import normalize_scope
from living_memory.storage import recall_fingerprint

#: ``LM_HUB_MIN_QUERIES`` default: distinct questions needed to call a node a hub.
DEFAULT_HUB_MIN_QUERIES = 3

#: Minimum age of the cached hub set before new irrelevant marks trigger a
#: full recount. Lifts are never delayed; only *becoming* a hub is.
HUB_REFRESH_SECONDS = 60.0

_MARKS = "recall_feedback_marks"
_LEDGER = "recall_credit_ledger"
_EXPLICIT = "recall_explicit_credit"
_ANCHORS = "query_anchors"
_EVENTS = "recall_events"
_REVISION_TABLES = (_MARKS, _LEDGER, _EXPLICIT, _ANCHORS)
# Shared by the full recount and appended-row lift. Lookup ledger rows stay in
# the history and cache revision, but do not count as positive evidence.
_LIFTING_CREDITS = (
    (_EXPLICIT, "1 = 1", "idx_recall_explicit_credit_node_time"),
    (_LEDGER, "c.basis = 'grounded'", "idx_recall_credit_ledger_node_time"),
)
_USED_MARKS_INDEX = "idx_recall_feedback_marks_used_node_time"
_HUB_INDEXES = (
    _USED_MARKS_INDEX,
    "idx_recall_explicit_credit_node_time",
    "idx_recall_credit_ledger_node_time",
)


def hub_suppression_factor() -> float | None:
    """``LM_HUB_SUPPRESSION_FACTOR`` in ``[0, 1)``, or ``None`` (off)."""

    raw = os.environ.get("LM_HUB_SUPPRESSION_FACTOR", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0 or value >= 1.0:
        return None
    return value


def hub_min_queries() -> int:
    """``LM_HUB_MIN_QUERIES`` (>= 1); invalid values fall back to the default."""

    raw = os.environ.get("LM_HUB_MIN_QUERIES", "").strip()
    if not raw:
        return DEFAULT_HUB_MIN_QUERIES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_HUB_MIN_QUERIES
    return value if value >= 1 else DEFAULT_HUB_MIN_QUERIES


@dataclass(frozen=True)
class HubCount:
    """One node's evidence. ``hub`` is the verdict at the requested threshold."""

    node_id: str
    distinct_anchors: int
    distinct_queries: int
    irrelevant_marks: int
    first_irrelevant_at: str
    used_marks: int
    credits_after_first: int
    hub: bool


def _present_objects(conn: sqlite3.Connection) -> tuple[set[str], set[str]]:
    tables: set[str] = set()
    indexes: set[str] = set()
    for obj_type, name in conn.execute(
        "SELECT type, name FROM sqlite_master"
        " WHERE (type = 'table' AND name IN (?, ?, ?, ?, ?))"
        "    OR (type = 'index' AND name IN (?, ?, ?))",
        (_MARKS, _LEDGER, _EXPLICIT, _ANCHORS, _EVENTS, *_HUB_INDEXES),
    ).fetchall():
        if obj_type == "table":
            tables.add(str(name))
        else:
            indexes.add(str(name))
    return tables, indexes


def _present(conn: sqlite3.Connection) -> set[str]:
    return _present_objects(conn)[0]


def _variable_limit(conn: sqlite3.Connection) -> int:
    try:
        return max(1, min(999, conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)))
    except (AttributeError, sqlite3.Error):
        return 999


def _before_clause(column: str, before: str | None) -> tuple[str, tuple[Any, ...]]:
    return ("", ()) if before is None else (f" AND {column} < ?", (before,))


def hub_counts(
    conn: sqlite3.Connection,
    *,
    min_queries: int = DEFAULT_HUB_MIN_QUERIES,
    before: str | None = None,
) -> list[HubCount]:
    """Per-node irrelevance evidence for every node with an accepted irrelevant mark.

    Pure over ``conn`` (read-only use is fine), so offline harnesses can call it
    on a snapshot. ``before`` restricts every input (marks by ``marked_at``,
    credit by ``credited_at``) to rows strictly earlier than that timestamp,
    e.g. a train/eval split point. Sorted by ``distinct_anchors`` descending.
    """

    return _hub_counts(conn, min_queries=min_queries, before=before, hubs_only=False)


def _hub_counts(
    conn: sqlite3.Connection,
    *,
    min_queries: int,
    before: str | None = None,
    hubs_only: bool,
) -> list[HubCount]:
    """Share evidence and policy; finalize only the consumer's selected nodes."""

    present, indexes = _present_objects(conn)
    if _MARKS not in present:
        return []

    strings: dict[str, str] = {}
    intern = strings.setdefault

    def shared_rows(cursor: sqlite3.Cursor) -> list[tuple[Any, ...]]:
        # Share raw text only within this read; finish the statement before
        # observing anchors so a WAL reader does not retain its older snapshot.
        try:
            return [
                tuple(intern(value, value) if type(value) is str else value
                      for value in row)
                for row in cursor
            ]
        finally:
            cursor.close()

    clause, params = _before_clause("m.marked_at", before)
    rows = shared_rows(conn.execute(
        f"""
        SELECT m.node_id, m.recall_event_id, MIN(m.marked_at), COUNT(*)
        FROM {_MARKS} m
        WHERE m.accepted = 1 AND m.mark = 'irrelevant'{clause}
        GROUP BY m.node_id, m.recall_event_id
        """,
        params,
    ))
    if not rows:
        return []

    var_limit = _variable_limit(conn)
    event_meta: dict[str, tuple[Any, str | None]] = {}
    if _EVENTS in present:
        raw_event_ids = list(dict.fromkeys(event_id for _, event_id, _, _ in rows))
        if len(raw_event_ids) <= 256:
            for offset in range(0, len(raw_event_ids), var_limit):
                batch = raw_event_ids[offset : offset + var_limit]
                placeholders = ",".join("?" for _ in batch)
                cur = conn.execute(
                    f"SELECT id, query, scope FROM {_EVENTS} WHERE id IN ({placeholders})",
                    batch,
                )
                try:
                    for eid, query, scope in cur:
                        if query is not None:
                            s_eid = intern(eid, eid) if type(eid) is str else str(eid)
                            s_query = intern(query, query) if type(query) is str else query
                            s_scope = (
                                None
                                if scope is None
                                else (intern(scope, scope) if type(scope) is str else str(scope))
                            )
                            event_meta[s_eid] = (s_query, s_scope)
                finally:
                    cur.close()
        else:
            raw_event_set = set(raw_event_ids)
            cur = conn.execute(f"SELECT id, query, scope FROM {_EVENTS}")
            try:
                for eid, query, scope in cur:
                    if eid in raw_event_set and query is not None:
                        s_eid = intern(eid, eid) if type(eid) is str else str(eid)
                        s_query = intern(query, query) if type(query) is str else query
                        s_scope = (
                            None
                            if scope is None
                            else (intern(scope, scope) if type(scope) is str else str(scope))
                        )
                        event_meta[s_eid] = (s_query, s_scope)
            finally:
                cur.close()

    exact_anchors: set[tuple[str, str]] = set()
    if _ANCHORS in present and _EVENTS in present:
        cur = conn.execute(f"SELECT scope, fingerprint FROM {_ANCHORS}")
        try:
            for scope, fingerprint in cur:
                s_scope = intern(scope, scope) if type(scope) is str else str(scope)
                exact_anchors.add((s_scope, str(fingerprint)))
        finally:
            cur.close()

    anchor_by_event: dict[str, tuple[str, str | None]] = {}
    anchors: dict[str, set[str]] = {}
    queries: dict[str, set[str]] = {}
    marks: dict[str, int] = {}
    first: dict[str, str] = {}
    for node_id, event_id, marked_at, count in rows:
        node_id = str(node_id)
        event_id = str(event_id)
        cached = anchor_by_event.get(event_id)
        if cached is not None:
            raw_key, exact = cached
        else:
            ev = event_meta.get(event_id)
            if ev is None:
                raw_key, exact = f"event:{event_id}", None
            else:
                query, scope = ev
                anchor_scope = normalize_scope(scope or "global")
                raw_key = f"query:{anchor_scope}\n{' '.join(str(query).split())}"
                fp = recall_fingerprint(query, anchor_scope)
                exact = (
                    f"anchor:{anchor_scope}\n{fp}"
                    if (anchor_scope, fp) in exact_anchors
                    else None
                )
            anchor_by_event[event_id] = (raw_key, exact)
        anchor_key = exact or raw_key
        anchors.setdefault(node_id, set()).add(anchor_key)
        queries.setdefault(node_id, set()).add(raw_key)
        marks[node_id] = marks.get(node_id, 0) + int(count)
        stamp = str(marked_at)
        if node_id not in first or stamp < first[node_id]:
            first[node_id] = stamp

    threshold = max(1, int(min_queries))
    used: dict[str, int] = {}
    if hubs_only:
        candidates = [nid for nid, aset in anchors.items() if len(aset) >= threshold]
        if candidates:
            if _USED_MARKS_INDEX in indexes:
                u_clause, u_params = _before_clause("m.marked_at", before)
                step = min(400, max(1, var_limit - len(u_params)))
                for offset in range(0, len(candidates), step):
                    batch = candidates[offset : offset + step]
                    values = ",".join("(?)" for _ in batch)
                    for (nid,) in conn.execute(
                        f"WITH cands(node_id) AS (VALUES {values})"
                        f" SELECT c.node_id FROM cands c"
                        f" WHERE EXISTS ("
                        f"   SELECT 1 FROM {_MARKS} m"
                        f"   WHERE m.node_id = c.node_id AND m.accepted = 1 AND m.mark = 'used'{u_clause}"
                        f" )",
                        (*batch, *u_params),
                    ):
                        used[str(nid)] = 1
            else:
                u_clause, u_params = _before_clause("marked_at", before)
                cand_set = set(candidates)
                for (nid,) in conn.execute(
                    f"SELECT node_id FROM {_MARKS}"
                    f" WHERE accepted = 1 AND mark = 'used'{u_clause}",
                    u_params,
                ):
                    s_nid = str(nid)
                    if s_nid in cand_set:
                        used[s_nid] = 1
    else:
        u_clause, u_params = _before_clause("marked_at", before)
        for node_id, count in conn.execute(
            f"""
            SELECT node_id, COUNT(*) FROM {_MARKS}
            WHERE accepted = 1 AND mark = 'used'{u_clause} GROUP BY node_id
            """,
            u_params,
        ):
            used[str(node_id)] = int(count)

    credits: dict[str, int] = {}
    c_clause, c_params = _before_clause("c.credited_at", before)
    pair_step = min(400, max(1, (var_limit - len(c_params)) // 2))
    if hubs_only:
        credit_candidates = [
            (nid, first[nid])
            for nid in anchors
            if len(anchors[nid]) >= threshold and not used.get(nid)
        ]
        for table, predicate, index_name in _LIFTING_CREDITS:
            if table not in present or not credit_candidates:
                continue
            if index_name in indexes:
                lifted_ids: set[str] = set()
                for offset in range(0, len(credit_candidates), pair_step):
                    batch = credit_candidates[offset : offset + pair_step]
                    values = ",".join("(?,?)" for _ in batch)
                    flat = [item for pair in batch for item in pair]
                    for (nid,) in conn.execute(
                        f"WITH first(node_id, first_at) AS (VALUES {values})"
                        f" SELECT f.node_id FROM first f"
                        f" WHERE EXISTS ("
                        f"   SELECT 1 FROM {table} c"
                        f"   WHERE c.node_id = f.node_id AND c.credited_at >= f.first_at"
                        f"     AND {predicate}{c_clause}"
                        f" )",
                        (*flat, *c_params),
                    ):
                        s_nid = str(nid)
                        credits[s_nid] = 1
                        lifted_ids.add(s_nid)
                if lifted_ids:
                    credit_candidates = [
                        pair for pair in credit_candidates if pair[0] not in lifted_ids
                    ]
            else:
                cand_first = dict(credit_candidates)
                for nid, credited_at in conn.execute(
                    f"SELECT c.node_id, c.credited_at FROM {table} c"
                    f" WHERE {predicate}{c_clause}",
                    c_params,
                ):
                    s_nid = str(nid)
                    first_at = cand_first.get(s_nid)
                    if first_at is not None and str(credited_at) >= first_at:
                        credits[s_nid] = 1
                credit_candidates = [
                    pair for pair in credit_candidates if not credits.get(pair[0])
                ]
    else:
        all_pairs = list(first.items())
        for table, predicate, index_name in _LIFTING_CREDITS:
            if table not in present:
                continue
            if index_name in indexes:
                for offset in range(0, len(all_pairs), pair_step):
                    batch = all_pairs[offset : offset + pair_step]
                    values = ",".join("(?,?)" for _ in batch)
                    flat = [item for pair in batch for item in pair]
                    for nid, count in conn.execute(
                        f"WITH first(node_id, first_at) AS (VALUES {values})"
                        f" SELECT f.node_id, ("
                        f"   SELECT COUNT(*) FROM {table} c"
                        f"   WHERE c.node_id = f.node_id AND c.credited_at >= f.first_at"
                        f"     AND {predicate}{c_clause}"
                        f" ) FROM first f",
                        (*flat, *c_params),
                    ):
                        if count:
                            s_nid = str(nid)
                            credits[s_nid] = credits.get(s_nid, 0) + int(count)
            else:
                for nid, credited_at in conn.execute(
                    f"SELECT c.node_id, c.credited_at FROM {table} c"
                    f" WHERE {predicate}{c_clause}",
                    c_params,
                ):
                    s_nid = str(nid)
                    first_at = first.get(s_nid)
                    if first_at is not None and str(credited_at) >= first_at:
                        credits[s_nid] = credits.get(s_nid, 0) + 1

    result = []
    for node_id in anchors:
        hub = (
            len(anchors[node_id]) >= threshold
            and not used.get(node_id)
            and not credits.get(node_id)
        )
        if hubs_only and not hub:
            continue
        result.append(HubCount(
            node_id=node_id,
            distinct_anchors=len(anchors[node_id]),
            distinct_queries=len(queries[node_id]),
            irrelevant_marks=marks[node_id],
            first_irrelevant_at=first[node_id],
            used_marks=used.get(node_id, 0),
            credits_after_first=credits.get(node_id, 0),
            hub=hub,
        ))
    result.sort(key=lambda item: (-item.distinct_anchors, -item.irrelevant_marks, item.node_id))
    return result


def hub_ids(
    conn: sqlite3.Connection,
    *,
    min_queries: int = DEFAULT_HUB_MIN_QUERIES,
    before: str | None = None,
) -> dict[str, int]:
    """``{node_id: distinct anchors}`` for the hubs only (the suppressed set)."""

    return {
        item.node_id: item.distinct_anchors
        for item in hub_counts(conn, min_queries=min_queries, before=before)
        if item.hub
    }


def store_revision(conn: sqlite3.Connection) -> tuple[Any, ...]:
    """Cache key: ``MAX(rowid)`` of every append-only input table (``None`` if absent).

    Order is ``(marks, ledger, explicit credit, anchors)``.
    """

    present = _present(conn)
    return tuple(
        conn.execute(f"SELECT MAX(rowid) FROM {table}").fetchone()[0]
        if table in present
        else None
        for table in _REVISION_TABLES
    )


@dataclass
class _HubCache:
    min_queries: int
    revision: tuple[Any, ...]
    #: hub id -> first counted irrelevant mark, the lower bound for lifting credit
    hubs: dict[str, str]
    computed_at: float
    #: ``MAX(rowid)`` of the marks table at the last full count; irrelevant
    #: marks past it are pending until the next recount
    counted_marks: Any


def _connection(store: Any) -> sqlite3.Connection | None:
    conn = getattr(store, "connection", None)
    if conn is None:
        conn = getattr(store, "_conn", None)
    return conn if isinstance(conn, sqlite3.Connection) else None


def _full(conn: sqlite3.Connection, min_queries: int, revision: tuple[Any, ...]) -> _HubCache:
    return _HubCache(
        min_queries=min_queries,
        revision=revision,
        hubs={
            item.node_id: item.first_irrelevant_at
            for item in _hub_counts(conn, min_queries=min_queries, hubs_only=True)
        },
        computed_at=time.monotonic(),
        counted_marks=revision[0],
    )


def _new_irrelevant(conn: sqlite3.Connection, since: Any) -> bool:
    # Unary + keeps SQLite seeking INTEGER PRIMARY KEY (rowid > ?) over only
    # newly appended rows instead of scanning the full partial irrelevant index.
    row = conn.execute(
        f"""
        SELECT 1 FROM {_MARKS}
        WHERE rowid > ? AND +accepted = 1 AND +mark = 'irrelevant' LIMIT 1
        """,
        (since or 0,),
    ).fetchone()
    return row is not None


def _lift(conn: sqlite3.Connection, cache: _HubCache, revision: tuple[Any, ...]) -> None:
    """Drop hubs that gained positive evidence in rows appended since ``cache.revision``."""

    if not cache.hubs:
        return
    old_marks, old_ledger, old_explicit, _ = cache.revision
    new_marks, new_ledger, new_explicit, _ = revision
    lifted: set[str] = set()
    if new_marks is not None and new_marks != old_marks:
        for (node_id,) in conn.execute(
            f"""
            SELECT node_id FROM {_MARKS}
            WHERE rowid > ? AND +accepted = 1 AND +mark = 'used'
            """,
            (old_marks or 0,),
        ):
            lifted.add(str(node_id))
    for (table, predicate, _), old, new in zip(
        _LIFTING_CREDITS, (old_explicit, old_ledger), (new_explicit, new_ledger)
    ):
        if new is None or new == old:
            continue
        for node_id, credited_at in conn.execute(
            f"SELECT c.node_id, c.credited_at FROM {table} c"
            f" WHERE c.rowid > ? AND {predicate}", (old or 0,)
        ):
            first = cache.hubs.get(str(node_id))
            if first is not None and str(credited_at) >= first:
                lifted.add(str(node_id))
    for node_id in lifted:
        cache.hubs.pop(node_id, None)


def hub_demotions(store: Any, *, candidate_ids: Iterable[str] | None = None) -> dict[str, float]:
    """``{node_id: multiplier in [0, 1)}`` for globally demoted hubs; ``{}`` when off.

    With candidate_ids, return only matching multipliers from the same global cache.
    Caller-owned transactions count their visible evidence without retaining it.
    Otherwise unchanged inputs are served from the cache on ``store``. When rows were
    appended, positive evidence among them lifts its hubs at once (an
    index-range read of the new rows only); a full recount, the only way a
    node *becomes* a hub, runs when new irrelevant marks arrived and the last
    recount is older than :data:`HUB_REFRESH_SECONDS`.
    """

    factor = hub_suppression_factor()
    if factor is None:
        return {}
    conn = _connection(store)
    if conn is None:
        return {}
    min_queries = hub_min_queries()
    try:
        revision = store_revision(conn)
        cacheable = getattr(store, "cacheable_read", not conn.in_transaction)
        cache: _HubCache | None = getattr(store, "_hub_suppression_cache", None) if cacheable else None
        if cache is None or cache.min_queries != min_queries:
            cache = _full(conn, min_queries, revision)
        else:
            if cache.revision != revision:
                _lift(conn, cache, revision)
                cache.revision = revision
            if (
                cache.counted_marks != revision[0]
                and time.monotonic() - cache.computed_at >= HUB_REFRESH_SECONDS
            ):
                if _new_irrelevant(conn, cache.counted_marks):
                    cache = _full(conn, min_queries, revision)
                else:
                    cache.counted_marks = revision[0]
        if cacheable:
            try:
                store._hub_suppression_cache = cache
            except AttributeError:  # pragma: no cover - slotted stand-ins
                pass
    except sqlite3.Error:
        return {}
    if candidate_ids is None:
        return {node_id: factor for node_id in cache.hubs}
    if not cache.hubs:
        return {}
    return {node_id: factor for node_id in candidate_ids if node_id in cache.hubs}
