"""FastMCP server surface for Living Memory."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import deque
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import wraps
import inspect
from pathlib import Path
from threading import Event, RLock, Thread, Timer
from types import CodeType, FunctionType, ModuleType
from typing import Annotated, Any, Literal
from uuid import uuid4
import hashlib
import json
import logging
import marshal
import math
import os
import secrets
import sys
import time as _time

from pydantic import Field

from living_memory.embeddings import (
    _HASH_BACKENDS,
    configure_default_cpu_thread_env,
    configure_non_tty_progress_bars,
)

# Ensure BLAS/OpenMP defaults are seeded strictly before any module imports numpy.
configure_default_cpu_thread_env()

from living_memory.auto_consolidation import (
    PENDING_KV_KEY as AUTO_CONSOLIDATION_PENDING_KV_KEY,
    AutoConsolidationScheduler,
)
from living_memory.chunking import TextChunk
from living_memory.config import MemoryConfig, load_config
from living_memory.consolidation import (
    _correction_text,
    _DerivedOutputRequired,
    DEFAULT_DECAYED_EMBEDDING_PURGE_BATCH,
    DEFAULT_MIN_CLUSTER_SIZE,
    ConsolidationResult,
    ConsolidationService,
    TeachResult,
    prepare_forget,
    prepare_teach,
)
from living_memory.decay import apply_decay_counts
from living_memory.delivery import (
    DELIVERY_SNIPPET,
    DeliveryHistory,
    context_value_max_chars_from_env,
    full_node_diet_enabled_from_env,
    knowledge_node,
    provenance_value_max_chars_from_env,
    select_recall_bodies,
    session_dedup_enabled_from_env,
    shape_recall_results,
    snippet_ladder_from_env,
    snippet_max_chars_from_env,
    sparse_entries_enabled_from_env,
    stats_compaction_enabled_from_env,
)
from living_memory.digest import passage_source
from living_memory.edge_derivation import derive_edges_for_new_trace
from living_memory.models import Node, SourcePassage, duplicate_bearers
from living_memory.prompts import (
    DEFAULT_CONTEXT_CONCEPTS, DEFAULT_CONTEXT_SCHEMAS, MEMORY_GUIDANCE, retrieval_context_prompt,
)
from living_memory.recall_map import RecallMapBuilder
from living_memory.resources import (
    connection_to_dict,
    global_concepts,
    memory_health as health_view,
    memory_stats,
    memory_status as status_view,
    node_to_dict,
    project_concepts,
    recent_interactions,
)
from living_memory import retrieval as retrieval_module
from living_memory.retrieval import MemoryRecallService, RecallResult
from living_memory.scope import ScopePlan, normalize_scope, resolve_scope
from living_memory.score_gate import QueryRelevance
from living_memory.feedback import (
    ExplicitMark,
    apply_explicit_marks,
    apply_lookup_credit,
    apply_pending_recall_feedback,
    has_explicit_marks,
    map_feedback_refs,
    prepared_feedback,
    prepared_read_feedback,
)
from living_memory.http_sessions import install_persistent_http_sessions
from living_memory.systemd_listener import (
    clear_stored_listeners_for_exec,
    systemd_listener,
)
from living_memory import storage as storage_module
from living_memory.storage import (
    DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH,
    DEFAULT_DECAYED_CONNECTION_PURGE_BATCH,
    DEFAULT_INCREMENTAL_VACUUM_PAGES,
    DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH,
    DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH,
    MemoryStore,
    RecallCandidateNode,
)
from living_memory.temporal import parse_timestamp
from living_memory.validity import correction_references, read_validity

_BOOT_ID = uuid4().hex
_STARTED_AT = datetime.now(timezone.utc)
_RESTART_PENDING = False

DEFAULT_ANYIO_THREAD_LIMIT = 8
_ANYIO_THREAD_LIMIT_ENV_VAR = "LM_ANYIO_THREAD_LIMIT"


def _resolve_anyio_thread_limit() -> int:
    """Resolve the bounded anyio worker-thread cap for HTTP/MCP sync handlers."""

    raw = os.environ.get(_ANYIO_THREAD_LIMIT_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_ANYIO_THREAD_LIMIT
    try:
        value = int(raw.strip())
    except ValueError:
        logging.getLogger(__name__).warning(
            "ignoring invalid %s=%r; using default %d",
            _ANYIO_THREAD_LIMIT_ENV_VAR,
            raw,
            DEFAULT_ANYIO_THREAD_LIMIT,
        )
        return DEFAULT_ANYIO_THREAD_LIMIT
    if value < 1:
        logging.getLogger(__name__).warning(
            "ignoring non-positive %s=%r; using default %d",
            _ANYIO_THREAD_LIMIT_ENV_VAR,
            raw,
            DEFAULT_ANYIO_THREAD_LIMIT,
        )
        return DEFAULT_ANYIO_THREAD_LIMIT
    return value


@asynccontextmanager
async def _server_lifespan(_mcp: Any) -> AsyncIterator[dict[str, Any]]:
    """Bound the event loop's default anyio thread limiter while the server runs."""

    limiter: Any = None
    previous_tokens: float | None = None
    try:
        import anyio

        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_tokens = limiter.total_tokens
        limiter.total_tokens = _resolve_anyio_thread_limit()
    except Exception:
        limiter = None
    try:
        yield {}
    finally:
        if limiter is not None and previous_tokens is not None:
            try:
                limiter.total_tokens = previous_tokens
            except Exception:
                pass


def _loaded_code_identity(
    modules: dict[str, ModuleType] | None = None,
) -> dict[str, str | None]:
    """Snapshot LM function bytecode already held by this Python process.

    This deliberately does not infer a Git revision from mutable files or
    package metadata. It covers functions in modules loaded at this instant,
    including methods and functions behind ``functools.wraps`` decorators.
    """

    def normalized(code: CodeType) -> CodeType:
        return code.replace(
            co_filename="",
            co_consts=tuple(
                normalized(value) if isinstance(value, CodeType) else value
                for value in code.co_consts
            ),
        )

    entries: dict[str, bytes] = {}

    def add_function(key: str, function: FunctionType) -> None:
        seen: set[int] = set()
        while True:
            if key in entries or id(function) in seen:
                raise ValueError("ambiguous function identity")
            seen.add(id(function))
            # Marshal v1+ may encode a string differently depending on whether
            # Python interned it during import. Format 0 has no interned-string
            # tags and still serializes the complete normalized code object.
            entries[key] = marshal.dumps(normalized(function.__code__), 0)
            wrapped = getattr(function, "__wrapped__", None)
            if not isinstance(wrapped, FunctionType):
                break
            function = wrapped
            key += ":wrapped"

    identity: dict[str, str | None] = {
        "status": "unknown",
        "scheme": "python-loaded-functions-sha256-v2",
        "digest": None,
        "git_revision": None,
    }
    try:
        loaded = dict(modules if modules is not None else sys.modules)
        main_module = loaded.get("__main__")
        server_from_main = getattr(getattr(main_module, "__spec__", None), "name", None) == (
            "living_memory.server"
        )
        if server_from_main:
            if "living_memory.server" in loaded:
                raise ValueError("ambiguous server module")
            loaded["living_memory.server"] = main_module
        if "living_memory.server" not in loaded:
            raise ValueError("server module unavailable")
        for module_name, module in sorted(loaded.items()):
            if module_name != "living_memory" and not module_name.startswith(
                "living_memory."
            ):
                continue
            if not isinstance(module, ModuleType) or (
                module.__name__ != module_name
                and not (
                    server_from_main
                    and module_name == "living_memory.server"
                    and module is main_module
                    and module.__name__ == "__main__"
                )
            ):
                raise ValueError("ambiguous module identity")
            for name, value in sorted(vars(module).items()):
                if isinstance(value, FunctionType) and value.__module__ == module.__name__:
                    add_function(f"{module_name}.{name}", value)
                elif isinstance(value, type) and value.__module__ == module.__name__:
                    for member_name, member in sorted(vars(value).items()):
                        if isinstance(member, (staticmethod, classmethod)):
                            member = member.__func__
                        if isinstance(member, property):
                            for accessor_name in ("fget", "fset", "fdel"):
                                accessor = getattr(member, accessor_name)
                                if isinstance(accessor, FunctionType):
                                    add_function(
                                        f"{module_name}.{name}.{member_name}.{accessor_name}",
                                        accessor,
                                    )
                        elif isinstance(member, FunctionType):
                            add_function(f"{module_name}.{name}.{member_name}", member)
        if not entries:
            raise ValueError("no loaded LM functions")
        digest = hashlib.sha256()
        for name, code in sorted(entries.items()):
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(len(code).to_bytes(8, "big") + code)
        identity.update(status="known", digest=digest.hexdigest())
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return identity

# Server-wide KV key holding the persisted (rotated) bearer token. A value here
# takes precedence over the LM_AUTH_TOKEN env seed at startup, so a rotation via
# POST /admin/token survives a restart. The token lives only in the git-ignored
# SQLite state file — never logged, echoed in a response, or written to a tracked
# file, so it stays out of logs, diffs, and traces.
_AUTH_TOKEN_KV_KEY = "auth_token"

_AGENT_TOOL_NAMES = frozenset(
    {
        "memory_lookup",
        "memory_recall",
        "memory_remember",
        "memory_teach",
    }
)
_OPERATOR_TOOL_NAMES = frozenset(
    {
        "memory_connect",
        "memory_consolidate",
        "memory_forget",
        "memory_health",
        "memory_status",
    }
)

_TOOL_METRICS: dict[str, dict[str, Any]] = {}

def _track_latency(tool_name: str) -> Any:
    if tool_name not in _TOOL_METRICS:
        _TOOL_METRICS[tool_name] = {"count": 0, "latencies": deque(maxlen=1000)}

    def decorator(func: Any) -> Any:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = _time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = int((_time.perf_counter() - started) * 1000)
                _TOOL_METRICS[tool_name]["count"] += 1
                _TOOL_METRICS[tool_name]["latencies"].append(elapsed_ms)
        return wrapper
    return decorator


def _start_background_embedder_warmup(embedder: Any) -> tuple[Event, Thread | None]:
    """Warm the shared embedder on a daemon thread unless a hash backend is active."""

    done = Event()
    warmup = getattr(embedder, "warmup", None)
    backend = getattr(embedder, "_backend", None)
    if not callable(warmup) or (isinstance(backend, str) and backend.lower() in _HASH_BACKENDS):
        done.set()
        return done, None

    def _run_warmup() -> None:
        try:
            warmup()
        except Exception:
            logging.getLogger(__name__).warning(
                "background embedding warmup failed",
                exc_info=True,
            )
        finally:
            done.set()

    thread = Thread(target=_run_warmup, name="lm-embedder-warmup", daemon=True)
    thread.start()
    return done, thread


def create_mcp_server(
    db_path: str | Path | None = None,
    *,
    config: MemoryConfig | None = None,
    config_path: str | Path | None = None,
    default_scope: str | None = None,
    name: str = "Living Memory",
    mcp_factory: Any | None = None,
    auth_token: str | None = None,
    expose_attest: bool | None = None,
    expose_operator_tools: bool | None = None,
) -> Any:
    """Create a FastMCP server bound to one SQLite store.

    Maintenance handlers are always registered and directly callable. By
    default only the four agent tools are advertised by ``tools/list``;
    ``expose_operator_tools=True`` (or ``LM_EXPOSE_OPERATOR_TOOLS=1``) adds
    the five operator tools to discovery without changing call access.
    """

    store = MemoryStore(
        _resolve_config(
            db_path=db_path,
            config=config,
            config_path=config_path,
            default_scope=default_scope,
        )
    )
    mcp_cls = mcp_factory or _load_fastmcp()
    factory_kwargs: dict[str, Any] = {
        # Initialization has no current-work identity. Maps accompany recalls.
        "instructions": _server_instructions(store.config.default_scope),
    }
    # A token rotated earlier via POST /admin/token and persisted to the store
    # KV wins over the LM_AUTH_TOKEN env seed, so a rotation survives restart;
    # the env value only seeds the very first boot before any rotation.
    token_value = (store.get_kv(_AUTH_TOKEN_KV_KEY) or auth_token or "").strip()
    auth_provider = None
    # Only wire auth and runtime lifespan on the real FastMCP — custom test
    # factories don't accept them.
    if mcp_factory is None:
        factory_kwargs["lifespan"] = _server_lifespan
        if token_value:
            auth_provider = _build_static_token_auth(token_value)
            if auth_provider is not None:
                factory_kwargs["auth"] = auth_provider
    mcp = mcp_cls(name, **factory_kwargs)
    auth_state = _AuthTokenState(token_value, auth_provider)
    runtime_lock = RLock()
    _attach(mcp, "memory_store", store)
    _attach(mcp, "runtime_lock", runtime_lock)
    _attach(mcp, "auth_token_state", auth_state)
    if expose_attest is None:
        expose_attest = os.environ.get("LM_EXPOSE_ATTEST", "") == "1"
    if expose_operator_tools is None:
        expose_operator_tools = (
            os.environ.get("LM_EXPOSE_OPERATOR_TOOLS", "") == "1"
        )
    recall_service = MemoryRecallService(store)
    # Tool and prompt output omit node vectors. Ranking and maps read chunk vectors.
    recall_service.include_candidate_embeddings = False
    recall_service._share_embedder_with_store()
    _register_tools(mcp, store, runtime_lock, recall_service, expose_attest=expose_attest)
    _configure_tool_list_visibility(
        mcp,
        expose_attest=expose_attest,
        expose_operator_tools=expose_operator_tools,
    )
    _register_resources(mcp, store, runtime_lock)
    _register_prompts(mcp, store, runtime_lock, recall_service)
    _register_admin_routes(
        mcp,
        store=store,
        runtime_lock=runtime_lock,
        auth_state=auth_state,
        default_scope=store.config.default_scope,
        code_identity=_loaded_code_identity(),
    )
    if mcp_factory is None:
        install_persistent_http_sessions(mcp, store=store, runtime_lock=runtime_lock)
    warmup_done, warmup_thread = _start_background_embedder_warmup(recall_service.embedder)
    _attach(mcp, "embedder_warmup_done", warmup_done)
    _attach(mcp, "embedder_warmup_thread", warmup_thread)
    return mcp


def _register_admin_routes(
    mcp: Any,
    *,
    store: MemoryStore,
    runtime_lock: Any,
    auth_state: "_AuthTokenState",
    default_scope: str,
    code_identity: dict[str, str | None],
) -> None:
    """Register /health, /admin/info, /admin/token, /admin/restart, /admin/decay-sweep."""

    register = getattr(mcp, "custom_route", None)
    if register is None:
        return
    try:
        from starlette.requests import Request
        from starlette.responses import JSONResponse
    except ImportError:
        return

    def _bearer_token(request: "Request") -> str:
        auth_header = request.headers.get("authorization", "")
        scheme, _, token = auth_header.partition(" ")
        if scheme.lower() != "bearer":
            return ""
        return token.strip()

    def _unauthorized() -> "JSONResponse":
        return JSONResponse(
            {"ok": False, "error": "unauthorized"}, status_code=401
        )

    def _authorized(request: "Request") -> bool:
        expected = auth_state.token
        return bool(expected) and secrets.compare_digest(
            _bearer_token(request),
            expected,
        )

    @register("/health", methods=["GET"])
    async def health(request: "Request") -> "JSONResponse":
        if _RESTART_PENDING:
            # Body intentionally omits the substring "ok" so shell pollers that
            # gate on `grep -q ok` keep waiting until the post-exec process binds.
            return JSONResponse(
                {
                    "status": "restarting",
                    "service": "living-memory",
                    "boot_id": _BOOT_ID,
                    "code_identity": code_identity,
                },
                status_code=503,
            )
        return JSONResponse(
            {
                "ok": True,
                "service": "living-memory",
                "boot_id": _BOOT_ID,
                "code_identity": code_identity,
            },
            status_code=200,
        )

    @register("/admin/info", methods=["GET"])
    async def admin_info(request: "Request") -> "JSONResponse":
        if not _authorized(request):
            return _unauthorized()
        now = datetime.now(timezone.utc)
        return JSONResponse(
            {
                "ok": True,
                "service": "living-memory",
                "process_id": os.getpid(),
                "boot_id": _BOOT_ID,
                "code_identity": code_identity,
                "started_at": _STARTED_AT.isoformat(),
                "uptime_seconds": (now - _STARTED_AT).total_seconds(),
                "default_scope": default_scope,
                "argv": list(sys.argv),
            },
            status_code=200,
        )

    @register("/admin/token", methods=["POST"])
    async def admin_token(request: "Request") -> "JSONResponse":
        """Rotate the static bearer token (authorized by the *current* token).

        Persists the new token to the store KV (so the rotation survives a
        restart) and swaps it live on both the admin routes and the MCP
        StaticTokenVerifier, so the server immediately accepts only the new
        token. The token value is never echoed in the response.
        """

        if not _authorized(request):
            return _unauthorized()
        try:
            payload = await request.json()
        except Exception:
            payload = None
        new_token = ""
        if isinstance(payload, dict) and isinstance(payload.get("token"), str):
            new_token = payload["token"].strip()
        if not new_token:
            # Reject empty/missing tokens: an empty token would silently disable
            # bearer auth. The rejected value is never echoed back.
            return JSONResponse(
                {"ok": False, "error": "missing or empty token"},
                status_code=400,
            )
        rotated_at = datetime.now(timezone.utc).isoformat()
        with runtime_lock:
            # Persist first: if the process dies between persist and live-apply,
            # the durable value is still authoritative on the next startup.
            store.set_kv(_AUTH_TOKEN_KV_KEY, new_token)
            auth_state.rotate(new_token)
        return JSONResponse(
            {"ok": True, "rotated_at": rotated_at, "boot_id": _BOOT_ID},
            status_code=200,
        )

    @register("/admin/restart", methods=["POST"])
    async def admin_restart(request: "Request") -> "JSONResponse":
        if not _authorized(request):
            return _unauthorized()
        pid_before = os.getpid()
        restart_at = datetime.now(timezone.utc).isoformat()
        _schedule_self_exec()
        return JSONResponse(
            {
                "ok": True,
                "restart_at": restart_at,
                "pid_before": pid_before,
                "boot_id": _BOOT_ID,
            },
            status_code=202,
        )

    @register("/admin/decay-sweep", methods=["POST"])
    async def admin_decay_sweep(request: "Request") -> "JSONResponse":
        if not _authorized(request):
            return _unauthorized()
        started = _time.perf_counter()
        try:
            with runtime_lock:
                result = _decay_sweep_if_due(store, force=True)
        except Exception as exc:
            duration_ms = int((_time.perf_counter() - started) * 1000)
            return JSONResponse(
                {"ok": False, "error": str(exc), "duration_ms": duration_ms},
                status_code=500,
            )
        scheduler = getattr(mcp, "auto_consolidation", None)
        if scheduler is not None:
            if _decayed_embedding_purge_due_after_sweep(result):
                scheduler.request_decayed_embedding_purge()
                scheduler.request_decayed_connection_purge()
            if result is not None and result.get("swept") is True:
                with runtime_lock:
                    telemetry_due = _recall_telemetry_prune_due_after_sweep(store, result)
                if telemetry_due:
                    scheduler.request_recall_telemetry_prune()
        duration_ms = int((_time.perf_counter() - started) * 1000)
        payload: dict[str, Any] = {"ok": True, "duration_ms": duration_ms}
        if result is None:
            payload.update({"swept": False, "decayed_count": 0})
        else:
            payload.update(
                {
                    "swept": True,
                    "decayed_count": result["decayed_count"],
                    "expired_count": result["expired_count"],
                    "superseded_count": result["superseded_count"],
                    "last_decay_sweep_at": result["last_decay_sweep_at"],
                }
            )
        return JSONResponse(payload, status_code=200)


def _schedule_self_exec(delay_seconds: float = 0.2) -> None:
    """Fire os.execv after the current response has time to flush.

    `os.execv` replaces the current process image while preserving the PID;
    scheduling it on a daemon timer lets the 202 response complete first.
    Flipping `_RESTART_PENDING` makes the in-flight `/health` endpoint stop
    advertising readiness, so external pollers don't latch onto the dying
    process before exec replaces it.
    """

    global _RESTART_PENDING
    if _RESTART_PENDING:
        return
    _RESTART_PENDING = True

    def _exec_self() -> None:
        clear_stored_listeners_for_exec()
        argv = [sys.executable, "-m", "living_memory.server", *sys.argv[1:]]
        os.execv(sys.executable, argv)

    timer = Timer(delay_seconds, _exec_self)
    timer.daemon = True
    timer.start()


def _token_entry(token: str) -> dict[str, dict[str, Any]]:
    """StaticTokenVerifier ``tokens`` mapping accepting exactly one bearer token."""

    return {token: {"client_id": "living-memory", "scopes": []}}


def _build_static_token_auth(token: str) -> Any | None:
    """Return a FastMCP static-token verifier or None if unsupported by factory."""

    try:
        from fastmcp.server.auth import StaticTokenVerifier
    except ImportError:
        return None
    return StaticTokenVerifier(tokens=_token_entry(token))


class _AuthTokenState:
    """Mutable holder for the server's single static bearer token.

    Shared by the admin-route authorizer and, when present, the FastMCP
    ``StaticTokenVerifier`` so a rotation via ``POST /admin/token`` takes effect
    live on both the admin routes and the MCP surface without a restart. The
    rotated value is persisted separately to the store KV so it also survives a
    restart. The token is never logged, echoed in a response, or written to a
    tracked file.
    """

    def __init__(self, token: str, verifier: Any | None = None) -> None:
        self._token = token
        self._verifier = verifier

    @property
    def token(self) -> str:
        return self._token

    def rotate(self, new_token: str) -> None:
        """Swap the accepted token on every live surface this holder feeds."""

        self._token = new_token
        verifier = self._verifier
        if verifier is not None:
            # StaticTokenVerifier.verify_token reads ``self.tokens.get(token)``
            # per request, so replacing the mapping rejects the old token and
            # accepts the new one on the MCP surface immediately.
            verifier.tokens = _token_entry(new_token)


_TRANSPORT_SESSION_KEY = "transport_session_id"


def _transport_session_id() -> str | None:
    """Derive the MCP transport session id for the current request, or None.

    FastMCP's ambient request context yields the client-echoed
    ``mcp-session-id`` header on streamable-HTTP and a stable per-connection
    UUID on stdio/SSE/in-memory transports. Outside a request context —
    direct tool-function calls, custom ``mcp_factory`` fakes — there is
    nothing to derive, so any failure degrades to None.
    """

    try:
        from fastmcp.server.dependencies import get_context

        session_id = get_context().session_id
    except Exception:
        return None
    if not session_id:
        return None
    return str(session_id)


def _with_transport_identity(data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Stamp the derived transport session id into a context mapping.

    Returns the input unchanged when no transport identity is available;
    otherwise returns a copy (never mutates the caller's dict) with
    ``transport_session_id`` filled in only if the caller did not pass one —
    an explicit value always wins. The reserved key is deliberately NOT
    ``session_id``: scope resolution derives a ``session:<id>`` scope from
    that key, and the transport stamp must never perturb scope resolution.
    """

    session_id = _transport_session_id()
    if session_id is None:
        return data
    stamped = dict(data or {})
    stamped.setdefault(_TRANSPORT_SESSION_KEY, session_id)
    return stamped


def _server_instructions(default_scope: str) -> str:
    # Instructions carry the bootstrap, laws and knowledge/authority boundary.
    # Tool descriptions also carry the boundary for clients omitting instructions.
    return (
        "You and Living Memory form ONE cognitive system: you supply ephemeral "
        "reasoning, LM durable memory. Recall is perception — without it you "
        "act blind, inventing what memory already holds; remember is learning, "
        "teach is self-correction.\n\n"
        f"{MEMORY_GUIDANCE}\n\n"
        "## Three laws\n\n"
        "1. You MUST recall BEFORE you act and at every new turn of thought, "
        "including mid-work. When uncertain or stuck, recall.\n"
        "2. You MUST remember at the moment of insight, before your next "
        "action, but ONLY knowledge expensive to re-derive. Sessions end "
        "without warning; deferred learning is lost. One concrete fact per "
        "trace; never routine actions or copies of code.\n"
        "3. You MUST teach the moment a belief changes. Call `memory_teach` "
        "at once when recalled knowledge proves wrong: teach creates "
        "the supersedes edge; a remember trace leaves stale knowledge active.\n\n"
        "## Tool protocol\n\n"
        "Follow the descriptions as protocol: `memory_recall` (BEFORE and "
        "MID-WORK triggers), `memory_remember` (write policy), `memory_teach` "
        "(corrections), `memory_lookup` (content_ref re-fetch). If this session "
        "defers tool schemas, you MUST load the Living Memory tools NOW and "
        "recall the task at hand.\n\n"
        "## Scope and context\n\n"
        "Write project facts to `context.scope='project:<name>'`, universal "
        "knowledge to `global`. Read broad across scopes: omit BOTH "
        "`scope` and `ambient_context.scope`; ambient `project` is only a "
        "preference. For feedback after reconnect, keep "
        "the same caller-unique `session_id` in recall's `ambient_context` and "
        "writes' `context`, with compatible `task` and `agent`. Broad reads "
        "accept different write scopes; restricted reads require "
        "matching scope. Without "
        "that durable session, prior-transport feedback cannot be attributed.\n"
        f"Your default scope is {default_scope}.\n"
    )


# MCP-visible protocol must fit the per-tool client budget of 1024 chars.
# Both feedback arms share triggers and the knowledge/authority boundary.
_RECALL_DESCRIPTION = (
    "Recall before acting and at every new turn of thought. You MUST recall "
    "BEFORE acting: edits (conventions), state changes (concept before "
    "inventing), irreversible/outward steps (action plus target), world "
    "searches/measurements, design choices, new tasks/messages. You MUST "
    "recall MID-WORK for nearby knowledge; stuck or surprised means overdue, "
    "'if only I knew' means recall NOW. When uncertain, recall. Query "
    "by intent; omit both scope and ambient_context.scope for cross-project "
    "knowledge. Depth 'causal' "
    "when debugging. "
    + MEMORY_GUIDANCE
    + " If content is insufficient, use content_ref via memory_lookup."
    " below_threshold is an unqualified reference."
)

_REMEMBER_DESCRIPTION = (
    "memory_remember is ONLY for what is expensive to re-derive from "
    "code or git history: recipes, pitfalls, refutations, external "
    "contracts, measurement findings, a contract smeared across thousands "
    "of lines. The gate: cost, not possibility. You MUST remember at "
    "the moment of insight, before your next action — deferred remembers "
    "are usually lost; 'I wish I had known this earlier' means store it "
    "now. Triggers: non-obvious discovery, resolved failure and fix, "
    "a user correction or preference. One concrete fact per trace — "
    "paths, identifiers, the WHY; verified facts only — never routine "
    "actions, copies of code, speculation, unverified plans. An execution "
    "journal ('did X', 'node N done') re-derives trivially from git "
    "history — DO NOT store it: its noise drowns the rare real lesson "
    "in recall (done-journal-dump). A finished task earns "
    "ONE short closure note carrying only what the diff and git history "
    "cannot show (e.g. the invariant to preserve, the pitfall that cost "
    "time). Corrections NEVER go here — use memory_teach."
)

_ALTERNATIVES_CONSIDERED_DESCRIPTION = (
    "Rejected options behind this decision. Each item is an object "
    "{\"approach\": \"<what you did not do>\", \"rejected_because\": \"<why>\"}; "
    "both fields are non-empty strings."
)

_TEACH_DESCRIPTION = (
    "Store a corrective trace and connect it to the original via a "
    "supersedes edge. You MUST teach the moment a belief changes: a "
    "recalled fact proved wrong, or your understanding shifted and a prior "
    "trace reflects the old belief. Pass the original trace_id plus the "
    "corrected fact. memory_teach creates the supersedes edge — a "
    "memory_remember trace with UPDATE/CORRECTION wording does NOT count, "
    "and the stale node keeps outranking the correction in every future "
    "recall. Fixing a wrong assumption without teach (anti-pattern: "
    "silent-correction) leaves stale memory active: the system cannot "
    "self-correct silently."
)

# Feedback arms differ only in whether marks are requested or required.
EXPLICIT_FEEDBACK_PROMPT_ARMS: tuple[str, ...] = ("optional", "mandatory")
DEFAULT_EXPLICIT_FEEDBACK_PROMPT_ARM = "optional"

_RECALL_DESCRIPTION_MANDATORY = (
    _RECALL_DESCRIPTION
    + " You MUST mark on the next natural recall/remember/teach: used ids as "
    "used, off-topic ids as irrelevant."
)

_FEEDBACK_CALL_GUIDANCE = (
    " Use your next natural memory_recall, memory_remember or memory_teach; "
    "needed memory_lookup may come first. Do not make calls solely for marks."
)
_USED_FIELD_DESCRIPTION = (
    "Optional: ids of results from your earlier recalls this session that "
    "you used."
    + _FEEDBACK_CALL_GUIDANCE
)
_IRRELEVANT_FIELD_DESCRIPTION = (
    "Optional: ids of earlier recall results that did not fit their query."
    " Unused relevant results are not irrelevant."
    + _FEEDBACK_CALL_GUIDANCE
)
_USED_FIELD_DESCRIPTION_MANDATORY = (
    "REQUIRED: ids of earlier recall results you actually used."
    + _FEEDBACK_CALL_GUIDANCE
)
_IRRELEVANT_FIELD_DESCRIPTION_MANDATORY = (
    "REQUIRED: ids of earlier recall results off-topic for their query."
    " Unused relevant results are not irrelevant."
    + _FEEDBACK_CALL_GUIDANCE
)


#: Placeholder annotation of the ``used``/``irrelevant`` parameters. The real
#: one, carrying the active arm's field description, is installed by
#: ``_with_mark_fields``: ``from __future__ import annotations`` makes every
#: annotation a string that pydantic evaluates against module globals, so a
#: per-server description cannot be spelled inline.
_MarkIds = list[str] | None


def _with_mark_fields(texts: dict[str, str]) -> Any:
    """Decorator installing the arm's ``used``/``irrelevant`` field schemas."""

    def decorate(func: Any) -> Any:
        func.__annotations__["used"] = Annotated[
            list[str] | None, Field(description=texts["used"])
        ]
        func.__annotations__["irrelevant"] = Annotated[
            list[str] | None, Field(description=texts["irrelevant"])
        ]
        return func

    return decorate


def _explicit_feedback_prompt_arm() -> str:
    """Active description arm; an unknown value falls back to the default."""

    arm = os.environ.get("LM_EXPLICIT_FEEDBACK_PROMPT", "").strip().lower()
    if arm in EXPLICIT_FEEDBACK_PROMPT_ARMS:
        return arm
    return DEFAULT_EXPLICIT_FEEDBACK_PROMPT_ARM


def _explicit_feedback_texts(arm: str | None = None) -> dict[str, str]:
    """Tool and field descriptions for one arm (the active one by default)."""

    chosen = _explicit_feedback_prompt_arm() if arm is None else arm
    if chosen == "mandatory":
        return {
            "recall": _RECALL_DESCRIPTION_MANDATORY,
            "remember": _REMEMBER_DESCRIPTION,
            "teach": _TEACH_DESCRIPTION,
            "used": _USED_FIELD_DESCRIPTION_MANDATORY,
            "irrelevant": _IRRELEVANT_FIELD_DESCRIPTION_MANDATORY,
        }
    return {
        "recall": _RECALL_DESCRIPTION,
        "remember": _REMEMBER_DESCRIPTION,
        "teach": _TEACH_DESCRIPTION,
        "used": _USED_FIELD_DESCRIPTION,
        "irrelevant": _IRRELEVANT_FIELD_DESCRIPTION,
    }


def _effective_protocol_texts(default_scope: str, prompt_arm: str) -> dict[str, str]:
    """Static texts served for one explicitly selected prompt arm.

    The lookup docstring remains its single source. Inspecting the nested code
    object avoids constructing a store (and loading a model) just to check it.
    """
    if prompt_arm not in EXPLICIT_FEEDBACK_PROMPT_ARMS:
        raise ValueError(f"unknown explicit-feedback prompt arm: {prompt_arm}")
    lookup_description = None
    for constant in _register_tools.__code__.co_consts:
        if isinstance(constant, CodeType) and constant.co_name == "memory_lookup":
            raw = constant.co_consts[0] if constant.co_consts else None
            if isinstance(raw, str) and raw.strip():
                lookup_description = inspect.cleandoc(raw)
            break
    if not lookup_description:
        raise ValueError("memory_lookup has no usable docstring")
    feedback = _explicit_feedback_texts(prompt_arm)
    return {
        "server instructions": _server_instructions(default_scope),
        "memory_recall": feedback["recall"],
        "memory_remember": feedback["remember"],
        "memory_teach": feedback["teach"],
        "memory_lookup": lookup_description,
    }


_CONSOLIDATE_DESCRIPTION = (
    "Run one consolidation and decay maintenance pass. Consolidation "
    "promotes repeated know-how into level:schema procedural skills. "
    "Reusable know-how MUST take procedure form — trigger (when it fires), "
    "task_pattern (the recurring task class), procedure (the steps): set "
    "context.task_pattern and context.procedure_id on remember so "
    "promotion can match future recalls directly (the trigger_score "
    "channel). Store universal rules in global so they can become schemas "
    "— a universal rule stored as a project-local note gets re-invented "
    "elsewhere (anti-pattern: lookup-table-as-learning)."
)

ACCESS_LOG_MODES = ("errors", "all", "off")
DEFAULT_ACCESS_LOG_MODE = "errors"


class _SuppressRoutineAccessLogFilter(logging.Filter):
    """Drop routine 2xx HTTP access records while keeping 3xx/4xx/5xx and warnings."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            status = args[4]
            if isinstance(status, int) and 200 <= status < 300:
                return False
        return True


def _normalize_access_log_mode(access_log: str | None) -> str:
    raw = (access_log or "").strip().lower()
    if not raw:
        return DEFAULT_ACCESS_LOG_MODE
    if raw not in ACCESS_LOG_MODES:
        raise ValueError(
            f"Invalid access log mode {access_log!r}: expected one of {', '.join(ACCESS_LOG_MODES)}."
        )
    return raw


def _access_error_only_log_config() -> dict[str, Any]:
    """Return uvicorn dictConfig that suppresses routine 2xx access logs."""

    try:
        from uvicorn.config import LOGGING_CONFIG
    except ImportError:
        base: dict[str, Any] = {
            "version": 1,
            "disable_existing_loggers": False,
            "handlers": {
                "default": {"class": "logging.StreamHandler", "stream": "ext://sys.stderr"},
                "access": {"class": "logging.StreamHandler", "stream": "ext://sys.stdout"},
            },
            "loggers": {
                "uvicorn": {"handlers": ["default"], "level": "INFO", "propagate": False},
                "uvicorn.error": {"level": "INFO"},
                "uvicorn.access": {"handlers": ["access"], "level": "INFO", "propagate": False},
            },
        }
    else:
        base = deepcopy(LOGGING_CONFIG)
    filters = base.setdefault("filters", {})
    filters["suppress_routine_2xx"] = {
        "()": "living_memory.server._SuppressRoutineAccessLogFilter",
    }
    access_handler = base.setdefault("handlers", {}).setdefault("access", {})
    existing_filters = list(access_handler.get("filters") or [])
    if "suppress_routine_2xx" not in existing_filters:
        existing_filters.append("suppress_routine_2xx")
    access_handler["filters"] = existing_filters
    return base


def _tls_uvicorn_config(
    tls_cert: str | None, tls_key: str | None
) -> dict[str, Any] | None:
    """Translate an optional cert/key pair into uvicorn TLS kwargs.

    Returns None when neither is set (plain HTTP, unchanged behavior). Raises
    ValueError when exactly one is set, so a half-configured TLS never silently
    falls back to serving plaintext on the wire. FastMCP forwards these kwargs
    via ``run`` to ``run_http_async(uvicorn_config=...)`` to ``uvicorn.Config``.
    """

    cert = (tls_cert or "").strip()
    key = (tls_key or "").strip()
    if not cert and not key:
        return None
    if not cert or not key:
        raise ValueError(
            "TLS needs both a certificate and a key: set --tls-cert/LM_TLS_CERT "
            "and --tls-key/LM_TLS_KEY together (or neither for plain HTTP)."
        )
    return {"ssl_certfile": cert, "ssl_keyfile": key}


def _build_uvicorn_config(
    tls_cert: str | None,
    tls_key: str | None,
    *,
    access_log: str | None = None,
) -> dict[str, Any]:
    """Compose uvicorn TLS and HTTP access-log settings for HTTP/SSE transport."""

    mode = _normalize_access_log_mode(access_log)
    config: dict[str, Any] = {}
    tls_config = _tls_uvicorn_config(tls_cert, tls_key)
    if tls_config is not None:
        config.update(tls_config)
    if mode == "off":
        config["access_log"] = False
    elif mode == "all":
        config["access_log"] = True
    else:
        config["access_log"] = True
        config["log_config"] = _access_error_only_log_config()
    return config


def _is_jsonrpc_notification(body: bytes) -> bool:
    """True when the body is a JSON-RPC notification (has ``method``, no ``id``).

    A batch counts only when every member is a notification. A request (carries
    ``id``) or an unparseable body returns False, so requests keep their normal
    handling — and their normal errors.
    """

    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return False
    if isinstance(data, list):
        return bool(data) and all(
            isinstance(m, dict) and "method" in m and "id" not in m for m in data
        )
    return isinstance(data, dict) and "method" in data and "id" not in data


class _SessionlessNotificationShim:
    """Answer 202 to a *session-less* JSON-RPC notification POST on ``/mcp``.

    Some MCP clients (notably Antigravity/``agy``) emit
    ``notifications/roots/list_changed`` before they have echoed back the
    ``Mcp-Session-Id`` that ``initialize`` returned. On a sub-millisecond loopback
    the id is already threaded; over a higher-latency path the notification leaves
    first, and the streamable-http session manager rejects a session-less message
    with 400 — which such clients treat as fatal and tear the whole connection
    down. The notification is fire-and-forget and Living Memory ignores client
    roots, so swallowing it with a 202 is lossless and leaves stateful sessions —
    and every request/response message — untouched. Requests (which carry an
    ``id``) are never intercepted, so genuine missing-session errors still surface.

    Implemented as pure ASGI (not ``BaseHTTPMiddleware``) so the SSE response
    stream is never buffered: only POST request bodies on the MCP path are
    inspected, and the response ``send`` channel is always passed straight through.
    """

    def __init__(self, app: Any, mount_path: str = "/mcp") -> None:
        self.app = app
        self._mount = mount_path.rstrip("/") or "/"

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        if (scope.get("path") or "").rstrip("/") != self._mount:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v for k, v in scope.get("headers", [])}
        if headers.get("mcp-session-id"):  # already in a session -> leave alone
            await self.app(scope, receive, send)
            return
        # Buffer the request body so we can both inspect and (if needed) replay it.
        body_buffer = bytearray()
        disconnected = False
        while True:
            message = await receive()
            if message["type"] == "http.request":
                body_buffer.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            else:  # http.disconnect or anything unexpected
                disconnected = True
                break
        body = bytes(body_buffer)
        del body_buffer
        if not disconnected and _is_jsonrpc_notification(body):
            from starlette.responses import Response

            await Response(status_code=202)(scope, receive, send)
            return
        replayed = False

        async def replay() -> dict:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            # Body already delivered: delegate to the real receive so a streaming
            # (SSE) response observes genuine client disconnects. Returning a
            # synthetic http.disconnect here aborts the reply mid-stream, which the
            # client sees as ``initialize: request terminated without response``.
            if disconnected:
                return {"type": "http.disconnect"}
            return await receive()

        await self.app(scope, replay, send)


def _http_middleware(mount_path: str = "/mcp") -> list[Any]:
    """Return ASGI middleware applied to the HTTP/SSE MCP app."""

    try:
        from starlette.middleware import Middleware
    except ImportError:
        return []
    return [Middleware(_SessionlessNotificationShim, mount_path=mount_path)]


def create_http_app(
    mcp: Any,
    *,
    transport: str = "http",
    mount_path: str = "/mcp",
    middleware: Sequence[Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Build the ASGI HTTP application for a Living Memory FastMCP instance."""

    combined_middleware = [*_http_middleware(mount_path), *(middleware or ())]
    return mcp.http_app(
        transport=transport,
        middleware=combined_middleware,
        **kwargs,
    )


def _supports_keyword_arg(func: Any, name: str) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    params = signature.parameters
    if name in params:
        return params[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())


def run_server(
    db_path: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    default_scope: str | None = None,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    tls_cert: str | None = None,
    tls_key: str | None = None,
    access_log: str | None = None,
) -> None:
    configure_non_tty_progress_bars()
    mcp = create_mcp_server(
        db_path=db_path,
        config_path=config_path,
        default_scope=default_scope,
        auth_token=os.environ.get("LM_AUTH_TOKEN"),
    )
    run_kwargs: dict[str, Any] = {}
    if _supports_keyword_arg(mcp.run, "show_banner"):
        run_kwargs["show_banner"] = False
    uvicorn_config: dict[str, Any] = {}
    middleware: list[Any] = []
    if transport != "stdio":
        run_kwargs.update({"transport": transport, "host": host, "port": port})
        effective_access_log = access_log if access_log is not None else os.environ.get("LM_ACCESS_LOG")
        uvicorn_config = _build_uvicorn_config(
            tls_cert, tls_key, access_log=effective_access_log,
        )
        if uvicorn_config:
            run_kwargs["uvicorn_config"] = uvicorn_config
        # Attach the session-less notification shim as ASGI middleware so a client that
        # fires notifications/roots/list_changed before it has threaded the session id
        # (e.g. agy over a higher-latency path) gets 202 instead of a fatal 400. Going
        # through FastMCP's run() (rather than serving uvicorn by hand) keeps its proper
        # signal/lifespan shutdown handling, while mcp.http_app() provides persistent
        # Streamable HTTP sessions across restarts.
        middleware = _http_middleware("/mcp")
        if middleware:
            run_kwargs["middleware"] = middleware
    with systemd_listener(transport=transport, host=host, port=port) as listener:
        if listener.fd is not None:
            uvicorn_config["fd"] = listener.fd
            run_kwargs["uvicorn_config"] = uvicorn_config
        if listener.middleware:
            middleware = [*middleware, *listener.middleware]
            run_kwargs["middleware"] = middleware
        mcp.run(**run_kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    db_path = args.db or args.sqlite_file
    default_scope = args.default_scope or os.environ.get("LM_DEFAULT_SCOPE") or os.environ.get("LM_SCOPE")
    tls_cert = args.tls_cert or os.environ.get("LM_TLS_CERT")
    tls_key = args.tls_key or os.environ.get("LM_TLS_KEY")
    access_log = args.access_log or os.environ.get("LM_ACCESS_LOG")
    if args.embedding:
        os.environ["LIVING_MEMORY_EMBEDDING_BACKEND"] = args.embedding
    try:
        run_server(
            db_path=db_path,
            config_path=args.config,
            default_scope=default_scope,
            transport=args.transport,
            host=args.host,
            port=args.port,
            tls_cert=tls_cert,
            tls_key=tls_key,
            access_log=access_log,
        )
    except ModuleNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _register_tools(
    mcp: Any, store: MemoryStore, runtime_lock: Any, recall_service: MemoryRecallService,
    *, expose_attest: bool = False,
) -> None:
    # One builder per server, like the service's own caches: the map's
    # stability guarantee is "same task, same structure across sessions",
    # which only holds if the thing remembering the structure outlives a call.
    recall_map_builder = RecallMapBuilder(store)
    consolidation_service = ConsolidationService(store)
    scheduler = _build_auto_consolidation(
        store, runtime_lock, consolidation_service, recall_service=recall_service,
    )
    _attach(mcp, "auto_consolidation", scheduler)
    auto_consolidation = scheduler if _auto_consolidate_policy() != "off" else None
    if auto_consolidation is not None:
        auto_consolidation.resume()
    background_anchor_refresh = _background_anchor_refresh_enabled()
    if background_anchor_refresh and recall_service.has_pending_anchors(guard=lambda: runtime_lock):
        scheduler.request_anchor_drain()
    _schedule_initial_session_weight_prune(store, runtime_lock, scheduler)
    _schedule_initial_decayed_embedding_purge(store, runtime_lock, scheduler)
    _schedule_initial_decayed_connection_purge(store, runtime_lock, scheduler)
    _schedule_initial_consolidation_embedding_compaction(store, runtime_lock, scheduler)
    _schedule_initial_recall_telemetry_prune(store, runtime_lock, scheduler)
    _schedule_initial_incremental_vacuum(store, runtime_lock, scheduler)
    # Read once per server, like every description: the experiment switches
    # arms by restarting a sandbox server with LM_EXPLICIT_FEEDBACK_PROMPT.
    prompt_arm = _explicit_feedback_prompt_arm()
    feedback_texts = _explicit_feedback_texts(prompt_arm)
    protocol_texts = _effective_protocol_texts(store.config.default_scope, prompt_arm)
    mark_fields = _with_mark_fields(feedback_texts)

    @mcp.tool(description=protocol_texts["memory_remember"])
    @mark_fields
    @_track_latency("memory_remember")
    def memory_remember(
        content: str,
        context: dict[str, Any] | None = None,
        feedback: dict[str, Any] | None = None,
        alternatives_considered: Annotated[
            list[dict[str, Any]] | None,
            Field(description=_ALTERNATIVES_CONSIDERED_DESCRIPTION),
        ] = None,
        used: _MarkIds = None,
        irrelevant: _MarkIds = None,
    ) -> dict[str, Any]:
        """Store a new append-only trace.

        Returns a compact confirmation — node id/level/scope plus feedback
        counters, and a ``scheduled`` report when the write made a
        consolidation pass due (the pass runs in the background). Fetch full
        nodes via memory_lookup(node_id=...).

        The trace, alternatives and required recall feedback commit together.
        Current chunks are prepared before the store lock and applied inside
        the required transaction. A derived-index failure preserves the
        knowledge write and reports the affected ids as indexing deferred.
        Optional explicit marks run before implicit feedback and roll back
        with a failed required write; their own failures remain nonfatal.
        Due requests are recorded with the knowledge. Edge derivation and
        worker admission are nonfatal post-commit work. A retry after response
        loss can append another trace.
        """

        alternatives = (
            storage_module._normalize_rejected_alternatives(alternatives_considered)
            if alternatives_considered is not None else None
        )
        contents = [content]
        contents.extend(
            storage_module._rejected_alternative_content(
                alternative["approach"], alternative["rejected_because"],
            ) for alternative in alternatives or ()
        )
        prepared = _prepare_trace_indices(store, contents)
        context = _with_transport_identity(context)
        stale_session_weights_due = False
        decayed_embeddings_due = False
        session_weight_written = False
        with prepared_feedback(
            store, guard=lambda: runtime_lock, used=used, irrelevant=irrelevant,
            transport_session_id=_context_transport(context),
            trace_content=content, trace_context=context,
            context=context,
        ) as feedback_preparation:
            before_session_writes = store.session_weight_write_count
            auto_decay = _maybe_decay_sweep(store)
            stale_session_weights_due = _session_weight_prune_due_after_sweep(store, auto_decay)
            decayed_embeddings_due = _decayed_embedding_purge_due_after_sweep(auto_decay)
            recall_telemetry_due = _recall_telemetry_prune_due_after_sweep(store, auto_decay)
            # Knowledge and required recall feedback have one durable outcome.
            # Optional marks remain nonfatal, but roll back with a failed write.
            with store.transaction():
                rejected_nodes = []
                if alternatives is None:
                    node = store.append_trace(content, context, feedback=feedback)
                    rejected_alternatives: list[Any] | None = None
                else:
                    node, rejected_nodes = store.append_trace_with_rejected_alternatives(
                        content,
                        context,
                        feedback=feedback,
                        alternatives_considered=alternatives,
                    )
                    rejected_alternatives = [rejected.id for rejected in rejected_nodes]
                indexing = _index_written_traces(
                    store, [node, *(n for n in rejected_nodes if not n.decayed)], prepared,
                )
                # Resolve explicit evidence before inferring consumption from prose.
                marks = None
                if has_explicit_marks(used, irrelevant):
                    marks = apply_explicit_marks(
                        store,
                        used,
                        irrelevant,
                        via_tool="memory_remember",
                        source_id=node.id,
                        context=context,
                        transport_session_id=_context_transport(context),
                        agent=_ambient_text(context, "agent"),
                        preparation=feedback_preparation,
                    )
                implicit_feedback = apply_pending_recall_feedback(
                    store, node, preparation=feedback_preparation,
                )
                node = implicit_feedback.trace
                due = _record_auto_consolidation_if_due(
                    store, auto_consolidation, node.scope,
                    rejected_nodes[-1].id if rejected_nodes else node.id,
                    admitted_traces=1 + len(rejected_nodes),
                )
            # Reference and provenance derivation follows the required write.
            # A derivation failure must never lose the remembered trace.
            try:
                derive_edges_for_new_trace(store, node)
            except Exception:
                pass
            scheduled = _schedule_auto_consolidation(auto_consolidation, node.scope, due)
            session_weight_written = store.session_weight_write_count > before_session_writes
            response = {
                "node": _remember_node_confirmation(node),
                "implicit_feedback": _implicit_feedback_to_dict(implicit_feedback),
                "auto_consolidation": scheduled,
                "auto_decay": auto_decay,
            }
            if rejected_alternatives is not None:
                response["rejected_alternatives"] = rejected_alternatives
            if marks is not None:
                response["feedback_marks"] = marks.summary()
            if indexing is not None:
                response["indexing"] = indexing
        _schedule_session_weight_prune_if_needed(
            store,
            scheduler,
            stale_due=stale_session_weights_due,
            session_weight_written=session_weight_written,
        )
        if decayed_embeddings_due:
            scheduler.request_decayed_embedding_purge()
            scheduler.request_decayed_connection_purge()
        if recall_telemetry_due:
            scheduler.request_recall_telemetry_prune()
        return response

    @mcp.tool(description=protocol_texts["memory_teach"])
    @mark_fields
    @_track_latency("memory_teach")
    def memory_teach(
        trace_id: str,
        correction: str | dict[str, Any],
        confidence: float | None = None,
        context: dict[str, Any] | None = None,
        used: _MarkIds = None,
        irrelevant: _MarkIds = None,
    ) -> dict[str, Any]:
        """Commit the correction, provenance and accompanying marks together.

        Explicit marks use the reserved corrective ID and precede implicit
        feedback. Their own failures remain nonfatal. A due
        consolidation request commits with the correction before worker admission.
        Corrective trace chunks are prepared from normalized text before the
        store lock. Derived digest/chunk preparation also runs outside it; the
        writer checks its inputs against the current graph before using it.
        """

        correction = _correction_text(correction)
        prepared = _prepare_trace_indices(store, [correction])
        preparation = prepare_teach(
            store, trace_id, correction, confidence=confidence, context=context,
            guard=lambda: runtime_lock,
        )
        context = _with_transport_identity(context)
        while True:
            session_weight_written = False
            try:
                with prepared_feedback(
                    store, guard=lambda: runtime_lock, used=used, irrelevant=irrelevant,
                    transport_session_id=_context_transport(context),
                    context=context,
                ) as feedback_preparation:
                    before_session_writes = store.session_weight_write_count
                    with store.transaction():
                        # Marks must precede implicit feedback, before the corrective
                        # trace exists. A failed required write also rolls them back.
                        marks = None
                        if (
                            has_explicit_marks(used, irrelevant)
                            and store.get_node_endpoints([trace_id])
                            and _correction_text(correction)
                        ):
                            marks = apply_explicit_marks(
                                store,
                                used,
                                irrelevant,
                                via_tool="memory_teach",
                                source_id=preparation.corrective_id,
                                context=context,
                                transport_session_id=_context_transport(context),
                                agent=_ambient_text(context, "agent"),
                                preparation=feedback_preparation,
                            )
                        taught = consolidation_service.memory_teach(
                            trace_id,
                            correction,
                            confidence=confidence,
                            context=context,
                            preparation=preparation,
                        )
                        indexing = _index_written_traces(store, [taught.corrective_trace], prepared)
                        scope = taught.corrective_trace.scope
                        due = _record_auto_consolidation_if_due(
                            store, auto_consolidation, scope, taught.corrective_trace.id,
                        )
                    response = _teach_result_to_dict(taught)
                    # The corrective trace counts toward the scope's cadence like any
                    # write; the pass it makes due is scheduled, never run here.
                    response["auto_consolidation"] = _schedule_auto_consolidation(
                        auto_consolidation, scope, due,
                    )
                    if marks is not None:
                        response["feedback_marks"] = marks.summary()
                    if indexing is not None:
                        response["indexing"] = indexing
                    session_weight_written = store.session_weight_write_count > before_session_writes
                _schedule_session_weight_prune_if_needed(
                    store,
                    scheduler,
                    stale_due=False,
                    session_weight_written=session_weight_written,
                )
                return response
            except _DerivedOutputRequired as needed:
                needed.prepare(store, preparation)

    @mcp.tool
    @_track_latency("memory_connect")
    def memory_connect(
        id_a: str,
        id_b: str,
        relation_type: str,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Connect existing nodes, refreshing derivatives of explicit corrections."""

        connection = recall_service.memory_connect(
            id_a,
            id_b,
            relation_type,
            weight=weight,
            metadata=metadata,
            guard=lambda: runtime_lock,
        )
        return {"connection": connection_to_dict(connection)}

    @mcp.tool(description=protocol_texts["memory_recall"])
    @mark_fields
    @_track_latency("memory_recall")
    def memory_recall(
        query: Annotated[str, Field(description=(
            "For a procedure, describe the recurring action in the user's words "
            "and your current role or stage. For a factual question, name the "
            "fact sought and include identifiers that distinguish the subject."
        ))],
        scope: str | None = None,
        depth: int | str | None = 1,
        max_results: int = 5,
        ambient_context: dict[str, Any] | None = None,
        used: _MarkIds = None,
        irrelevant: _MarkIds = None,
        view: Annotated[
            Literal["knowledge", "full"],
            Field(description=(
                "knowledge returns flat content, identity, validity, delivery and "
                "content_ref. full returns diagnostic node wrappers, context and "
                "ranking scores with delivery compaction, plus recall-map "
                "selection accounting; memory_lookup by id "
                "with context_key or view='full' restores original metadata. "
                "Both views include superseded and scope-visible direct correction "
                "ids in superseded_by, even when corrections are not in results."
            )),
        ] = "knowledge",
    ) -> dict[str, Any]:
        """Retrieve relevant memory nodes using scope, text, vector, and graph signals.

        Each result carries a ``delivery`` class: ``full``, ``snippet`` (long
        content truncated inline), ``session_duplicate`` (already delivered on
        this transport session), ``twin_duplicate`` (byte-identical to a
        higher-ranked result with the same scope and source identity), or
        ``below_threshold`` (found source whose evidence did not qualify for
        inline content; its empty body and content_ref permit exact lookup).
        The evidence gate applies at every rank. In drop form, qualified
        results take priority and spare slots hold below-threshold references;
        stub form preserves the ranked cut. Both stay within max_results.
        Session dedup requires a transport session id and recorded delivery.
        Similarity ranks candidates without declaring them duplicates.
        The top-ranked content-bearer has a bounded default budget;
        lower-ranked bearers get descending budgets. Oversized content is
        selected for the query, while short content and complete schema recipes stay
        complete.
        The default ``view="knowledge"`` returns flat knowledge records with
        identity, content, correction/supersedes provenance and decay validity.
        Each includes ``delivery`` and a ``content_ref`` for complete content
        via ``memory_lookup``. ``view="full"`` returns diagnostic node wrappers
        with ranking scores and compacted context/provenance/stats. Original
        metadata is available through exact-id lookup's ``context_key`` or
        ``view="full"``. Both recall views use the same retrieval and delivery
        selection and keep all envelope fields, including warnings and maps.
        Map selection accounting (``sel``) is diagnostic: it remains in the
        stored map and ``view="full"``; knowledge keeps every other map field.
        ``superseded`` reports an incoming correction relation independently
        of correction availability; ``superseded_by`` lists scope-visible ids
        for exact lookup, including decayed history. Neither asserts that a
        correction is itself current. Chains and cycles retain direct links.

        When the ranked candidate pool holds more than the delivered results,
        an additive top-level ``recall_map`` describes the *residual*: a
        handful of labelled clusters with counts, a medoid example and a
        phrasing to ask with — what else memory holds for this task, as a plan
        for the next recall. It never reorders or replaces ``results``, and it
        is absent whenever there is no residual or nothing worth saying about
        it (``LM_RECALL_MAP=0`` removes it outright). Map construction and
        recording are optional: failures are logged and leave the selected
        knowledge intact. A map is returned only after its attribution is stored.

        Optional ``used``/``irrelevant`` mark results of *earlier* recalls by
        this caller (docs/explicit-feedback.md); the response then
        carries a ``feedback_marks`` summary.
        """

        if view not in ("knowledge", "full"):
            raise ValueError("view must be 'knowledge' or 'full'")
        ambient_context = _with_transport_identity(ambient_context)
        feedback_context = {**(ambient_context or {}), **({"scope": scope} if scope else {})}
        raw_transport_id = (ambient_context or {}).get(_TRANSPORT_SESSION_KEY)
        # Mirror storage's stamping (str() of any non-None value) so the dedup
        # probe compares equal to the recall_events.transport_session_id column.
        transport_session_id = str(raw_transport_id) if raw_transport_id is not None else None
        session_dedup = bool(transport_session_id) and session_dedup_enabled_from_env()
        prepared_query = recall_service.prepare_query(query, max_results=max_results)
        with runtime_lock:
            auto_decay = _maybe_decay_sweep(store)
            stale_session_weights_due = _session_weight_prune_due_after_sweep(store, auto_decay)
            recall_telemetry_due = _recall_telemetry_prune_due_after_sweep(store, auto_decay)
        if stale_session_weights_due:
            scheduler.request_session_weight_prune()
        if _decayed_embedding_purge_due_after_sweep(auto_decay):
            scheduler.request_decayed_embedding_purge()
            scheduler.request_decayed_connection_purge()
        if recall_telemetry_due:
            scheduler.request_recall_telemetry_prune()
        if prepared_query.text:
            recall_service.refresh_pending_chunks(
                query=prepared_query, scope=scope, ambient_context=ambient_context, guard=lambda: runtime_lock,
            )
        prepared_query = recall_service.prepare_anchor_history(
            prepared_query, scope=scope, ambient_context=ambient_context, depth=depth, guard=lambda: runtime_lock,
            repair_pending=True,
        )
        if (
            background_anchor_refresh
            and prepared_query.encoder_id
            and recall_service.has_remaining_foreign_anchors(
                prepared_query.encoder_id, guard=lambda: runtime_lock,
            )
        ):
            scheduler.request_anchor_drain()

        def form_response(
            feedback_preparation: Mapping[tuple[str, str], Sequence[float]] | None,
            pending_marks: list[ExplicitMark] | None,
        ) -> tuple[dict[str, Any], list[RecallResult]]:
            delivery_history = DeliveryHistory()
            correction_refs: dict[str, list[str]] = {}
            hydrated_nodes: dict[str, Node] = {}
            twins: dict[str, str] | None = None

            def resolve_nodes(nodes: Sequence[Any]) -> list[Node]:
                # Selection and body delivery can each encounter the first collision.
                to_load = [
                    node for node in nodes
                    if isinstance(node, RecallCandidateNode) and node.id not in hydrated_nodes
                ]
                if to_load:
                    relevance = recall_service.last_query_relevance
                    assert relevance is not None
                    hydrated_nodes.update(recall_service._hydrate_nodes(to_load, relevance.plan))
                inputs = storage_module.trace_inputs(
                    store.connection, (node.id for node in nodes if node.level == "trace"),
                )
                return [storage_module.with_inputs(hydrated_nodes.get(n.id, n), inputs) for n in nodes]

            def resolved(results: list[RecallResult]) -> list[RecallResult]:
                return [
                    r._with_node(hydrated_nodes[r.node_id]) if r.node_id in hydrated_nodes else r
                    for r in results
                ]

            def project_knowledge(selected: list[RecallResult]) -> list[RecallResult]:
                candidates = {
                    r.node_id: r.node for r in selected
                    if isinstance(r.node, RecallCandidateNode) and r.node_id not in hydrated_nodes
                }
                validity = store.get_node_knowledge(candidates, for_recall=True)
                for key, node in candidates.items():
                    fields = validity[key]
                    hydrated_nodes[key] = Node(
                        **fields, level=node.level, content=node.content, scope=node.scope,
                        decayed=node.decayed, corrections=fields["provenance"]["corrections"],
                    )
                return resolved(selected)

            def select_delivery(
                limited: list[RecallResult], residual: list[RecallResult], limit: int, relevance: QueryRelevance,
            ) -> tuple[list[RecallResult], list[RecallResult]]:
                nonlocal delivery_history, correction_refs, twins
                pool = _delivery_pool(limited, residual, limit)
                # Withheld slots stay in the cut, so residual candidates alone
                # cannot use delivery evidence for replacement or shaping.
                if session_dedup and any(not result.withheld for result in limited):
                    try:
                        with store.stream_recall_delivery_history(transport_session_id) as history_results:
                            delivery_history = DeliveryHistory(
                                history_results, pool=pool, cut_size=len(limited),
                            )
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "could not read recall delivery history", exc_info=True,
                        )
                        delivery_history = DeliveryHistory()
                # Without replacements, delivery makes the first comparison.
                twins = None if pool is limited else {}
                selected, residual = _select_distinct_results(
                    limited, residual, limit, delivery_history, relevance=relevance,
                    resolve_nodes=resolve_nodes, pool=pool, twins=twins,
                )
                if hydrated_nodes:
                    if view == "full":
                        selected = resolved(selected)
                    residual = resolved(residual)
                correction_refs = correction_references(
                    store, {result.node_id: result.correction_ids for result in selected}, relevance.plan,
                )
                return selected, residual

            snippet_max_chars = snippet_max_chars_from_env()
            snippet_ladder = snippet_ladder_from_env()
            recall_map_enabled = _recall_map_enabled()
            map_prepare_error: BaseException | None = None
            bodies = None

            def resolve_passages(selected: list[RecallResult]) -> dict[str, SourcePassage]:
                nonlocal bodies, map_prepare_error
                bodies, passages = select_recall_bodies(
                    selected, query=query, delivery_history=delivery_history, session_dedup=session_dedup,
                    snippet_ladder=snippet_ladder, snippet_max_chars=snippet_max_chars,
                    read_passages=store.get_chunk_passages, resolve_nodes=resolve_nodes, twins=twins,
                )
                try:
                    selection.receipts = [
                        body.receipt(result.node.content, delivery_history.digest)
                        for result, body in zip(selected, bodies, strict=True)
                    ]
                except Exception:
                    logging.getLogger(__name__).warning(
                        "could not prepare recall delivery receipts", exc_info=True,
                    )
                if recall_map_enabled:
                    # Capture projected map metadata in the same read_snapshot as
                    # selection without hydrating full residual Nodes.
                    map_view = getattr(recall_service.last_residual, "for_recall_map", None)
                    if map_view is not None:
                        try:
                            map_view(in_selection=True)
                        except Exception as exc:
                            map_prepare_error = exc
                return passages

            selection = storage_module.RecallSelection()
            with recall_service.recall_response(
                prepared_query,
                repair_pending=False,
                scope=scope,
                ambient_context=ambient_context,
                depth=depth,
                max_results=max_results,
                repeatable_selection=True,
                select_results=select_delivery,
                hydrate_selector_prefix=False,
                project_results=project_knowledge if view == "knowledge" else None,
                resolve_passages=resolve_passages,
                selection=selection,
            ) as results:
                shaped = shape_recall_results(
                    results,
                    correction_refs=correction_refs,
                    view=view,
                    query=query,
                    delivery_history=delivery_history,
                    bodies=bodies,
                    snippet_max_chars=snippet_max_chars,
                    context_value_max_chars=context_value_max_chars_from_env(),
                    session_dedup=session_dedup,
                    snippet_ladder=snippet_ladder,
                    full_node_diet=full_node_diet_enabled_from_env(),
                    provenance_value_max_chars=provenance_value_max_chars_from_env(),
                    stats_compaction=stats_compaction_enabled_from_env(),
                    sparse_entries=sparse_entries_enabled_from_env(),
                )
                response: dict[str, Any] = {
                    "query": query,
                    "scope": scope,
                    "recall_event_id": recall_service.last_recall_event_id,
                    "count": len(shaped),
                    "results": shaped,
                    "auto_decay": auto_decay,
                }
            if pending_marks is not None:
                marks = apply_explicit_marks(
                    store,
                    used,
                    irrelevant,
                    via_tool="memory_recall",
                    source_id=recall_service.last_recall_event_id or "",
                    transport_session_id=transport_session_id,
                    agent=_ambient_text(ambient_context, "agent"),
                    resolved=pending_marks,
                    preparation=feedback_preparation,
                )
                response["feedback_marks"] = marks.summary()
            # The required response is complete. Publish the optional map only
            # after its payload and attribution have been recorded together.
            residual = recall_service.last_residual
            if residual and recall_map_enabled:
                try:
                    if map_prepare_error is not None:
                        raise map_prepare_error
                    built = recall_map_builder.build(
                        residual,
                        relevance=recall_service.last_query_relevance,
                        scope=resolve_scope(
                            scope=scope, ambient_context=ambient_context, store=store,
                        ).requested_scope,
                        task=(ambient_context or {}).get("task"),
                        task_pattern=(ambient_context or {}).get("task_pattern"),
                        transport_session_id=transport_session_id,
                    )
                    if built is not None and recall_service.last_recall_event_id is not None:
                        payload = built.to_dict()
                        store.attach_recall_map(
                            recall_service.last_recall_event_id,
                            payload,
                        )
                        response["recall_map"] = (
                            payload if view == "full"
                            else {key: value for key, value in payload.items() if key != "sel"}
                        )
                except Exception:
                    logging.getLogger(__name__).warning(
                        "could not deliver optional recall map for event %s",
                        recall_service.last_recall_event_id,
                        exc_info=True,
                    )
            return response, [
                result for result, entry in zip(results, shaped, strict=True)
                if entry["delivery"] == DELIVERY_SNIPPET
            ]

        session_weight_written = False
        with prepared_read_feedback(
            store, guard=lambda: runtime_lock, used=used, irrelevant=irrelevant,
            transport_session_id=transport_session_id, context=feedback_context,
        ) as (feedback_preparation, pending_marks):
            before_session_writes = store.session_weight_write_count
            try:
                response, snippets = form_response(feedback_preparation, pending_marks)
            finally:
                # The shared service still belongs to this call until the guard exits.
                recall_service.last_query_relevance = None
                recall_service.last_residual = []
                session_weight_written = store.session_weight_write_count > before_session_writes
        _schedule_session_weight_prune_if_needed(
            store,
            scheduler,
            stale_due=False,
            session_weight_written=session_weight_written,
        )
        try:
            recall_service.refresh_legacy_passages(snippets, guard=lambda: runtime_lock)
        except Exception:
            logging.getLogger(__name__).warning(
                "could not maintain recall passages", exc_info=True,
            )
        return response

    # memory_attest is NOT registered by default (expose_attest=False). Field
    # data (2026-08-20, both hosts): agents folded it into their closure
    # ritual, attesting their own same-session recalls — the case
    # memory_remember already closes implicitly — with prose evidence that
    # fails containment (credited 0/21 and 1/6). Every session paid ~250
    # context tokens for a tool that never earned credit. The machinery
    # stays: attestation.py, the recall_attestations table, and this guarded
    # registration serve the post-session extraction runner — enable via
    # LM_EXPOSE_ATTEST=1 (or expose_attest=True) when that stage goes live
    # (contract: docs/post-session-attestation.md).
    if expose_attest:
        from living_memory.attestation import attest_recall_usage

        @mcp.tool
        @_track_latency("memory_attest")
        def memory_attest(
            recall_event_id: str,
            evidence: list[str],
            context: dict[str, Any] | None = None,
            trace_id: str | None = None,
        ) -> dict[str, Any]:
            """Offline attestation of a FINISHED session's recall — extraction
            tooling, not an agent action. Recalls of the current session are
            closed by your memory_remember automatically; do NOT attest them.
            Full contract: docs/post-session-attestation.md."""

            context = _with_transport_identity(context)
            return attest_recall_usage(
                store,
                recall_event_id,
                evidence,
                context=context,
                trace_id=trace_id,
                guard=lambda: runtime_lock,
            )


    @mcp.tool(description=protocol_texts["memory_lookup"])
    @_track_latency("memory_lookup")
    def memory_lookup(
        scope: str | None = None,
        task_pattern: str | None = None,
        procedure_id: str | None = None,
        lesson_kind: str | None = None,
        level: str | None = "trace",
        node_id: str | None = None,
        node_ids: list[str] | None = None,
        view: str = "knowledge",
        context_key: str | None = None,
        map_event_id: str | None = None,
        digest_version: str | None = None,
        passage: str | None = None,
        passage_start: int | None = None,
    ) -> dict[str, Any]:
        """Match context fields exactly or read knowledge by id.

        node_id/node_ids return full content and validity, including decayed
        history. level is ignored. Unknown ids appear in missing. scope verifies
        (see scope_mismatches) without filtering. Add context_key for one field
        or view="full" for diagnostics. superseded reports replacement even
        without readable links. superseded_by lists in-scope direct corrections.
        For a map medoid pass its recall_event_id as map_event_id and use the
        returned feedback_ref for later used/irrelevant marks.

        To inspect a digest claim, pass only node_id, provenance.digest_version
        as digest_version, and an exact passage. Repeat the read scope to filter
        both ends. For repeats add passage_start (zero-based character offset
        in full content). Returns one direct source with source_start and
        validity, or no result if unverified. Judge which node to teach.
        """

        normalized_scope = normalize_scope(scope) if scope is not None else None
        filters = {
            key: value
            for key, value in {
                "task_pattern": task_pattern,
                "procedure_id": procedure_id,
                "lesson_kind": lesson_kind,
            }.items()
            if value is not None
        }
        requested_ids = list(dict.fromkeys(
            candidate for candidate in (node_id, *(node_ids or ())) if candidate
        ))

        if passage is not None or digest_version is not None or passage_start is not None:
            if (not node_id or node_ids is not None or filters or not digest_version
                    or not passage or not passage.strip() or view != "knowledge"
                    or context_key is not None or map_event_id is not None):
                return {"error": "use node_id, digest_version and a literal passage",
                        "count": 0, "results": []}
            with runtime_lock, store.read_snapshot():
                plan = resolve_scope(scope=normalized_scope, store=store)
                match = passage_source(store, plan, node_id, digest_version, passage, passage_start)
                if match is None:
                    return {"count": 0, "results": []}
                source, offset = match
                # Stored correction bodies can come from outside the read scope.
                key = source["id"]
                entry = knowledge_node(source, history=False) | read_validity(store, [key], plan)[key]
                return {"count": 1, "results": [entry], "source_start": offset}

        identity = _with_transport_identity(None) or {}
        transport_session_id = identity.get(_TRANSPORT_SESSION_KEY)
        occurred_at = storage_module._utc_now()
        valid_fetch = (requested_ids and not filters and view in ("knowledge", "full")
                       and (context_key is None or (context_key and view == "knowledge")))
        with prepared_read_feedback(
            store, guard=lambda: runtime_lock,
            lookup_ids=requested_ids if valid_fetch else None,
            transport_session_id=transport_session_id, occurred_at=occurred_at,
        ) as (feedback_preparation, _):
            if requested_ids:
                if filters:
                    return {
                        "error": "node_id/node_ids cannot be combined with context filters",
                        "scope": normalized_scope,
                        "filters": dict(filters),
                        "count": 0,
                        "results": [],
                    }
                if view not in ("knowledge", "full") or (
                    context_key is not None and (not context_key or view == "full")
                ):
                    return {
                        "error": (
                            "use view='knowledge' or view='full'; context_key "
                            "requires view='knowledge' and a nonempty key"
                        ),
                        "scope": normalized_scope,
                        "filters": {},
                        "count": 0,
                        "results": [],
                    }
                plan = resolve_scope(scope=normalized_scope, store=store)
                # A separate client can commit a teach while this runtime holds its lock.
                # Pin the rows, incident edges and correction scopes to one SQLite snapshot.
                with store.transaction():
                    found = (
                        store.get_nodes(requested_ids, include_embedding=False) if view == "full"
                        else store.get_node_knowledge(requested_ids, context_key=context_key)
                    )
                    validity = read_validity(store, found, plan)
                results = []
                for requested in requested_ids:
                    if requested not in found:
                        continue
                    node = found[requested]
                    if isinstance(node, Node):
                        entry = node_to_dict(node)
                    else:
                        entry = knowledge_node(node)
                        if context_key is not None:
                            entry["context"] = node["context"]
                    results.append(entry | validity[requested])
                response: dict[str, Any] = {
                    "scope": normalized_scope,
                    "filters": {},
                    "count": len(results),
                    "results": results,
                    "missing": [
                        requested for requested in requested_ids if requested not in found
                    ],
                }
                if normalized_scope is not None:
                    response["scope_mismatches"] = [
                        {"id": entry["id"], "scope": entry["scope"]}
                        for entry in results
                        if entry["scope"] != normalized_scope
                    ]
                # Audit the request, including misses. Credit uses only this
                # read's results and the same storage timestamp as the audit.
                # Recording can fail after a write, so return the read without
                # retrying or spending credit on an uncertain lookup event.
                try:
                    lookup_event_id = store.record_lookup_event(
                        requested_ids,
                        transport_session_id=transport_session_id,
                        occurred_at=occurred_at,
                    )
                except Exception as error:
                    logging.getLogger(__name__).warning(
                        "lookup usage recording failed (%s; %d requested id(s)); credit skipped",
                        type(error).__name__[:80],
                        len(requested_ids),
                    )
                    return response
                if map_event_id and lookup_event_id and results:
                    try:
                        refs = map_feedback_refs(store, map_event_id, lookup_event_id, results,
                                                 transport_session_id, occurred_at)
                    except Exception as error:
                        logging.getLogger(__name__).warning(
                            "could not record map read (%s)", type(error).__name__[:80],
                        )
                    else:
                        for entry in results:
                            if entry["id"] in refs:
                                entry["feedback_ref"] = refs[entry["id"]]
                if lookup_event_id is not None and feedback_preparation is not None:
                    apply_lookup_credit(
                        store,
                        lookup_event_id,
                        [entry["id"] for entry in results],
                        transport_session_id,
                        occurred_at,
                        returned={entry["id"]: entry for entry in results},
                        preparation=feedback_preparation,
                    )
                return response

            if view != "knowledge" or context_key is not None:
                return {
                    "error": "view and context_key require node_id or node_ids",
                    "scope": normalized_scope,
                    "filters": dict(filters),
                    "count": 0,
                    "results": [],
                }
            if not filters:
                return {
                    "error": "at least one exact context filter is required",
                    "scope": normalized_scope,
                    "filters": {},
                    "count": 0,
                    "results": [],
                }
            if normalized_scope is None:
                return {
                    "error": "scope is required with context filters",
                    "scope": None,
                    "filters": dict(filters),
                    "count": 0,
                    "results": [],
                }
            plan = ScopePlan(normalized_scope, (normalized_scope,))
            with store.transaction():
                nodes = store.list_nodes_by_context(
                    scope=normalized_scope,
                    context_filters=filters,
                    include_embedding=False,
                    level=level,  # type: ignore[arg-type]
                )
                validity = read_validity(store, (node.id for node in nodes), plan)
            return {
                "scope": normalized_scope,
                "filters": dict(filters),
                "count": len(nodes),
                "results": [node_to_dict(node) | validity[node.id] for node in nodes],
            }

    @mcp.tool(description=_CONSOLIDATE_DESCRIPTION)
    @_track_latency("memory_consolidate")
    def memory_consolidate(scope: str | None = None, force: bool = False) -> dict[str, Any]:
        """Run one consolidation and decay maintenance pass."""

        with runtime_lock:
            auto_decay = _maybe_decay_sweep(store)
            stale_session_weights_due = _session_weight_prune_due_after_sweep(
                store, auto_decay, check_always=True,
            )
            recall_telemetry_due = _recall_telemetry_prune_due_after_sweep(
                store, auto_decay, check_always=True,
            )
        if stale_session_weights_due:
            scheduler.request_session_weight_prune()
        if _decayed_embedding_purge_due_after_sweep(auto_decay):
            scheduler.request_decayed_embedding_purge()
            scheduler.request_decayed_connection_purge()
        if recall_telemetry_due:
            scheduler.request_recall_telemetry_prune()
        result = consolidation_service.memory_consolidate(
            scope=scope, force=force, guard=lambda: _consolidation_step(runtime_lock),
        )
        payload = _consolidation_result_to_dict(result)
        payload["auto_decay"] = auto_decay
        return payload

    @mcp.tool
    @_track_latency("memory_forget")
    def memory_forget(id: str, reason: str | None = None) -> dict[str, Any]:
        """Forget a source and refresh its derivatives, preserving stored history."""

        preparation = prepare_forget(store, id, guard=lambda: runtime_lock)
        while True:
            try:
                with runtime_lock, store.transaction():
                    node = consolidation_service.memory_forget(id, reason, preparation=preparation)
                scheduler.request_decayed_connection_purge()
                return {"node": node_to_dict(node)}
            except _DerivedOutputRequired as needed:
                needed.prepare(store, preparation)

    @mcp.tool
    @_track_latency("memory_status")
    def memory_status(scope: str | None = None) -> dict[str, Any]:
        """Describe current memory counts, coverage, confidence, and retrieval policy."""

        with runtime_lock:
            return status_view(store, scope=scope)

    @mcp.tool
    @_track_latency("memory_health")
    def memory_health(
        scope: str | None = None,
        window_hours: int = 168,
        top_stale: int = 5,
    ) -> dict[str, Any]:
        """Report activity ratios, dedup density, staleness, and retrieval policy."""

        with runtime_lock:
            return health_view(
                store,
                scope=scope,
                window_hours=window_hours,
                top_stale=top_stale,
            )


def _register_resources(mcp: Any, store: MemoryStore, runtime_lock: Any) -> None:
    @mcp.resource("memory://global/concepts")
    def resource_global_concepts() -> dict[str, Any]:
        with runtime_lock:
            return global_concepts(store)

    @mcp.resource("memory://project/{name}/concepts")
    def resource_project_concepts(name: str) -> dict[str, Any]:
        with runtime_lock:
            return project_concepts(store, name)

    @mcp.resource("memory://stats")
    def resource_stats() -> dict[str, Any]:
        with runtime_lock:
            return memory_stats(store)

    @mcp.resource("memory://recent")
    def resource_recent() -> dict[str, Any]:
        with runtime_lock:
            return recent_interactions(store)

    @mcp.resource("memory://latency")
    def resource_latency() -> dict[str, Any]:
        metrics = {}
        for tool_name, data in _TOOL_METRICS.items():
            count = data["count"]
            if count == 0:
                continue
            latencies = sorted(data["latencies"])
            n = len(latencies)
            metrics[tool_name] = {
                "count": count,
                "p50_ms": latencies[int(n * 0.50)],
                "p95_ms": latencies[int(n * 0.95)],
                "p99_ms": latencies[int(n * 0.99)],
            }
        return {"uri": "memory://latency", "metrics": metrics}


def _register_prompts(
    mcp: Any, store: MemoryStore, runtime_lock: Any, recall_service: MemoryRecallService,
) -> None:

    @mcp.prompt(name="memory://prompt/retrieval_context")
    def retrieval_context(
        task: str = "",
        scope: str | None = None,
        max_concepts: int = DEFAULT_CONTEXT_CONCEPTS,
        min_confidence: float = 0.0,
        retrieval_policy: str = "balanced",
        agent: str | None = None,
        ambient_context: dict[str, Any] | None = None,
        max_schemas: int = DEFAULT_CONTEXT_SCHEMAS,
    ) -> str:
        """Return a formatted active memory context block."""

        result = retrieval_context_prompt(
            store,
            task=task,
            scope=scope,
            max_concepts=max_concepts,
            max_schemas=max_schemas,
            min_confidence=min_confidence,
            retrieval_policy=retrieval_policy,
            agent=agent,
            ambient_context=ambient_context,
            refresh_anchor_backlog=False,
            recall_service=recall_service,
            guard=lambda: runtime_lock,
        )
        if (
            task.strip()
            and _background_anchor_refresh_enabled()
            and recall_service.has_remaining_foreign_anchors(guard=lambda: runtime_lock)
        ):
            scheduler = getattr(mcp, "auto_consolidation", None)
            if scheduler is not None:
                scheduler.request_anchor_drain()
        return result


_ADAPTIVE_MIN_WRITES = 5


def _adaptive_trigger_step(write_count: int) -> int | None:
    """Trigger step for adaptive auto-consolidate policy.

    Counts admitted traces, including replacements and decayed traces:
    every 5 writes up to 50, every 25 up to 500, then the fixed cadence.
    """

    if write_count < _ADAPTIVE_MIN_WRITES:
        return None
    if write_count < 50:
        return 5
    if write_count < 500:
        return 25
    return DEFAULT_MIN_CLUSTER_SIZE


def _auto_consolidate_policy() -> str:
    return os.environ.get("LM_AUTO_CONSOLIDATE_POLICY", "fixed").strip().lower()


def _background_anchor_refresh_enabled() -> bool:
    """Read ``LM_BACKGROUND_ANCHOR_REFRESH``: default on, ``"0"`` disables server drain."""

    return os.environ.get("LM_BACKGROUND_ANCHOR_REFRESH", "").strip() != "0"


def _recall_map_enabled() -> bool:
    """Read ``LM_RECALL_MAP``: default on, ``"0"`` removes the key.

    The rollback valve for the additive ``recall_map``, in the shape of the
    ``LM_DELIVERY_*`` valves: on unless explicitly switched off, and switching
    it off restores a byte-identical pre-map response rather than an empty map.
    """

    return os.environ.get("LM_RECALL_MAP", "").strip() != "0"


def _delivery_pool(limited: list[Any], residual: list[Any], limit: int) -> list[Any]:
    """Candidates for the initial cut and its bounded replacements."""
    if len(limited) < limit or not residual:
        return limited
    return limited + residual[:limit]


def _select_distinct_results(
    limited: list[Any],
    residual: list[Any],
    max_results: int,
    delivery_history: DeliveryHistory,
    *,
    relevance: QueryRelevance | None = None,
    resolve_nodes: Callable[[Sequence[Any]], Sequence[Node]] | None = None,
    pool: list[Any] | None = None,
    twins: dict[str, str] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Spend a bounded cut on distinct knowledge when a repeat hides a fact.

    Keep the ordinary cut unless a classified repeat can actually be replaced
    by a later independent result. Session repeats remain selectable: a caller
    may intentionally ask again for the prior fact. Only exact content with
    matching scope and source identity can release a slot. Replacement content
    must pass the same query gate; withheld references keep their original slots
    and cannot act as duplicate bearers. The residual window stays bounded
    before qualification, and is evaluated only while a replacement is needed.
    """

    if pool is None:
        pool = _delivery_pool(limited, residual, max_results)
    if pool is limited:
        return limited, residual
    selected: list[Any] = []
    bearers = duplicate_bearers(
        (result.node for result in pool if not result.withheld),
        resolve=resolve_nodes,
    )
    selected_groups: dict[str, str] = {}
    recipe_bearers: set[str] = set()
    for index, result in enumerate(pool):
        node = result.node
        bearer = None if result.withheld else next(bearers)
        if index >= len(limited) and (
            result.withheld or (relevance is not None and relevance.threshold is not None
                                and not relevance.passes(result))
        ):
            continue
        # A group can start with a rejected candidate. Its first selected
        # member bears every later twin, including any ranked filler.
        first = selected_groups.get(bearer) if bearer is not None else None
        if first is not None:
            if twins is not None:
                twins[node.id] = first
            if not delivery_history.has_content(node):
                if index < len(limited) and result.current_schema:
                    recipe_bearers.add(first)
                continue
        elif not result.withheld:
            selected_groups[bearer or node.id] = node.id
        selected.append(result)
        if len(selected) == max_results:
            break
    selected_ids = {result.node.id for result in selected}
    if len(selected) < max_results:
        # Keep available replacements and fill spare slots in original rank order.
        fillers = [result for result in limited if result.node.id not in selected_ids]
        selected_ids.update(result.node.id for result in fillers[:max_results - len(selected)])
        selected = [result for result in pool if result.node.id in selected_ids]
    if twins:
        for node_id in twins.keys() - selected_ids:
            del twins[node_id]
    if selected_ids == {result.node.id for result in limited}:
        return limited, residual
    if recipe_bearers:
        selected = [replace(result, has_recipe_twin=True) if result.node_id in recipe_bearers else result
                    for result in selected]
    return selected, [result for result in limited + residual if result.node.id not in selected_ids]


def _context_transport(context: dict[str, Any] | None) -> str | None:
    """The transport id a write is stamped with, as storage stamps it."""

    value = (context or {}).get(_TRANSPORT_SESSION_KEY)
    return str(value) if value is not None and str(value) else None


def _ambient_text(ambient_context: dict[str, Any] | None, key: str) -> str | None:
    """One ambient field as a non-empty string, or None.

    ``str()`` of whatever was passed, the same coercion storage stamps its
    ``task`` column with, so the map's cache key is built from the value the
    recall event records — plus: blank is absent. A whitespace-only ``task``
    would otherwise key a cache entry that no later recall can hit and that
    every task-less recall would collide on.
    """

    if not ambient_context:
        return None
    value = ambient_context.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


_DECAY_SWEEP_KV_KEY = "last_decay_sweep_at"
_DECAY_SWEEP_DEFAULT_INTERVAL_SEC = 3600


def _decay_sweep_interval_seconds() -> int:
    """Read LM_DECAY_SWEEP_INTERVAL_SEC. 0 disables time-based sweep."""

    raw = os.environ.get("LM_DECAY_SWEEP_INTERVAL_SEC")
    if raw is None or not raw.strip():
        return _DECAY_SWEEP_DEFAULT_INTERVAL_SEC
    try:
        value = int(raw.strip())
    except ValueError:
        return _DECAY_SWEEP_DEFAULT_INTERVAL_SEC
    return max(0, value)


def _decay_sweep_if_due(
    store: MemoryStore,
    *,
    force: bool = False,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Run a scope-agnostic decay sweep when the time gate has elapsed.

    Returns a summary dict after the sweep and completion marker were saved,
    or None when it was skipped
    (interval disabled, or last sweep too recent). Raises on storage or
    decay errors; changes may already be durable when an error is raised.
    """

    interval = _decay_sweep_interval_seconds()
    if not force and interval <= 0:
        return None

    current = now or datetime.now(timezone.utc)

    if not force:
        last_raw = store.get_kv(_DECAY_SWEEP_KV_KEY)
        if last_raw:
            last = parse_timestamp(last_raw)
            if last is not None and (current - last).total_seconds() < interval:
                return None

    started = _time.perf_counter()
    expired, superseded = apply_decay_counts(store, now=current)
    duration_ms = int((_time.perf_counter() - started) * 1000)

    timestamp_iso = current.astimezone(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")
    store.set_kv(_DECAY_SWEEP_KV_KEY, timestamp_iso)

    return {
        "swept": True,
        "decayed_count": expired + superseded,
        "expired_count": expired,
        "superseded_count": superseded,
        "duration_ms": duration_ms,
        "last_decay_sweep_at": timestamp_iso,
    }


def _maybe_decay_sweep(store: MemoryStore) -> dict[str, Any] | None:
    """Report skipped, completed or failed optional maintenance without raising.

    Failure leaves sweep completeness unknown: decay may have committed before
    the completion marker failed. Only a skipped sweep returns None.
    """

    try:
        return _decay_sweep_if_due(store)
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "optional decay sweep failed; completion unknown", exc_info=True,
        )
        return {"swept": None, "error": str(exc)}


_AUTO_CONSOLIDATION_STEP_HANDOFF_SECONDS = 0.005


def _auto_consolidation_due(
    store: MemoryStore, scope: str, last_trace_id: str, admitted_traces: int = 1,
) -> int | None:
    """Active population when the committed writes crossed an interval.

    Trace rows retain admitted knowledge, including replacements and soft
    deletions. SQLite serializes inserts and assigns increasing rowids.
    Count through this transaction's last inserted trace, so later commits
    cannot shift its interval. The covering-index count includes alternatives
    in the same write.
    """

    row = store.connection.execute(
        """
        -- Single-scope statistics can favor reading full rows up to the boundary.
        SELECT COUNT(*) AS count FROM nodes INDEXED BY idx_nodes_trace_scope
        WHERE level = 'trace' AND scope = ?
          AND rowid <= (SELECT rowid FROM nodes WHERE id = ?)
        """,
        (scope, last_trace_id),
    ).fetchone()
    write_count = int(row["count"])
    step = (
        _adaptive_trigger_step(write_count)
        if _auto_consolidate_policy() == "adaptive"
        else DEFAULT_MIN_CLUSTER_SIZE
    )
    if step is None or write_count < step:
        return None
    if write_count // step == max(0, write_count - admitted_traces) // step:
        return None

    # Population supplies material, not cadence. Consolidation owns the
    # merge floors and sizes them from the active traces it actually loads.
    row = store.connection.execute(
        """
        SELECT COUNT(*) AS count
        FROM nodes
        WHERE level = 'trace' AND scope = ? AND decayed = 0
        """,
        (scope,),
    ).fetchone()
    return int(row["count"]) or None


def _record_auto_consolidation_if_due(
    store: MemoryStore, scheduler: AutoConsolidationScheduler | None, scope: str,
    last_trace_id: str, admitted_traces: int = 1,
) -> tuple[int, str | None] | None:
    """Record only crossed intervals, using the trace identity as the pending mark."""
    # Required write work must finish before the optional active-count read.
    store.finalize_trace_copies()
    if scheduler is None:
        return None
    try:
        trace_count = _auto_consolidation_due(store, scope, last_trace_id, admitted_traces)
        if trace_count is None:
            return None
    except Exception:
        logging.getLogger(__name__).warning("could not check consolidation cadence", exc_info=True)
        return None
    try:
        scheduler.record_request(scope, last_trace_id)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not record consolidation request for %s", scope, exc_info=True,
        )
        return trace_count, None
    return trace_count, last_trace_id


def _schedule_auto_consolidation(
    scheduler: AutoConsolidationScheduler | None, scope: str, due: tuple[int, str | None] | None,
) -> dict[str, Any] | None:
    """Admit a committed request or retry outstanding work after a knowledge write."""
    if scheduler is None:
        return None
    try:
        if due is None:
            scheduler.retry_pending()
            return None
        trace_count, mark = due
        if mark is None:
            scheduler.defer_request(scope)
            return None
        return scheduler.request(scope, trace_count=trace_count, committed_mark=mark)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not schedule post-commit auto-consolidation for %s", scope, exc_info=True
        )
        return None


@contextmanager
def _consolidation_step(runtime_lock: Any) -> Iterator[None]:
    with runtime_lock:
        yield
    # Give waiting foreground calls a chance before the next guarded step.
    _time.sleep(_AUTO_CONSOLIDATION_STEP_HANDOFF_SECONDS)


_BACKGROUND_ANCHOR_BATCH_LIMIT = 16
_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS = 0.01
_BACKGROUND_SESSION_WEIGHT_PRUNE_BATCH_LIMIT = DEFAULT_SESSION_RETRIEVAL_WEIGHT_PRUNE_BATCH
_BACKGROUND_SESSION_WEIGHT_PRUNE_HANDOFF_SECONDS = 0.01
_BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS = 900.0
_BACKGROUND_DECAYED_EMBEDDING_PURGE_BATCH_LIMIT = DEFAULT_DECAYED_EMBEDDING_PURGE_BATCH
_BACKGROUND_DECAYED_EMBEDDING_PURGE_HANDOFF_SECONDS = 0.01
_BACKGROUND_DECAYED_CONNECTION_PURGE_BATCH_LIMIT = DEFAULT_DECAYED_CONNECTION_PURGE_BATCH
_BACKGROUND_DECAYED_CONNECTION_PURGE_HANDOFF_SECONDS = 0.01
_BACKGROUND_CONSOLIDATION_EMBEDDING_COMPACT_BATCH_LIMIT = (
    DEFAULT_CONSOLIDATION_EMBEDDING_COMPACT_BATCH
)
_BACKGROUND_CONSOLIDATION_EMBEDDING_COMPACT_HANDOFF_SECONDS = 0.05
_BACKGROUND_RECALL_TELEMETRY_PRUNE_BATCH_LIMIT = DEFAULT_RECALL_TELEMETRY_PRUNE_BATCH
_BACKGROUND_RECALL_TELEMETRY_PRUNE_HANDOFF_SECONDS = 0.01
_BACKGROUND_RECALL_TELEMETRY_PRUNE_MIN_IDLE_SECONDS = 900.0
_BACKGROUND_INCREMENTAL_VACUUM_PAGES = DEFAULT_INCREMENTAL_VACUUM_PAGES
_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES = DEFAULT_INCREMENTAL_VACUUM_PAGES
_BACKGROUND_INCREMENTAL_VACUUM_HANDOFF_SECONDS = 0.05


def _has_decayed_embeddings(store: MemoryStore) -> bool:
    """Fast covering-index probe for derived embeddings left on decayed nodes."""

    if store._chunk_table_present():
        row = store.connection.execute(
            f"""
            SELECT 1
            FROM {storage_module.CHUNK_EMBEDDING_TABLE} c
            JOIN nodes n ON n.id = c.node_id
            WHERE n.decayed = 1
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            return True
    if store._consolidation_embedding_table_present():
        row = store.connection.execute(
            f"""
            SELECT 1
            FROM {storage_module.CONSOLIDATION_EMBEDDING_TABLE} e
            JOIN nodes n ON n.id = e.node_id
            WHERE n.decayed = 1
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            return True
    return False


def _decayed_embedding_purge_due_after_sweep(
    auto_decay: Mapping[str, Any] | None,
) -> bool:
    return (
        auto_decay is not None
        and auto_decay.get("swept") is True
        and int(auto_decay.get("decayed_count") or 0) > 0
    )


def _schedule_initial_decayed_embedding_purge(
    store: MemoryStore,
    runtime_lock: Any,
    scheduler: AutoConsolidationScheduler,
) -> None:
    try:
        with runtime_lock:
            has_decayed = _has_decayed_embeddings(store)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not inspect initial decayed embeddings", exc_info=True,
        )
        return
    if has_decayed:
        scheduler.request_decayed_embedding_purge()


def _schedule_initial_decayed_connection_purge(
    store: MemoryStore,
    runtime_lock: Any,
    scheduler: AutoConsolidationScheduler,
) -> None:
    try:
        with runtime_lock:
            has_dead = store.has_decayed_connections()
    except Exception:
        logging.getLogger(__name__).warning(
            "could not inspect initial decayed connections", exc_info=True,
        )
        return
    if has_dead:
        scheduler.request_decayed_connection_purge()


def _recall_telemetry_retention_days(store: MemoryStore) -> float:
    """Read ``LM_RECALL_TELEMETRY_RETENTION_DAYS`` (default from config; <= 0 disables)."""

    raw = os.environ.get("LM_RECALL_TELEMETRY_RETENTION_DAYS")
    if raw is not None and raw.strip():
        try:
            value = float(raw.strip())
        except ValueError:
            value = store.config.recall_telemetry_retention_days
        else:
            if not math.isfinite(value):
                value = store.config.recall_telemetry_retention_days
        return value
    return float(store.config.recall_telemetry_retention_days)


def _recall_telemetry_prune_due_after_sweep(
    store: MemoryStore,
    auto_decay: Mapping[str, Any] | None,
    *,
    check_always: bool = False,
) -> bool:
    if not check_always and not (auto_decay is not None and auto_decay.get("swept") is True):
        return False
    ttl_days = _recall_telemetry_retention_days(store)
    if ttl_days <= 0.0:
        return False
    try:
        delay = store.next_recall_telemetry_prune_delay(max_age_days=ttl_days)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not check recall telemetry retention", exc_info=True,
        )
        return False
    return delay is not None and delay <= 0.0


def _schedule_initial_recall_telemetry_prune(
    store: MemoryStore,
    runtime_lock: Any,
    scheduler: AutoConsolidationScheduler,
) -> None:
    ttl_days = _recall_telemetry_retention_days(store)
    if ttl_days <= 0.0:
        return
    try:
        with runtime_lock:
            delay = store.next_recall_telemetry_prune_delay(max_age_days=ttl_days)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not inspect initial recall telemetry retention", exc_info=True,
        )
        return
    if delay is None:
        return
    if delay <= 0.0:
        scheduler.request_recall_telemetry_prune()
    else:
        scheduler.schedule_recall_telemetry_prune(
            delay_seconds=max(_BACKGROUND_RECALL_TELEMETRY_PRUNE_MIN_IDLE_SECONDS, delay),
        )


def _schedule_initial_consolidation_embedding_compaction(
    store: MemoryStore,
    runtime_lock: Any,
    scheduler: AutoConsolidationScheduler,
) -> None:
    try:
        with runtime_lock:
            has_work = store.has_compactable_consolidation_embeddings()
    except Exception:
        logging.getLogger(__name__).warning(
            "could not inspect initial consolidation embeddings", exc_info=True,
        )
        return
    if has_work:
        scheduler.request_consolidation_embedding_compaction()


def _schedule_initial_incremental_vacuum(
    store: MemoryStore,
    runtime_lock: Any,
    scheduler: AutoConsolidationScheduler,
) -> None:
    try:
        with runtime_lock:
            reclaimable = store.has_reclaimable_freelist_pages(
                min_pages=_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES,
            )
    except Exception:
        logging.getLogger(__name__).warning(
            "could not inspect initial freelist pages", exc_info=True,
        )
        return
    if reclaimable:
        scheduler.request_incremental_vacuum()


def _session_retrieval_weight_ttl_days(store: MemoryStore) -> float:
    """Read ``LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS`` (default from config; <= 0 disables)."""

    raw = os.environ.get("LM_SESSION_RETRIEVAL_WEIGHT_TTL_DAYS")
    if raw is not None and raw.strip():
        try:
            value = float(raw.strip())
        except ValueError:
            value = store.config.session_retrieval_weight_ttl_days
        else:
            if not math.isfinite(value):
                value = store.config.session_retrieval_weight_ttl_days
        return value
    return float(store.config.session_retrieval_weight_ttl_days)


def _session_weight_prune_due_after_sweep(
    store: MemoryStore,
    auto_decay: Mapping[str, Any] | None,
    *,
    check_always: bool = False,
) -> bool:
    if not check_always and not (auto_decay is not None and auto_decay.get("swept") is True):
        return False
    ttl_days = _session_retrieval_weight_ttl_days(store)
    if ttl_days <= 0.0:
        return False
    try:
        return store.has_expired_session_retrieval_weights(max_age_days=ttl_days)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not check stale session retrieval weights", exc_info=True,
        )
        return False


def _schedule_initial_session_weight_prune(
    store: MemoryStore,
    runtime_lock: Any,
    scheduler: AutoConsolidationScheduler,
) -> None:
    ttl_days = _session_retrieval_weight_ttl_days(store)
    if ttl_days <= 0.0:
        return
    try:
        with runtime_lock:
            delay = store.next_session_retrieval_weight_prune_delay(max_age_days=ttl_days)
    except Exception:
        logging.getLogger(__name__).warning(
            "could not inspect initial session retrieval-weight retention", exc_info=True,
        )
        return
    if delay is None:
        return
    if delay <= 0.0:
        scheduler.request_session_weight_prune()
    else:
        scheduler.schedule_session_weight_prune(
            delay_seconds=max(_BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS, delay),
        )


def _schedule_session_weight_prune_if_needed(
    store: MemoryStore,
    scheduler: AutoConsolidationScheduler,
    *,
    stale_due: bool,
    session_weight_written: bool,
) -> None:
    if stale_due:
        scheduler.request_session_weight_prune()
        return
    if not session_weight_written:
        return
    ttl_days = _session_retrieval_weight_ttl_days(store)
    if ttl_days <= 0.0:
        return
    scheduler.schedule_session_weight_prune(
        delay_seconds=max(_BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS, ttl_days * 86400.0),
    )


def _build_auto_consolidation(
    store: MemoryStore,
    runtime_lock: Any,
    consolidation_service: ConsolidationService,
    *,
    recall_service: MemoryRecallService | None = None,
) -> AutoConsolidationScheduler:
    """One background worker per server, stepping under ``runtime_lock``.

    The pass takes the lock one short step at a time (see ``guard`` on
    ``memory_consolidate``), so recall, lookup and other clients' writes are
    served between its steps instead of after it. The same worker also runs
    cooperative maintenance drains (query-anchor embeddings, stale
    ``session:*`` retrieval weights, and decayed-node derived embeddings) in
    bounded batches with zero idle I/O once exhausted.
    """

    def run_pass(scope: str) -> dict[str, Any]:
        return _compact_consolidation_summary(
            consolidation_service.memory_consolidate(
                scope=scope,
                force=False,
                guard=lambda: _consolidation_step(runtime_lock),
            )
        )

    def load_pending() -> str | None:
        with runtime_lock:
            return store.get_kv(AUTO_CONSOLIDATION_PENDING_KV_KEY)

    def save_pending(raw: str) -> None:
        store.set_kv(AUTO_CONSOLIDATION_PENDING_KV_KEY, raw)

    drain_anchors = None
    if recall_service is not None:
        def drain_anchors() -> str:
            batch_limit = min(_BACKGROUND_ANCHOR_BATCH_LIMIT, retrieval_module.LAZY_ANCHOR_LIMIT)
            return recall_service.drain_pending_anchor_batch(
                guard=lambda: runtime_lock,
                limit=batch_limit,
            )

    scheduler_ref: list[AutoConsolidationScheduler] = []

    def _trigger_vacuum_if_due(should_vacuum: bool) -> None:
        if should_vacuum and scheduler_ref:
            scheduler_ref[0].request_incremental_vacuum()

    def prune_session_weights() -> tuple[str, float | None]:
        ttl_days = _session_retrieval_weight_ttl_days(store)
        if ttl_days <= 0.0:
            return ("done", None)
        should_vacuum = False
        with runtime_lock:
            deleted = store.prune_stale_session_retrieval_weights(
                max_age_days=ttl_days,
                limit=_BACKGROUND_SESSION_WEIGHT_PRUNE_BATCH_LIMIT,
            )
            if deleted > 0:
                should_vacuum = store.has_reclaimable_freelist_pages(
                    min_pages=_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES,
                )
            if deleted >= _BACKGROUND_SESSION_WEIGHT_PRUNE_BATCH_LIMIT:
                more = True
                next_delay = None
            else:
                more = False
                next_delay = store.next_session_retrieval_weight_prune_delay(
                    max_age_days=ttl_days,
                )
        _trigger_vacuum_if_due(should_vacuum)
        if more:
            return ("more", None)
        if next_delay is not None:
            return (
                "done",
                max(_BACKGROUND_SESSION_WEIGHT_PRUNE_MIN_IDLE_SECONDS, next_delay),
            )
        return ("done", None)

    def purge_decayed_embeddings() -> str:
        batch_limit = _BACKGROUND_DECAYED_EMBEDDING_PURGE_BATCH_LIMIT
        should_vacuum = False
        with runtime_lock:
            purged = store.purge_decayed_embeddings(limit=batch_limit)
            if purged["chunks"] > 0 or purged["consolidation"] > 0:
                should_vacuum = store.has_reclaimable_freelist_pages(
                    min_pages=_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES,
                )
        _trigger_vacuum_if_due(should_vacuum)
        if purged["chunks"] >= batch_limit or purged["consolidation"] >= batch_limit:
            return "more"
        return "done"

    def purge_decayed_connections() -> str:
        batch_limit = _BACKGROUND_DECAYED_CONNECTION_PURGE_BATCH_LIMIT
        should_vacuum = False
        with runtime_lock:
            purged = store.purge_decayed_connections(limit=batch_limit)
            if purged > 0:
                should_vacuum = store.has_reclaimable_freelist_pages(
                    min_pages=_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES,
                )
        _trigger_vacuum_if_due(should_vacuum)
        if purged >= batch_limit:
            return "more"
        return "done"

    def compact_consolidation_embeddings() -> str:
        batch_limit = _BACKGROUND_CONSOLIDATION_EMBEDDING_COMPACT_BATCH_LIMIT
        should_vacuum = False
        with runtime_lock:
            step = store.compact_consolidation_embeddings(limit=batch_limit)
            affected = step["deleted_redundant"] + step["repacked_float32"]
            if affected > 0:
                should_vacuum = store.has_reclaimable_freelist_pages(
                    min_pages=_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES,
                )
        _trigger_vacuum_if_due(should_vacuum)
        if affected >= batch_limit:
            return "more"
        return "done"

    def prune_recall_telemetry() -> tuple[str, float | None]:
        ttl_days = _recall_telemetry_retention_days(store)
        if ttl_days <= 0.0:
            return ("done", None)
        batch_limit = _BACKGROUND_RECALL_TELEMETRY_PRUNE_BATCH_LIMIT
        should_vacuum = False
        more = False
        next_delay: float | None = None
        with runtime_lock:
            pruned = store.prune_recall_telemetry(
                max_age_days=ttl_days,
                limit=batch_limit,
            )
            total_pruned = sum(pruned.values())
            if total_pruned > 0:
                should_vacuum = store.has_reclaimable_freelist_pages(
                    min_pages=_BACKGROUND_INCREMENTAL_VACUUM_MIN_FREELIST_PAGES,
                )
            hit_batch_limit = (
                any(value >= batch_limit for value in pruned.values())
                or (pruned["recall_events_compacted"] + pruned["recall_events_deleted"]) >= batch_limit
            )
            if hit_batch_limit:
                more = True
            else:
                cascading = (
                    pruned["recall_delivery_history"] > 0
                    or pruned["recall_history_events"] > 0
                    or pruned["recall_map_observations"] > 0
                    or pruned["recall_events_deleted"] > 0
                )
                next_delay = store.next_recall_telemetry_prune_delay(
                    max_age_days=ttl_days,
                    check_due=cascading,
                )
                if cascading and next_delay is not None and next_delay <= 0.0:
                    more = True
        _trigger_vacuum_if_due(should_vacuum)
        if more:
            return ("more", None)
        if next_delay is not None:
            return (
                "done",
                max(_BACKGROUND_RECALL_TELEMETRY_PRUNE_MIN_IDLE_SECONDS, next_delay),
            )
        return ("done", None)

    def incremental_vacuum() -> str:
        with runtime_lock:
            result = store.incremental_vacuum(pages=_BACKGROUND_INCREMENTAL_VACUUM_PAGES)
        if result["freed_pages"] > 0 and result["freelist_after"] > 0:
            return "more"
        return "done"

    scheduler = AutoConsolidationScheduler(
        run_pass,
        load_pending=load_pending,
        save_pending=save_pending,
        persist_guard=runtime_lock,
        pending_transaction=lambda: store.transaction(immediate=True),
        drain_anchors=drain_anchors,
        anchor_handoff_seconds=_BACKGROUND_ANCHOR_STEP_HANDOFF_SECONDS,
        prune_session_weights=prune_session_weights,
        session_weight_handoff_seconds=_BACKGROUND_SESSION_WEIGHT_PRUNE_HANDOFF_SECONDS,
        purge_decayed_embeddings=purge_decayed_embeddings,
        decayed_embedding_handoff_seconds=_BACKGROUND_DECAYED_EMBEDDING_PURGE_HANDOFF_SECONDS,
        purge_decayed_connections=purge_decayed_connections,
        decayed_connection_handoff_seconds=_BACKGROUND_DECAYED_CONNECTION_PURGE_HANDOFF_SECONDS,
        compact_consolidation_embeddings=compact_consolidation_embeddings,
        consolidation_embedding_compact_handoff_seconds=(
            _BACKGROUND_CONSOLIDATION_EMBEDDING_COMPACT_HANDOFF_SECONDS
        ),
        prune_recall_telemetry=prune_recall_telemetry,
        recall_telemetry_handoff_seconds=_BACKGROUND_RECALL_TELEMETRY_PRUNE_HANDOFF_SECONDS,
        incremental_vacuum=incremental_vacuum,
        incremental_vacuum_handoff_seconds=_BACKGROUND_INCREMENTAL_VACUUM_HANDOFF_SECONDS,
    )
    scheduler_ref.append(scheduler)
    return scheduler


def _resolve_config(
    *,
    db_path: str | Path | None,
    config: MemoryConfig | None,
    config_path: str | Path | None,
    default_scope: str | None,
) -> MemoryConfig:
    if config is not None and config_path is not None:
        raise ValueError("provide config or config_path, not both")
    if config_path is not None:
        resolved = load_config(config_path)
    else:
        resolved = config or MemoryConfig()
    if db_path is not None:
        resolved = replace(resolved, db_path=Path(db_path))
    if default_scope is not None:
        resolved = replace(resolved, default_scope=default_scope)
    return resolved


def _load_fastmcp() -> Any:
    try:
        from fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "FastMCP is required to run the MCP server. Install project dependencies first."
        ) from exc
    return FastMCP


def _configure_tool_list_visibility(
    mcp: Any,
    *,
    expose_attest: bool,
    expose_operator_tools: bool,
) -> None:
    """Filter tool discovery without changing registration or call lookup."""

    add_middleware = getattr(mcp, "add_middleware", None)
    if add_middleware is None:
        # Lightweight test factories expose their registration dictionaries
        # directly and deliberately do not implement the FastMCP runtime.
        return

    from fastmcp.server.middleware import Middleware

    advertised_names = set(_AGENT_TOOL_NAMES)
    if expose_operator_tools:
        advertised_names.update(_OPERATOR_TOOL_NAMES)
    if expose_attest:
        advertised_names.add("memory_attest")

    class _ToolListVisibilityMiddleware(Middleware):
        async def on_list_tools(
            self,
            context: Any,
            call_next: Any,
        ) -> Sequence[Any]:
            tools = await call_next(context)
            return [tool for tool in tools if tool.name in advertised_names]

    add_middleware(_ToolListVisibilityMiddleware())


def _consolidation_result_to_dict(result: ConsolidationResult) -> dict[str, Any]:
    return {
        "concepts_created": [node_to_dict(node) for node in result.concepts_created],
        "concepts_updated": [node_to_dict(node) for node in result.concepts_updated],
        "concepts_promoted": [node_to_dict(node) for node in result.concepts_promoted],
        "schemas_created": [node_to_dict(node) for node in result.schemas_created],
        "schemas_updated": [node_to_dict(node) for node in result.schemas_updated],
        "decayed": [node_to_dict(node) for node in result.decayed],
        "clusters_considered": result.clusters_considered,
        "traces_considered": result.traces_considered,
    }


def _compact_consolidation_summary(result: ConsolidationResult) -> dict[str, Any]:
    """Id-only consolidation report for the memory_remember auto pass.

    memory_consolidate keeps returning full node dicts via
    _consolidation_result_to_dict; ids here resolve through memory_lookup.
    """

    return {
        "concepts_created": [node.id for node in result.concepts_created],
        "concepts_updated": [node.id for node in result.concepts_updated],
        "concepts_promoted": [node.id for node in result.concepts_promoted],
        "schemas_created": [node.id for node in result.schemas_created],
        "schemas_updated": [node.id for node in result.schemas_updated],
        "decayed": [node.id for node in result.decayed],
        "clusters_considered": result.clusters_considered,
        "traces_considered": result.traces_considered,
    }


@dataclass(frozen=True, slots=True)
class _PreparedTraceIndex:
    chunks: tuple[tuple[TextChunk, Sequence[float]], ...] = ()
    error: str | None = None


def _prepare_trace_indices(
    store: MemoryStore, contents: Sequence[str],
) -> dict[str, _PreparedTraceIndex]:
    """Prepare exact source bytes without reading knowledge or session state."""

    prepared: dict[str, _PreparedTraceIndex] = {}
    for content in contents:
        try:
            chunks = store._chunk_embeddings_for(content, None, require_complete=True)
            prepared[content] = _PreparedTraceIndex(tuple(chunks))
        except Exception as exc:
            prepared[content] = _PreparedTraceIndex(error=type(exc).__name__)
    return prepared


def _index_written_traces(
    store: MemoryStore, nodes: Sequence[Node],
    prepared: Mapping[str, _PreparedTraceIndex],
) -> dict[str, Any] | None:
    """Apply only an exact prepared source inside the required transaction.

    The outer transaction keeps content identity stable and rolls chunks back
    with required knowledge/feedback failures. Each replacement has its own
    savepoint, so a derived-index fault cannot leave a partial chunk set or
    discard knowledge. Missing chunks remain eligible for bounded recall repair.
    """

    deferred = []
    for node in nodes:
        try:
            index = prepared.get(node.content)
            if index is None:
                raise ValueError("prepared trace source does not match stored content")
            error = index.error
            if error is None:
                store.replace_node_chunks(node.id, index.chunks)
        except Exception as exc:
            error = type(exc).__name__
        if error is not None:
            logging.getLogger(__name__).warning("new trace indexing deferred (%s)", error)
            deferred.append(node.id)
    return {"status": "deferred", "node_ids": deferred} if deferred else None


def _remember_node_confirmation(node: Any) -> dict[str, Any]:
    """Compact write receipt for remember and teach: no content echo.

    The writer already holds the content it just stored; provenance bodies
    (prior recall query texts) stay retrievable via memory_lookup(node_id=...).
    """

    provenance = node.provenance or {}
    return {
        "id": node.id,
        "level": node.level,
        "scope": node.scope,
        "created_at": node.created_at,
        "prior_recall_count": len(provenance.get("prior_recalls") or []),
        "source_trace_count": len(node.source_traces or []),
    }


def _teach_result_to_dict(result: TeachResult) -> dict[str, Any]:
    return {
        "corrective_trace": _remember_node_confirmation(result.corrective_trace),
        "supersedes": {"id": result.supersedes.id, "type": result.supersedes.type},
        "original": {"id": result.original.id},
        "implicit_feedback": _implicit_feedback_to_dict(result.implicit_feedback),
    }


def _implicit_feedback_to_dict(feedback: Any) -> dict[str, Any]:
    if feedback is None:
        return {"recall_event_ids": [], "feedback_applied": False}
    return {
        "recall_event_ids": [event.id for event in feedback.events],
        "feedback_applied": feedback.feedback_applied,
    }


def _attach(target: Any, name: str, value: Any) -> None:
    try:
        setattr(target, name, value)
    except Exception:
        return


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Run the Living Memory MCP server over one SQLite file.")
    parser.add_argument(
        "sqlite_file",
        nargs="?",
        help="SQLite database file. Defaults to the configured path.",
    )
    parser.add_argument(
        "--db",
        dest="db",
        help="SQLite database file. Overrides the optional positional path.",
    )
    parser.add_argument(
        "--config",
        help="Optional TOML config path.",
    )
    parser.add_argument(
        "--default-scope",
        dest="default_scope",
        help="Fallback scope for new traces when context.scope is omitted. "
             "Also reads LM_DEFAULT_SCOPE or LM_SCOPE env vars (CLI wins).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http", "sse"),
        default="stdio",
        help="MCP transport to run.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for HTTP or SSE transport.")
    parser.add_argument("--port", type=int, default=8000, help="Port for HTTP or SSE transport.")
    parser.add_argument(
        "--tls-cert",
        dest="tls_cert",
        help="PEM TLS certificate path. When set together with --tls-key, the "
             "HTTP/SSE transport serves /mcp and admin routes over HTTPS. "
             "Also reads LM_TLS_CERT (CLI wins). Omit both for plain HTTP.",
    )
    parser.add_argument(
        "--tls-key",
        dest="tls_key",
        help="PEM private key path for --tls-cert. Also reads LM_TLS_KEY "
             "(CLI wins). Required together with --tls-cert to enable TLS.",
    )
    parser.add_argument(
        "--embedding",
        dest="embedding",
        help="Embedding backend override (e.g. 'hash', 'online', 'auto'). "
             "Sets LIVING_MEMORY_EMBEDDING_BACKEND for the running server.",
    )
    parser.add_argument(
        "--access-log",
        dest="access_log",
        choices=ACCESS_LOG_MODES,
        default=None,
        help="HTTP access log policy for uvicorn ('errors' suppresses routine 2xx "
             "requests while keeping 3xx/4xx/5xx and server lifecycle/error logs; "
             "'off' disables access logs; 'all' logs every HTTP request). "
             "Also reads LM_ACCESS_LOG (CLI wins, default: errors).",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
