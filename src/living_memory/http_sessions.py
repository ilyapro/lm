"""Persistent Streamable HTTP MCP session registry and session manager.

Keeps issued Streamable HTTP ``mcp-session-id`` values valid across normal
service restarts by persisting active session metadata in SQLite and
rehydrating verified, unexpired sessions whose advertised protocol digest still
matches the running server instance.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import hashlib
from http import HTTPStatus
import inspect
import json
import logging
import math
import os
import sqlite3
import time
from typing import Any

from living_memory.temporal import parse_timestamp

logger = logging.getLogger(__name__)

HTTP_MCP_SESSIONS_TABLE = "http_mcp_sessions"
DEFAULT_HTTP_SESSION_TTL_SEC = 86400.0
DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC = 900.0
DEFAULT_HTTP_SESSION_TOUCH_INTERVAL_SEC = 300.0
_MAX_DISCOVER_PROBE_BYTES = 64 * 1024
_UNSET: Any = object()
_OPENING_SESSION_IDS: ContextVar[list[str] | None] = ContextVar(
    "_lm_opening_session_ids", default=None
)


class _TrackedInstancesDict(dict[str, Any]):
    """Dict that records session IDs inserted during an opening handshake task."""

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        tracker = _OPENING_SESSION_IDS.get()
        if tracker is not None:
            tracker.append(key)

_SCHEMA_SQL = (
    f"""
    CREATE TABLE IF NOT EXISTS {HTTP_MCP_SESSIONS_TABLE} (
        session_id TEXT PRIMARY KEY,
        protocol_digest TEXT NOT NULL,
        created_at TEXT NOT NULL,
        last_seen_at TEXT NOT NULL
    )
    """,
    f"""
    CREATE INDEX IF NOT EXISTS idx_{HTTP_MCP_SESSIONS_TABLE}_last_seen
    ON {HTTP_MCP_SESSIONS_TABLE} (last_seen_at)
    """,
)


def http_session_ttl_seconds(env: Mapping[str, str] | None = None) -> float:
    """Read ``LM_HTTP_SESSION_TTL_SEC`` (default 86400s; <= 0 disables reuse)."""

    source = os.environ if env is None else env
    raw = source.get("LM_HTTP_SESSION_TTL_SEC")
    if raw is None or not raw.strip():
        return DEFAULT_HTTP_SESSION_TTL_SEC
    try:
        value = float(raw.strip())
    except ValueError:
        return DEFAULT_HTTP_SESSION_TTL_SEC
    if not math.isfinite(value):
        return DEFAULT_HTTP_SESSION_TTL_SEC
    return max(0.0, value)


def http_session_idle_timeout_seconds(
    env: Mapping[str, str] | None = None,
) -> float | None:
    """Read ``LM_HTTP_SESSION_IDLE_TIMEOUT_SEC`` (default 900s; <= 0/off disables)."""

    source = os.environ if env is None else env
    raw = source.get("LM_HTTP_SESSION_IDLE_TIMEOUT_SEC")
    if raw is None or not raw.strip():
        return DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
    text = raw.strip().lower()
    if text in ("none", "off", "disabled"):
        return None
    try:
        value = float(text)
    except ValueError:
        logger.warning(
            "ignoring invalid LM_HTTP_SESSION_IDLE_TIMEOUT_SEC=%r; using default %.1fs",
            raw,
            DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC,
        )
        return DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
    if not math.isfinite(value):
        logger.warning(
            "ignoring non-finite LM_HTTP_SESSION_IDLE_TIMEOUT_SEC=%r; using default %.1fs",
            raw,
            DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC,
        )
        return DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
    if value <= 0.0:
        return None
    return value


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


async def compute_protocol_digest(mcp: Any) -> str:
    """Deterministic SHA-256 over advertised instructions and visible tools."""

    mcp_server = getattr(mcp, "_mcp_server", None)
    instructions = (
        getattr(mcp_server, "instructions", None)
        if mcp_server is not None
        else None
    )
    if instructions is None:
        instructions = getattr(mcp, "instructions", None)
    raw_tools = await mcp.list_tools()
    tools: list[dict[str, Any]] = []
    for tool in raw_tools:
        mcp_tool = tool.to_mcp_tool() if hasattr(tool, "to_mcp_tool") else tool
        name = str(getattr(mcp_tool, "name", "") or "")
        description = getattr(mcp_tool, "description", None)
        input_schema = getattr(mcp_tool, "inputSchema", None)
        if input_schema is None:
            input_schema = getattr(mcp_tool, "parameters", None)
        tools.append(
            {
                "name": name,
                "description": "" if description is None else str(description),
                "inputSchema": {} if input_schema is None else input_schema,
            }
        )
    tools.sort(key=lambda item: item["name"])
    payload = {
        "instructions": "" if instructions is None else str(instructions),
        "tools": tools,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class HttpSessionRegistry:
    """SQLite-backed registry of active Streamable HTTP MCP session IDs."""

    def __init__(
        self,
        store: Any,
        *,
        runtime_lock: Any | None = None,
        ttl_seconds: float | None = None,
        touch_interval_seconds: float = DEFAULT_HTTP_SESSION_TOUCH_INTERVAL_SEC,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._store = store
        self._lock = runtime_lock if runtime_lock is not None else nullcontext()
        self._ttl_seconds = (
            http_session_ttl_seconds()
            if ttl_seconds is None
            else max(0.0, float(ttl_seconds))
        )
        self._touch_interval_seconds = max(0.0, float(touch_interval_seconds))
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._monotonic = monotonic or time.monotonic
        self._last_touched: dict[str, float] = {}
        self._last_pruned_mono: float | None = None
        self._writable = self._init_schema()

    @property
    def writable(self) -> bool:
        return self._writable

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def _init_schema(self) -> bool:
        if self._store is None or getattr(self._store, "read_only", False):
            return False
        conn = getattr(self._store, "connection", None)
        if conn is None or not callable(getattr(self._store, "transaction", None)):
            return False
        try:
            with self._lock:
                row = conn.execute("PRAGMA query_only").fetchone()
                if row is not None and int(row[0]) != 0:
                    return False
                for statement in _SCHEMA_SQL:
                    conn.execute(statement)
            return True
        except (sqlite3.OperationalError, sqlite3.DatabaseError, AttributeError, RuntimeError):
            logger.warning(
                "HTTP session persistence unavailable (store is read-only or incompatible)",
                exc_info=True,
            )
            return False

    def needs_touch(self, session_id: str) -> bool:
        if not self._writable or not session_id or self._ttl_seconds <= 0.0:
            return False
        last = self._last_touched.get(session_id)
        if last is None:
            return True
        return (self._monotonic() - last) >= self._touch_interval_seconds

    def _prune_expired_locked(self, now: datetime, *, force: bool = False) -> None:
        if not self._writable:
            return
        now_mono = self._monotonic()
        prune_interval = min(self._touch_interval_seconds, max(self._ttl_seconds, 1.0))
        if (
            not force
            and self._last_pruned_mono is not None
            and (now_mono - self._last_pruned_mono) < prune_interval
        ):
            return
        cutoff = _format_utc(now - timedelta(seconds=self._ttl_seconds))
        with self._store.transaction():
            self._store.connection.execute(
                f"DELETE FROM {HTTP_MCP_SESSIONS_TABLE} WHERE last_seen_at < ?",
                (cutoff,),
            )
        self._last_pruned_mono = now_mono
        if self._last_touched:
            stale = [
                sid
                for sid, seen_mono in self._last_touched.items()
                if (now_mono - seen_mono) > self._ttl_seconds
            ]
            for sid in stale:
                self._last_touched.pop(sid, None)

    def record_session(self, session_id: str, protocol_digest: str) -> bool:
        if not self._writable or not session_id or self._ttl_seconds <= 0.0:
            return False
        now = self._clock()
        now_iso = _format_utc(now)
        now_mono = self._monotonic()
        try:
            with self._lock:
                with self._store.transaction():
                    self._store.connection.execute(
                        f"""
                        INSERT INTO {HTTP_MCP_SESSIONS_TABLE} (
                            session_id, protocol_digest, created_at, last_seen_at
                        )
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            protocol_digest = excluded.protocol_digest,
                            last_seen_at = excluded.last_seen_at
                        """,
                        (session_id, protocol_digest, now_iso, now_iso),
                    )
                self._prune_expired_locked(now)
                self._last_touched[session_id] = now_mono
            return True
        except (sqlite3.OperationalError, sqlite3.DatabaseError):
            logger.warning("Failed to persist HTTP MCP session %s", session_id, exc_info=True)
            return False

    def touch_session(self, session_id: str) -> bool:
        if not self.needs_touch(session_id):
            return False
        now = self._clock()
        now_iso = _format_utc(now)
        now_mono = self._monotonic()
        try:
            with self._lock:
                last = self._last_touched.get(session_id)
                if last is not None and (now_mono - last) < self._touch_interval_seconds:
                    return False
                with self._store.transaction():
                    self._store.connection.execute(
                        f"UPDATE {HTTP_MCP_SESSIONS_TABLE} SET last_seen_at = ? WHERE session_id = ?",
                        (now_iso, session_id),
                    )
                self._prune_expired_locked(now)
                self._last_touched[session_id] = now_mono
            return True
        except (sqlite3.OperationalError, sqlite3.DatabaseError):
            logger.warning("Failed to update HTTP MCP session %s", session_id, exc_info=True)
            return False

    def delete_session(self, session_id: str) -> bool:
        self._last_touched.pop(session_id, None)
        if not self._writable or not session_id:
            return False
        try:
            with self._lock:
                with self._store.transaction():
                    cursor = self._store.connection.execute(
                        f"DELETE FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = ?",
                        (session_id,),
                    )
                    return cursor.rowcount > 0
        except (sqlite3.OperationalError, sqlite3.DatabaseError):
            logger.warning("Failed to delete HTTP MCP session %s", session_id, exc_info=True)
            return False

    def validate_session(
        self,
        session_id: str,
        protocol_digest: str,
        *,
        consume: bool = False,
    ) -> bool:
        """Check whether ``session_id`` can be rehydrated (or deleted if ``consume``)."""

        if not self._writable or not session_id or self._ttl_seconds <= 0.0:
            return False
        now = self._clock()
        now_iso = _format_utc(now)
        now_mono = self._monotonic()
        try:
            with self._lock:
                row = self._store.connection.execute(
                    f"""
                    SELECT protocol_digest, last_seen_at
                    FROM {HTTP_MCP_SESSIONS_TABLE}
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
                if row is None:
                    self._prune_expired_locked(now)
                    return False
                last_seen = parse_timestamp(str(row["last_seen_at"]))
                if (
                    last_seen is None
                    or (now - last_seen).total_seconds() > self._ttl_seconds
                ):
                    with self._store.transaction():
                        self._store.connection.execute(
                            f"DELETE FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = ?",
                            (session_id,),
                        )
                    self._last_touched.pop(session_id, None)
                    self._prune_expired_locked(now, force=True)
                    return False
                if str(row["protocol_digest"]) != protocol_digest:
                    return False
                with self._store.transaction():
                    if consume:
                        self._store.connection.execute(
                            f"DELETE FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = ?",
                            (session_id,),
                        )
                        self._last_touched.pop(session_id, None)
                    else:
                        self._store.connection.execute(
                            f"UPDATE {HTTP_MCP_SESSIONS_TABLE} SET last_seen_at = ? WHERE session_id = ?",
                            (now_iso, session_id),
                        )
                        self._last_touched[session_id] = now_mono
                self._prune_expired_locked(now)
                return True
        except (sqlite3.OperationalError, sqlite3.DatabaseError):
            logger.warning("Failed to validate HTTP MCP session %s", session_id, exc_info=True)
            return False


def _header_value(headers: Any, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower().encode("latin-1")
    for key, value in headers:
        if bytes(key).lower() == target:
            return bytes(value).decode("latin-1")
    return None


def _has_json_content_type(content_type: str) -> bool:
    parts = [part.strip().lower() for part in content_type.split(";")[0].split(",")]
    return any(part == "application/json" for part in parts)


def _accepts_json(accept: str) -> bool:
    parts = [part.strip().lower() for part in accept.split(",")]
    return any(part.startswith("application/json") for part in parts)


def _extract_server_discover_request_id(body: bytes) -> str | int | None:
    """Return the JSON-RPC request id for a single ``server/discover`` probe, else None."""

    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("jsonrpc") != "2.0" or data.get("method") != "server/discover":
        return None
    req_id = data.get("id")
    if isinstance(req_id, bool) or not isinstance(req_id, (str, int)):
        return None
    return req_id


def _find_streamable_http_app(app: Any) -> Any | None:
    from fastmcp.server.http import StreamableHTTPASGIApp

    for route in getattr(app, "routes", ()):
        for attr in ("endpoint", "app"):
            candidate = getattr(route, attr, None)
            seen: set[int] = set()
            while candidate is not None and id(candidate) not in seen:
                seen.add(id(candidate))
                if isinstance(candidate, StreamableHTTPASGIApp):
                    return candidate
                candidate = getattr(candidate, "app", None)
    return None


try:
    import anyio
    from anyio.abc import TaskStatus
    from mcp.server.streamable_http import (
        MCP_SESSION_ID_HEADER,
        StreamableHTTPServerTransport,
    )
    from mcp.server import streamable_http_manager as _shm_module
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.types import ErrorData, INTERNAL_ERROR, JSONRPCError, METHOD_NOT_FOUND
    from starlette.requests import Request
    from starlette.responses import Response

    try:
        from fastmcp.server.http import (
            FastMCPStreamableHTTPSessionManager as _BaseSessionManager,
        )
    except ImportError:
        _BaseSessionManager = StreamableHTTPSessionManager  # type: ignore[misc]

    try:
        from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser as _AuthenticatedUser
    except ImportError:
        _AuthenticatedUser = None  # type: ignore[assignment]

    _AUTHORIZATION_CONTEXT = getattr(_shm_module, "authorization_context", None)
    _BASE_SUPPORTS_SESSION_IDLE_TIMEOUT = (
        "session_idle_timeout"
        in inspect.signature(_BaseSessionManager.__init__).parameters
    )
    _TRANSPORT_SUPPORTS_IDLE_TIMEOUT = (
        "idle_timeout" in inspect.signature(StreamableHTTPServerTransport.__init__).parameters
    )

    def _extract_requestor(scope: Any) -> Any | None:
        if _AUTHORIZATION_CONTEXT is None or _AuthenticatedUser is None:
            return None
        user = scope.get("user")
        if isinstance(user, _AuthenticatedUser):
            return _AUTHORIZATION_CONTEXT(user)
        return None

    class PersistentStreamableHTTPSessionManager(_BaseSessionManager):  # type: ignore[valid-type,misc]
        """StreamableHTTPSessionManager that rehydrates verified persisted sessions."""

        def __init__(
            self,
            app: Any,
            *,
            registry: HttpSessionRegistry,
            protocol_digest: str,
            event_store: Any = None,
            json_response: bool = False,
            stateless: bool = False,
            security_settings: Any = None,
            retry_interval: int | None = None,
            session_idle_timeout: float | None = None,
        ) -> None:
            if session_idle_timeout is not None and not (
                math.isfinite(session_idle_timeout) and session_idle_timeout > 0.0
            ):
                raise ValueError(
                    "session_idle_timeout must be a positive, finite number of seconds"
                )
            if stateless and session_idle_timeout is not None:
                raise RuntimeError(
                    "session_idle_timeout is not supported in stateless mode"
                )
            super_kwargs: dict[str, Any] = {
                "app": app,
                "event_store": event_store,
                "json_response": json_response,
                "stateless": stateless,
                "security_settings": security_settings,
                "retry_interval": retry_interval,
            }
            if _BASE_SUPPORTS_SESSION_IDLE_TIMEOUT:
                super_kwargs["session_idle_timeout"] = session_idle_timeout
            super().__init__(**super_kwargs)
            self._server_instances = _TrackedInstancesDict(self._server_instances)
            self.session_idle_timeout = session_idle_timeout
            self._registry = registry
            self._protocol_digest = protocol_digest

        async def handle_request(
            self,
            scope: Any,
            receive: Any,
            send: Any,
        ) -> None:
            response_started = False
            response_completed = False

            async def guarded_send(message: Any) -> None:
                nonlocal response_started, response_completed
                msg_type = message.get("type")
                if msg_type == "http.response.start":
                    response_started = True
                elif msg_type == "http.response.body" and not message.get(
                    "more_body", False
                ):
                    response_completed = True
                await send(message)

            await super().handle_request(scope, receive, guarded_send)
            # sse_starlette cancels _stream_response on server shutdown without
            # sending the terminal empty body chunk; completing it here avoids
            # uvicorn logging "ASGI callable returned without completing response."
            if response_started and not response_completed:
                await send(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )

        def _build_rehydrated_transport(
            self, session_id: str
        ) -> StreamableHTTPServerTransport:
            kwargs: dict[str, Any] = {
                "mcp_session_id": session_id,
                "is_json_response_enabled": self.json_response,
                "event_store": self.event_store,
                "security_settings": self.security_settings,
                "retry_interval": self.retry_interval,
            }
            if _TRANSPORT_SUPPORTS_IDLE_TIMEOUT:
                kwargs["idle_timeout"] = getattr(self, "session_idle_timeout", None)
            return StreamableHTTPServerTransport(**kwargs)

        def _register_owner_if_supported(self, session_id: str, scope: Any) -> None:
            session_owners = getattr(self, "_session_owners", None)
            if session_owners is None:
                return
            requestor = _extract_requestor(scope)
            if requestor is not None:
                session_owners[session_id] = requestor

        def _bump_idle_deadline(
            self, transport: StreamableHTTPServerTransport | None
        ) -> None:
            if (
                transport is not None
                and transport.idle_scope is not None
                and getattr(self, "session_idle_timeout", None) is not None
                and not _TRANSPORT_SUPPORTS_IDLE_TIMEOUT
            ):
                transport.idle_scope.deadline = (
                    anyio.current_time() + self.session_idle_timeout
                )

        async def _cleanup_session(
            self,
            session_id: str,
            http_transport: StreamableHTTPServerTransport,
            *,
            terminate: bool = False,
        ) -> None:
            if self._server_instances.get(session_id) is http_transport:
                self._server_instances.pop(session_id, None)
                session_owners = getattr(self, "_session_owners", None)
                if session_owners is not None:
                    session_owners.pop(session_id, None)
            if terminate and not http_transport.is_terminated:
                with anyio.CancelScope(shield=True):
                    await http_transport.terminate()

        async def _run_rehydrated_app(
            self,
            session_id: str,
            http_transport: StreamableHTTPServerTransport,
            read_stream: Any,
            write_stream: Any,
        ) -> None:
            session_idle_timeout = getattr(self, "session_idle_timeout", None)
            if http_transport.idle_scope is not None:
                async with anyio.create_task_group() as session_tg:

                    async def end_when_idle(idle_scope: anyio.CancelScope) -> None:
                        with idle_scope:
                            await anyio.sleep_forever()
                        logger.info("Rehydrated session %s idle timeout", session_id)
                        await self._cleanup_session(
                            session_id, http_transport, terminate=True
                        )

                    session_tg.start_soon(end_when_idle, http_transport.idle_scope)
                    await self.app.run(
                        read_stream,
                        write_stream,
                        self.app.create_initialization_options(),
                        stateless=True,
                    )
                    session_tg.cancel_scope.cancel()
                return

            idle_scope = anyio.CancelScope()
            if session_idle_timeout is not None:
                idle_scope.deadline = anyio.current_time() + session_idle_timeout
                http_transport.idle_scope = idle_scope

            with idle_scope:
                await self.app.run(
                    read_stream,
                    write_stream,
                    self.app.create_initialization_options(),
                    stateless=True,
                )

            if idle_scope.cancelled_caught:
                logger.info("Rehydrated session %s idle timeout", session_id)
                await self._cleanup_session(
                    session_id, http_transport, terminate=True
                )

        async def _start_rehydrated_transport(
            self,
            session_id: str,
            scope: Any,
        ) -> StreamableHTTPServerTransport:
            assert self._task_group is not None
            http_transport = self._build_rehydrated_transport(session_id)
            self._server_instances[session_id] = http_transport
            self._register_owner_if_supported(session_id, scope)

            async def run_rehydrated_server(
                *, task_status: TaskStatus[None] = anyio.TASK_STATUS_IGNORED
            ) -> None:
                async with http_transport.connect() as streams:
                    read_stream, write_stream = streams
                    task_status.started()
                    try:
                        await self._run_rehydrated_app(
                            session_id, http_transport, read_stream, write_stream
                        )
                    except Exception:
                        logger.exception("Rehydrated session %s crashed", session_id)
                    finally:
                        await self._cleanup_session(session_id, http_transport)

            try:
                await self._task_group.start(run_rehydrated_server)
            except BaseException:
                if self._server_instances.get(session_id) is http_transport:
                    self._server_instances.pop(session_id, None)
                    session_owners = getattr(self, "_session_owners", None)
                    if session_owners is not None:
                        session_owners.pop(session_id, None)
                raise
            logger.info("Rehydrated HTTP MCP session %s", session_id)
            return http_transport

        async def _handle_live_request(
            self,
            session_id: str,
            method: str,
            scope: Any,
            receive: Any,
            send: Any,
        ) -> None:
            if method == "DELETE":
                deleted_ok = False

                async def track_delete_send(message: Any) -> None:
                    nonlocal deleted_ok
                    if (
                        message.get("type") == "http.response.start"
                        and message.get("status") == HTTPStatus.OK
                    ):
                        deleted_ok = True
                        await anyio.to_thread.run_sync(
                            self._registry.delete_session, session_id
                        )
                    await send(message)

                await super()._handle_stateful_request(scope, receive, track_delete_send)
                if deleted_ok:
                    transport = self._server_instances.get(session_id)
                    if transport is not None and transport.is_terminated:
                        self._server_instances.pop(session_id, None)
                        session_owners = getattr(self, "_session_owners", None)
                        if session_owners is not None:
                            session_owners.pop(session_id, None)
                return

            touched = False

            async def track_activity_send(message: Any) -> None:
                nonlocal touched
                if (
                    not touched
                    and message.get("type") == "http.response.start"
                    and int(message.get("status", 500)) < 400
                ):
                    touched = True
                    if self._registry.needs_touch(session_id):
                        await anyio.to_thread.run_sync(
                            self._registry.touch_session, session_id
                        )
                await send(message)

            try:
                await super()._handle_stateful_request(scope, receive, track_activity_send)
            finally:
                self._bump_idle_deadline(self._server_instances.get(session_id))

        async def _handle_stateful_request(
            self,
            scope: Any,
            receive: Any,
            send: Any,
        ) -> None:
            request = Request(scope, receive)
            request_mcp_session_id = request.headers.get(MCP_SESSION_ID_HEADER)
            method = str(scope.get("method") or "").upper()

            if request_mcp_session_id is None:
                if (
                    method == "POST"
                    and _has_json_content_type(request.headers.get("content-type", ""))
                    and _accepts_json(request.headers.get("accept", ""))
                ):
                    body_buffer = bytearray()
                    disconnected = False
                    buffered_complete = False
                    while True:
                        message = await receive()
                        if message["type"] == "http.request":
                            body_buffer.extend(message.get("body", b""))
                            if not message.get("more_body", False):
                                buffered_complete = True
                                break
                            if len(body_buffer) > _MAX_DISCOVER_PROBE_BYTES:
                                break
                        else:
                            disconnected = True
                            break
                    raw_body = bytes(body_buffer)
                    del body_buffer
                    if buffered_complete and not disconnected:
                        discover_id = _extract_server_discover_request_id(raw_body)
                        if discover_id is not None:
                            error_response = JSONRPCError(
                                jsonrpc="2.0",
                                id=discover_id,
                                error=ErrorData(
                                    code=METHOD_NOT_FOUND,
                                    message="Method not found",
                                ),
                            )
                            response = Response(
                                content=error_response.model_dump_json(
                                    by_alias=True, exclude_none=True
                                ),
                                status_code=HTTPStatus.OK,
                                media_type="application/json",
                            )
                            await response(scope, receive, send)
                            return

                    orig_receive = receive
                    replayed = False

                    async def replay_receive() -> Any:
                        nonlocal replayed
                        if not replayed:
                            replayed = True
                            return {
                                "type": "http.request",
                                "body": raw_body,
                                "more_body": not buffered_complete and not disconnected,
                            }
                        if disconnected:
                            return {"type": "http.disconnect"}
                        return await orig_receive()

                    receive = replay_receive

                response_status: int | None = None
                issued_id: str | None = None
                established = False
                created_ids: list[str] = []
                tracker_token = _OPENING_SESSION_IDS.set(created_ids)

                async def record_on_start(message: Any) -> None:
                    nonlocal response_status, issued_id, established
                    if message.get("type") == "http.response.start":
                        response_status = int(message.get("status", 500))
                        issued_id = _header_value(
                            message.get("headers"), MCP_SESSION_ID_HEADER
                        )
                        if response_status == HTTPStatus.OK and issued_id:
                            established = True
                            await anyio.to_thread.run_sync(
                                self._registry.record_session,
                                issued_id,
                                self._protocol_digest,
                            )
                    await send(message)

                try:
                    await super()._handle_stateful_request(
                        scope, receive, record_on_start
                    )
                finally:
                    _OPENING_SESSION_IDS.reset(tracker_token)
                    if not established:
                        candidate_ids = list(dict.fromkeys(
                            [*created_ids, *([issued_id] if issued_id else [])]
                        ))
                        for sid in candidate_ids:
                            orphan = self._server_instances.get(sid)
                            if orphan is not None:
                                await self._cleanup_session(
                                    sid, orphan, terminate=True
                                )
                return

            if request_mcp_session_id in self._server_instances:
                await self._handle_live_request(
                    request_mcp_session_id, method, scope, receive, send
                )
                return

            rehydrated_transport: StreamableHTTPServerTransport | None = None
            live_after_lock = False
            deleted_persisted = False
            too_many_sessions = False

            async with self._session_creation_lock:
                if request_mcp_session_id in self._server_instances:
                    live_after_lock = True
                elif method == "DELETE":
                    deleted_persisted = await anyio.to_thread.run_sync(
                        lambda: self._registry.validate_session(
                            request_mcp_session_id,
                            self._protocol_digest,
                            consume=True,
                        )
                    )
                elif method in ("GET", "POST"):
                    valid = await anyio.to_thread.run_sync(
                        self._registry.validate_session,
                        request_mcp_session_id,
                        self._protocol_digest,
                    )
                    if valid:
                        max_sessions = getattr(self, "max_sessions", None)
                        if (
                            max_sessions is not None
                            and len(self._server_instances) >= max_sessions
                        ):
                            too_many_sessions = True
                        else:
                            rehydrated_transport = await self._start_rehydrated_transport(
                                request_mcp_session_id, scope
                            )

            if live_after_lock:
                await self._handle_live_request(
                    request_mcp_session_id, method, scope, receive, send
                )
                return

            if deleted_persisted:
                response = Response(
                    None,
                    status_code=HTTPStatus.OK,
                    headers={
                        "Content-Type": "application/json",
                        MCP_SESSION_ID_HEADER: request_mcp_session_id,
                    },
                )
                await response(scope, receive, send)
                return

            if too_many_sessions:
                error_response = JSONRPCError(
                    jsonrpc="2.0",
                    id="server-error",
                    error=ErrorData(
                        code=INTERNAL_ERROR,
                        message="Too many open sessions",
                    ),
                )
                response = Response(
                    content=error_response.model_dump_json(
                        by_alias=True, exclude_none=True
                    ),
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                    media_type="application/json",
                )
                await response(scope, receive, send)
                return

            if rehydrated_transport is not None:
                try:
                    self._bump_idle_deadline(rehydrated_transport)
                    await rehydrated_transport.handle_request(scope, receive, send)
                finally:
                    self._bump_idle_deadline(rehydrated_transport)
                return

            await super()._handle_stateful_request(scope, receive, send)

except ImportError:
    PersistentStreamableHTTPSessionManager = None  # type: ignore[assignment,misc]


def create_persistent_http_app(
    mcp: Any,
    *args: Any,
    base_http_app: Callable[..., Any] | None = None,
    store: Any | None = None,
    runtime_lock: Any | None = None,
    ttl_seconds: float | None = None,
    idle_timeout_seconds: float | None = _UNSET,
    touch_interval_seconds: float = DEFAULT_HTTP_SESSION_TOUCH_INTERVAL_SEC,
    **kwargs: Any,
) -> Any:
    """Build a FastMCP HTTP ASGI app with persistent Streamable HTTP sessions."""

    factory = base_http_app or mcp.http_app
    app = factory(*args, **kwargs)
    if PersistentStreamableHTTPSessionManager is None:
        return app

    bound = inspect.signature(factory).bind_partial(*args, **kwargs)
    bound.apply_defaults()
    transport = bound.arguments.get("transport", "http")
    event_store = bound.arguments.get("event_store")
    retry_interval = bound.arguments.get("retry_interval")
    json_response = bound.arguments.get("json_response")
    stateless_http = bound.arguments.get("stateless_http")

    import fastmcp

    resolved_json_response = (
        bool(json_response)
        if json_response is not None
        else bool(fastmcp.settings.json_response)
    )
    resolved_stateless = (
        bool(stateless_http)
        if stateless_http is not None
        else bool(fastmcp.settings.stateless_http)
    )
    if transport not in ("http", "streamable-http") or resolved_stateless:
        return app

    streamable_http_app = _find_streamable_http_app(app)
    if streamable_http_app is None:
        return app

    resolved_store = store if store is not None else getattr(mcp, "memory_store", None)
    resolved_lock = (
        runtime_lock if runtime_lock is not None else getattr(mcp, "runtime_lock", None)
    )
    resolved_idle_timeout = (
        http_session_idle_timeout_seconds()
        if idle_timeout_seconds is _UNSET
        else idle_timeout_seconds
    )
    registry = HttpSessionRegistry(
        resolved_store,
        runtime_lock=resolved_lock,
        ttl_seconds=ttl_seconds,
        touch_interval_seconds=touch_interval_seconds,
    )

    @asynccontextmanager
    async def lifespan(starlette_app: Any) -> AsyncIterator[None]:
        protocol_digest = await compute_protocol_digest(mcp)
        session_manager = PersistentStreamableHTTPSessionManager(
            app=mcp._mcp_server,
            registry=registry,
            protocol_digest=protocol_digest,
            event_store=event_store,
            retry_interval=retry_interval,
            json_response=resolved_json_response,
            stateless=False,
            session_idle_timeout=resolved_idle_timeout,
        )
        streamable_http_app.session_manager = session_manager
        starlette_app.state.http_session_registry = registry
        starlette_app.state.http_session_manager = session_manager
        starlette_app.state.protocol_digest = protocol_digest
        async with (
            mcp._lifespan_manager(),
            session_manager.run(),
        ):
            try:
                yield
            finally:
                for transport_inst in list(session_manager._server_instances.values()):
                    try:
                        await transport_inst.terminate()
                    except Exception:
                        logger.debug(
                            "Error terminating streamable-HTTP transport on shutdown",
                            exc_info=True,
                        )

    app.router.lifespan_context = lifespan
    app.state.http_session_registry = registry
    return app


def install_persistent_http_sessions(
    mcp: Any,
    *,
    store: Any,
    runtime_lock: Any,
    ttl_seconds: float | None = None,
    idle_timeout_seconds: float | None = _UNSET,
    touch_interval_seconds: float = DEFAULT_HTTP_SESSION_TOUCH_INTERVAL_SEC,
) -> None:
    """Bind ``mcp.http_app`` to the persistent Streamable HTTP app factory."""

    base_http_app = getattr(mcp, "http_app", None)
    if not callable(base_http_app) or getattr(base_http_app, "_lm_persistent_http_app", False):
        return

    def persistent_http_app(*args: Any, **kwargs: Any) -> Any:
        override_ttl = kwargs.pop("ttl_seconds", ttl_seconds)
        override_idle = kwargs.pop("idle_timeout_seconds", idle_timeout_seconds)
        override_touch = kwargs.pop("touch_interval_seconds", touch_interval_seconds)
        return create_persistent_http_app(
            mcp,
            *args,
            base_http_app=base_http_app,
            store=store,
            runtime_lock=runtime_lock,
            ttl_seconds=override_ttl,
            idle_timeout_seconds=override_idle,
            touch_interval_seconds=override_touch,
            **kwargs,
        )

    setattr(persistent_http_app, "_lm_persistent_http_app", True)
    setattr(mcp, "http_app", persistent_http_app)
