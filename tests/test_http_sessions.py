"""Tests for bounded Streamable HTTP session retention, orphan cleanup, and SSE shutdown."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import socket
from typing import Any, AsyncIterator

os.environ.setdefault("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")

import httpx
import pytest
import uvicorn

from living_memory import http_sessions
from living_memory.http_sessions import (
    DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC,
    HttpSessionRegistry,
    PersistentStreamableHTTPSessionManager,
    http_session_idle_timeout_seconds,
)
from living_memory.server import create_http_app, create_mcp_server
from living_memory.storage import MemoryStore

TOKEN = "test-http-sessions-token-abc123"
LOOPBACK = "127.0.0.1"
PROTOCOL_VERSION = "2025-11-25"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((LOOPBACK, 0))
        return int(sock.getsockname()[1])


def _mcp_headers(
    *,
    token: str | None = TOKEN,
    session_id: str | None = None,
    accept: str = "application/json, text/event-stream",
    content_type: str | None = "application/json",
) -> dict[str, str]:
    headers: dict[str, str] = {
        "Accept": accept,
        "MCP-Protocol-Version": PROTOCOL_VERSION,
    }
    if content_type is not None:
        headers["Content-Type"] = content_type
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if session_id is not None:
        headers["mcp-session-id"] = session_id
    return headers


def _parse_mcp_response(resp: httpx.Response) -> dict[str, Any]:
    content_type = resp.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        messages: list[dict[str, Any]] = []
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                raw = line[len("data:") :].strip()
                if raw:
                    messages.append(json.loads(raw))
        assert messages, f"empty SSE response: {resp.text!r}"
        return messages[-1]
    return resp.json()


def _tool_payload(rpc_message: dict[str, Any]) -> dict[str, Any]:
    assert "result" in rpc_message, f"unexpected JSON-RPC message: {rpc_message!r}"
    result = rpc_message["result"]
    if isinstance(result.get("structuredContent"), dict):
        structured = result["structuredContent"]
        if set(structured) == {"result"} and isinstance(structured["result"], dict):
            return structured["result"]
        return structured
    for item in result.get("content") or ():
        if isinstance(item, dict) and item.get("type") == "text":
            return json.loads(item["text"])
    raise AssertionError(f"no structured/text payload in tool result: {result!r}")


async def _reset_sse_starlette_state(*, restore_auto_drain: bool | None = None) -> None:
    try:
        from sse_starlette import sse as sse_module
    except ImportError:
        return
    current = asyncio.current_task()
    for task in list(asyncio.all_tasks()):
        if task is current or task.done():
            continue
        coro = task.get_coro()
        if getattr(coro, "__qualname__", "").endswith("_shutdown_watcher"):
            task.cancel()
            try:
                await task
            except BaseException:
                pass
    sse_module.AppStatus.should_exit = False
    if hasattr(sse_module.AppStatus, "should_exit_event"):
        sse_module.AppStatus.should_exit_event = None
    if restore_auto_drain is not None:
        sse_module.AppStatus.enable_automatic_graceful_drain = restore_auto_drain
    thread_state = getattr(sse_module, "_thread_state", None)
    if thread_state is not None and hasattr(thread_state, "shutdown_state"):
        delattr(thread_state, "shutdown_state")


@asynccontextmanager
async def _running_http_server(
    db_path: Path,
    *,
    auth_token: str | None = TOKEN,
    default_scope: str = "project:http-sessions-test",
    idle_timeout_seconds: float | None = None,
    enable_sse_auto_drain: bool = False,
) -> AsyncIterator[tuple[str, Any, Any, uvicorn.Server]]:
    prev_auto_drain: bool | None = None
    try:
        from sse_starlette import sse as sse_module

        prev_auto_drain = sse_module.AppStatus.enable_automatic_graceful_drain
    except ImportError:
        pass
    await _reset_sse_starlette_state(restore_auto_drain=enable_sse_auto_drain)
    mcp = create_mcp_server(
        db_path=db_path,
        default_scope=default_scope,
        auth_token=auth_token,
    )
    app_kwargs: dict[str, Any] = {}
    if idle_timeout_seconds is not None:
        app_kwargs["idle_timeout_seconds"] = idle_timeout_seconds
    app = create_http_app(mcp, **app_kwargs)
    port = _free_port()
    config = uvicorn.Config(
        app,
        host=LOOPBACK,
        port=port,
        lifespan="on",
        log_level="warning",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    serve_task = asyncio.create_task(server.serve())
    base_url = f"http://{LOOPBACK}:{port}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as probe:
            for _ in range(100):
                if serve_task.done():
                    serve_task.result()
                try:
                    resp = await probe.get(f"{base_url}/health")
                    if resp.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError("uvicorn server did not become ready in time")
        yield base_url, mcp, app, server
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=5.0)
        finally:
            mcp.memory_store.close()
            await _reset_sse_starlette_state(restore_auto_drain=prev_auto_drain)


async def _initialize_session(
    client: httpx.AsyncClient,
    base_url: str,
    *,
    token: str | None = TOKEN,
) -> str:
    init_resp = await client.post(
        f"{base_url}/mcp",
        headers=_mcp_headers(token=token),
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "http-sessions-test", "version": "1.0"},
            },
        },
    )
    assert init_resp.status_code == 200, init_resp.text
    session_id = init_resp.headers.get("mcp-session-id")
    assert session_id
    notif_resp = await client.post(
        f"{base_url}/mcp",
        headers=_mcp_headers(token=token, session_id=session_id),
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notif_resp.status_code == 202, notif_resp.text
    return session_id


async def _call_tool(
    client: httpx.AsyncClient,
    base_url: str,
    session_id: str,
    name: str,
    arguments: dict[str, Any],
    *,
    request_id: int = 2,
    token: str | None = TOKEN,
) -> tuple[httpx.Response, dict[str, Any] | None]:
    resp = await client.post(
        f"{base_url}/mcp",
        headers=_mcp_headers(token=token, session_id=session_id),
        json={
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    if resp.status_code != 200:
        return resp, None
    return resp, _tool_payload(_parse_mcp_response(resp))


def test_http_session_idle_timeout_env_parsing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """LM_HTTP_SESSION_IDLE_TIMEOUT_SEC parses defaults, positive overrides, disable, and invalid values."""

    assert http_session_idle_timeout_seconds({}) == DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": ""}) == (
        DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
    )
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "120"}) == 120.0
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "0.5"}) == 0.5
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "0"}) is None
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "-5"}) is None
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "off"}) is None
    assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "none"}) is None

    with caplog.at_level(logging.WARNING, logger="living_memory.http_sessions"):
        assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "bogus"}) == (
            DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
        )
        assert http_session_idle_timeout_seconds({"LM_HTTP_SESSION_IDLE_TIMEOUT_SEC": "nan"}) == (
            DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_SEC
        )
    assert len(caplog.records) >= 2


def test_persistent_session_manager_sets_idle_timeout_even_when_base_init_omits_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compatibility with fastmcp 3.4.10 FastMCPStreamableHTTPSessionManager.__init__."""

    store = MemoryStore(tmp_path / "compat.sqlite3")
    try:
        registry = HttpSessionRegistry(store)
        mcp = create_mcp_server(tmp_path / "compat-mcp.sqlite3")
        try:
            monkeypatch.setattr(http_sessions, "_BASE_SUPPORTS_SESSION_IDLE_TIMEOUT", False)
            manager = PersistentStreamableHTTPSessionManager(
                app=mcp._mcp_server,
                registry=registry,
                protocol_digest="digest-1",
                session_idle_timeout=321.0,
            )
            assert manager.session_idle_timeout == 321.0
        finally:
            mcp.memory_store.close()
    finally:
        store.close()


def test_idle_eviction_removes_transport_and_transparently_rehydrates_with_feedback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle transport is evicted from memory while SQLite TTL rehydrates it with feedback intact."""

    db_path = tmp_path / "idle-rehydrate.sqlite3"
    seed = MemoryStore(db_path)
    used_node = seed.append_trace(
        "aurora telemetry valve requires nitrogen purge before ignition",
        {"scope": "project:http-sessions-test"},
    )
    irrelevant_node = seed.append_trace(
        "aurora hangar floor epoxy cures in forty-eight hours",
        {"scope": "project:http-sessions-test"},
    )
    seed.close()

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("LM_HTTP_SESSION_IDLE_TIMEOUT_SEC", "0.6")

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with _running_http_server(db_path) as (base_url, mcp, app, _server):
                sm = app.state.http_session_manager
                assert sm.session_idle_timeout == pytest.approx(0.6)

                session_id = await _initialize_session(client, base_url)
                assert session_id in sm._server_instances
                initial_transport = sm._server_instances[session_id]

                recall_resp, recall_data = await _call_tool(
                    client,
                    base_url,
                    session_id,
                    "memory_recall",
                    {"query": "aurora telemetry valve nitrogen purge", "scope": "project:http-sessions-test"},
                    request_id=2,
                )
                assert recall_resp.status_code == 200
                assert recall_data is not None
                recall_event_id = recall_data["recall_event_id"]
                delivered_ids = {item["id"] for item in recall_data["results"]}
                assert {used_node.id, irrelevant_node.id}.issubset(delivered_ids)

                # Wait for idle timeout to evict the in-memory transport & finish its task.
                for _ in range(50):
                    if session_id not in sm._server_instances and initial_transport.is_terminated:
                        break
                    await asyncio.sleep(0.05)
                assert session_id not in sm._server_instances
                assert len(sm._server_instances) == 0
                assert initial_transport.is_terminated is True

                # Active client sends its next request with the same mcp-session-id -> rehydrates transparently
                # and attributes explicit feedback marks via transport_session_id without caller session_id.
                rem_resp, rem_data = await _call_tool(
                    client,
                    base_url,
                    session_id,
                    "memory_remember",
                    {
                        "content": "Verified aurora telemetry valve purge pressure at 4.2 bar.",
                        "context": {"scope": "project:http-sessions-test"},
                        "used": [used_node.id],
                        "irrelevant": [irrelevant_node.id],
                    },
                    request_id=3,
                )
                assert rem_resp.status_code == 200, rem_resp.text
                assert rem_data is not None
                assert rem_data["feedback_marks"] == {
                    "accepted": 2,
                    "dropped": 0,
                    "by_reason": {},
                }
                assert session_id in sm._server_instances
                rehydrated_transport = sm._server_instances[session_id]
                assert rehydrated_transport is not initial_transport

                rows = mcp.memory_store.connection.execute(
                    "SELECT recall_event_id, node_id, mark, accepted, transport_session_id "
                    "FROM recall_feedback_marks ORDER BY id"
                ).fetchall()
                assert len(rows) == 2
                assert all(row["recall_event_id"] == recall_event_id for row in rows)
                assert all(row["accepted"] == 1 for row in rows)
                assert all(row["transport_session_id"] == session_id for row in rows)

                # Rehydrated transport also obeys idle eviction.
                for _ in range(50):
                    if session_id not in sm._server_instances and rehydrated_transport.is_terminated:
                        break
                    await asyncio.sleep(0.05)
                assert session_id not in sm._server_instances
                assert rehydrated_transport.is_terminated is True

    asyncio.run(scenario())


def test_failed_sessionless_requests_leave_zero_transports_and_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sessionless POST/GET requests ending in >=400 must not leak transports or background tasks."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    db_path = tmp_path / "orphan-cleanup.sqlite3"

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with _running_http_server(
                db_path,
                idle_timeout_seconds=900.0,
            ) as (base_url, _mcp, app, _server):
                sm = app.state.http_session_manager
                assert sm.session_idle_timeout == pytest.approx(900.0)
                baseline_tasks = len(asyncio.all_tasks())

                # Trigger diverse sessionless >=400 errors that previously leaked transports forever.
                for idx in range(5):
                    r_missing = await client.post(
                        f"{base_url}/mcp",
                        headers=_mcp_headers(),
                        json={"jsonrpc": "2.0", "id": idx + 1, "method": "tools/list"},
                    )
                    assert r_missing.status_code == 400

                    r_bad_json = await client.post(
                        f"{base_url}/mcp",
                        headers=_mcp_headers(),
                        content=b"{not-json",
                    )
                    assert r_bad_json.status_code == 400

                    r_bad_accept = await client.post(
                        f"{base_url}/mcp",
                        headers=_mcp_headers(accept="text/plain"),
                        json={"jsonrpc": "2.0", "id": idx + 100, "method": "tools/list"},
                    )
                    assert r_bad_accept.status_code == 406

                    r_bad_ct = await client.post(
                        f"{base_url}/mcp",
                        headers=_mcp_headers(content_type="text/plain"),
                        content=b"hello",
                    )
                    assert r_bad_ct.status_code in (400, 415)

                    r_get = await client.get(
                        f"{base_url}/mcp",
                        headers=_mcp_headers(accept="text/event-stream", content_type=None),
                    )
                    assert r_get.status_code == 400

                # Allow terminated run_server tasks a brief tick to unwind.
                await asyncio.sleep(0.1)
                assert len(sm._server_instances) == 0
                assert len(getattr(sm, "_session_owners", {})) == 0
                # Task count must not accumulate with the 25 failed sessionless requests.
                assert len(asyncio.all_tasks()) <= baseline_tasks + 2

    asyncio.run(scenario())


def test_graceful_shutdown_with_open_sse_stream_completes_asgi_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Shutdown while a GET /mcp SSE stream is open must not log ASGI incomplete-response errors."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    db_path = tmp_path / "sse-shutdown.sqlite3"

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with _running_http_server(
                db_path,
                enable_sse_auto_drain=True,
            ) as (base_url, _mcp, _app, server):
                session_id = await _initialize_session(client, base_url)
                sse_opened = asyncio.Event()

                async def hold_sse() -> None:
                    try:
                        async with client.stream(
                            "GET",
                            f"{base_url}/mcp",
                            headers=_mcp_headers(
                                session_id=session_id,
                                accept="text/event-stream",
                                content_type=None,
                            ),
                        ) as resp:
                            assert resp.status_code == 200
                            sse_opened.set()
                            async for _ in resp.aiter_bytes():
                                pass
                    except httpx.HTTPError:
                        pass

                sse_task = asyncio.create_task(hold_sse())
                await asyncio.wait_for(sse_opened.wait(), timeout=5.0)
                await asyncio.sleep(0.05)

                # Trigger uvicorn graceful shutdown while GET /mcp SSE stream is open.
                server.should_exit = True
                await asyncio.wait_for(sse_task, timeout=5.0)

    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        asyncio.run(scenario())

    incomplete = [
        rec.getMessage()
        for rec in caplog.records
        if "ASGI callable returned without completing response" in rec.getMessage()
    ]
    assert incomplete == []
