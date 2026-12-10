"""End-to-end and unit tests for Streamable HTTP MCP session restart continuity.

Exercises a real ephemeral loopback uvicorn + FastMCP server across restarts
sharing one temporary SQLite database, verifying:
1. Reconnect continuity (`GET /mcp` SSE 200 and `POST /mcp` `tools/call` 200)
   plus `transport_session_id` feedback attribution across restart.
2. Concurrent `GET /mcp` + `POST /mcp` race immediately after restart creates
   exactly one transport instance.
3. Strict 404 for unknown/forged, explicitly DELETEd (before and after restart),
   TTL-expired, and protocol-digest-changed (instructions or tool schema) IDs.
4. Bearer auth enforcement (401) before session lookup/rehydration.
5. Read-only store safety, `last_seen_at` touch throttling, and code identity.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
import sqlite3
from typing import Any, AsyncIterator

os.environ.setdefault("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")

import httpx
import pytest
import uvicorn

from living_memory.http_sessions import (
    HTTP_MCP_SESSIONS_TABLE,
    HttpSessionRegistry,
    compute_protocol_digest,
)
from living_memory.server import (
    _loaded_code_identity,
    create_http_app,
    create_mcp_server,
)
from living_memory.storage import MemoryStore

TOKEN = "test-http-restart-token-xyz789"
LOOPBACK = "127.0.0.1"
PROTOCOL_VERSION = "2025-06-18"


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
    """Decode either direct JSON or SSE-wrapped JSON-RPC response body."""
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
    """Clear sse_starlette global/thread shutdown flags and stale watchers."""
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
    default_scope: str = "project:restart-test",
    expose_operator_tools: bool = False,
    mutate_mcp: Any | None = None,
) -> AsyncIterator[tuple[str, Any, Any]]:
    """Run one real loopback uvicorn/FastMCP HTTP server and shut it down cleanly."""
    prev_auto_drain: bool | None = None
    try:
        from sse_starlette import sse as sse_module

        prev_auto_drain = sse_module.AppStatus.enable_automatic_graceful_drain
    except ImportError:
        pass
    await _reset_sse_starlette_state(restore_auto_drain=False)
    mcp = create_mcp_server(
        db_path=db_path,
        default_scope=default_scope,
        auth_token=auth_token,
        expose_operator_tools=expose_operator_tools,
    )
    if mutate_mcp is not None:
        mutate_mcp(mcp)
    app = create_http_app(mcp)
    port = _free_port()
    config = uvicorn.Config(
        app,
        host=LOOPBACK,
        port=port,
        lifespan="on",
        log_level="warning",
        timeout_graceful_shutdown=1,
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
        yield base_url, mcp, app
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
                "clientInfo": {"name": "agy-restart-test", "version": "1.0"},
            },
        },
    )
    assert init_resp.status_code == 200, init_resp.text
    session_id = init_resp.headers.get("mcp-session-id")
    assert session_id
    rpc = _parse_mcp_response(init_resp)
    assert "result" in rpc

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


def test_restart_preserves_session_sse_tool_calls_and_feedback_attribution(
    tmp_path: Path,
) -> None:
    """Server #1 recall -> restart -> Server #2 GET SSE 200 + POST remember marks."""
    db_path = tmp_path / "restart.sqlite3"
    seed = MemoryStore(db_path)
    used_node = seed.append_trace(
        "kestrel turbine startup requires priming the auxiliary oil pump",
        {"scope": "project:restart-test"},
    )
    irrelevant_node = seed.append_trace(
        "kestrel turbine paint specification uses matte slate epoxy",
        {"scope": "project:restart-test"},
    )
    seed.close()

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # --- Server #1 ---
            async with _running_http_server(db_path) as (url1, mcp1, _app1):
                health = await client.get(f"{url1}/health")
                assert health.status_code == 200
                assert health.json()["ok"] is True

                # Sessionless notification shim keeps answering 202.
                shim_resp = await client.post(
                    f"{url1}/mcp",
                    headers=_mcp_headers(),
                    json={"jsonrpc": "2.0", "method": "notifications/roots/list_changed"},
                )
                assert shim_resp.status_code == 202

                session_id = await _initialize_session(client, url1)
                recall_resp, recall_data = await _call_tool(
                    client,
                    url1,
                    session_id,
                    "memory_recall",
                    {"query": "kestrel turbine startup oil pump", "scope": "project:restart-test"},
                    request_id=2,
                )
                assert recall_resp.status_code == 200
                assert recall_data is not None
                recall_event_id = recall_data["recall_event_id"]
                delivered_ids = {item["id"] for item in recall_data["results"]}
                assert {used_node.id, irrelevant_node.id}.issubset(delivered_ids)

                # Recall event captured the HTTP mcp-session-id as transport_session_id.
                event = mcp1.memory_store.get_recall_event(recall_event_id)
                assert event is not None
                assert event.transport_session_id == session_id

            # --- Server #2 (fresh process state, same SQLite DB) ---
            async with _running_http_server(db_path) as (url2, mcp2, app2):
                sm2 = app2.state.http_session_manager
                assert session_id not in sm2._server_instances

                # Client reconnects GET /mcp SSE stream with prior mcp-session-id.
                async with client.stream(
                    "GET",
                    f"{url2}/mcp",
                    headers=_mcp_headers(
                        session_id=session_id,
                        accept="text/event-stream",
                        content_type=None,
                    ),
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    assert "text/event-stream" in sse_resp.headers.get("content-type", "")
                    assert session_id in sm2._server_instances

                    # While SSE is open, POST memory_remember with explicit feedback marks
                    # and NO caller session_id — attribution relies on transport_session_id.
                    rem_resp, rem_data = await _call_tool(
                        client,
                        url2,
                        session_id,
                        "memory_remember",
                        {
                            "content": "Verified kestrel auxiliary oil pump priming pressure.",
                            "context": {"scope": "project:restart-test"},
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

                rows = mcp2.memory_store.connection.execute(
                    "SELECT recall_event_id, node_id, mark, accepted, transport_session_id "
                    "FROM recall_feedback_marks ORDER BY id"
                ).fetchall()
                assert len(rows) == 2
                assert all(row["recall_event_id"] == recall_event_id for row in rows)
                assert all(row["accepted"] == 1 for row in rows)
                assert all(row["transport_session_id"] == session_id for row in rows)
                assert {(row["node_id"], row["mark"]) for row in rows} == {
                    (used_node.id, "used"),
                    (irrelevant_node.id, "irrelevant"),
                }

            # --- Server #3 (consecutive restart keeps rehydrated session alive) ---
            async with _running_http_server(db_path) as (url3, _mcp3, _app3):
                resp3, data3 = await _call_tool(
                    client,
                    url3,
                    session_id,
                    "memory_lookup",
                    {"node_id": used_node.id},
                    request_id=4,
                )
                assert resp3.status_code == 200
                assert data3 is not None
                assert data3["count"] == 1

    asyncio.run(scenario())


def test_concurrent_get_and_post_after_restart_creates_single_transport(
    tmp_path: Path,
) -> None:
    """Simultaneous GET SSE + POST tools/call after restart do not duplicate transports."""
    db_path = tmp_path / "race.sqlite3"
    seed = MemoryStore(db_path)
    node = seed.append_trace("concurrent reconnect probe trace", {"scope": "project:restart-test"})
    seed.close()

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with _running_http_server(db_path) as (url1, _mcp1, _app1):
                session_id = await _initialize_session(client, url1)

            async with _running_http_server(db_path) as (url2, _mcp2, app2):
                sm2 = app2.state.http_session_manager
                created_transports: list[Any] = []
                original_build = sm2._build_rehydrated_transport

                def counted_build(sid: str) -> Any:
                    transport = original_build(sid)
                    created_transports.append(transport)
                    return transport

                sm2._build_rehydrated_transport = counted_build

                sse_ready = asyncio.Event()

                async def open_sse() -> int:
                    async with client.stream(
                        "GET",
                        f"{url2}/mcp",
                        headers=_mcp_headers(
                            session_id=session_id,
                            accept="text/event-stream",
                            content_type=None,
                        ),
                    ) as resp:
                        sse_ready.set()
                        await asyncio.sleep(0.15)
                        return resp.status_code

                async def post_lookup(req_id: int) -> int:
                    resp, data = await _call_tool(
                        client,
                        url2,
                        session_id,
                        "memory_lookup",
                        {"node_id": node.id},
                        request_id=req_id,
                    )
                    assert data is not None and data["count"] == 1
                    return resp.status_code

                statuses = await asyncio.gather(
                    open_sse(),
                    post_lookup(10),
                    post_lookup(11),
                )
                assert statuses == [200, 200, 200]
                assert len(created_transports) == 1
                assert len(sm2._server_instances) == 1
                assert sm2._server_instances[session_id] is created_transports[0]

    asyncio.run(scenario())


def test_unknown_deleted_expired_and_protocol_changed_sessions_return_404(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown/forged, DELETEd (before/after restart), TTL-expired, and protocol-changed IDs get 404."""
    db_path = tmp_path / "reject.sqlite3"
    monkeypatch.setenv("LM_HTTP_SESSION_TTL_SEC", "60")

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # --- Server #1: establish sessions ---
            async with _running_http_server(db_path) as (url1, _mcp1, _app1):
                forged_id = "deadbeef" * 4
                for method in ("GET", "POST", "DELETE"):
                    headers = _mcp_headers(
                        session_id=forged_id,
                        accept="text/event-stream" if method == "GET" else "application/json, text/event-stream",
                        content_type=None if method != "POST" else "application/json",
                    )
                    kwargs: dict[str, Any] = {"headers": headers}
                    if method == "POST":
                        kwargs["json"] = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
                    resp = await client.request(method, f"{url1}/mcp", **kwargs)
                    assert resp.status_code == 404
                    assert "Session not found" in resp.text

                deleted_before_restart = await _initialize_session(client, url1)
                deleted_after_restart = await _initialize_session(client, url1)
                expired_session = await _initialize_session(client, url1)
                protocol_session = await _initialize_session(client, url1)

                # Explicit DELETE before restart removes both live transport and SQLite row.
                del_resp = await client.delete(
                    f"{url1}/mcp",
                    headers=_mcp_headers(session_id=deleted_before_restart, content_type=None),
                )
                assert del_resp.status_code == 200

                after_del = await client.post(
                    f"{url1}/mcp",
                    headers=_mcp_headers(session_id=deleted_before_restart),
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                )
                assert after_del.status_code == 404

            # Backdate expired_session beyond TTL (60s) directly in SQLite.
            conn = sqlite3.connect(str(db_path))
            stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=120)).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )
            conn.execute(
                f"UPDATE {HTTP_MCP_SESSIONS_TABLE} SET last_seen_at = ? WHERE session_id = ?",
                (stale_ts, expired_session),
            )
            conn.commit()
            conn.close()

            # --- Server #2 (same protocol): test deleted-before, deleted-after, expired ---
            async with _running_http_server(db_path) as (url2, mcp2, _app2):
                # 1. Deleted before restart -> 404 on GET/POST/DELETE.
                resp_del_before = await client.post(
                    f"{url2}/mcp",
                    headers=_mcp_headers(session_id=deleted_before_restart),
                    json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                )
                assert resp_del_before.status_code == 404
                assert "Session not found" in resp_del_before.text

                # 2. Valid persisted session receives DELETE directly after restart -> 200, then 404.
                del_after_resp = await client.delete(
                    f"{url2}/mcp",
                    headers=_mcp_headers(session_id=deleted_after_restart, content_type=None),
                )
                assert del_after_resp.status_code == 200

                second_del = await client.delete(
                    f"{url2}/mcp",
                    headers=_mcp_headers(session_id=deleted_after_restart, content_type=None),
                )
                assert second_del.status_code == 404
                assert "Session not found" in second_del.text

                post_after_del = await client.post(
                    f"{url2}/mcp",
                    headers=_mcp_headers(session_id=deleted_after_restart),
                    json={"jsonrpc": "2.0", "id": 4, "method": "tools/list"},
                )
                assert post_after_del.status_code == 404

                # 3. Expired session -> 404 and lazily deleted from SQLite.
                expired_get = await client.get(
                    f"{url2}/mcp",
                    headers=_mcp_headers(
                        session_id=expired_session,
                        accept="text/event-stream",
                        content_type=None,
                    ),
                )
                assert expired_get.status_code == 404
                assert "Session not found" in expired_get.text

                expired_row = mcp2.memory_store.connection.execute(
                    f"SELECT 1 FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = ?",
                    (expired_session,),
                ).fetchone()
                assert expired_row is None

                # Confirm protocol_session is still valid under matching protocol.
                ok_resp = await client.post(
                    f"{url2}/mcp",
                    headers=_mcp_headers(session_id=protocol_session),
                    json={"jsonrpc": "2.0", "id": 5, "method": "tools/list"},
                )
                assert ok_resp.status_code == 200

            # --- Server #3: changed instructions -> 404 ---
            def change_instructions(mcp: Any) -> None:
                mcp._mcp_server.instructions = (mcp._mcp_server.instructions or "") + "\nExtra rule."

            async with _running_http_server(
                db_path, mutate_mcp=change_instructions
            ) as (url3, _mcp3, _app3):
                for method in ("GET", "POST", "DELETE"):
                    headers = _mcp_headers(
                        session_id=protocol_session,
                        accept="text/event-stream" if method == "GET" else "application/json, text/event-stream",
                        content_type=None if method != "POST" else "application/json",
                    )
                    kwargs = {"headers": headers}
                    if method == "POST":
                        kwargs["json"] = {"jsonrpc": "2.0", "id": 6, "method": "tools/list"}
                    resp = await client.request(method, f"{url3}/mcp", **kwargs)
                    assert resp.status_code == 404
                    assert "Session not found" in resp.text

            # --- Server #4: changed visible tool surface/schema -> 404 ---
            async with _running_http_server(
                db_path, expose_operator_tools=True
            ) as (url4, _mcp4, _app4):
                resp_tools = await client.post(
                    f"{url4}/mcp",
                    headers=_mcp_headers(session_id=protocol_session),
                    json={"jsonrpc": "2.0", "id": 7, "method": "tools/list"},
                )
                assert resp_tools.status_code == 404
                assert "Session not found" in resp_tools.text

    asyncio.run(scenario())


def test_unauthorized_request_with_valid_persisted_session_returns_401(
    tmp_path: Path,
) -> None:
    """Bearer authentication runs strictly before session lookup/rehydration."""
    db_path = tmp_path / "auth.sqlite3"

    async def scenario() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with _running_http_server(db_path) as (url1, _mcp1, _app1):
                session_id = await _initialize_session(client, url1)

            async with _running_http_server(db_path) as (url2, _mcp2, app2):
                sm2 = app2.state.http_session_manager
                for bad_token in (None, "wrong-token"):
                    for method in ("GET", "POST", "DELETE"):
                        headers = _mcp_headers(
                            token=bad_token,
                            session_id=session_id,
                            accept="text/event-stream" if method == "GET" else "application/json, text/event-stream",
                            content_type=None if method != "POST" else "application/json",
                        )
                        kwargs: dict[str, Any] = {"headers": headers}
                        if method == "POST":
                            kwargs["json"] = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
                        resp = await client.request(method, f"{url2}/mcp", **kwargs)
                        assert resp.status_code == 401
                        assert session_id not in sm2._server_instances

                # Authorized client can still rehydrate the untouched session.
                ok_resp = await client.post(
                    f"{url2}/mcp",
                    headers=_mcp_headers(token=TOKEN, session_id=session_id),
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                )
                assert ok_resp.status_code == 200
                assert session_id in sm2._server_instances

    asyncio.run(scenario())


def test_readonly_store_refuses_writes_and_rehydration(tmp_path: Path) -> None:
    """Read-only SQLite store does not fail init, does not write, and refuses rehydration."""
    db_path = tmp_path / "ro.sqlite3"
    writer = MemoryStore(db_path)
    reg_rw = HttpSessionRegistry(writer)
    assert reg_rw.writable is True
    assert reg_rw.record_session("sess-ro", "digest-1") is True
    writer.close()

    ro_store = MemoryStore(db_path)
    ro_store.connection.execute("PRAGMA query_only = ON")
    try:
        reg_ro = HttpSessionRegistry(ro_store)
        assert reg_ro.writable is False
        assert reg_ro.record_session("sess-new", "digest-1") is False
        assert reg_ro.touch_session("sess-ro") is False
        assert reg_ro.delete_session("sess-ro") is False
        assert reg_ro.validate_session("sess-ro", "digest-1") is False
        assert reg_ro.validate_session("sess-ro", "digest-1", consume=True) is False
    finally:
        ro_store.close()


def test_touch_throttling_and_protocol_digest_determinism(tmp_path: Path) -> None:
    """last_seen_at writes are throttled; protocol_digest is deterministic and sensitive."""
    db_path = tmp_path / "throttle.sqlite3"
    store = MemoryStore(db_path)
    try:
        current_wall = [datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)]
        current_mono = [1000.0]

        reg = HttpSessionRegistry(
            store,
            ttl_seconds=3600.0,
            touch_interval_seconds=300.0,
            clock=lambda: current_wall[0],
            monotonic=lambda: current_mono[0],
        )
        assert reg.record_session("sess-1", "digest-a") is True
        row0 = store.connection.execute(
            f"SELECT last_seen_at FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = 'sess-1'"
        ).fetchone()
        assert row0 is not None

        # Within 300s throttle window: no SQLite write.
        current_wall[0] += timedelta(seconds=120)
        current_mono[0] += 120.0
        assert reg.needs_touch("sess-1") is False
        assert reg.touch_session("sess-1") is False
        row1 = store.connection.execute(
            f"SELECT last_seen_at FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = 'sess-1'"
        ).fetchone()
        assert row1["last_seen_at"] == row0["last_seen_at"]

        # Past 300s throttle window: SQLite last_seen_at advances.
        current_wall[0] += timedelta(seconds=200)
        current_mono[0] += 200.0
        assert reg.needs_touch("sess-1") is True
        assert reg.touch_session("sess-1") is True
        row2 = store.connection.execute(
            f"SELECT last_seen_at FROM {HTTP_MCP_SESSIONS_TABLE} WHERE session_id = 'sess-1'"
        ).fetchone()
        assert row2["last_seen_at"] > row0["last_seen_at"]
    finally:
        store.close()

    mcp_a = create_mcp_server(tmp_path / "d1.sqlite3")
    mcp_b = create_mcp_server(tmp_path / "d2.sqlite3")
    mcp_c = create_mcp_server(tmp_path / "d3.sqlite3", expose_operator_tools=True)
    try:
        digest_a = asyncio.run(compute_protocol_digest(mcp_a))
        digest_b = asyncio.run(compute_protocol_digest(mcp_b))
        digest_c = asyncio.run(compute_protocol_digest(mcp_c))
        assert digest_a == digest_b
        assert digest_a != digest_c

        mcp_b._mcp_server.instructions = (mcp_b._mcp_server.instructions or "") + "!"
        digest_b2 = asyncio.run(compute_protocol_digest(mcp_b))
        assert digest_b2 != digest_a
    finally:
        mcp_a.memory_store.close()
        mcp_b.memory_store.close()
        mcp_c.memory_store.close()

    identity = _loaded_code_identity()
    assert identity["status"] == "known"
    assert identity["digest"]
