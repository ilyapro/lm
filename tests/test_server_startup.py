"""Tests for non-blocking embedder warmup and fast HTTP socket bind on server startup."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Thread
import time
from typing import Any
import urllib.error
import urllib.request

import pytest

from living_memory import retrieval as retrieval_module
from living_memory import server as server_module
from living_memory.embeddings import LocalEmbeddingModel, _ENCODER_LOCK
from living_memory.server import (
    _SessionlessNotificationShim,
    create_mcp_server,
    run_server,
)


class _FakeMCP:
    def __init__(self, name: str, instructions: str | None = None) -> None:
        self.name = name
        self.instructions = instructions
        self.tools: dict[str, Any] = {}
        self.resources: dict[str, Any] = {}
        self.prompts: dict[str, Any] = {}

    def tool(self, func: Any | None = None, **kwargs: Any) -> Any:
        def decorate(inner: Any) -> Any:
            self.tools[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)

    def resource(self, uri: str, **_kwargs: Any) -> Any:
        def decorate(func: Any) -> Any:
            self.resources[uri] = func
            return func

        return decorate

    def prompt(self, func: Any | None = None, **kwargs: Any) -> Any:
        def decorate(inner: Any) -> Any:
            self.prompts[str(kwargs.get("name") or inner.__name__)] = inner
            return inner

        return decorate if func is None else decorate(func)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_mcp(
    url: str,
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2025-06-18",
    }
    if session_id is not None:
        headers["mcp-session-id"] = session_id
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, resp_headers, body


def _parse_rpc_body(body: str) -> dict[str, Any]:
    text = body.strip()
    if text.startswith("{"):
        return json.loads(text)
    messages = []
    for line in text.splitlines():
        if line.startswith("data:"):
            raw = line[len("data:") :].strip()
            if raw:
                messages.append(json.loads(raw))
    assert messages, f"empty SSE response: {body!r}"
    return messages[-1]


def test_create_mcp_server_does_not_block_on_slow_warmup_and_reuses_shared_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """create_mcp_server() returns immediately while warming the shared embedder in a daemon thread."""

    warmup_entered = Event()
    release_warmup = Event()
    constructed: list[LocalEmbeddingModel] = []
    warmed: list[LocalEmbeddingModel] = []

    class _BarrierEmbedder(LocalEmbeddingModel):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, backend="auto", **kwargs)
            constructed.append(self)

        def warmup(self) -> None:
            warmed.append(self)
            warmup_entered.set()
            assert release_warmup.wait(timeout=5.0), "warmup barrier was not released"

    monkeypatch.setattr(retrieval_module, "LocalEmbeddingModel", _BarrierEmbedder)

    started = time.perf_counter()
    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=_FakeMCP)
    elapsed = time.perf_counter() - started

    try:
        assert elapsed < 2.0
        assert len(constructed) == 1, "must not create a second throwaway LocalEmbeddingModel"
        assert mcp.embedder_warmup_thread is not None
        assert mcp.embedder_warmup_thread.daemon is True
        assert warmup_entered.wait(timeout=5.0)
        assert not mcp.embedder_warmup_done.is_set()
        assert warmed == constructed
    finally:
        release_warmup.set()

    assert mcp.embedder_warmup_done.wait(timeout=5.0)
    mcp.embedder_warmup_thread.join(timeout=5.0)
    assert not mcp.embedder_warmup_thread.is_alive()


def test_create_mcp_server_skips_warmup_thread_for_hash_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hash backend sets embedder_warmup_done synchronously without spawning a thread."""

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    warmup_called = Event()
    monkeypatch.setattr(LocalEmbeddingModel, "warmup", lambda self: warmup_called.set())

    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=_FakeMCP)

    assert mcp.embedder_warmup_thread is None
    assert mcp.embedder_warmup_done.is_set()
    assert not warmup_called.is_set()


def test_background_warmup_exception_is_logged_and_completes_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An exception inside background warmup logs a warning and still sets embedder_warmup_done."""

    class _FailingEmbedder(LocalEmbeddingModel):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, backend="auto", **kwargs)

        def warmup(self) -> None:
            raise RuntimeError("simulated warmup failure")

    monkeypatch.setattr(retrieval_module, "LocalEmbeddingModel", _FailingEmbedder)

    with caplog.at_level(logging.WARNING, logger="living_memory.server"):
        mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=_FakeMCP)
        assert mcp.embedder_warmup_done.wait(timeout=5.0)
        assert mcp.embedder_warmup_thread is not None
        mcp.embedder_warmup_thread.join(timeout=5.0)

    assert any("background embedding warmup failed" in rec.getMessage() for rec in caplog.records)


def test_concurrent_remember_and_recall_serialize_cleanly_during_active_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """memory_remember and memory_recall invoked while warmup holds _ENCODER_LOCK wait and succeed."""

    warmup_entered = Event()
    release_warmup = Event()
    timeline: list[str] = []

    class _LockedSlowWarmupEmbedder(LocalEmbeddingModel):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, backend="auto", **kwargs)

        def _sentence_transformer(self) -> Any | None:
            # Stay lightweight (hash fallback vector) while exercising real _ENCODER_LOCK serialization.
            return None

        def warmup(self) -> None:
            with _ENCODER_LOCK:
                timeline.append("warmup_start")
                warmup_entered.set()
                assert release_warmup.wait(timeout=5.0)
                timeline.append("warmup_end")

    monkeypatch.setattr(retrieval_module, "LocalEmbeddingModel", _LockedSlowWarmupEmbedder)

    mcp = create_mcp_server(tmp_path / "memory.sqlite3", mcp_factory=_FakeMCP)
    assert warmup_entered.wait(timeout=5.0)

    remember_out: dict[str, Any] = {}
    recall_out: dict[str, Any] = {}
    errors: list[BaseException] = []

    def do_remember() -> None:
        try:
            res = mcp.tools["memory_remember"](
                "orbital calibration telemetry uses dual manifold lock",
                {"scope": "project:race"},
            )
            timeline.append("remember_done")
            remember_out["result"] = res
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            errors.append(exc)

    def do_recall() -> None:
        try:
            res = mcp.tools["memory_recall"](
                "orbital calibration telemetry",
                scope="project:race",
            )
            timeline.append("recall_done")
            recall_out["result"] = res
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            errors.append(exc)

    t_remember = Thread(target=do_remember, daemon=True)
    t_recall = Thread(target=do_recall, daemon=True)
    t_remember.start()
    t_recall.start()

    # Neither tool should have finished while warmup still holds _ENCODER_LOCK.
    time.sleep(0.1)
    assert not remember_out and not recall_out

    release_warmup.set()
    t_remember.join(timeout=5.0)
    t_recall.join(timeout=5.0)
    assert mcp.embedder_warmup_done.wait(timeout=5.0)

    assert not errors, f"concurrent calls raised: {errors!r}"
    assert timeline[0] == "warmup_start"
    assert timeline[1] == "warmup_end"
    assert remember_out["result"]["node"]["scope"] == "project:race"
    assert "results" in recall_out["result"]

    # After remember completed, a recall must see the stored trace cleanly.
    verified = mcp.tools["memory_recall"](
        "orbital calibration telemetry",
        scope="project:race",
    )
    assert verified["count"] >= 1
    assert remember_out["result"]["node"]["id"] in {r["id"] for r in verified["results"]}


@pytest.mark.parametrize("transport", ["stdio", "http"])
def test_run_server_passes_show_banner_false_and_preserves_http_middleware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """run_server() passes show_banner=False on stdio and http, keeping _SessionlessNotificationShim."""

    captured: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _RecordingMCP:
        def run(self, transport: str | None = None, show_banner: bool | None = None, **kwargs: Any) -> None:
            call_kwargs = dict(kwargs)
            if transport is not None:
                call_kwargs["transport"] = transport
            if show_banner is not None:
                call_kwargs["show_banner"] = show_banner
            captured.append(((), call_kwargs))

    monkeypatch.setattr(server_module, "create_mcp_server", lambda **kwargs: _RecordingMCP())

    run_server(
        db_path=tmp_path / "memory.sqlite3",
        transport=transport,
        host="127.0.0.1",
        port=8765,
    )

    assert len(captured) == 1
    _, kwargs = captured[0]
    assert kwargs["show_banner"] is False
    if transport == "stdio":
        assert kwargs == {"show_banner": False}
    else:
        assert kwargs["transport"] == "http"
        assert kwargs["host"] == "127.0.0.1"
        assert kwargs["port"] == 8765
        middleware = kwargs.get("middleware")
        assert middleware and any(
            getattr(m, "cls", None) is _SessionlessNotificationShim for m in middleware
        )


def test_run_server_skips_show_banner_for_fake_mcp_without_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fake MCP implementations whose run() does not accept show_banner remain compatible."""

    called: list[dict[str, Any]] = []

    class _LegacyFakeMCP:
        def run(self) -> None:
            called.append({"ok": True})

    monkeypatch.setattr(server_module, "create_mcp_server", lambda **kwargs: _LegacyFakeMCP())

    run_server(db_path=tmp_path / "memory.sqlite3", transport="stdio")
    assert called == [{"ok": True}]


def test_run_server_real_fastmcp_does_not_call_log_server_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real FastMCP invoked via run_server() must never trigger log_server_banner / PyPI check."""

    fastmcp = pytest.importorskip("fastmcp")
    import uvicorn

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")

    transport_mod = sys.modules[fastmcp.FastMCP.run_http_async.__module__]
    banner_calls: list[Any] = []
    if hasattr(transport_mod, "log_server_banner"):
        monkeypatch.setattr(
            transport_mod,
            "log_server_banner",
            lambda *args, **kwargs: banner_calls.append((args, kwargs)),
        )
    try:
        import fastmcp.utilities.cli as fastmcp_cli_mod

        if hasattr(fastmcp_cli_mod, "log_server_banner"):
            monkeypatch.setattr(
                fastmcp_cli_mod,
                "log_server_banner",
                lambda *args, **kwargs: banner_calls.append((args, kwargs)),
            )
    except ImportError:
        pass

    served: list[tuple[str, int]] = []

    async def _fake_serve(self: Any, sockets: Any = None) -> None:
        served.append((self.config.host, self.config.port))

    monkeypatch.setattr(uvicorn.Server, "serve", _fake_serve)

    run_server(
        db_path=tmp_path / "memory.sqlite3",
        transport="http",
        host="127.0.0.1",
        port=18765,
    )

    assert served == [("127.0.0.1", 18765)]
    assert banner_calls == [], "show_banner=False must skip log_server_banner completely"


def test_http_subprocess_serves_health_and_initialize_before_warmup_finishes(
    tmp_path: Path,
) -> None:
    """A real HTTP server process answers /health 200 and MCP initialize while warmup is blocked."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    port = _free_port()
    db_path = tmp_path / "http_startup.sqlite3"
    started_flag = tmp_path / "warmup_started"
    release_flag = tmp_path / "warmup_release"
    finished_flag = tmp_path / "warmup_finished"

    harness = (
        "from pathlib import Path\n"
        "import time\n"
        "from living_memory.embeddings import LocalEmbeddingModel, _ENCODER_LOCK\n"
        "from living_memory.storage import MemoryStore\n"
        "from living_memory.server import run_server\n"
        f"db_path = Path({str(db_path)!r})\n"
        f"started_flag = Path({str(started_flag)!r})\n"
        f"release_flag = Path({str(release_flag)!r})\n"
        f"finished_flag = Path({str(finished_flag)!r})\n"
        "with MemoryStore(db_path) as s:\n"
        "    s.append_trace('fast bind calibration trace for startup test', {'scope': 'project:fastbind'})\n"
        "def _slow_warmup(self):\n"
        "    with _ENCODER_LOCK:\n"
        "        started_flag.write_text('started', encoding='utf-8')\n"
        "        deadline = time.monotonic() + 20.0\n"
        "        while not release_flag.exists() and time.monotonic() < deadline:\n"
        "            time.sleep(0.02)\n"
        "        finished_flag.write_text('finished', encoding='utf-8')\n"
        "LocalEmbeddingModel._sentence_transformer = lambda self: None\n"
        "LocalEmbeddingModel.warmup = _slow_warmup\n"
        f"run_server(db_path=db_path, transport='http', host='127.0.0.1', port={port})\n"
    )

    env = dict(os.environ)
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "auto"
    env.pop("LM_AUTH_TOKEN", None)

    proc = subprocess.Popen(
        [sys.executable, "-c", harness],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        # 1. /health must return 200 OK while warmup is still blocked!
        health_ok = False
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(f"server exited early rc={proc.returncode}\n{out}\n{err}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("ok") is True:
                        health_ok = True
                        break
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(0.02)

        assert health_ok, "/health did not return 200 OK while warmup was blocked"

        # Wait briefly for background warmup thread to reach the barrier if not already there.
        barrier_deadline = time.monotonic() + 5.0
        while not started_flag.exists() and time.monotonic() < barrier_deadline:
            time.sleep(0.02)
        assert started_flag.exists(), "background warmup did not start"
        assert not finished_flag.exists(), "warmup should still be blocked"

        # 2. MCP initialize must succeed while warmup is STILL blocked!
        init_status, init_headers, init_body = _post_mcp(
            f"{base_url}/mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "startup-test", "version": "1"},
                },
            },
        )
        assert init_status == 200
        session_id = init_headers.get("mcp-session-id")
        assert session_id
        init_rpc = _parse_rpc_body(init_body)
        assert "result" in init_rpc
        assert not finished_flag.exists(), "initialize succeeded while warmup remained blocked"

        # 3. Release warmup and confirm memory_recall works cleanly.
        release_flag.write_text("go", encoding="utf-8")
        notif_status, _, _ = _post_mcp(
            f"{base_url}/mcp",
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            session_id=session_id,
        )
        assert notif_status in (200, 202)

        recall_status, _, recall_body = _post_mcp(
            f"{base_url}/mcp",
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {
                        "query": "fast bind calibration",
                        "scope": "project:fastbind",
                    },
                },
            },
            session_id=session_id,
        )
        assert recall_status == 200
        recall_rpc = _parse_rpc_body(recall_body)
        assert "result" in recall_rpc and not recall_rpc["result"].get("isError")
        assert finished_flag.exists()
    finally:
        release_flag.write_text("go", encoding="utf-8")
        proc.terminate()
        try:
            _, stderr_text = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_text = proc.communicate(timeout=5)

    assert "FastMCP" not in stderr_text or "╭" not in stderr_text, (
        f"FastMCP banner must be suppressed, got stderr:\n{stderr_text}"
    )


def test_suppress_routine_access_log_filter_drops_2xx_and_keeps_errors() -> None:
    flt = server_module._SuppressRoutineAccessLogFilter()

    def make_record(status: int, *, level: int = logging.INFO) -> logging.LogRecord:
        return logging.LogRecord(
            name="uvicorn.access",
            level=level,
            pathname="uvicorn",
            lineno=1,
            msg='%s - "%s %s HTTP/%s" %d',
            args=("127.0.0.1:1234", "POST", "/mcp", "1.1", status),
            exc_info=None,
        )

    assert flt.filter(make_record(200)) is False
    assert flt.filter(make_record(202)) is False
    assert flt.filter(make_record(204)) is False
    assert flt.filter(make_record(301)) is True
    assert flt.filter(make_record(400)) is True
    assert flt.filter(make_record(401)) is True
    assert flt.filter(make_record(500)) is True
    assert flt.filter(make_record(200, level=logging.WARNING)) is True
    non_standard = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="uvicorn",
        lineno=1,
        msg="unexpected access message",
        args=(),
        exc_info=None,
    )
    assert flt.filter(non_standard) is True


def test_build_uvicorn_config_composes_access_log_with_tls() -> None:
    default_cfg = server_module._build_uvicorn_config(None, None)
    assert default_cfg["access_log"] is True
    assert "log_config" in default_cfg
    assert "suppress_routine_2xx" in default_cfg["log_config"]["filters"]
    assert "ssl_certfile" not in default_cfg

    tls_and_errors = server_module._build_uvicorn_config(
        "/tmp/cert.pem", "/tmp/key.pem", access_log="errors"
    )
    assert tls_and_errors["ssl_certfile"] == "/tmp/cert.pem"
    assert tls_and_errors["ssl_keyfile"] == "/tmp/key.pem"
    assert tls_and_errors["access_log"] is True
    assert "suppress_routine_2xx" in tls_and_errors["log_config"]["filters"]

    tls_and_off = server_module._build_uvicorn_config(
        "/tmp/cert.pem", "/tmp/key.pem", access_log="off"
    )
    assert tls_and_off == {
        "ssl_certfile": "/tmp/cert.pem",
        "ssl_keyfile": "/tmp/key.pem",
        "access_log": False,
    }

    all_cfg = server_module._build_uvicorn_config(None, None, access_log="all")
    assert all_cfg == {"access_log": True}

    with pytest.raises(ValueError, match="Invalid access log mode"):
        server_module._build_uvicorn_config(None, None, access_log="verbose")

    with pytest.raises(ValueError, match="TLS needs both"):
        server_module._build_uvicorn_config("/tmp/cert.pem", None, access_log="off")


def test_main_access_log_cli_overrides_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(server_module, "run_server", lambda **kw: seen.append(kw))
    monkeypatch.setenv("LM_ACCESS_LOG", "off")

    assert server_module.main([str(tmp_path / "m.sqlite3"), "--transport", "http"]) == 0
    assert seen[-1]["access_log"] == "off"

    assert (
        server_module.main(
            [str(tmp_path / "m.sqlite3"), "--transport", "http", "--access-log", "all"]
        )
        == 0
    )
    assert seen[-1]["access_log"] == "all"


@pytest.mark.parametrize("mode", ["errors", "off", "all"])
def test_live_http_access_log_modes_preserve_startup_and_control_2xx_noise(
    tmp_path: Path, mode: str
) -> None:
    """Real uvicorn subprocess respects errors/off/all access-log modes."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    port = _free_port()
    db_path = tmp_path / f"access-{mode}.sqlite3"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    env["LM_AUTH_TOKEN"] = "access-log-test-token"
    env.pop("LM_ACCESS_LOG", None)

    cmd = [
        sys.executable,
        "-m",
        "living_memory.server",
        "--db",
        str(db_path),
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if mode != "errors":
        cmd += ["--access-log", mode]

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 15.0
        ready = False
        while time.monotonic() < deadline:
            assert proc.poll() is None, f"server exited early: {proc.stderr.read()}"
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.05)
        assert ready, "/health did not become ready"

        # Trigger one routine 200 and one 401 unauthorized error.
        with urllib.request.urlopen(f"{base_url}/health?probe=routine", timeout=2.0) as resp:
            assert resp.status == 200
        with pytest.raises(urllib.error.HTTPError) as err_info:
            urllib.request.urlopen(f"{base_url}/admin/info", timeout=2.0)
        assert err_info.value.code == 401
        time.sleep(0.1)
    finally:
        proc.terminate()
        try:
            stdout_text, stderr_text = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout_text, stderr_text = proc.communicate(timeout=5)

    combined = stdout_text + "\n" + stderr_text
    # Startup / lifecycle logs remain visible in every mode.
    assert "Uvicorn running on" in combined or "Application startup complete" in combined

    if mode == "errors":
        assert "/health?probe=routine" not in combined
        assert '"GET /admin/info HTTP/1.1" 401' in combined
    elif mode == "off":
        assert "/health?probe=routine" not in combined
        assert '"GET /admin/info HTTP/1.1" 401' not in combined
    else:
        assert "/health?probe=routine" in combined
        assert '"GET /admin/info HTTP/1.1" 401' in combined


def test_server_lifespan_bounds_anyio_thread_limiter_and_restores_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FastMCP server lifespan caps anyio's default thread limiter and restores it on shutdown."""

    anyio = pytest.importorskip("anyio")
    pytest.importorskip("fastmcp")
    import asyncio

    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    monkeypatch.delenv("LM_ANYIO_THREAD_LIMIT", raising=False)

    async def exercise(expected_limit: int) -> tuple[float, float, float, list[int]]:
        mcp = create_mcp_server(tmp_path / f"limiter-{expected_limit}.sqlite3")
        before = anyio.to_thread.current_default_thread_limiter().total_tokens
        async with mcp._lifespan_manager():
            during = anyio.to_thread.current_default_thread_limiter().total_tokens
            # Concurrent sync tasks exceeding the limiter still complete cleanly.
            results = await asyncio.gather(
                *[anyio.to_thread.run_sync(lambda idx=i: idx * 2) for i in range(expected_limit + 4)]
            )
        after = anyio.to_thread.current_default_thread_limiter().total_tokens
        mcp.memory_store.close()
        return before, during, after, list(results)

    before, during, after, results = asyncio.run(exercise(server_module.DEFAULT_ANYIO_THREAD_LIMIT))
    assert during == server_module.DEFAULT_ANYIO_THREAD_LIMIT
    assert after == before
    assert results == [i * 2 for i in range(server_module.DEFAULT_ANYIO_THREAD_LIMIT + 4)]

    # Explicit LM_ANYIO_THREAD_LIMIT override is respected.
    monkeypatch.setenv("LM_ANYIO_THREAD_LIMIT", "4")
    before_ov, during_ov, after_ov, results_ov = asyncio.run(exercise(4))
    assert during_ov == 4
    assert after_ov == before_ov
    assert results_ov == [i * 2 for i in range(8)]

    # Invalid value warns and falls back to DEFAULT_ANYIO_THREAD_LIMIT.
    monkeypatch.setenv("LM_ANYIO_THREAD_LIMIT", "0")
    with caplog.at_level(logging.WARNING, logger="living_memory.server"):
        assert server_module._resolve_anyio_thread_limit() == server_module.DEFAULT_ANYIO_THREAD_LIMIT
    assert any("LM_ANYIO_THREAD_LIMIT" in rec.getMessage() for rec in caplog.records)


def test_configure_non_tty_progress_bars_suppresses_non_tty_and_preserves_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-TTY stderr disables HF/transformers/tqdm progress bars; TTY and explicit overrides stay untouched."""

    from types import SimpleNamespace
    from living_memory import embeddings as embeddings_module

    monkeypatch.delenv("TQDM_DISABLE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)

    hf_disabled: list[bool] = []
    t_disabled: list[bool] = []
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.utils",
        SimpleNamespace(disable_progress_bars=lambda: hf_disabled.append(True)),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.utils.logging",
        SimpleNamespace(disable_progress_bar=lambda: t_disabled.append(True)),
    )

    # Interactive TTY stderr: leave progress bars enabled.
    monkeypatch.setattr(sys, "stderr", SimpleNamespace(isatty=lambda: True))
    assert embeddings_module.configure_non_tty_progress_bars() is False
    assert "TQDM_DISABLE" not in os.environ
    assert "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ
    assert hf_disabled == []
    assert t_disabled == []

    # Non-TTY stderr: disable progress bars and call module helpers.
    monkeypatch.setattr(sys, "stderr", SimpleNamespace(isatty=lambda: False))
    assert embeddings_module.configure_non_tty_progress_bars() is True
    assert os.environ["TQDM_DISABLE"] == "1"
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    assert hf_disabled == [True]
    assert t_disabled == [True]

    # Explicit operator override (0) is respected.
    monkeypatch.setenv("TQDM_DISABLE", "0")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    hf_disabled.clear()
    t_disabled.clear()
    assert embeddings_module.configure_non_tty_progress_bars() is True
    assert os.environ["TQDM_DISABLE"] == "0"
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "0"
    assert hf_disabled == []
    assert t_disabled == []


def test_non_tty_warmup_emits_no_tqdm_progress_bar_to_stderr() -> None:
    """Subprocess warmup with non-TTY stderr emits no 'Loading weights:' or CR progress bar bytes."""

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env.pop("LIVING_MEMORY_EMBEDDING_BACKEND", None)
    env.pop("TQDM_DISABLE", None)
    env.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)

    code = (
        "from living_memory.embeddings import LocalEmbeddingModel\n"
        "LocalEmbeddingModel().warmup()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert b"Loading weights:" not in proc.stderr
    assert b"\r" not in proc.stderr
