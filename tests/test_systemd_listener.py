"""Tests for systemd FDSTORE HTTP listening-socket handoff across restarts."""

from __future__ import annotations

import array
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
from threading import Thread
import time
from typing import Any
import urllib.error
import urllib.request

import pytest

from living_memory import server as server_module
from living_memory import systemd_listener as sl
from living_memory.storage import MemoryStore

pytestmark = pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX") or not hasattr(socket, "SCM_RIGHTS"),
    reason="requires POSIX AF_UNIX and SCM_RIGHTS",
)

PROTOCOL_VERSION = "2025-06-18"
AUTH_TOKEN = "systemd-fdstore-test-token-abc123"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _bind_loopback_listener(host: str = "127.0.0.1", port: int = 0) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((host, port))
    sock.listen(64)
    return sock


class _MockNotifyServer:
    """In-test AF_UNIX SOCK_DGRAM receiver emulating systemd's NOTIFY_SOCKET."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(path))
        self.sock.settimeout(5.0)
        self.received_fds: list[int] = []

    def recv(self, timeout: float = 5.0) -> tuple[str, list[int]]:
        self.sock.settimeout(timeout)
        fds = array.array("i")
        msg, ancdata, _flags, _addr = self.sock.recvmsg(
            4096, socket.CMSG_SPACE(16 * fds.itemsize)
        )
        for cmsg_level, cmsg_type, cmsg_data in ancdata:
            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                fds.frombytes(
                    cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)]
                )
        got = list(fds)
        self.received_fds.extend(got)
        return msg.decode("utf-8", errors="replace"), got

    def close(self) -> None:
        for fd in self.received_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.received_fds.clear()
        self.sock.close()
        try:
            self.path.unlink()
        except OSError:
            pass


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_context) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, resp_headers, body


def _parse_rpc_body(body: str) -> dict[str, Any]:
    text = body.strip()
    if text.startswith("{"):
        return json.loads(text)
    messages: list[dict[str, Any]] = []
    for line in text.splitlines():
        if line.startswith("data:"):
            raw = line[len("data:") :].strip()
            if raw:
                messages.append(json.loads(raw))
    assert messages, f"empty SSE response: {body!r}"
    return messages[-1]


def _mcp_headers(
    *,
    token: str | None = AUTH_TOKEN,
    session_id: str | None = None,
) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": PROTOCOL_VERSION,
    }
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if session_id is not None:
        headers["mcp-session-id"] = session_id
    return headers


def _wait_for_health(
    base_url: str,
    proc: subprocess.Popen[str],
    *,
    timeout: float = 15.0,
    ssl_context: ssl.SSLContext | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise AssertionError(
                f"server exited early rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        try:
            status, _, body = _http_json(
                f"{base_url}/health", timeout=2.0, ssl_context=ssl_context
            )
            if status == 200:
                data = json.loads(body)
                if data.get("ok") is True:
                    return data
        except (urllib.error.URLError, ConnectionError, OSError, ValueError):
            time.sleep(0.05)
    raise AssertionError(f"/health did not become ready on {base_url}")


def _spawn_with_listen_fd(
    cmd: list[str],
    *,
    env: dict[str, str],
    listen_fd: int,
    fd_name: str = sl.LISTENER_FD_NAME,
) -> subprocess.Popen[str]:
    """Spawn a child process with ``listen_fd`` placed at fd 3 and LISTEN_* set."""

    dup_fd = os.dup(listen_fd)
    trampoline = (
        "import json, os, sys\n"
        "src_fd = int(sys.argv[1])\n"
        "fd_name = sys.argv[2]\n"
        "target_cmd = json.loads(sys.argv[3])\n"
        "if src_fd != 3:\n"
        "    os.dup2(src_fd, 3)\n"
        "    os.close(src_fd)\n"
        "os.set_inheritable(3, True)\n"
        "os.environ['LISTEN_PID'] = str(os.getpid())\n"
        "os.environ['LISTEN_FDS'] = '1'\n"
        "os.environ['LISTEN_FDNAMES'] = fd_name\n"
        "os.execv(target_cmd[0], target_cmd)\n"
    )
    try:
        return subprocess.Popen(
            [sys.executable, "-c", trampoline, str(dup_fd), fd_name, json.dumps(cmd)],
            env=dict(env),
            pass_fds=(dup_fd,),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    finally:
        os.close(dup_fd)


def test_fdstore_capacity_and_notify_address_validation() -> None:
    assert sl.fdstore_capacity({}) == 0
    assert sl.fdstore_capacity({"FDSTORE": "1"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "/run/user/1000/systemd/notify"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "relative/sock", "FDSTORE": "1"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "/", "FDSTORE": "1"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "@", "FDSTORE": "1"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "/run/notify", "FDSTORE": "0"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "/run/notify", "FDSTORE": "-2"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "/run/notify", "FDSTORE": "abc"}) == 0
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "/run/notify", "FDSTORE": "1"}) == 1
    assert sl.fdstore_capacity({"NOTIFY_SOCKET": "@abstract/notify", "FDSTORE": "4"}) == 4
    assert sl._notify_socket_address({"NOTIFY_SOCKET": "@abstract/notify"}) == "\0abstract/notify"


def test_claim_inherited_listeners_enforces_pid_ownership_and_fdname() -> None:
    sock = _bind_loopback_listener("127.0.0.1", 0)
    try:
        port = sock.getsockname()[1]
        fd = sock.fileno()

        # Wrong LISTEN_PID: leaves env and fd completely untouched.
        wrong_pid_env = {
            "LISTEN_PID": str(os.getpid() + 999999),
            "LISTEN_FDS": "1",
            "LISTEN_FDNAMES": sl.LISTENER_FD_NAME,
        }
        assert sl.claim_inherited_listeners("127.0.0.1", port, env=wrong_pid_env, fd_start=fd) == []
        assert "LISTEN_PID" in wrong_pid_env
        assert sock.getsockname()[1] == port  # still open

        # Foreign FDNAME: consumes LISTEN_* for this PID, but does not adopt or close foreign fd.
        foreign_env = {
            "LISTEN_PID": str(os.getpid()),
            "LISTEN_FDS": "1",
            "LISTEN_FDNAMES": "unrelated-socket",
        }
        assert sl.claim_inherited_listeners("127.0.0.1", port, env=foreign_env, fd_start=fd) == []
        assert "LISTEN_PID" not in foreign_env
        assert sock.getsockname()[1] == port  # still open
    finally:
        sock.close()


def test_claim_inherited_listeners_adopts_exact_match_and_sets_cloexec_nonblocking() -> None:
    raw = _bind_loopback_listener("127.0.0.1", 0)
    port = raw.getsockname()[1]
    dup_fd = os.dup(raw.fileno())
    os.set_inheritable(dup_fd, True)
    raw.close()

    env = {
        "LISTEN_PID": str(os.getpid()),
        "LISTEN_FDS": "1",
        "LISTEN_FDNAMES": sl.LISTENER_FD_NAME,
    }
    claimed = sl.claim_inherited_listeners("127.0.0.1", port, env=env, fd_start=dup_fd)
    try:
        assert len(claimed) == 1
        assert "LISTEN_PID" not in env
        assert "LISTEN_FDS" not in env
        assert "LISTEN_FDNAMES" not in env
        assert claimed[0].getsockname() == ("127.0.0.1", port)
        assert os.get_inheritable(claimed[0].fileno()) is False
        assert claimed[0].getblocking() is False
    finally:
        for item in claimed:
            item.close()


def test_claim_inherited_listeners_rejects_mismatched_address_port_type_and_non_listening(
    tmp_path: Path,
) -> None:
    notify = _MockNotifyServer(tmp_path / "notify.sock")
    try:
        def _run_reject_case(fd: int, host: str, port: int) -> None:
            env = {
                "LISTEN_PID": str(os.getpid()),
                "LISTEN_FDS": "1",
                "LISTEN_FDNAMES": sl.LISTENER_FD_NAME,
                "NOTIFY_SOCKET": str(notify.path),
            }
            claimed = sl.claim_inherited_listeners(host, port, env=env, fd_start=fd)
            assert claimed == []
            msg, recv_fds = notify.recv(timeout=2.0)
            assert "FDSTOREREMOVE=1" in msg
            assert f"FDNAME={sl.LISTENER_FD_NAME}" in msg
            assert recv_fds == []
            # Rejected fd must be closed in this process.
            with pytest.raises(OSError):
                os.fstat(fd)

        # 1. Wrong port.
        s_port = _bind_loopback_listener("127.0.0.1", 0)
        bound_port = s_port.getsockname()[1]
        fd_port = os.dup(s_port.fileno())
        s_port.close()
        _run_reject_case(fd_port, "127.0.0.1", bound_port + 1 if bound_port < 65535 else bound_port - 1)

        # 2. Loopback boundary violation: bound to 0.0.0.0 when configured for 127.0.0.1.
        s_wild = _bind_loopback_listener("0.0.0.0", 0)
        wild_port = s_wild.getsockname()[1]
        fd_wild = os.dup(s_wild.fileno())
        s_wild.close()
        _run_reject_case(fd_wild, "127.0.0.1", wild_port)

        # 3. Non-listening TCP socket (bound, listen() never called).
        s_nolisten = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s_nolisten.bind(("127.0.0.1", 0))
        nolisten_port = s_nolisten.getsockname()[1]
        fd_nolisten = os.dup(s_nolisten.fileno())
        s_nolisten.close()
        _run_reject_case(fd_nolisten, "127.0.0.1", nolisten_port)

        # 4. UDP socket instead of TCP stream socket.
        s_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s_udp.bind(("127.0.0.1", 0))
        udp_port = s_udp.getsockname()[1]
        fd_udp = os.dup(s_udp.fileno())
        s_udp.close()
        _run_reject_case(fd_udp, "127.0.0.1", udp_port)

        # 5. Non-socket file descriptor (pipe read end).
        r_fd, w_fd = os.pipe()
        os.close(w_fd)
        _run_reject_case(r_fd, "127.0.0.1", _free_port())

        # 6. Ephemeral port=0 must never adopt a fixed stored listener.
        s_zero = _bind_loopback_listener("127.0.0.1", 0)
        fd_zero = os.dup(s_zero.fileno())
        s_zero.close()
        _run_reject_case(fd_zero, "127.0.0.1", 0)
    finally:
        notify.close()


def test_clear_stored_listeners_for_exec_sends_fdstoreremove(tmp_path: Path) -> None:
    notify = _MockNotifyServer(tmp_path / "notify.sock")
    old_sock = sl._ACTIVE_NOTIFY_SOCKET
    try:
        sl._ACTIVE_NOTIFY_SOCKET = str(notify.path)
        sl._ACTIVE_FD_NAME = sl.LISTENER_FD_NAME
        assert sl.clear_stored_listeners_for_exec() is True
        msg, fds = notify.recv(timeout=2.0)
        assert "FDSTOREREMOVE=1" in msg
        assert f"FDNAME={sl.LISTENER_FD_NAME}" in msg
        assert fds == []
        # Second call is a no-op once cleared.
        assert sl.clear_stored_listeners_for_exec() is False
    finally:
        sl._ACTIVE_NOTIFY_SOCKET = old_sock
        notify.close()


def test_stdio_transport_ignores_fdstore_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[bool] = []

    class _FakeStdioMCP:
        def run(self, **kwargs: Any) -> None:
            called.append(True)

    monkeypatch.setenv("FDSTORE", "1")
    monkeypatch.setenv("NOTIFY_SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.setattr(server_module, "create_mcp_server", lambda **kwargs: _FakeStdioMCP())

    server_module.run_server(db_path=tmp_path / "stdio.sqlite3", transport="stdio")
    assert called == [True]


def test_http_restart_serves_connection_opened_during_downtime_window_exactly_once(
    tmp_path: Path,
) -> None:
    """Real living_memory.server cold start -> FDSTORE -> restart with queued MCP write."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    port = _free_port()
    db_path = tmp_path / "fdstore_restart.sqlite3"
    notify = _MockNotifyServer(tmp_path / "notify.sock")
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    env["LM_AUTH_TOKEN"] = AUTH_TOKEN
    env["NOTIFY_SOCKET"] = str(notify.path)
    env["FDSTORE"] = "1"
    env.pop("LISTEN_PID", None)
    env.pop("LISTEN_FDS", None)
    env.pop("LISTEN_FDNAMES", None)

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
        "--default-scope",
        "project:fdstore-e2e",
    ]

    proc1 = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc2: subprocess.Popen[str] | None = None
    stored_fd: int | None = None
    try:
        health1 = _wait_for_health(base_url, proc1)
        boot1 = health1["boot_id"]

        # Cold start must store exactly 1 listening socket fd in systemd's fdstore.
        msg, fds = notify.recv(timeout=5.0)
        assert "FDSTORE=1" in msg
        assert f"FDNAME={sl.LISTENER_FD_NAME}" in msg
        assert len(fds) == 1
        stored_fd = fds[0]

        # Initialize a real Streamable HTTP MCP session on server #1.
        status, headers, body = _http_json(
            f"{base_url}/mcp",
            method="POST",
            headers=_mcp_headers(),
            payload={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "fdstore-test", "version": "1.0"},
                },
            },
        )
        assert status == 200
        session_id = headers.get("mcp-session-id")
        assert session_id
        assert "result" in _parse_rpc_body(body)

        notif_status, _, _ = _http_json(
            f"{base_url}/mcp",
            method="POST",
            headers=_mcp_headers(session_id=session_id),
            payload={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif_status in (200, 202)

        # Verify bearer auth is enforced before restart.
        with pytest.raises(urllib.error.HTTPError) as auth_err:
            _http_json(
                f"{base_url}/admin/info",
                headers={"Authorization": "Bearer wrong-token"},
            )
        assert auth_err.value.code == 401

        # Stop server #1 completely while only notify (simulating systemd) holds stored_fd!
        proc1.terminate()
        out1, err1 = proc1.communicate(timeout=10)
        assert "Uvicorn running on http://127.0.0.1:" in (out1 + err1)

        # Controlled downtime window: ZERO server process is running right now!
        # Open ONE new HTTP MCP connection (memory_remember) during this window.
        queued_result: dict[str, Any] = {}
        queued_error: list[BaseException] = []
        unique_marker = "queued-during-restart-window-exactly-once-7391"

        def _send_during_window() -> None:
            try:
                st, _hdrs, resp_body = _http_json(
                    f"{base_url}/mcp",
                    method="POST",
                    headers=_mcp_headers(session_id=session_id),
                    payload={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_remember",
                            "arguments": {
                                "content": unique_marker,
                                "context": {"scope": "project:fdstore-e2e"},
                            },
                        },
                    },
                    timeout=20.0,
                )
                queued_result["status"] = st
                queued_result["rpc"] = _parse_rpc_body(resp_body)
            except BaseException as exc:
                queued_error.append(exc)

        client_thread = Thread(target=_send_during_window, daemon=True)
        client_thread.start()
        # Keep the connection sitting in the kernel accept queue with no server alive.
        time.sleep(0.5)
        assert client_thread.is_alive(), f"client failed prematurely during window: {queued_error!r}"

        # Now spawn server #2 inheriting stored_fd at fd 3!
        proc2 = _spawn_with_listen_fd(cmd, env=env, listen_fd=stored_fd)

        client_thread.join(timeout=20.0)
        assert not client_thread.is_alive(), "queued MCP request did not complete after server #2 started"
        assert not queued_error, f"queued MCP request failed: {queued_error!r}"
        assert queued_result["status"] == 200
        assert "result" in queued_result["rpc"]
        assert not queued_result["rpc"]["result"].get("isError")

        # Confirm server #2 is a new boot_id and still enforces auth.
        health2 = _wait_for_health(base_url, proc2)
        assert health2["boot_id"] != boot1

        with pytest.raises(urllib.error.HTTPError) as auth_err2:
            _http_json(f"{base_url}/admin/info")
        assert auth_err2.value.code == 401

        # Confirm the queued write executed EXACTLY ONCE in SQLite.
        with MemoryStore(db_path) as check_store:
            rows = check_store.connection.execute(
                "SELECT id, content FROM nodes WHERE content = ?",
                (unique_marker,),
            ).fetchall()
            assert len(rows) == 1

        # Server #2 should NOT have re-sent FDSTORE=1 (systemd already holds it).
        with pytest.raises(socket.timeout):
            notify.recv(timeout=0.3)

        proc2.terminate()
        out2, err2 = proc2.communicate(timeout=10)
        assert "Uvicorn running on http://127.0.0.1:" in (out2 + err2)
        proc2 = None
    finally:
        for p in (proc1, proc2):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.communicate(timeout=5)
        notify.close()


def test_cold_start_failure_does_not_store_fd_in_systemd(tmp_path: Path) -> None:
    """A startup error (missing TLS cert) must exit non-zero and never send FDSTORE=1."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    port = _free_port()
    notify = _MockNotifyServer(tmp_path / "notify.sock")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    env["NOTIFY_SOCKET"] = str(notify.path)
    env["FDSTORE"] = "1"
    env.pop("LISTEN_PID", None)
    env.pop("LISTEN_FDS", None)
    env.pop("LISTEN_FDNAMES", None)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "living_memory.server",
            "--db",
            str(tmp_path / "fail.sqlite3"),
            "--transport",
            "http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tls-cert",
            str(tmp_path / "missing-cert.pem"),
            "--tls-key",
            str(tmp_path / "missing-key.pem"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    try:
        assert proc.returncode != 0
        with pytest.raises(socket.timeout):
            notify.recv(timeout=0.3)
    finally:
        notify.close()


def test_tls_works_with_inherited_systemd_listener(tmp_path: Path) -> None:
    """TLS (--tls-cert/--tls-key) works cleanly over an inherited listening socket."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")
    if shutil.which("openssl") is None:
        pytest.skip("openssl CLI not available")

    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    gen = subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    listener = _bind_loopback_listener("127.0.0.1", 0)
    port = listener.getsockname()[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    env.pop("FDSTORE", None)
    env.pop("NOTIFY_SOCKET", None)

    cmd = [
        sys.executable,
        "-m",
        "living_memory.server",
        "--db",
        str(tmp_path / "tls.sqlite3"),
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tls-cert",
        str(cert_path),
        "--tls-key",
        str(key_path),
    ]

    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    proc = _spawn_with_listen_fd(cmd, env=env, listen_fd=listener.fileno())
    try:
        health = _wait_for_health(f"https://127.0.0.1:{port}", proc, ssl_context=ssl_ctx)
        assert health["ok"] is True
        proc.terminate()
        out, err = proc.communicate(timeout=10)
        assert "Uvicorn running on https://127.0.0.1:" in (out + err)
    finally:
        listener.close()
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)


def test_mismatched_inherited_fd_is_evicted_and_server_binds_configured_port(
    tmp_path: Path,
) -> None:
    """When unit port changes across restart, stale fd is evicted and new port is bound & stored."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    stale_listener = _bind_loopback_listener("127.0.0.1", 0)
    stale_port = stale_listener.getsockname()[1]
    new_port = _free_port()
    while new_port == stale_port:
        new_port = _free_port()

    notify = _MockNotifyServer(tmp_path / "notify.sock")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    env["NOTIFY_SOCKET"] = str(notify.path)
    env["FDSTORE"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "living_memory.server",
        "--db",
        str(tmp_path / "port_change.sqlite3"),
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(new_port),
    ]

    proc = _spawn_with_listen_fd(cmd, env=env, listen_fd=stale_listener.fileno())
    try:
        health = _wait_for_health(f"http://127.0.0.1:{new_port}", proc)
        assert health["ok"] is True

        # First datagram evicts stale fd; second stores the freshly bound new_port fd.
        msg1, fds1 = notify.recv(timeout=5.0)
        assert "FDSTOREREMOVE=1" in msg1
        assert fds1 == []

        msg2, fds2 = notify.recv(timeout=5.0)
        assert "FDSTORE=1" in msg2
        assert len(fds2) == 1
        with socket.socket(fileno=os.dup(fds2[0])) as stored_sock:
            assert stored_sock.getsockname() == ("127.0.0.1", new_port)
    finally:
        stale_listener.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate(timeout=5)
        notify.close()


def test_systemd_http_listener_is_noop_without_systemd_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside systemd (no FDSTORE, no LISTEN_FDS), uvicorn.Server is never modified."""

    uvicorn = pytest.importorskip("uvicorn")
    orig_server = uvicorn.Server
    env: dict[str, str] = {}
    with sl.systemd_http_listener(host="127.0.0.1", port=8765, env=env):
        assert uvicorn.Server is orig_server
    assert uvicorn.Server is orig_server


def test_schedule_self_exec_clears_fdstore_before_execv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /admin/restart self-exec drops stored fdstore entries before os.execv."""

    events: list[str] = []
    monkeypatch.setattr(server_module, "_RESTART_PENDING", False)
    monkeypatch.setattr(
        server_module,
        "clear_stored_listeners_for_exec",
        lambda: events.append("clear") or True,
    )
    monkeypatch.setattr(
        server_module.os,
        "execv",
        lambda exe, argv: events.append("execv"),
    )

    class _ImmediateTimer:
        def __init__(self, _delay: float, fn: Any) -> None:
            self._fn = fn
            self.daemon = False

        def start(self) -> None:
            self._fn()

    monkeypatch.setattr(server_module, "Timer", _ImmediateTimer)
    try:
        server_module._schedule_self_exec(delay_seconds=0.0)
        assert events == ["clear", "execv"]
    finally:
        monkeypatch.setattr(server_module, "_RESTART_PENDING", False)
