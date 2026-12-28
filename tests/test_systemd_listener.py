"""Tests for systemd FDSTORE loopback HTTP listening-socket handoff."""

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
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")


def _free_port(host: str = "127.0.0.1") -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind((host, 0))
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


def _server_env(
    *,
    auth_token: str | None = None,
    notify_socket: Path | None = None,
    fdstore: str | None = None,
) -> dict[str, str]:
    """Build subprocess env preserving the runner's PYTHONPATH dependencies."""

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if not parts or parts[0] != _SRC_DIR:
        parts = [_SRC_DIR, *(p for p in parts if p != _SRC_DIR)]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    for key in (
        "LISTEN_PID",
        "LISTEN_FDS",
        "LISTEN_FDNAMES",
        "LM_AUTH_TOKEN",
        "NOTIFY_SOCKET",
        "FDSTORE",
    ):
        env.pop(key, None)
    if auth_token is not None:
        env["LM_AUTH_TOKEN"] = auth_token
    if notify_socket is not None:
        env["NOTIFY_SOCKET"] = str(notify_socket)
    if fdstore is not None:
        env["FDSTORE"] = fdstore
    return env


def _server_cmd(
    db_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int,
    extra: tuple[str, ...] = (),
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "living_memory.server",
        "--db",
        str(db_path),
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        *extra,
    ]


def _terminate_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate(timeout=5)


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

    def close_received_fds(self) -> None:
        for fd in self.received_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.received_fds.clear()

    def close(self) -> None:
        self.close_received_fds()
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
    exclude_boot: str | None = None,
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
                if data.get("ok") is True and (
                    exclude_boot is None or data.get("boot_id") != exclude_boot
                ):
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


def test_parse_fixed_loopback_endpoint_allows_only_fixed_numeric_loopback() -> None:
    assert sl.parse_fixed_loopback_endpoint("127.0.0.1", 8765) == (socket.AF_INET, "127.0.0.1", 8765)
    assert sl.parse_fixed_loopback_endpoint("127.0.0.2", 8080) == (socket.AF_INET, "127.0.0.2", 8080)
    assert sl.parse_fixed_loopback_endpoint("::1", 8765) == (socket.AF_INET6, "::1", 8765)
    assert sl.parse_fixed_loopback_endpoint("[::1]", 8765) == (socket.AF_INET6, "::1", 8765)
    assert sl.parse_fixed_loopback_endpoint("0:0:0:0:0:0:0:1", 8765) == (socket.AF_INET6, "::1", 8765)

    assert sl.parse_fixed_loopback_endpoint("localhost", 8765) is None
    assert sl.parse_fixed_loopback_endpoint("0.0.0.0", 8765) is None
    assert sl.parse_fixed_loopback_endpoint("::", 8765) is None
    assert sl.parse_fixed_loopback_endpoint("192.168.1.10", 8765) is None
    assert sl.parse_fixed_loopback_endpoint("::1%lo", 8765) is None
    assert sl.parse_fixed_loopback_endpoint("", 8765) is None
    assert sl.parse_fixed_loopback_endpoint("127.0.0.1", 0) is None
    assert sl.parse_fixed_loopback_endpoint("127.0.0.1", -1) is None
    assert sl.parse_fixed_loopback_endpoint("127.0.0.1", 65536) is None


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


def test_claim_inherited_listener_enforces_pid_ownership_and_fdname() -> None:
    sock = _bind_loopback_listener("127.0.0.1", 0)
    try:
        port = sock.getsockname()[1]
        fd = sock.fileno()

        wrong_pid_env = {
            "LISTEN_PID": str(os.getpid() + 999999),
            "LISTEN_FDS": "1",
            "LISTEN_FDNAMES": sl.LISTENER_FD_NAME,
        }
        assert sl.claim_inherited_listener("127.0.0.1", port, env=wrong_pid_env, fd_start=fd) is None
        assert "LISTEN_PID" in wrong_pid_env
        assert sock.getsockname()[1] == port

        foreign_env = {
            "LISTEN_PID": str(os.getpid()),
            "LISTEN_FDS": "1",
            "LISTEN_FDNAMES": "unrelated-socket",
        }
        assert sl.claim_inherited_listener("127.0.0.1", port, env=foreign_env, fd_start=fd) is None
        assert "LISTEN_PID" not in foreign_env
        assert sock.getsockname()[1] == port
    finally:
        sock.close()


def test_claim_inherited_listener_adopts_exact_match_and_sets_cloexec_nonblocking() -> None:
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
    claimed = sl.claim_inherited_listener("127.0.0.1", port, env=env, fd_start=dup_fd)
    try:
        assert claimed is not None
        assert "LISTEN_PID" not in env
        assert "LISTEN_FDS" not in env
        assert "LISTEN_FDNAMES" not in env
        assert claimed.getsockname() == ("127.0.0.1", port)
        assert os.get_inheritable(claimed.fileno()) is False
        assert claimed.getblocking() is False
    finally:
        if claimed is not None:
            claimed.close()


def test_claim_inherited_listener_rejects_mismatched_address_port_type_and_non_listening(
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
            assert sl.claim_inherited_listener(host, port, env=env, fd_start=fd) is None
            msg, recv_fds = notify.recv(timeout=2.0)
            assert "FDSTOREREMOVE=1" in msg
            assert f"FDNAME={sl.LISTENER_FD_NAME}" in msg
            assert recv_fds == []
            with pytest.raises(OSError):
                os.fstat(fd)

        def _dup_and_close(sock: socket.socket) -> tuple[int, int]:
            bound_port = sock.getsockname()[1]
            dup_fd = os.dup(sock.fileno())
            sock.close()
            return dup_fd, bound_port

        fd_port, bound_port = _dup_and_close(_bind_loopback_listener("127.0.0.1", 0))
        _run_reject_case(
            fd_port,
            "127.0.0.1",
            bound_port + 1 if bound_port < 65535 else bound_port - 1,
        )

        fd_wild, wild_port = _dup_and_close(_bind_loopback_listener("0.0.0.0", 0))
        _run_reject_case(fd_wild, "127.0.0.1", wild_port)

        fd_host, host_port = _dup_and_close(_bind_loopback_listener("127.0.0.1", 0))
        _run_reject_case(fd_host, "localhost", host_port)

        s_nolisten = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s_nolisten.bind(("127.0.0.1", 0))
        fd_nolisten, nolisten_port = _dup_and_close(s_nolisten)
        _run_reject_case(fd_nolisten, "127.0.0.1", nolisten_port)

        s_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s_udp.bind(("127.0.0.1", 0))
        fd_udp, udp_port = _dup_and_close(s_udp)
        _run_reject_case(fd_udp, "127.0.0.1", udp_port)

        r_fd, w_fd = os.pipe()
        os.close(w_fd)
        _run_reject_case(r_fd, "127.0.0.1", _free_port())

        fd_zero, _ = _dup_and_close(_bind_loopback_listener("127.0.0.1", 0))
        _run_reject_case(fd_zero, "127.0.0.1", 0)
    finally:
        notify.close()


def test_systemd_http_listener_stays_ordinary_without_fdstore_or_non_loopback(
    tmp_path: Path,
) -> None:
    """Outside systemd or for non-numeric/non-loopback configs, listener is a no-op."""

    with sl.systemd_http_listener(host="127.0.0.1", port=8765, env={}) as prepared:
        assert prepared == sl.PreparedSystemdListener()

    notify_env = {"FDSTORE": "1", "NOTIFY_SOCKET": str(tmp_path / "notify.sock")}
    for host, port in (("localhost", 8765), ("0.0.0.0", 8765), ("127.0.0.1", 0)):
        with sl.systemd_http_listener(host=host, port=port, env=dict(notify_env)) as prepared:
            assert prepared == sl.PreparedSystemdListener()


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
    env = _server_env(auth_token=AUTH_TOKEN, notify_socket=notify.path, fdstore="1")
    cmd = _server_cmd(db_path, port=port, extra=("--default-scope", "project:fdstore-e2e"))

    proc1 = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    proc2: subprocess.Popen[str] | None = None
    try:
        health1 = _wait_for_health(base_url, proc1)
        boot1 = health1["boot_id"]

        msg, fds = notify.recv(timeout=5.0)
        assert "FDSTORE=1" in msg and f"FDNAME={sl.LISTENER_FD_NAME}" in msg
        assert len(fds) == 1
        stored_fd = fds[0]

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
        assert session_id and "result" in _parse_rpc_body(body)

        notif_status, _, _ = _http_json(
            f"{base_url}/mcp",
            method="POST",
            headers=_mcp_headers(session_id=session_id),
            payload={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif_status in (200, 202)

        with pytest.raises(urllib.error.HTTPError) as auth_err:
            _http_json(
                f"{base_url}/admin/info",
                headers={"Authorization": "Bearer wrong-token"},
            )
        assert auth_err.value.code == 401

        proc1.terminate()
        out1, err1 = proc1.communicate(timeout=10)
        assert "Uvicorn running on socket ('127.0.0.1'," in (out1 + err1)

        # Controlled downtime window: zero server process alive; open one new MCP write.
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
        time.sleep(0.5)
        assert client_thread.is_alive(), f"client failed prematurely during window: {queued_error!r}"

        proc2 = _spawn_with_listen_fd(cmd, env=env, listen_fd=stored_fd)

        client_thread.join(timeout=20.0)
        assert not client_thread.is_alive(), "queued MCP request did not complete after server #2 started"
        assert not queued_error, f"queued MCP request failed: {queued_error!r}"
        assert queued_result["status"] == 200
        assert "result" in queued_result["rpc"]
        assert not queued_result["rpc"]["result"].get("isError")

        health2 = _wait_for_health(base_url, proc2, exclude_boot=boot1)
        assert health2["boot_id"] != boot1

        with pytest.raises(urllib.error.HTTPError) as auth_err2:
            _http_json(f"{base_url}/admin/info")
        assert auth_err2.value.code == 401

        with MemoryStore(db_path) as check_store:
            rows = check_store.connection.execute(
                "SELECT id FROM nodes WHERE content = ?",
                (unique_marker,),
            ).fetchall()
            assert len(rows) == 1

        with pytest.raises(socket.timeout):
            notify.recv(timeout=0.3)

        proc2.terminate()
        out2, err2 = proc2.communicate(timeout=10)
        assert "Uvicorn running on socket ('127.0.0.1'," in (out2 + err2)
        proc2 = None
    finally:
        _terminate_process(proc1)
        _terminate_process(proc2)
        notify.close()


def test_cold_start_failures_do_not_store_fd_in_systemd(tmp_path: Path) -> None:
    """Startup errors (missing TLS cert or port already in use) never send FDSTORE=1."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    notify = _MockNotifyServer(tmp_path / "notify.sock")
    env = _server_env(notify_socket=notify.path, fdstore="1")
    try:
        proc_tls = subprocess.run(
            _server_cmd(
                tmp_path / "fail_tls.sqlite3",
                port=_free_port(),
                extra=(
                    "--tls-cert",
                    str(tmp_path / "missing-cert.pem"),
                    "--tls-key",
                    str(tmp_path / "missing-key.pem"),
                ),
            ),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc_tls.returncode != 0
        with pytest.raises(socket.timeout):
            notify.recv(timeout=0.3)

        blocker = _bind_loopback_listener("127.0.0.1", 0)
        try:
            proc_busy = subprocess.run(
                _server_cmd(tmp_path / "fail_busy.sqlite3", port=blocker.getsockname()[1]),
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert proc_busy.returncode != 0
            with pytest.raises(socket.timeout):
                notify.recv(timeout=0.3)
        finally:
            blocker.close()
    finally:
        notify.close()


def test_admin_restart_self_exec_evicts_fdstore_and_rebinds_cleanly(tmp_path: Path) -> None:
    """POST /admin/restart sends FDSTOREREMOVE=1 before os.execv and comes back on the same port."""

    pytest.importorskip("fastmcp")
    pytest.importorskip("uvicorn")

    port = _free_port()
    notify = _MockNotifyServer(tmp_path / "notify.sock")
    base_url = f"http://127.0.0.1:{port}"
    env = _server_env(auth_token=AUTH_TOKEN, notify_socket=notify.path, fdstore="1")

    proc = subprocess.Popen(
        _server_cmd(tmp_path / "exec_restart.sqlite3", port=port),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health1 = _wait_for_health(base_url, proc)
        boot1 = health1["boot_id"]

        msg1, fds1 = notify.recv(timeout=5.0)
        assert "FDSTORE=1" in msg1 and len(fds1) == 1

        st, _, _ = _http_json(
            f"{base_url}/admin/restart",
            method="POST",
            headers={"Authorization": f"Bearer {AUTH_TOKEN}"},
        )
        assert st == 202

        msg2, fds2 = notify.recv(timeout=5.0)
        assert "FDSTOREREMOVE=1" in msg2 and fds2 == []
        notify.close_received_fds()

        health2 = _wait_for_health(base_url, proc, exclude_boot=boot1)
        assert health2["boot_id"] != boot1

        msg3, fds3 = notify.recv(timeout=5.0)
        assert "FDSTORE=1" in msg3 and len(fds3) == 1
    finally:
        _terminate_process(proc)
        notify.close()


def test_tls_and_ipv6_loopback_work_with_inherited_systemd_listener(tmp_path: Path) -> None:
    """TLS (--tls-cert/--tls-key) and IPv6 ::1 both serve cleanly over an inherited fd."""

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
    env = _server_env()

    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    proc_tls = _spawn_with_listen_fd(
        _server_cmd(
            tmp_path / "tls.sqlite3",
            port=port,
            extra=("--tls-cert", str(cert_path), "--tls-key", str(key_path)),
        ),
        env=env,
        listen_fd=listener.fileno(),
    )
    try:
        health = _wait_for_health(f"https://127.0.0.1:{port}", proc_tls, ssl_context=ssl_ctx)
        assert health["ok"] is True
        proc_tls.terminate()
        out, err = proc_tls.communicate(timeout=10)
        assert "Uvicorn running on socket ('127.0.0.1'," in (out + err)
    finally:
        listener.close()
        _terminate_process(proc_tls)

    try:
        listener6 = _bind_loopback_listener("::1", 0)
    except OSError:
        pytest.skip("IPv6 loopback ::1 unavailable")
    port6 = listener6.getsockname()[1]
    proc6 = _spawn_with_listen_fd(
        _server_cmd(tmp_path / "v6.sqlite3", host="::1", port=port6),
        env=env,
        listen_fd=listener6.fileno(),
    )
    try:
        health6 = _wait_for_health(f"http://[::1]:{port6}", proc6)
        assert health6["ok"] is True
    finally:
        listener6.close()
        _terminate_process(proc6)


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
    env = _server_env(notify_socket=notify.path, fdstore="1")

    proc = _spawn_with_listen_fd(
        _server_cmd(tmp_path / "port_change.sqlite3", port=new_port),
        env=env,
        listen_fd=stale_listener.fileno(),
    )
    try:
        health = _wait_for_health(f"http://127.0.0.1:{new_port}", proc)
        assert health["ok"] is True

        msg1, fds1 = notify.recv(timeout=5.0)
        assert "FDSTOREREMOVE=1" in msg1 and fds1 == []

        msg2, fds2 = notify.recv(timeout=5.0)
        assert "FDSTORE=1" in msg2 and len(fds2) == 1
        with socket.socket(fileno=os.dup(fds2[0])) as stored_sock:
            assert stored_sock.getsockname() == ("127.0.0.1", new_port)
    finally:
        stale_listener.close()
        _terminate_process(proc)
        notify.close()
