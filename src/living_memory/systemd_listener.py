"""Optional systemd file-descriptor store handoff for HTTP listening sockets.

When a systemd service configures ``FileDescriptorStoreMax >= 1`` (with
``FileDescriptorStorePreserve=restart`` and ``NotifyAccess=main``), systemd
retains the bound TCP listening socket across ``systemctl restart`` and passes
it back to the replacement process via ``LISTEN_PID`` / ``LISTEN_FDS`` /
``LISTEN_FDNAMES``.

This keeps the kernel TCP accept queue open while the old server exits and the
new server imports and initializes, without adding a proxy, watcher, second
server, or on-demand socket activation after ``systemctl stop``. Outside
systemd (or when ``FileDescriptorStoreMax=0``), this module is a no-op.
"""

from __future__ import annotations

import array
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
import ipaddress
import logging
import os
import socket
import stat
from typing import Any

logger = logging.getLogger(__name__)

LISTENER_FD_NAME = "lm-http-listener"
SD_LISTEN_FDS_START = 3

_ACTIVE_NOTIFY_SOCKET: str | None = None
_ACTIVE_FD_NAME: str = LISTENER_FD_NAME

Endpoint = tuple[int, str, int, int]


def _supports_fd_passing() -> bool:
    return (
        hasattr(socket, "AF_UNIX")
        and hasattr(socket, "SCM_RIGHTS")
        and hasattr(socket, "SO_ACCEPTCONN")
    )


def _notify_socket_address(env: Mapping[str, str] | None = None) -> str | None:
    """Parse ``NOTIFY_SOCKET`` into a valid AF_UNIX address, or None."""

    source = os.environ if env is None else env
    raw = (source.get("NOTIFY_SOCKET") or "").strip()
    if len(raw) <= 1:
        return None
    if raw.startswith("@"):
        return "\0" + raw[1:]
    if raw.startswith("/"):
        return raw
    return None


def fdstore_capacity(env: Mapping[str, str] | None = None) -> int:
    """Return systemd's advertised ``$FDSTORE`` slot limit when usable, else 0."""

    if not _supports_fd_passing():
        return 0
    if _notify_socket_address(env) is None:
        return 0
    source = os.environ if env is None else env
    raw = (source.get("FDSTORE") or "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value >= 1 else 0


def _sd_notify(
    payload: bytes,
    *,
    notify_address: str,
    fds: Sequence[int] = (),
) -> bool:
    """Send one ``sd_notify`` datagram (with optional ``SCM_RIGHTS`` fds)."""

    if not _supports_fd_passing():
        return False
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        os.set_inheritable(sock.fileno(), False)
        if fds:
            ancdata = [
                (
                    socket.SOL_SOCKET,
                    socket.SCM_RIGHTS,
                    array.array("i", fds),
                )
            ]
            sock.sendmsg([payload], ancdata, 0, notify_address)
        else:
            sock.sendto(payload, notify_address)
        return True
    except OSError as exc:
        logger.warning("systemd notify failed: %s", exc)
        return False
    finally:
        sock.close()


def store_listener_fds(
    fds: Sequence[int],
    *,
    notify_address: str,
    fd_name: str = LISTENER_FD_NAME,
) -> bool:
    """Store bound listening socket fd(s) in systemd's file descriptor store."""

    if not fds:
        return False
    payload = f"FDSTORE=1\nFDNAME={fd_name}\n".encode("ascii")
    return _sd_notify(payload, notify_address=notify_address, fds=fds)


def remove_stored_listener_fds(
    *,
    notify_address: str,
    fd_name: str = LISTENER_FD_NAME,
) -> bool:
    """Remove stored listener fd(s) for ``fd_name`` from systemd's fdstore."""

    payload = f"FDSTOREREMOVE=1\nFDNAME={fd_name}\n".encode("ascii")
    return _sd_notify(payload, notify_address=notify_address)


def clear_stored_listeners_for_exec() -> bool:
    """Drop stored listener fd(s) before an in-process ``os.execv`` restart.

    ``os.execv`` replaces the current process without a systemd restart cycle,
    so systemd would not re-pass ``LISTEN_FDS`` while still holding the port.
    """

    global _ACTIVE_NOTIFY_SOCKET
    notify_address = _ACTIVE_NOTIFY_SOCKET
    if not notify_address:
        return False
    _ACTIVE_NOTIFY_SOCKET = None
    return remove_stored_listener_fds(
        notify_address=notify_address,
        fd_name=_ACTIVE_FD_NAME,
    )


def _canonical_endpoint(family: int, sockaddr: tuple[Any, ...]) -> Endpoint:
    raw_host = str(sockaddr[0]).split("%", 1)[0]
    ip = ipaddress.ip_address(raw_host).compressed
    port = int(sockaddr[1])
    scope_id = int(sockaddr[3]) if family == socket.AF_INET6 and len(sockaddr) >= 4 else 0
    return (family, ip, port, scope_id)


def _expected_endpoints(host: str, port: int) -> set[Endpoint]:
    """Resolve the exact TCP listen endpoints expected for ``(host, port)``."""

    if port <= 0:
        return set()
    target_host = host or None
    infos = socket.getaddrinfo(
        target_host,
        port,
        socket.AF_UNSPEC,
        socket.SOCK_STREAM,
        0,
        socket.AI_PASSIVE,
    )
    endpoints: set[Endpoint] = set()
    for family, _socktype, _proto, _canon, sockaddr in infos:
        if family in (socket.AF_INET, socket.AF_INET6):
            endpoints.add(_canonical_endpoint(family, sockaddr))
    return endpoints


def _close_fd_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _close_sockets_quietly(sockets: Sequence[socket.socket]) -> None:
    for sock in sockets:
        try:
            sock.close()
        except OSError:
            pass


def _validate_listening_fd(fd: int) -> tuple[socket.socket | None, Endpoint | None, str | None]:
    """Validate that ``fd`` is a bound, listening IPv4/IPv6 TCP socket.

    Always takes ownership of ``fd``: returns an open ``socket.socket`` on
    success, or closes ``fd`` and returns an error reason on failure.
    """

    try:
        st = os.fstat(fd)
    except OSError as exc:
        return None, None, f"fstat failed ({exc})"
    if not stat.S_ISSOCK(st.st_mode):
        _close_fd_quietly(fd)
        return None, None, "fd is not a socket"

    try:
        sock = socket.socket(fileno=fd)
    except OSError as exc:
        _close_fd_quietly(fd)
        return None, None, f"socket wrap failed ({exc})"

    try:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            raise ValueError(f"unsupported socket family {sock.family}")
        so_type = sock.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
        if so_type != socket.SOCK_STREAM:
            raise ValueError(f"expected SOCK_STREAM, got {so_type}")
        acceptconn = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        if acceptconn != 1:
            raise ValueError("socket is not listening")
        if sock.family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            v6only = sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY)
            if v6only != 1:
                raise ValueError("IPv6 socket is not IPV6_V6ONLY")
        endpoint = _canonical_endpoint(sock.family, sock.getsockname())
    except (OSError, ValueError) as exc:
        sock.close()
        return None, None, str(exc)

    return sock, endpoint, None


def claim_inherited_listeners(
    host: str,
    port: int,
    *,
    env: MutableMapping[str, str] | None = None,
    pid: int | None = None,
    fd_name: str = LISTENER_FD_NAME,
    fd_start: int = SD_LISTEN_FDS_START,
) -> list[socket.socket]:
    """Claim and verify systemd-passed listening socket(s) matching ``(host, port)``.

    Verifies PID ownership (``LISTEN_PID == current pid``), fd name
    (``LISTEN_FDNAMES == fd_name``), socket type/family/listening state, and
    exact bound address+port match against ``(host, port)``. Mismatched or
    invalid sockets for ``fd_name`` are closed and evicted via
    ``FDSTOREREMOVE=1`` so the server falls back to binding fresh.
    """

    if not _supports_fd_passing():
        return []

    target_env = os.environ if env is None else env
    expected_pid = os.getpid() if pid is None else pid

    raw_pid = (target_env.get("LISTEN_PID") or "").strip()
    if not raw_pid:
        return []
    try:
        listen_pid = int(raw_pid)
    except ValueError:
        return []
    if listen_pid != expected_pid:
        return []

    # Ownership matches this process: consume LISTEN_* so child processes
    # never mistake them for their own inherited descriptors.
    target_env.pop("LISTEN_PID", None)
    raw_fds = (target_env.pop("LISTEN_FDS", None) or "").strip()
    raw_names = target_env.pop("LISTEN_FDNAMES", None)

    try:
        listen_fds = int(raw_fds)
    except ValueError:
        return []
    if listen_fds <= 0 or not raw_names:
        return []

    names = raw_names.split(":")
    if len(names) != listen_fds:
        logger.warning(
            "ignoring systemd LISTEN_FDS=%d with mismatched LISTEN_FDNAMES count=%d",
            listen_fds,
            len(names),
        )
        return []

    matching_fds = [
        fd_start + idx
        for idx, name in enumerate(names)
        if name == fd_name
    ]
    if not matching_fds:
        return []

    for fd in matching_fds:
        try:
            os.set_inheritable(fd, False)
        except OSError:
            pass

    notify_address = _notify_socket_address(target_env)

    def _reject(reason: str, opened: Sequence[socket.socket], remaining_fds: Sequence[int]) -> list[socket.socket]:
        _close_sockets_quietly(opened)
        for rem_fd in remaining_fds:
            _close_fd_quietly(rem_fd)
        if notify_address is not None:
            remove_stored_listener_fds(notify_address=notify_address, fd_name=fd_name)
        logger.warning(
            "rejected systemd fdstore listener(s) (%s); binding fresh",
            reason,
        )
        return []

    try:
        expected = _expected_endpoints(host, port)
    except OSError as exc:
        return _reject(f"could not resolve configured host/port ({exc})", (), matching_fds)
    if not expected:
        return _reject("configured port does not support fixed fdstore matching", (), matching_fds)

    claimed: list[socket.socket] = []
    seen_endpoints: set[Endpoint] = set()
    for idx, fd in enumerate(matching_fds):
        sock, endpoint, err = _validate_listening_fd(fd)
        if sock is None or endpoint is None:
            return _reject(err or "invalid socket", claimed, matching_fds[idx + 1 :])
        if endpoint in seen_endpoints:
            claimed.append(sock)
            return _reject(f"duplicate endpoint {endpoint}", claimed, matching_fds[idx + 1 :])
        if endpoint not in expected:
            claimed.append(sock)
            return _reject(
                f"bound endpoint {endpoint[1]}:{endpoint[2]} does not match configured {host}:{port}",
                claimed,
                matching_fds[idx + 1 :],
            )
        seen_endpoints.add(endpoint)
        claimed.append(sock)

    if seen_endpoints != expected:
        return _reject(
            f"inherited {len(seen_endpoints)} endpoint(s), expected {len(expected)} for {host}:{port}",
            claimed,
            (),
        )

    for sock in claimed:
        sock.setblocking(False)
    logger.info(
        "Adopted %d HTTP listening socket(s) from systemd fdstore (%s)",
        len(claimed),
        fd_name,
    )
    return claimed


@contextmanager
def systemd_http_listener(
    *,
    host: str,
    port: int,
    env: MutableMapping[str, str] | None = None,
    fd_name: str = LISTENER_FD_NAME,
) -> Iterator[None]:
    """Bridge FastMCP's uvicorn startup with systemd's file-descriptor store.

    - Outside systemd (or when ``FileDescriptorStoreMax=0``), yields immediately
      without importing or modifying ``uvicorn``.
    - On cold start under systemd with ``$FDSTORE >= 1``, lets uvicorn bind and
      complete startup (including TLS and ASGI lifespan), then stores the bound
      listening socket(s) via ``FDSTORE=1``.
    - On restart with verified inherited socket(s), hands them directly to
      ``uvicorn.Server.serve(sockets=...)`` and emits uvicorn's normal startup
      log line without duplicating the fdstore entry.
    """

    global _ACTIVE_NOTIFY_SOCKET, _ACTIVE_FD_NAME

    if not _supports_fd_passing():
        yield
        return

    target_env = os.environ if env is None else env
    inherited = claim_inherited_listeners(host, port, env=target_env, fd_name=fd_name)
    notify_address = _notify_socket_address(target_env)
    capacity = fdstore_capacity(target_env) if port > 0 else 0

    if not inherited and capacity < 1:
        yield
        return

    import uvicorn

    base_server_cls = uvicorn.Server
    if inherited and notify_address is not None:
        _ACTIVE_NOTIFY_SOCKET = notify_address
        _ACTIVE_FD_NAME = fd_name

    class _SystemdFDStoreUvicornServer(base_server_cls):  # type: ignore[valid-type, misc]
        async def serve(self, sockets: list[socket.socket] | None = None) -> None:
            if sockets is None and inherited:
                sockets = list(inherited)
            await super().serve(sockets=sockets)

        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            global _ACTIVE_NOTIFY_SOCKET, _ACTIVE_FD_NAME
            await super().startup(sockets=sockets)
            if not getattr(self, "started", False):
                return
            if inherited and sockets is not None:
                log_started = getattr(self, "_log_started_message", None)
                if callable(log_started):
                    log_started(sockets)
            elif not inherited and notify_address is not None and capacity >= 1:
                fds: list[int] = []
                for srv in getattr(self, "servers", ()):
                    for sock in getattr(srv, "sockets", None) or ():
                        fd = sock.fileno()
                        if isinstance(fd, int) and fd >= 0:
                            fds.append(fd)
                if not fds:
                    return
                if len(fds) > capacity:
                    logger.warning(
                        "Skipping systemd fdstore: %d listening socket(s) exceed FDSTORE=%d",
                        len(fds),
                        capacity,
                    )
                    return
                if store_listener_fds(
                    fds,
                    notify_address=notify_address,
                    fd_name=fd_name,
                ):
                    _ACTIVE_NOTIFY_SOCKET = notify_address
                    _ACTIVE_FD_NAME = fd_name
                    logger.info(
                        "Stored %d HTTP listening socket(s) in systemd fdstore (%s)",
                        len(fds),
                        fd_name,
                    )

    uvicorn.Server = _SystemdFDStoreUvicornServer  # type: ignore[misc]
    try:
        yield
    finally:
        uvicorn.Server = base_server_cls  # type: ignore[misc]
        _ACTIVE_NOTIFY_SOCKET = None
        _close_sockets_quietly(inherited)
