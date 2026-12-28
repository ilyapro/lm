"""Optional systemd file-descriptor store handoff for LM's loopback listener.

When a systemd service configures ``FileDescriptorStoreMax >= 1`` (with
``FileDescriptorStorePreserve=restart`` and ``NotifyAccess=main``) and LM runs
an HTTP/SSE transport on a fixed numeric loopback address (e.g.
``127.0.0.1:8765`` or ``[::1]:8765``), systemd keeps that single TCP listening
socket open across ``systemctl restart`` and passes it back via ``LISTEN_PID``
/ ``LISTEN_FDS`` / ``LISTEN_FDNAMES``.

All transports enter ``systemd_listener(...)`` so endpoint selection and the
fate of any inherited ``lm-http-listener`` descriptor are decided in one place:
adopt when it matches the requested fixed loopback endpoint, or release both
the local descriptor and systemd's stored copy when switching transport or
address, while leaving unrelated descriptors and ordinary stdio untouched.
"""

from __future__ import annotations

import array
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import ipaddress
import logging
import os
import socket
import stat
from typing import Any

logger = logging.getLogger(__name__)

LISTENER_FD_NAME = "lm-http-listener"
SD_LISTEN_FDS_START = 3
_DEFAULT_BACKLOG = 2048
_FDSTORE_PAYLOAD = f"FDSTORE=1\nFDNAME={LISTENER_FD_NAME}\n".encode("ascii")
_FDSTOREREMOVE_PAYLOAD = f"FDSTOREREMOVE=1\nFDNAME={LISTENER_FD_NAME}\n".encode("ascii")
_UNSET: Any = object()

_ACTIVE_NOTIFY_SOCKET: str | None = None

LoopbackEndpoint = tuple[int, str, int]


@dataclass(frozen=True, slots=True)
class PreparedSystemdListener:
    """Optional fd + ASGI middleware additions for ``mcp.run(**run_kwargs)``."""

    fd: int | None = None
    middleware: tuple[Any, ...] = ()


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


def _fdstore_limit(env: Mapping[str, str]) -> int:
    raw = (env.get("FDSTORE") or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value >= 1 else 0


def fdstore_capacity(env: Mapping[str, str] | None = None) -> int:
    """Return systemd's advertised ``$FDSTORE`` slot limit when usable, else 0."""

    source = os.environ if env is None else env
    if not _supports_fd_passing() or _notify_socket_address(source) is None:
        return 0
    return _fdstore_limit(source)


def parse_fixed_loopback_endpoint(
    host: str,
    port: int,
    *,
    transport: str = "http",
) -> LoopbackEndpoint | None:
    """Parse a single fixed numeric loopback ``(family, ip, port)`` or return None.

    Returns ``None`` for ``stdio`` or for any non-numeric, wildcard,
    non-loopback, scoped, or ephemeral-port configuration.
    """

    if transport == "stdio":
        return None
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        return None
    raw_host = (host or "").strip()
    if not raw_host or "%" in raw_host:
        return None
    if raw_host.startswith("[") and raw_host.endswith("]"):
        raw_host = raw_host[1:-1]
    try:
        addr = ipaddress.ip_address(raw_host)
    except ValueError:
        return None
    if not addr.is_loopback:
        return None
    family = socket.AF_INET6 if addr.version == 6 else socket.AF_INET
    return (family, addr.compressed, port)


def _sd_notify(
    payload: bytes,
    *,
    notify_address: str,
    fds: Sequence[int] = (),
) -> bool:
    """Send one ``sd_notify`` datagram (with optional ``SCM_RIGHTS`` fds)."""

    if not _supports_fd_passing():
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        try:
            if fds:
                ancdata = [
                    (socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))
                ]
                sock.sendmsg([payload], ancdata, 0, notify_address)
            else:
                sock.sendto(payload, notify_address)
            return True
        except OSError as exc:
            logger.warning("systemd notify failed: %s", exc)
            return False


def store_listener_fd(fd: int, *, notify_address: str) -> bool:
    """Store one bound listening socket fd in systemd's file descriptor store."""

    return _sd_notify(_FDSTORE_PAYLOAD, notify_address=notify_address, fds=(fd,))


def remove_stored_listener_fds(*, notify_address: str) -> bool:
    """Remove stored listener fd(s) for ``LISTENER_FD_NAME`` from systemd."""

    return _sd_notify(_FDSTOREREMOVE_PAYLOAD, notify_address=notify_address)


def clear_stored_listeners_for_exec() -> bool:
    """Drop stored listener fd before an in-process ``os.execv`` restart.

    ``os.execv`` replaces the current process without a systemd restart cycle,
    so systemd would not re-pass ``LISTEN_FDS`` while still holding the port.
    """

    global _ACTIVE_NOTIFY_SOCKET
    notify_address = _ACTIVE_NOTIFY_SOCKET
    if not notify_address:
        return False
    _ACTIVE_NOTIFY_SOCKET = None
    return remove_stored_listener_fds(notify_address=notify_address)


def _close_fd_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _close_socket_quietly(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _validate_listening_fd(
    fd: int,
) -> tuple[socket.socket | None, LoopbackEndpoint | None, str | None]:
    """Validate that ``fd`` is a bound, listening IPv4/IPv6 loopback TCP socket.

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
        if sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1:
            raise ValueError("socket is not listening")
        if sock.family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            if sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY) != 1:
                raise ValueError("IPv6 socket is not IPV6_V6ONLY")
        sockname = sock.getsockname()
        if sock.family == socket.AF_INET6 and len(sockname) >= 4 and int(sockname[3]) != 0:
            raise ValueError(f"unexpected IPv6 scope id {sockname[3]}")
        endpoint = parse_fixed_loopback_endpoint(str(sockname[0]), int(sockname[1]))
        if endpoint is None or endpoint[0] != sock.family:
            raise ValueError(
                f"bound address {sockname[0]}:{sockname[1]} is not a fixed loopback endpoint"
            )
    except (OSError, ValueError) as exc:
        sock.close()
        return None, None, str(exc)

    return sock, endpoint, None


def _bind_loopback_listener(endpoint: LoopbackEndpoint) -> socket.socket:
    """Create, bind, and listen on one fixed numeric loopback endpoint."""

    family, ip_str, port = endpoint
    sock = socket.create_server(
        (ip_str, port),
        family=family,
        backlog=_DEFAULT_BACKLOG,
    )
    try:
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


def claim_inherited_listener(
    expected: LoopbackEndpoint | None,
    *,
    env: MutableMapping[str, str] | None = None,
    pid: int | None = None,
    fd_start: int = SD_LISTEN_FDS_START,
    notify_address: Any = _UNSET,
) -> socket.socket | None:
    """Claim or release systemd-passed descriptors named ``LISTENER_FD_NAME``.

    Verifies PID ownership (``LISTEN_PID == current pid``), fd name
    (``LISTEN_FDNAMES == LISTENER_FD_NAME``), socket type/family/listening
    state, ``IPV6_V6ONLY`` on IPv6, and exact match against ``expected``.
    Unneeded (``expected is None``), mismatched, duplicate, or invalid LM fds
    are closed locally and evicted via ``FDSTOREREMOVE=1``; unrelated fds are
    left untouched.
    """

    if not _supports_fd_passing():
        return None

    target_env = os.environ if env is None else env
    expected_pid = os.getpid() if pid is None else pid

    raw_pid = (target_env.get("LISTEN_PID") or "").strip()
    try:
        listen_pid = int(raw_pid)
    except ValueError:
        return None
    if listen_pid != expected_pid:
        return None

    # Ownership matches this process: consume LISTEN_* so child processes
    # or in-process exec never mistake them for their own inherited descriptors.
    target_env.pop("LISTEN_PID", None)
    raw_fds = (target_env.pop("LISTEN_FDS", None) or "").strip()
    raw_names = target_env.pop("LISTEN_FDNAMES", None)

    try:
        listen_fds = int(raw_fds)
    except ValueError:
        return None
    if listen_fds <= 0 or not raw_names:
        return None

    names = raw_names.split(":")
    if len(names) != listen_fds:
        logger.warning(
            "ignoring systemd LISTEN_FDS=%d with mismatched LISTEN_FDNAMES count=%d",
            listen_fds,
            len(names),
        )
        return None

    matching_fds = [
        fd_start + idx
        for idx, name in enumerate(names)
        if name == LISTENER_FD_NAME
    ]
    if not matching_fds:
        return None

    for fd in matching_fds:
        try:
            os.set_inheritable(fd, False)
        except OSError:
            pass

    resolved_notify = (
        _notify_socket_address(target_env)
        if notify_address is _UNSET
        else notify_address
    )

    def _release(
        reason: str,
        fds_to_close: Sequence[int],
        sock_to_close: socket.socket | None = None,
    ) -> None:
        _close_socket_quietly(sock_to_close)
        for close_fd in fds_to_close:
            _close_fd_quietly(close_fd)
        if resolved_notify is not None:
            remove_stored_listener_fds(notify_address=resolved_notify)
        logger.warning("released systemd fdstore listener (%s)", reason)

    if expected is None:
        _release("no fixed loopback HTTP endpoint requested", matching_fds)
        return None

    if len(matching_fds) != 1:
        _release(
            f"expected 1 fd named {LISTENER_FD_NAME}, got {len(matching_fds)}",
            matching_fds,
        )
        return None

    sock, endpoint, err = _validate_listening_fd(matching_fds[0])
    if sock is None or endpoint is None:
        _release(err or "invalid socket", ())
        return None

    if endpoint != expected:
        _release(
            f"bound {endpoint[1]}:{endpoint[2]} does not match configured {expected[1]}:{expected[2]}",
            (),
            sock,
        )
        return None

    sock.setblocking(False)
    logger.info(
        "Adopted HTTP listening socket %s:%d from systemd fdstore (%s)",
        endpoint[1],
        endpoint[2],
        LISTENER_FD_NAME,
    )
    return sock


class _FDStoreOnLifespanStartup:
    """Pure ASGI middleware that stores the bound listener fd on startup complete.

    Runs only after ``uvicorn.Config.load()`` (including TLS cert/key loading)
    and ASGI application lifespan startup succeed, so startup errors never
    deposit an unusable descriptor in systemd's fdstore.
    """

    def __init__(self, app: Any, *, on_startup_complete: Any) -> None:
        self.app = app
        self._on_startup_complete = on_startup_complete
        self._done = False

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "lifespan" or self._done:
            await self.app(scope, receive, send)
            return

        async def wrapped_send(message: dict[str, Any]) -> None:
            if not self._done and message.get("type") == "lifespan.startup.complete":
                self._done = True
                self._on_startup_complete()
            await send(message)

        await self.app(scope, receive, wrapped_send)


@contextmanager
def systemd_listener(
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 0,
    env: MutableMapping[str, str] | None = None,
) -> Iterator[PreparedSystemdListener]:
    """Own any systemd-managed listener fd across all LM transports.

    Resolves the requested endpoint once, then either adopts a matching
    inherited ``lm-http-listener`` socket, releases both copies of a stale or
    unneeded one (e.g. HTTP->stdio or address change), or binds a fresh
    loopback listener for cold-start FDSTORE handoff.
    """

    global _ACTIVE_NOTIFY_SOCKET

    if not _supports_fd_passing():
        yield PreparedSystemdListener()
        return

    target_env = os.environ if env is None else env
    endpoint = parse_fixed_loopback_endpoint(host, port, transport=transport)
    notify_address = _notify_socket_address(target_env)
    inherited = claim_inherited_listener(
        endpoint,
        env=target_env,
        notify_address=notify_address,
    )

    if inherited is not None:
        if notify_address is not None:
            _ACTIVE_NOTIFY_SOCKET = notify_address
        try:
            yield PreparedSystemdListener(fd=inherited.fileno())
        finally:
            _ACTIVE_NOTIFY_SOCKET = None
            _close_socket_quietly(inherited)
        return

    if endpoint is None or notify_address is None or _fdstore_limit(target_env) < 1:
        yield PreparedSystemdListener()
        return

    try:
        from starlette.middleware import Middleware
    except ImportError:
        yield PreparedSystemdListener()
        return

    listener = _bind_loopback_listener(endpoint)
    stored_in_this_run = False

    def _store_once() -> None:
        nonlocal stored_in_this_run
        global _ACTIVE_NOTIFY_SOCKET
        if store_listener_fd(listener.fileno(), notify_address=notify_address):
            stored_in_this_run = True
            _ACTIVE_NOTIFY_SOCKET = notify_address
            logger.info(
                "Stored HTTP listening socket %s:%d in systemd fdstore (%s)",
                endpoint[1],
                endpoint[2],
                LISTENER_FD_NAME,
            )

    startup_middleware = (
        Middleware(_FDStoreOnLifespanStartup, on_startup_complete=_store_once),
    )
    try:
        yield PreparedSystemdListener(
            fd=listener.fileno(),
            middleware=startup_middleware,
        )
    except BaseException:
        if stored_in_this_run:
            remove_stored_listener_fds(notify_address=notify_address)
        raise
    finally:
        _ACTIVE_NOTIFY_SOCKET = None
        _close_socket_quietly(listener)
