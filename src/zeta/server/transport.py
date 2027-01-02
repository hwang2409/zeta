"""Serve WebSocket adapter and shared listener authentication and discovery."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import errno
import fcntl
import hmac
import json
import logging
import os
import secrets
import signal
import socket
import stat
import sys
import time
import weakref
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import MultipleValuesError
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.protocol import State

from .._unix_permissions import prepare_socket_directory
from ..core.thread_call import run_owned_thread_call
from ..locking import open_created, socket_lock
from ..runtime.offload import await_joined_offload
from ..web_devices import WebDevices, WebDevicesError
from .protocol import MAX_FRAME_BYTES, ErrorDescriptor, ProtocolError
from .web import SOCKET_PATH, WebApp, WebConnection
from .web.access import local_origins

if TYPE_CHECKING:
    from .server import ZetaServer, _Client

_UPGRADE_TIMEOUT = 5
_LOGGER = logging.getLogger("zeta.server.websocket")
_LOGGER.disabled = True


class ServerAlreadyListeningError(RuntimeError):
    def __init__(self, path: Path) -> None:
        super().__init__(f"a server is already listening on {path}")


def _try_flock(fd: int) -> bool:
    try:
        with socket_lock():
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


class _UnixSocketListener:
    def __init__(
        self,
        path: Path,
        server: asyncio.AbstractServer,
        lock_fd: int,
        identity: tuple[int, int],
    ) -> None:
        self.path = path
        self.server = server
        self._lock_fd = lock_fd
        self._identity = identity

    @classmethod
    def is_listening(cls, path: Path) -> bool:
        """True if another process holds the listener lock or accepts connections on `path`."""
        try:
            lock_fd = os.open(f"{path}.lock", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        except OSError:
            pass
        else:
            try:
                if not _try_flock(lock_fd):
                    return True
            finally:
                os.close(lock_fd)
        try:
            path_stat = path.lstat()
        except FileNotFoundError:
            return False
        if not stat.S_ISSOCK(path_stat.st_mode):
            return False
        try:
            return cls._socket_accepts(path)
        except RuntimeError:
            return False

    @classmethod
    async def start(
        cls,
        path: Path,
        accept: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
    ) -> _UnixSocketListener:
        await asyncio.to_thread(prepare_socket_directory, path.parent)
        # async-blocking: one local lock-file open at serve startup, moved unchanged from server.py
        lock_fd = open_created(
            f"{path}.lock",
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
        try:
            if not _try_flock(lock_fd):
                raise ServerAlreadyListeningError(path)
            cls._prepare_path(path)
            unix_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            identity: tuple[int, int] | None = None
            try:
                unix_socket.bind(str(path))
                # async-blocking: one lstat of the socket just bound, moved unchanged from server.py
                socket_stat = path.lstat()
                identity = (socket_stat.st_dev, socket_stat.st_ino)
                os.chmod(path, 0o600)
                server = await asyncio.start_unix_server(
                    accept, sock=unix_socket, limit=MAX_FRAME_BYTES + 1
                )
                return cls(path, server, lock_fd, identity)
            except BaseException:
                unix_socket.close()
                if identity is not None:
                    cls._unlink_if_owned(path, identity)
                raise
        except BaseException:
            os.close(lock_fd)
            raise

    async def close(self) -> None:
        try:
            self.server.close()
            await self.server.wait_closed()
            self._unlink_if_owned(self.path, self._identity)
        finally:
            os.close(self._lock_fd)

    @staticmethod
    def _socket_accepts(path: Path) -> bool:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(str(path))
        except OSError as exc:
            if exc.errno not in {errno.ECONNREFUSED, errno.ENOENT}:
                raise RuntimeError(f"could not inspect socket: {path}") from exc
            return False
        else:
            return True
        finally:
            probe.close()

    @classmethod
    def _prepare_path(cls, path: Path) -> None:
        try:
            path_stat = path.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(path_stat.st_mode):
            raise RuntimeError(f"refusing to replace non-socket path: {path}")
        if cls._socket_accepts(path):
            raise ServerAlreadyListeningError(path)
        cls._unlink_if_owned(path, (path_stat.st_dev, path_stat.st_ino))

    @staticmethod
    def _unlink_if_owned(path: Path, identity: tuple[int, int]) -> None:
        try:
            path_stat = path.lstat()
        except FileNotFoundError:
            return
        if (path_stat.st_dev, path_stat.st_ino) == identity:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()



def validate_origins(origins: Sequence[str]) -> tuple[str, ...]:
    validated: list[str] = []
    for origin in origins:
        try:
            parsed = urlsplit(origin)
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"invalid WebSocket origin: {origin!r}") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or port is None
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or origin != f"{parsed.scheme}://{parsed.netloc}"
        ):
            raise ValueError(
                f"WebSocket origin must be an exact scheme://host:port: {origin!r}"
            )
        if origin not in validated:
            validated.append(origin)
    return tuple(validated)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_matches(supplied: object, expected: str | None) -> bool:
    return (
        expected is not None
        and isinstance(supplied, str)
        and supplied.isascii()
        and hmac.compare_digest(supplied, expected)
    )


_AUTH_PREFIXES = {"zeta.bearer.": "bearer", "zeta.device.": "device", "zeta.pair.": "pair"}


def _parse_subprotocol_auth(
    fields: Sequence[str],
) -> tuple[str, str | None]:
    protocols = [item.strip() for field in fields for item in field.split(",")]
    found = [
        (kind, item[len(prefix):])
        for item in protocols
        for prefix, kind in _AUTH_PREFIXES.items()
        if item.startswith(prefix)
    ]
    if not found:
        return ("none", None)
    if len(found) != 1 or "zeta.v1" not in protocols or not found[0][1]:
        return ("invalid", None)
    return found[0]


# web_devices_v1: poll the devices file this often, so a revoke closes live sockets within 2 s
DEVICE_CHECK_SECONDS = 1.0
DEVICE_REVOKED_CLOSE = 4401
# this many failed pairing handshakes in the window void every pending code
PAIRING_FAILURE_LIMIT, PAIRING_FAILURE_WINDOW = 5, 600.0


# TCP sockets that have not sent a valid token; a new one past the cap closes the oldest.
MAX_TCP_HANDSHAKES = 32


class TcpDiscovery:
    """Own the per-port lock, publish the token, and hold sockets until they present it."""

    def __init__(self, home: Path, port: int, instance_id: str, warn: Callable[[str], None]) -> None:
        self._path = home / "run" / f"serve.tcp.{port}.json"
        self._port = port
        self._instance_id = instance_id
        self._lock_fd: int | None = None
        self.token: str | None = None
        self._warn = warn
        # Unauthenticated clients, oldest first; none of them holds a registry slot.
        self._handshakes: dict[_Client, None] = {}
        self._admitting = True

    def stop_admission(self) -> None:
        """Close every pending handshake and refuse new ones."""
        self._admitting = False
        for client in self._handshakes:
            client.writer.close()

    async def handshake(self, client: _Client, timeout: float) -> dict[str, Any] | None:
        """Return the client's first frame if it is a hello with this token; else close it."""
        if not self._admitting:
            client.writer.close()
            return None
        if len(self._handshakes) >= MAX_TCP_HANDSHAKES:
            oldest = next(iter(self._handshakes))
            del self._handshakes[oldest]
            self._warn("closing serve connection: pending TCP handshake limit reached")
            oldest.writer.close()
        self._handshakes[client] = None
        try:
            return await self._authenticate(client, timeout)
        finally:
            self._handshakes.pop(client, None)

    async def _authenticate(self, client: _Client, timeout: float) -> dict[str, Any] | None:
        line = await client.read_frame_before(timeout, "hello")
        if not line or client.writer.is_closing():  # closing: evicted or stopped after the read finished
            await client.refuse(None)
            return None
        try:
            request = client.codec.parse_request(line)
        except ProtocolError:
            request = None
        if request is not None and request["method"] == "hello" and token_matches(
            request["params"].pop("token", None), self.token
        ):
            return request
        await client.refuse(
            ProtocolError(ErrorDescriptor.AUTHENTICATION_REQUIRED, "missing or invalid TCP serve token")
        )
        return None

    async def start(self, server: asyncio.Server) -> None:
        self._lock_fd = await run_owned_thread_call(
            partial(acquire_connection_lock, self._path.with_suffix(".json.lock"), transport="TCP"),
            os.close,
            close_is_thread_safe=True,
        )
        self.token = new_token()
        await server.start_serving()
        await await_joined_offload(
            write_connection_file,
            self._path,
            payload={"port": self._port, "token": self.token, "pid": os.getpid(), "instance_id": self._instance_id},
            transport="TCP",
        )

    async def close(self) -> None:
        if self._lock_fd is not None:
            try:
                await asyncio.to_thread(
                    release_connection_lock, self._path, secure_parent=True,
                    token=self.token, lock_fd=self._lock_fd,
                )
            finally:
                self._lock_fd = None
                self.token = None


class WebSocketServer:
    """Own the secure loopback listener and its connection-discovery file."""

    def __init__(
        self,
        *,
        port: int,
        origins: Sequence[str],
        path: Path,
        lock_path: Path,
        secure_parent: bool,
        accept: Callable[[object, object], Awaitable[None]],
        instance_id: str,
        devices: WebDevices | None = None,
        web: WebApp | None = None,
    ) -> None:
        if not 0 <= port <= 65535:
            raise ValueError("ws_port must be between 0 and 65535")
        self.port = port
        self.origins = validate_origins(origins)
        self.web = web
        self.path = path
        self.lock_path = lock_path
        self.secure_parent = secure_parent
        self.accept = accept
        self.instance_id = instance_id
        self.token: str | None = None
        self.controller_token: str | None = None
        self.observer_token: str | None = None
        self.server: Server | None = None
        self._lock_fd: int | None = None
        self.devices = devices
        # live device sockets: device id and the order their authentication finished
        self._device_connections: weakref.WeakKeyDictionary[ServerConnection, tuple[str, int]] = (
            weakref.WeakKeyDictionary()
        )
        self._device_admissions = 0
        self._device_stamp: object = object()
        self._device_closes: set[asyncio.Task[None]] = set()
        self._device_watch: asyncio.Task[None] | None = None
        self._device_watch_logged = False
        self._pairing_failures: collections.deque[float] = collections.deque()
        # one pairing handshake at a time, so concurrent guesses cannot all read a code before the limit voids it
        self._pairing_lock = asyncio.Lock()

    async def start(self) -> None:
        self._lock_fd = await asyncio.to_thread(
            acquire_connection_lock, self.lock_path, self.secure_parent
        )
        if self.web:
            await self.web.access.start()
        self.controller_token = new_token()
        self.observer_token = new_token()
        self.token = self.controller_token
        self.server = await serve(
            self._handle,
            "127.0.0.1",
            self.port,
            process_request=self._authorize,
            create_connection=WebConnection if self.web else None,
            subprotocols=["zeta.v1"],
            select_subprotocol=lambda _connection, protocols: (
                "zeta.v1" if "zeta.v1" in protocols else None
            ),
            # permessage-deflate only when the client offers it (browsers do);
            # other clients keep raw frames. library defaults: window 12 bits,
            # memLevel 5, about 40 KiB of zlib state per connection. max_size
            # bounds the inflated size of incoming messages.
            compression="deflate",
            open_timeout=_UPGRADE_TIMEOUT,
            close_timeout=1,
            max_size=MAX_FRAME_BYTES - 1,
            logger=_LOGGER,
        )
        if self.server.sockets:
            self.port = int(self.server.sockets[0].getsockname()[1])
        payload: dict[str, object] = {
            "port": self.port,
            # ``token`` remains the controller credential for existing clients.
            "token": self.controller_token,
            "controller_token": self.controller_token,
            "observer_token": self.observer_token,
            "pid": os.getpid(),
            "instance_id": self.instance_id,
            "origins": list(self.origins),
            "ws_auth": ["subprotocol", "query", *(("device", "pair") if self.devices is not None else ())],
        }
        if self.web and self.web.proxy_origin:
            payload["web_origin"] = self.web.proxy_origin
        await asyncio.to_thread(
            write_connection_file,
            self.path,
            secure_parent=self.secure_parent,
            payload=payload,
        )
        if self.devices is not None:
            await self.check_devices()
            self._device_watch = asyncio.create_task(self._watch_devices())
        await asyncio.to_thread(
            print,
            f"zeta serve: websocket ready: ws://127.0.0.1:{self.port}/",
            file=sys.stderr,
        )

        if self.web:
            print(f"zeta serve: web app: {local_origins(self.port)[0]}/", file=sys.stderr)
            if self.web.proxy_origin:
                print(f"zeta serve: web proxy URL: {self.web.proxy_origin}/", file=sys.stderr)

    def _authorize_bearer(
        self, connection: ServerConnection, bearer: str | None
    ) -> Response | None:
        if token_matches(bearer, self.controller_token):
            connection.max_role = "controller"
            return None
        if token_matches(bearer, self.observer_token):
            connection.max_role = "observer"
            return None
        return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")

    async def _authorize_app(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        """The hosted app's socket: admitted by who the browser is, never by a token."""
        assert self.web is not None
        identity = await self.web.access.admit(request, connection.remote_address, self.port, socket=True)
        if identity is None:
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden\n")
        auth_kind, credential = _parse_subprotocol_auth(
            request.headers.get_all("Sec-WebSocket-Protocol")
        )
        if auth_kind in {"device", "pair"}:
            response = await self._authorize_device(connection, auth_kind, credential)
        elif auth_kind != "none":  # a serve token belongs on the native socket at `/`
            response = connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        else:
            response = None
            connection.max_role = "controller"
        if response is None:
            connection.web_identity = identity
        return response

    async def _authorize(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        if self.web:
            assert isinstance(connection, WebConnection)
            if self.web.serves_http(connection, request):
                identity = await self.web.access.admit(
                    request, connection.remote_address, self.port, socket=False,
                )
                return self.web.http_response(connection, request, identity, port=self.port)
        if self.web and request.path == SOCKET_PATH:
            return await self._authorize_app(connection, request)
        auth_kind, bearer = _parse_subprotocol_auth(
            request.headers.get_all("Sec-WebSocket-Protocol")
        )
        if auth_kind == "invalid":
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        if auth_kind in {"device", "pair"}:
            # Origin first: a refused page must not spend the pairing failure budget
            return self._refuse_origin(connection, request) or await self._authorize_device(
                connection, auth_kind, bearer
            )
        if auth_kind == "bearer":
            response = self._authorize_bearer(connection, bearer)
            if response is not None:
                return response
        else:
            supplied = parse_qs(
                urlsplit(request.path).query, keep_blank_values=True
            ).get("token", [])
            if (
                len(supplied) != 1
                or not token_matches(supplied[0], self.controller_token)
            ):
                return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
            connection.max_role = "controller"
        return self._refuse_origin(connection, request)

    def _refuse_origin(self, connection: ServerConnection, request: Request) -> Response | None:
        try:
            origin = request.headers.get("Origin")
        except MultipleValuesError:
            return connection.respond(HTTPStatus.BAD_REQUEST, "Bad Request\n")
        if origin is not None and origin not in self.origins:
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden\n")
        return None

    async def _authorize_device(
        self, connection: ServerConnection, kind: str, credential: str | None
    ) -> Response | None:
        devices = self.devices
        if devices is None:
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        if kind == "device":
            device_id = await asyncio.to_thread(devices.authenticate, credential)
            if device_id is None:
                return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
            connection.max_role = "controller"
            connection.device_id = device_id
            self._device_admissions += 1
            self._device_connections[connection] = (device_id, self._device_admissions)
            return None
        async with self._pairing_lock:
            code = await asyncio.to_thread(devices.pending_code, credential)
            if code is None:
                now = time.monotonic()
                failures = self._pairing_failures
                while failures and now - failures[0] > PAIRING_FAILURE_WINDOW:
                    failures.popleft()
                failures.append(now)
                if len(failures) >= PAIRING_FAILURE_LIMIT:
                    failures.clear()
                    with contextlib.suppress(WebDevicesError, OSError, ValueError):
                        await asyncio.to_thread(devices.void_codes)
                return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        connection.max_role = "pairing"
        connection.pairing_code = code
        return None

    async def check_devices(self) -> None:
        """Re-read the devices file when it changed, then close every live socket of a revoked device."""
        devices = self.devices
        if devices is None:
            return
        stamp = await asyncio.to_thread(devices.stamp)
        if stamp == self._device_stamp:
            return
        self._device_stamp = stamp
        # a socket admitted after this read began was checked against a file at least this new
        admitted = self._device_admissions
        try:
            ids = await asyncio.to_thread(devices.device_ids)  # None: device auth is off, close them all
        except OSError:
            self._device_stamp = object()  # a transient read error: keep the sockets, read again on the next poll
            return
        for connection, (device_id, order) in list(self._device_connections.items()):
            if ids is not None and device_id in ids:
                continue
            if connection.state in (State.CLOSING, State.CLOSED):
                del self._device_connections[connection]
                continue
            if order > admitted or connection.state is not State.OPEN:
                self._device_stamp = object()  # check it again on the next poll
                continue
            del self._device_connections[connection]
            task = asyncio.create_task(connection.close(DEVICE_REVOKED_CLOSE, "device_revoked"))
            self._device_closes.add(task)
            task.add_done_callback(self._device_closes.discard)

    async def _watch_devices(self) -> None:
        while True:
            await asyncio.sleep(DEVICE_CHECK_SECONDS)
            try:
                await self.check_devices()
            except Exception:  # noqa: BLE001 - the watch must outlive a refused or replaced home
                if not self._device_watch_logged:
                    self._device_watch_logged = True
                    _LOGGER.warning("web-device revoke check failed; retrying every second")
            else:
                self._device_watch_logged = False

    async def _handle(self, connection: ServerConnection) -> None:
        adapter = WebSocketConnection(connection)
        await self.accept(adapter, adapter)

    async def close(self) -> None:
        if self._device_watch is not None:
            self._device_watch.cancel()
            await asyncio.gather(self._device_watch, return_exceptions=True)
            self._device_watch = None
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        if self._lock_fd is not None:
            await asyncio.to_thread(
                release_connection_lock,
                self.path,
                secure_parent=self.secure_parent,
                token=self.token,
                lock_fd=self._lock_fd,
            )
            self._lock_fd = None
            self.token = None
            self.controller_token = None
            self.observer_token = None


class WebSocketConnection:
    """Expose WebSocket messages as the stream interface used by ``_Client``."""

    def __init__(self, connection: ServerConnection) -> None:
        self._connection = connection
        self._pending: bytes | None = None
        self._close_task: asyncio.Task[None] | None = None
        self.transport = connection.transport
        self.max_role = getattr(connection, "max_role", "controller")
        self.device_id = getattr(connection, "device_id", None)
        self.pairing_code = getattr(connection, "pairing_code", None)
        # web_identity_v1: how the hosted app's socket was admitted (None elsewhere)
        self.web_identity = getattr(connection, "web_identity", None)
        # Diagnostics captured once at accept (no behavior change): the remote
        # address and the request User-Agent, so a refusal log can name the page.
        request = getattr(connection, "request", None)
        headers = getattr(request, "headers", None)
        try:
            self.user_agent = headers.get("User-Agent") if headers is not None else None
        except MultipleValuesError:
            self.user_agent = None
        remote = getattr(connection, "remote_address", None)
        self.remote_address = f"{remote[0]}:{remote[1]}" if remote else None

    async def read(self, _size: int) -> bytes:
        try:
            message = await self._connection.recv()
        except ConnectionClosed:
            return b""
        if isinstance(message, bytes):
            await self._connection.close(1003)
            return b""
        return message.encode("utf-8") + b"\n"

    def peer_closed(self) -> bool:
        return self._connection.state in (State.CLOSING, State.CLOSED)

    def write(self, payload: bytes) -> None:
        if self._pending is not None:
            raise RuntimeError("WebSocket write already pending")
        self._pending = payload.removesuffix(b"\n")

    async def drain(self) -> None:
        if self._pending is None:
            return
        payload, self._pending = self._pending, None
        try:
            await self._connection.send(payload, text=True)
        except ConnectionClosed as exc:
            raise BrokenPipeError("WebSocket peer closed") from exc

    def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._connection.close())

    async def wait_closed(self) -> None:
        if self._close_task is not None:
            with contextlib.suppress(ConnectionClosed):
                await self._close_task
        await self._connection.wait_closed()


async def run_server(server: ZetaServer) -> None:
    from .. import __file__ as package_file
    from ..runtime.update_notice import process_update_monitor

    loop = asyncio.get_running_loop()
    monitor = process_update_monitor(package_file or "")
    unsubscribe = monitor.subscribe(server.publish_update)
    stopped = server.stop_requested
    installed: list[signal.Signals] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, server.stop_requested.set)
        except (NotImplementedError, RuntimeError):
            continue
        installed.append(signum)
    serving: asyncio.Task[None] | None = None
    try:
        await server.start()
        monitor.start()
        serving = asyncio.create_task(server.serve_forever())
        await stopped.wait()
    finally:
        unsubscribe()
        # close also owns a failed start: it is the one shutdown point for telemetry
        await server.close()
        if serving is not None:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
        await monitor.close()
        for signum in installed:
            loop.remove_signal_handler(signum)


def _prepare_parent(
    path: Path, *, secure_parent: bool, repair_parent: bool = True
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    info = os.fstat(parent_fd)
    if secure_parent and repair_parent:
        os.fchmod(parent_fd, 0o700)
    elif info.st_uid != os.getuid() or info.st_mode & 0o022:
        os.close(parent_fd)
        raise ValueError(
            "refusing unsafe WebSocket discovery parent; make a private "
            "subdirectory instead of using /tmp"
        )
    return parent_fd


def acquire_connection_lock(
    path: Path, secure_parent: bool = True, *, transport: str = "WebSocket"
) -> int:
    parent_fd = _prepare_parent(path, secure_parent=secure_parent)
    fd = -1
    try:
        fd = open_created(
            path.name,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=parent_fd,
        )
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"refusing unsafe {transport} lock file: {path}")
        os.fchmod(fd, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            pid = ""
            for _ in range(10):
                pid = os.pread(fd, 64, 0).decode(errors="replace").strip()
                if pid:
                    break
                time.sleep(0.01)
            raise ValueError(
                f"{transport} server already running for this ZETA_HOME "
                f"(pid {pid or 'unknown'}); stop it before starting another"
            ) from exc
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        os.fsync(fd)
        result, fd = fd, -1
        return result
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(parent_fd)


def release_connection_lock(
    path: Path, *, secure_parent: bool, token: str | None, lock_fd: int
) -> None:
    try:
        if token is not None:
            remove_connection_file(path, secure_parent=secure_parent, token=token)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def write_connection_file(
    path: Path,
    *,
    secure_parent: bool = True,
    payload: dict[str, object],
    transport: str = "WebSocket",
) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode()
    parent_fd = _prepare_parent(path, secure_parent=secure_parent)
    temporary = f".{path.name}.{secrets.token_hex(16)}.tmp"
    fd = -1
    try:
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent_fd,
        )
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            existing = os.lstat(path.name, dir_fd=parent_fd)
        except FileNotFoundError:
            existing = None
        if existing is not None and (
            stat.S_ISLNK(existing.st_mode) or not stat.S_ISREG(existing.st_mode)
        ):
            raise ValueError(f"refusing unsafe {transport} discovery file: {path}")
        os.replace(temporary, path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=parent_fd)
        os.close(parent_fd)


def remove_connection_file(
    path: Path, *, secure_parent: bool, token: str
) -> None:
    try:
        parent_fd = _prepare_parent(
            path, secure_parent=secure_parent, repair_parent=False
        )
    except (OSError, ValueError) as exc:
        _LOGGER.warning("could not safely remove WebSocket discovery file: %s", exc)
        return
    fd = -1
    try:
        fd = os.open(
            path.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=parent_fd,
        )
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return
        with os.fdopen(fd) as handle:
            fd = -1
            value = json.load(handle)
        if token_matches(value.get("token"), token):
            os.unlink(path.name, dir_fd=parent_fd)
    except (OSError, ValueError, AttributeError):
        return
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(parent_fd)


__all__ = ["WebSocketServer", "run_server"]
