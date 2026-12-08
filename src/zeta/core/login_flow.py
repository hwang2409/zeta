"""Local redirect-server orchestration for provider OAuth logins."""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import hmac
import ipaddress
import queue
import re
import socket
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TextIO, TypeVar
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx


TokenT = TypeVar("TokenT")
# Tolerates loop congestion; every wait is also capped by the publication deadline.
_PUBLICATION_DECISION_TIMEOUT_SECONDS = 20.0


class _PublicationArbiter:
    """Move the credential worker's final publication decision onto the loop."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        task: asyncio.Task[object],
        commit: Callable[[], bool],
        deadline: float,
    ) -> None:
        self._loop = loop
        self._deadline = deadline
        self._task = task
        self._commit = commit
        self.cancel_requested = False
        self.committed = False
        self.decision_failed = False

    def cancel(self) -> None:
        self.cancel_requested = True

    def _wait_seconds(self) -> float:
        remaining = max(0.0, self._deadline - time.monotonic())
        return min(_PUBLICATION_DECISION_TIMEOUT_SECONDS, remaining)

    def is_set(self) -> bool:
        response: concurrent.futures.Future[bool] = concurrent.futures.Future()
        try:
            self._loop.call_soon_threadsafe(self._decide, response)
        except RuntimeError:
            self.decision_failed = True
            return True
        try:
            return not response.result(timeout=self._wait_seconds())
        except TimeoutError:
            if response.cancel():
                self.decision_failed = True
                return True
            try:
                return not response.result(timeout=self._wait_seconds())
            except TimeoutError:
                self.decision_failed = True
                return True

    def _decide(self, response: concurrent.futures.Future[bool]) -> None:
        if not response.set_running_or_notify_cancel():
            return
        allowed = (
            not self.cancel_requested
            and self._task.cancelling() == 0
            and self._commit()
        )
        self.committed = allowed
        response.set_result(allowed)


async def _wait_bounded_work(
    task: asyncio.Task[object],
    on_cancel: Callable[[], None] | None = None,
) -> bool:
    """Wait for bounded worker work and report whether cancellation arrived."""

    cancelled = False
    current = asyncio.current_task()
    assert current is not None
    baseline = current.cancelling()
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
            if on_cancel is not None:
                on_cancel()
    while current.cancelling() > baseline:
        current.uncancel()
    task.result()
    return cancelled


def _save_by_deadline(
    provider: LoginProvider[TokenT],
    tokens: TokenT,
    deadline: float,
    arbiter: _PublicationArbiter,
) -> None:
    # The lock wait starts when the worker runs, so it gets only the time left.
    provider.credential_store.save(
        tokens,
        lock_timeout=max(0.0, deadline - time.monotonic()),
        cancel_event=arbiter,
    )


async def _publish_credentials(
    provider: LoginProvider[TokenT],
    tokens: TokenT,
    timeout: float | None,
    commit: Callable[[], bool] | None,
) -> _PublicationArbiter | None:
    if timeout is None:
        await asyncio.to_thread(provider.credential_store.save, tokens)
        return None

    deadline = time.monotonic() + timeout
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    arbiter = _PublicationArbiter(loop, task, commit or (lambda: True), deadline)
    publication = asyncio.create_task(
        asyncio.to_thread(_save_by_deadline, provider, tokens, deadline, arbiter)
    )
    cancelled = await _wait_bounded_work(publication, arbiter.cancel)
    if cancelled and not arbiter.committed:
        raise asyncio.CancelledError
    if arbiter.decision_failed:
        raise LoginPublicationError
    return arbiter


class CredentialSink(Protocol[TokenT]):
    """The part of a provider credential store used by login."""

    def save(
        self,
        tokens: TokenT,
        *,
        lock_timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Persist tokens."""


ExchangeAuthorizationCode = Callable[
    [httpx.AsyncClient, str, str, str, str], Awaitable[TokenT]
]
BuildAuthorizationURL = Callable[[str, str, str], str]
TokenHandle = Callable[[TokenT], str | None]


@dataclass(frozen=True, slots=True)
class LoginProvider(Generic[TokenT]):
    """Provider operations required by the shared login flow."""

    name: str
    callback_port: int
    callback_path: str
    build_authorization_url: BuildAuthorizationURL
    exchange_authorization_code: ExchangeAuthorizationCode[TokenT]
    credential_store: CredentialSink[TokenT]
    token_handle: TokenHandle[TokenT]
    fixed_callback_host: str | None = None


class LoginError(RuntimeError):
    """Raised for user-facing login failures."""


class LoginPublicationError(LoginError):
    """Raised when the event loop cannot authorize credential publication."""

    def __init__(self) -> None:
        super().__init__("Login could not be saved; try again.")


class LoginPortInUseError(LoginError):
    """Raised when a provider's registered callback port is unavailable."""

    def __init__(self, provider: str, port: int) -> None:
        self.provider = provider
        self.port = port
        provider_label = provider.capitalize()
        super().__init__(
            f"port {port} is already in use for {provider} login "
            f"— close any other {provider_label} login and retry"
        )


@dataclass(frozen=True, slots=True)
class _AuthorizationCode:
    code: str
    state: str


class _CallbackReceiver:
    def __init__(
        self,
        expected_state: str,
        expected_path: str,
        notify: Callable[[], None] | None = None,
    ) -> None:
        self.expected_state = expected_state
        self.expected_path = expected_path
        self._notify = notify
        self._result_lock = threading.Lock()
        self.results: queue.Queue[_AuthorizationCode | LoginError] = queue.Queue(maxsize=1)

    def receive(self, path: str) -> tuple[int, str]:
        parsed = urlsplit(path)
        if parsed.path != self.expected_path:
            return 404, "not found"
        query = parse_qs(parsed.query, keep_blank_values=True)
        state = _query_value(query, "state")
        if state != self.expected_state:
            self._set_result(LoginError("OAuth state mismatch"))
            return 400, "login failed: OAuth state mismatch"
        error = _query_value(query, "error")
        if error:
            description = _query_value(query, "error_description")
            message = f"OAuth provider returned {error}"
            if description:
                message += f": {description}"
            self._set_result(LoginError(message))
            return 400, "login failed"
        code = _query_value(query, "code")
        if not code:
            self._set_result(LoginError("OAuth callback did not include a code"))
            return 400, "login failed: callback did not include a code"
        self._set_result(_AuthorizationCode(code, state))
        return 200, "login complete; you may close this window"

    def _set_result(self, result: _AuthorizationCode | LoginError) -> None:
        with self._result_lock:
            if self.results.full():
                return
            self.results.put_nowait(result)
            if self._notify is not None:
                self._notify()


def _query_value(query: dict[str, list[str]], name: str) -> str:
    values = query.get(name)
    if values is None or len(values) != 1:
        return ""
    return values[0]


_REQUEST_LINE_LIMIT = 4096
_HEADER_LIMIT = 16 * 1024
_QUERY_LIMIT = 8192
_HEADER_DEADLINE = 5
_CALLBACK_ATTEMPTS = 8
_HTTP_FIELD = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


class LoginListenerError(LoginError):
    """The fixed loopback callback listener could not start."""


async def _read_fixed_frame(connection: socket.socket) -> tuple[bytes, bytes] | None:
    loop = asyncio.get_running_loop()
    data = bytearray()
    while True:
        line_end = data.find(b"\r\n")
        if line_end + 2 > _REQUEST_LINE_LIMIT or (line_end < 0 and len(data) >= _REQUEST_LINE_LIMIT):
            return None
        header_end = data.find(b"\r\n\r\n", line_end) if line_end >= 0 else -1
        if header_end >= 0:
            return _bounded_fixed_frame(data, line_end, header_end)
        if line_end >= 0 and len(data) - (line_end + 2) >= _HEADER_LIMIT:
            return None
        maximum = _REQUEST_LINE_LIMIT + _HEADER_LIMIT - len(data)
        chunk = await loop.sock_recv(connection, min(4096, maximum))
        if not chunk:
            return None
        data.extend(chunk)


def _bounded_fixed_frame(data: bytearray, line_end: int, header_end: int) -> tuple[bytes, bytes] | None:
    header_start = line_end + 2
    frame_end = header_end + 4
    if frame_end - header_start > _HEADER_LIMIT or len(data) != frame_end:
        return None
    return bytes(data[:line_end]), bytes(data[header_start:header_end])


def _parse_fixed_http(request_line: bytes, header_block: bytes, host: str) -> str | None:
    if any(byte < 32 or byte > 126 for byte in request_line):
        return None
    parts = request_line.decode("ascii").split(" ")
    if len(parts) != 3 or parts[0] != "GET" or parts[2] not in {"HTTP/1.0", "HTTP/1.1"}:
        return None
    headers = _parse_fixed_headers(header_block)
    if headers is None:
        return None
    if (
        headers.get(b"host") != host.encode("ascii")
        or b"origin" in headers or b"transfer-encoding" in headers
        or headers.get(b"content-length", b"0") != b"0"
    ):
        return None
    return parts[1]


def _parse_fixed_headers(header_block: bytes) -> dict[bytes, bytes] | None:
    headers: dict[bytes, bytes] = {}
    for line in header_block.split(b"\r\n"):
        name, separator, value = line.partition(b":")
        name = name.lower()
        if (
            not separator or not _HTTP_FIELD.fullmatch(name)
            or any(byte < 32 and byte != 9 or byte == 127 for byte in value)
            or name in headers
        ):
            return None
        headers[name] = value.strip(b" \t")
    return headers


def _parse_fixed_query(query: str) -> dict[str, str] | None:
    if re.search(r"%(?![0-9a-fA-F]{2})", query):
        return None
    try:
        pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True, errors="strict")
    except ValueError:
        return None
    fields = dict(pairs)
    if len(fields) != len(pairs) or any(
        not value.isascii() or any(ord(char) < 32 or ord(char) == 127 for char in value)
        for value in fields.values()
    ):
        return None
    return fields


def _validate_fixed_query(target: str, path: str, expected_state: str) -> _AuthorizationCode | LoginError | None:
    request_path, separator, query = target.partition("?")
    if request_path != path or not separator or len(query) > _QUERY_LIMIT or "#" in target:
        return None
    fields = _parse_fixed_query(query)
    if fields is None or not hmac.compare_digest(fields.get("state", ""), expected_state):
        return None
    if set(fields) == {"state", "code"} and fields["code"].strip():
        return _AuthorizationCode(fields["code"], expected_state)
    if fields.get("error") and fields.keys() <= {"state", "error", "error_description", "error_uri"}:
        return LoginError("OAuth provider declined authorization")
    return None


async def _fixed_request(
    connection: socket.socket, host: str, path: str, expected_state: str
) -> _AuthorizationCode | LoginError | None:
    frame = await _read_fixed_frame(connection)
    if frame is None:
        return None
    target = _parse_fixed_http(*frame, host)
    if target is None:
        return None
    return _validate_fixed_query(target, path, expected_state)


async def _fixed_callback(
    listener: socket.socket, host: str, path: str, state: str
) -> _AuthorizationCode:
    loop = asyncio.get_running_loop()
    for _ in range(_CALLBACK_ATTEMPTS):
        try:
            connection, peer = await loop.sock_accept(listener)
        except OSError:
            raise LoginListenerError("the fixed login callback listener could not accept a connection") from None
        with connection:
            connection.setblocking(False)
            result = None
            try:
                async with asyncio.timeout(_HEADER_DEADLINE):
                    if ipaddress.ip_address(peer[0]).is_loopback:
                        result = await _fixed_request(connection, host, path, state)
                    if result is not None:
                        listener.close()
                    status = b"200 OK" if isinstance(result, _AuthorizationCode) else b"400 Bad Request"
                    await loop.sock_sendall(
                        connection, b"HTTP/1.1 " + status + b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
            except (OSError, TimeoutError):
                pass
        if isinstance(result, LoginError):
            raise result
        if result is not None:
            return result
    raise LoginError("too many invalid OAuth callbacks")


def _fixed_listener(provider: LoginProvider[TokenT]) -> socket.socket:
    try:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", provider.callback_port))
            listener.listen(1)
            listener.setblocking(False)
        except BaseException:
            listener.close()
            raise
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise LoginPortInUseError(provider.name, provider.callback_port) from None
        raise LoginListenerError("the fixed login callback listener could not start") from None
    return listener


async def _fixed_login(
    provider: LoginProvider[TokenT],
    pkce: tuple[str, str, str],
    announce: Callable[[str], None],
    timeout_seconds: float,
) -> TokenT:
    verifier, challenge, state = pkce
    host = provider.fixed_callback_host
    assert host is not None
    redirect = f"http://{host}:{provider.callback_port}{provider.callback_path}"
    try:
        with _fixed_listener(provider) as listener:
            async with asyncio.timeout(min(timeout_seconds, 300)):
                announce(provider.build_authorization_url(state, challenge, redirect))
                result = await _fixed_callback(
                    listener, f"{host}:{provider.callback_port}", provider.callback_path, state
                )
                async with httpx.AsyncClient(trust_env=False) as client:
                    return await provider.exchange_authorization_code(
                        client, result.code, result.state, verifier, redirect
                    )
    except TimeoutError:
        raise LoginError("login timed out") from None


async def run_login(
    provider: LoginProvider[TokenT],
    build_pkce: Callable[[], tuple[str, str, str]],
    *,
    timeout_seconds: float = 300,
    output: TextIO | None = None,
    on_authorization_url: Callable[[str], None] | None = None,
    publication_timeout_seconds: float | None = None,
    on_publication_commit: Callable[[], bool] | None = None,
    publication_owner: Callable[[Callable[[], Awaitable[object]]], Awaitable[object]] | None = None,
) -> str | None:
    """Run one provider login and return its optional account handle."""

    def announce(url: str) -> None:
        if on_authorization_url is not None:
            on_authorization_url(url)
        else:
            print(
                f"open this URL to log in with {provider.name}:\n{url}",
                file=output or sys.stdout,
                flush=True,
            )

    async def publish_tokens(tokens: TokenT, timeout: float | None) -> None:
        async def publish() -> object:
            return await _publish_credentials(provider, tokens, timeout, on_publication_commit)

        if publication_owner is None:
            await publish()
        else:
            await publication_owner(publish)

    pkce = build_pkce()
    if provider.fixed_callback_host is not None:
        tokens = await _fixed_login(provider, pkce, announce, timeout_seconds)
        timeout = publication_timeout_seconds
        if timeout is None:
            timeout = _PUBLICATION_DECISION_TIMEOUT_SECONDS
        await publish_tokens(tokens, timeout)
        return provider.token_handle(tokens)

    verifier, challenge, state = pkce
    callback_ready = asyncio.Event()
    receiver = _CallbackReceiver(state, provider.callback_path, callback_ready.set)
    published = False
    connections: set[asyncio.StreamWriter] = set()

    async def handle_callback(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        connections.add(writer)
        try:
            request_line = await reader.readline()
            try:
                method, target, _version = request_line.decode("latin-1").split(" ", 2)
            except ValueError:
                status, message = 400, "bad request"
            else:
                while True:
                    header = await reader.readline()
                    if header in {b"", b"\r\n", b"\n"}:
                        break
                if method.upper() != "GET":
                    status, message = 405, "method not allowed"
                else:
                    status, message = receiver.receive(target)
            body = message.encode("utf-8")
            writer.write(
                f"HTTP/1.1 {status}\r\n"
                "Content-Type: text/plain; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n".encode("ascii") + body
            )
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            connections.discard(writer)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, RuntimeError):
                pass

    try:
        server = await asyncio.start_server(
            handle_callback, host="127.0.0.1", port=provider.callback_port
        )
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        raise LoginPortInUseError(provider.name, provider.callback_port) from exc
    sockets = server.sockets or ()
    if not sockets:
        server.close()
        await server.wait_closed()
        raise LoginError("login callback listener could not start")
    callback_port = sockets[0].getsockname()[1]
    redirect_uri = f"http://localhost:{callback_port}{provider.callback_path}"
    try:
        authorization_url = provider.build_authorization_url(state, challenge, redirect_uri)
        announce(authorization_url)
        try:
            await asyncio.wait_for(callback_ready.wait(), timeout_seconds)
        except asyncio.TimeoutError:
            raise LoginError("login timed out after 5 minutes")
        try:
            result = receiver.results.get_nowait()
        except queue.Empty:
            raise LoginError("OAuth callback was not received") from None
        if isinstance(result, LoginError):
            raise result
        async with httpx.AsyncClient() as client:
            tokens = await provider.exchange_authorization_code(
                client,
                result.code,
                result.state,
                verifier,
                redirect_uri,
            )
        await publish_tokens(tokens, publication_timeout_seconds)
        published = True
        return provider.token_handle(tokens)
    finally:
        server.close()
        # wait_closed() waits for every handler; an idle client (browser preconnect) never sends a
        # request, so drop open connections instead of waiting for the peer to close them.
        for writer in connections:
            writer.transport.abort()
        try:
            await server.wait_closed()
        except asyncio.CancelledError:
            if not published:
                raise


__all__ = [
    "LoginError",
    "LoginListenerError",
    "LoginPortInUseError",
    "LoginProvider",
    "LoginPublicationError",
    "run_login",
]
