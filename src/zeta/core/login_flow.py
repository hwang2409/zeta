"""Local redirect-server orchestration for provider OAuth logins."""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import hmac
import ipaddress
import re
import socket
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Generic, Protocol, TextIO, TypeVar
from urllib.parse import parse_qsl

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
        publication = asyncio.create_task(asyncio.to_thread(provider.credential_store.save, tokens))
        await _wait_bounded_work(publication)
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


class DeviceAuthorization(Protocol):
    """A pending device authorization: the user opens the URL and types the code."""

    verification_url: str
    user_code: str


@dataclass(frozen=True, slots=True)
class DeviceLogin(Generic[TokenT]):
    """A provider's device-code flow: no redirect, so it works from any device."""

    request: Callable[[httpx.AsyncClient], Awaitable[DeviceAuthorization]]
    complete: Callable[[httpx.AsyncClient, DeviceAuthorization], Awaitable[TokenT]]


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
    device_login: DeviceLogin[TokenT] | None = None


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


# One validator and one one-shot slot serve every callback path: each loopback
# listener, and later a submitted URL. No result, exception, or repr carries input text.


@dataclass(frozen=True, slots=True)
class CallbackContract:
    """The one redirect a pending login accepts."""

    host: str
    port: int
    path: str
    state: str = field(repr=False)

    @property
    def redirect_uri(self) -> str:
        return f"http://{self.host}:{self.port}{self.path}"


@dataclass(frozen=True, slots=True)
class AuthorizationCode:
    code: str = field(repr=False)
    state: str = field(repr=False)


class Rejected(Enum):
    MALFORMED = "callback_url_invalid"
    STATE_MISMATCH = "state_mismatch"


MAX_CALLBACK_URL_LENGTH = 4096
_BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_SUCCESS_REQUIRED = frozenset({"code", "state"})
_SUCCESS_ALLOWED = _SUCCESS_REQUIRED | {"scope", "iss"}
_ERROR_REQUIRED = frozenset({"error", "state"})
_ERROR_ALLOWED = _ERROR_REQUIRED | {"error_description", "error_uri", "iss"}


def _printable_ascii(text: str, *, space: bool) -> bool:
    low = 0x20 if space else 0x21
    return all(low <= ord(char) <= 0x7E for char in text)


def _query_fields(query: str) -> dict[str, str] | None:
    if _BAD_ESCAPE.search(query):
        return None
    try:
        pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True, errors="strict")
    except ValueError:
        return None
    fields = dict(pairs)
    if len(fields) != len(pairs) or not all(
        _printable_ascii(value, space=True) for value in fields.values()
    ):
        return None
    return fields


def validate_callback(
    contract: CallbackContract, url: str
) -> AuthorizationCode | LoginError | Rejected:
    """Classify one absolute redirect URL. Never raises; never puts input text in a result."""

    if (
        not isinstance(url, str)
        or len(url) > MAX_CALLBACK_URL_LENGTH
        or not _printable_ascii(url, space=False)
        or "#" in url
    ):
        return Rejected.MALFORMED
    prefix = contract.redirect_uri + "?"
    if not url.startswith(prefix):
        return Rejected.MALFORMED
    fields = _query_fields(url[len(prefix):])
    if fields is None:
        return Rejected.MALFORMED
    keys = fields.keys()
    success = _SUCCESS_REQUIRED <= keys <= _SUCCESS_ALLOWED
    if success:
        code = fields["code"]
        if not code or code != code.strip():
            return Rejected.MALFORMED
    elif not (_ERROR_REQUIRED <= keys <= _ERROR_ALLOWED and fields["error"]):
        return Rejected.MALFORMED
    if not hmac.compare_digest(
        fields["state"].encode("ascii"), contract.state.encode("ascii")
    ):
        return Rejected.STATE_MISMATCH
    if success:
        return AuthorizationCode(fields["code"], fields["state"])
    return LoginError("OAuth provider declined authorization")


class SubmitOutcome(Enum):
    ACCEPTED = auto()
    """A valid code was handed to the login."""
    DECLINED = auto()
    """A valid provider error was handed to the login; the login fails."""
    ALREADY_SUBMITTED = auto()
    NOT_OPEN = auto()


class CallbackSlot:
    """Hands the first valid redirect to a waiting login. Event-loop thread only.

    ``offer`` has no await between its check and its set, so when a listener
    and a submission race on one loop, the first wins and the rest get
    ``ALREADY_SUBMITTED``.
    """

    def __init__(self) -> None:
        self._contract: CallbackContract | None = None
        self._result: asyncio.Future[AuthorizationCode] | None = None
        self._closed = False

    @property
    def settled(self) -> bool:
        """A valid callback was accepted: the login now runs its exchange and publication."""
        result = self._result
        return result is not None and result.done() and not result.cancelled() and result.exception() is None

    def __repr__(self) -> str:
        return f"CallbackSlot(open={self._result is not None})"

    def open(self, contract: CallbackContract) -> None:
        if self._closed or self._result is not None:
            raise RuntimeError("a callback slot serves one login")
        self._contract = contract
        self._result = asyncio.get_running_loop().create_future()

    def offer(self, url: str) -> SubmitOutcome | Rejected:
        if self._contract is None or self._result is None:
            return SubmitOutcome.NOT_OPEN
        if self._result.done():
            return SubmitOutcome.ALREADY_SUBMITTED
        outcome = validate_callback(self._contract, url)
        if isinstance(outcome, Rejected):
            return outcome
        if isinstance(outcome, LoginError):
            self._result.set_exception(outcome)
            return SubmitOutcome.DECLINED
        self._result.set_result(outcome)
        return SubmitOutcome.ACCEPTED

    def fail(self, error: LoginError) -> None:
        """Let a transport end the wait, for example after too many bad callbacks."""

        if self._result is not None and not self._result.done():
            self._result.set_exception(error)

    async def wait(self) -> AuthorizationCode:
        assert self._result is not None, "open the slot before waiting"
        return await self._result

    def close(self) -> None:
        """Drop the contract (state) and any undelivered code or error."""

        result = self._result
        self._contract = None
        self._result = None
        self._closed = True
        if result is None:
            return
        if not result.done():
            result.cancel()
        elif not result.cancelled():
            result.exception()  # mark a delivered error as retrieved


_REQUEST_LINE_LIMIT = 4096
_HEADER_LIMIT = 16 * 1024
_HEADER_DEADLINE = 5
_CALLBACK_ATTEMPTS = 8
_SETTLED = frozenset({SubmitOutcome.ACCEPTED, SubmitOutcome.DECLINED})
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


async def _fixed_request(connection: socket.socket, host: str) -> str | None:
    frame = await _read_fixed_frame(connection)
    if frame is None:
        return None
    return _parse_fixed_http(*frame, host)


async def _fixed_callback(
    listener: socket.socket, contract: CallbackContract, slot: CallbackSlot
) -> None:
    """Offer loopback requests to the slot; close the listener before answering an accepted one."""

    loop = asyncio.get_running_loop()
    authority = f"{contract.host}:{contract.port}"
    for _ in range(_CALLBACK_ATTEMPTS):
        try:
            connection, peer = await loop.sock_accept(listener)
        except OSError:
            slot.fail(LoginListenerError("the fixed login callback listener could not accept a connection"))
            return
        with connection:
            connection.setblocking(False)
            outcome = None
            try:
                async with asyncio.timeout(_HEADER_DEADLINE):
                    if ipaddress.ip_address(peer[0]).is_loopback:
                        target = await _fixed_request(connection, authority)
                        if target is not None and target.startswith("/"):
                            outcome = slot.offer(f"http://{authority}{target}")
                    if outcome in _SETTLED:
                        listener.close()
                    status = b"200 OK" if outcome is SubmitOutcome.ACCEPTED else b"400 Bad Request"
                    await loop.sock_sendall(
                        connection, b"HTTP/1.1 " + status + b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
            except (OSError, TimeoutError):
                pass
        if outcome in _SETTLED:
            return
    slot.fail(LoginError("too many invalid OAuth callbacks"))


async def _stop_fixed_transport(transport: asyncio.Task[None], listener: socket.socket) -> None:
    # The transport closes the listener only after it settled the slot; let it finish that response.
    if listener.fileno() >= 0:
        transport.cancel()
    await asyncio.wait({transport})
    listener.close()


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


def _fail_slot_if_transport_crashed(slot: CallbackSlot) -> Callable[[asyncio.Task[None]], None]:
    def settle(transport: asyncio.Task[None]) -> None:
        if not transport.cancelled() and transport.exception() is not None:
            slot.fail(LoginListenerError("the login callback listener stopped"))

    return settle


async def _fixed_login(
    provider: LoginProvider[TokenT],
    pkce: tuple[str, str, str],
    slot: CallbackSlot,
    announce: Callable[[str], Awaitable[None]],
    timeout_seconds: float,
) -> TokenT:
    verifier, challenge, state = pkce
    host = provider.fixed_callback_host
    assert host is not None
    try:
        with _fixed_listener(provider) as listener:
            contract = CallbackContract(host, listener.getsockname()[1], provider.callback_path, state)
            async with asyncio.timeout(min(timeout_seconds, 300)):
                slot.open(contract)
                transport = asyncio.create_task(_fixed_callback(listener, contract, slot))
                transport.add_done_callback(_fail_slot_if_transport_crashed(slot))
                try:
                    await announce(provider.build_authorization_url(state, challenge, contract.redirect_uri))
                    result = await slot.wait()
                finally:
                    try:
                        await _stop_fixed_transport(transport, listener)
                    finally:
                        transport.cancel()
                async with httpx.AsyncClient(trust_env=False) as client:
                    return await provider.exchange_authorization_code(
                        client, result.code, result.state, verifier, contract.redirect_uri
                    )
    except TimeoutError:
        raise LoginError("login timed out") from None


_ACCEPTED_PAGE = (200, "login complete; you may close this window")
_DECLINED_PAGE = (400, "login failed; return to zeta")
# A refused callback leaves the login waiting, so the page must not say it failed.
_REFUSED_PAGE = (400, "callback not accepted; return to zeta")


def _callback_page(outcome: SubmitOutcome | Rejected) -> tuple[int, str]:
    if outcome is SubmitOutcome.ACCEPTED:
        return _ACCEPTED_PAGE
    if outcome is SubmitOutcome.DECLINED:
        return _DECLINED_PAGE
    return _REFUSED_PAGE


async def run_login(
    provider: LoginProvider[TokenT],
    build_pkce: Callable[[], tuple[str, str, str]],
    *,
    timeout_seconds: float = 300,
    output: TextIO | None = None,
    on_authorization_url: Callable[[str], Awaitable[None] | None] | None = None,
    publication_timeout_seconds: float | None = None,
    on_publication_commit: Callable[[], bool] | None = None,
    publication_owner: Callable[[Callable[[], Awaitable[object]]], Awaitable[object]] | None = None,
    callback: CallbackSlot | None = None,
    on_user_code: Callable[[str], None] | None = None,
) -> str | None:
    """Run one provider login and return its optional account handle.

    The loopback listener and any caller holding ``callback`` feed one slot;
    the first valid redirect completes the login. The slot is closed on exit.
    With ``on_user_code`` a provider that has a device flow uses it instead: the
    code goes only to that callback, then the verification URL is announced.
    Every path publishes through one step, which also clears the account's
    pool ``login`` flag and bumps ``pool.wake``.
    """

    async def announce(url: str) -> None:
        if on_authorization_url is not None:
            opening = on_authorization_url(url)
            if opening is not None:
                await opening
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
        await _clear_login_mark(provider.credential_store)

    slot = CallbackSlot() if callback is None else callback
    try:
        if on_user_code is not None and provider.device_login is not None:
            tokens = await _device_login(provider.device_login, on_user_code, announce, timeout_seconds)
            await publish_tokens(tokens, publication_timeout_seconds)
            return provider.token_handle(tokens)
        pkce = build_pkce()
        if provider.fixed_callback_host is not None:
            tokens = await _fixed_login(provider, pkce, slot, announce, timeout_seconds)
            timeout = publication_timeout_seconds
            if timeout is None:
                timeout = _PUBLICATION_DECISION_TIMEOUT_SECONDS
            await publish_tokens(tokens, timeout)
            return provider.token_handle(tokens)
        return await _loopback_login(
            provider, pkce, slot, announce, timeout_seconds,
            lambda tokens: publish_tokens(tokens, publication_timeout_seconds),
        )
    finally:
        slot.close()


async def _clear_login_mark(sink: object) -> None:
    """Credentials are saved: tell every process the account is usable again (off loop, awaited)."""
    from ..accounts.pool import clear_login_mark

    path = getattr(sink, "path", None)
    if isinstance(path, Path):
        # awaited even through a cancel: a CLI process may exit right after the login
        await _wait_bounded_work(asyncio.create_task(asyncio.to_thread(clear_login_mark, path)))


async def _device_login(
    device: DeviceLogin[TokenT],
    on_user_code: Callable[[str], None],
    announce: Callable[[str], Awaitable[None]],
    timeout_seconds: float,
) -> TokenT:
    try:
        async with asyncio.timeout(timeout_seconds), httpx.AsyncClient(trust_env=False) as client:
            authorization = await device.request(client)
            on_user_code(authorization.user_code)
            await announce(authorization.verification_url)
            return await device.complete(client, authorization)
    except TimeoutError:
        raise LoginError("login timed out") from None


async def _loopback_login(
    provider: LoginProvider[TokenT],
    pkce: tuple[str, str, str],
    slot: CallbackSlot,
    announce: Callable[[str], Awaitable[None]],
    timeout_seconds: float,
    publish_tokens: Callable[[TokenT], Awaitable[None]],
) -> str | None:
    verifier, challenge, state = pkce
    published = False
    callback_port = 0
    # Connections that have no answer yet; an early close aborts only these.
    unanswered: set[asyncio.StreamWriter] = set()

    async def handle_callback(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        unanswered.add(writer)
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
                elif not target.startswith("/"):
                    status, message = _REFUSED_PAGE
                else:
                    status, message = _callback_page(
                        slot.offer(f"http://localhost:{callback_port}{target}")
                    )
            # No await between the offer and the write: an early close cannot cut this answer.
            unanswered.discard(writer)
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
            unanswered.discard(writer)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, RuntimeError):
                pass

    def stop_listening() -> None:
        server.close()
        # wait_closed() waits for every handler; an idle client (browser preconnect) never sends a
        # request, so drop unanswered connections instead of waiting for the peer to close them.
        for writer in tuple(unanswered):
            writer.transport.abort()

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
    contract = CallbackContract("localhost", callback_port, provider.callback_path, state)
    try:
        slot.open(contract)
        await announce(provider.build_authorization_url(state, challenge, contract.redirect_uri))
        try:
            result = await asyncio.wait_for(slot.wait(), timeout_seconds)
        except asyncio.TimeoutError:
            raise LoginError("login timed out after 5 minutes") from None
        stop_listening()
        async with httpx.AsyncClient() as client:
            tokens = await provider.exchange_authorization_code(
                client,
                result.code,
                result.state,
                verifier,
                contract.redirect_uri,
            )
        await publish_tokens(tokens)
        published = True
        return provider.token_handle(tokens)
    finally:
        stop_listening()
        try:
            await server.wait_closed()
        except asyncio.CancelledError:
            if not published:
                raise


__all__ = [
    "MAX_CALLBACK_URL_LENGTH",
    "AuthorizationCode",
    "CallbackContract",
    "CallbackSlot",
    "DeviceLogin",
    "LoginError",
    "LoginListenerError",
    "LoginPortInUseError",
    "LoginProvider",
    "LoginPublicationError",
    "Rejected",
    "SubmitOutcome",
    "run_login",
    "validate_callback",
]
