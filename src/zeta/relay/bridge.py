"""One session's opt-in relay presence and durable inbox delivery."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import aclosing, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx

from ..project_inbox import InboxError, ProjectInbox
from .client import (
    AddressPage,
    Join,
    Message,
    RelayClient,
    RelayError,
    RelayProtocolError,
    RelayTransportError,
)
from .credential import CredentialError, load_credential

_RELAY_ERRORS = (RelayError, RelayProtocolError, RelayTransportError)
_RECONNECT_ERRORS = (*_RELAY_ERRORS, InboxError)
_REVOKED = "relay authorization failed after rejoin; check machine enrollment"

RelayNotice = Literal["revoked", "import_degraded", "rejoined"]


class RelayNotEnrolled(CredentialError):
    """No relay credential exists for this machine."""


def _inbox_message(message: Message) -> dict[str, Any]:
    return {
        "id": message.id, "from": message.from_address, "from_session_id": message.from_session_id,
        "to": message.to, "to_session_id": message.to_session_id, "kind": message.kind,
        "title": message.title, "body": message.body, "in_reply_to": message.in_reply_to,
        "created_at": _timestamp(message.created_at), "expires_at": _timestamp(message.expires_at),
    }


def _timestamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


async def _drain(task: asyncio.Task[Any]) -> None:
    """Wait for owned work even if the owner is cancelled again."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            cancelled = True
    if not task.cancelled():
        task.exception()
    if cancelled:
        raise asyncio.CancelledError


class RelayBridge:
    """Keep one address joined until leave, revocation, or session shutdown."""

    def __init__(
        self, home: Path, inbox: ProjectInbox, *, project_id: str, session_id: str,
        notify: Callable[[], None], notice: Callable[[RelayNotice], None],
        start_task: Callable[[Coroutine[Any, Any, None]], asyncio.Task[None]] = asyncio.create_task,
        transport: httpx.AsyncBaseTransport | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._home = home
        self._inbox = inbox
        self._project_id = project_id
        self._session_id = session_id
        self._notify = notify
        self._notice = notice
        self._start_task = start_task
        self._transport = transport
        self._now = now
        self._sleep = sleep
        self._lifecycle = asyncio.Lock()
        self._auth = asyncio.Lock()
        self._stop = asyncio.Event()
        self._started = asyncio.Event()
        self._owner: asyncio.Task[None] | None = None
        self._requests: set[asyncio.Task[Any]] = set()
        self._join: Join | None = None
        self._client: RelayClient
        self._name = ""
        self._state: Literal["off", "joining", "live", "reconnecting", "revoked", "closed"] = "off"
        self._last_error: str | None = None
        self._backoff = 1
        self._degraded_cursor: int | None = None

    def status(self) -> dict[str, str | None]:
        return {
            "state": self._state,
            "address": self._join.address if self._join is not None else None,
            "last_error": self._last_error,
        }

    async def join(self, name: str) -> str:
        async with self._lifecycle:
            if self._state in {"closed", "revoked"}:
                raise RuntimeError(self._last_error or "relay bridge is closed")
            if self._join is not None:
                if name != self._name:
                    raise RuntimeError("leave the current relay address before joining another")
                return self._join.address
            self._stop.clear()
            self._started.clear()
            self._state, self._last_error = "joining", None
            self._degraded_cursor = None
            try:
                self._join = await self._initial_join(name)
            except (*_RELAY_ERRORS, CredentialError) as exc:
                self._state, self._last_error = "off", str(exc)
                raise
            except asyncio.CancelledError:
                self._state = "off"
                raise
            self._name = name
            self._backoff = 1
            self._state = "live"
            address = self._join.address
            self._owner = self._start_task(self._supervise())
            try:
                await self._started.wait()
            except asyncio.CancelledError:
                await self._stop_owner()
                raise
            return address

    async def _initial_join(self, name: str) -> Join:
        credential = await asyncio.to_thread(load_credential, self._home)
        if credential is None:
            raise RelayNotEnrolled("this machine is not enrolled; henry runs `zeta relay enroll ...`")
        self._client = RelayClient(credential, transport=self._transport)
        try:
            return await self._client.join(self._project_id, self._session_id, name)
        except BaseException:
            with suppress(*_RELAY_ERRORS):
                await self._client.aclose()
            raise

    async def leave(self) -> None:
        async with self._lifecycle:
            await self._stop_owner()

    async def aclose(self) -> None:
        async with self._lifecycle:
            try:
                await self._stop_owner()
            finally:
                self._state, self._last_error = "closed", None

    async def _stop_owner(self) -> None:
        self._stop.set()
        if self._owner is not None:
            try:
                await _drain(self._owner)
                if not self._owner.cancelled():
                    self._owner.result()
            finally:
                self._owner = None

    def _active_join(self) -> Join:
        if self._join is None or self._stop.is_set():
            raise RuntimeError(self._last_error or "join a relay address first")
        return self._join

    async def addresses(self, *, limit: int = 50, cursor: str | None = None) -> AddressPage:
        return await self._request(lambda join: self._client.addresses(join, limit=limit, cursor=cursor))

    async def send(
        self, to: str, kind: str, title: str, body: str, in_reply_to: str | None = None,
    ) -> dict[str, str | bool]:
        message_id = uuid4().hex

        async def deliver(join: Join):
            return await self._client.send(join, message_id, to, kind, title, body, in_reply_to)

        try:
            result = await self._request(deliver)
        except RelayTransportError:
            result = await self._request(deliver)
        except RelayError as exc:
            if (exc.status, exc.code) != (503, "busy"):
                raise
            result = await self._request(deliver)
        return {"id": result.id, "expires_at": _timestamp(result.expires_at), "retried": not result.created}

    async def _request[T](self, call: Callable[[Join], Awaitable[T]]) -> T:
        join = self._active_join()
        task = asyncio.create_task(self._authorized(join, call))
        self._requests.add(task)
        task.add_done_callback(self._requests.discard)
        return await task

    async def _authorized[T](self, join: Join, call: Callable[[Join], Awaitable[T]]) -> T:
        try:
            return await call(join)
        except RelayError as exc:
            if exc.status != 401:
                raise
        replacement = await self._reauthenticate(join)
        try:
            return await call(replacement)
        except RelayError as exc:
            if exc.status == 401 and replacement is self._join:
                self._revoke()
            raise

    async def _reauthenticate(self, failed: Join) -> Join:
        async with self._auth:
            if self._stop.is_set():
                raise asyncio.CancelledError
            current = self._active_join()
            if failed is not current:
                return current
            try:
                self._join = await self._client.join(self._project_id, self._session_id, self._name)
            except RelayError as exc:
                if exc.status == 401:
                    self._revoke()
                raise
            self._notice("rejoined")
            return self._join

    def _revoke(self) -> None:
        if self._state == "revoked":
            return
        self._state, self._last_error = "revoked", _REVOKED
        self._stop.set()
        self._notice("revoked")

    async def _supervise(self) -> None:
        children = (
            asyncio.create_task(self._stream()),
            asyncio.create_task(self._renew()),
            asyncio.create_task(self._stop.wait()),
        )
        self._started.set()
        try:
            done, _ = await asyncio.wait(children, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            self._stop.set()
            cleanup = asyncio.create_task(self._shutdown((*children, *self._requests)))
            await _drain(cleanup)
            cleanup.result()

    async def _shutdown(self, tasks: tuple[asyncio.Task[Any], ...]) -> None:
        for task in tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if self._join is not None and self._state != "revoked":
                with suppress(TimeoutError, *_RELAY_ERRORS):
                    async with asyncio.timeout(2):
                        await self._client.leave(self._join)
        finally:
            with suppress(*_RELAY_ERRORS):
                await self._client.aclose()
            self._join = None
            if self._state != "revoked":
                self._state, self._last_error = "off", None

    async def _renew(self) -> None:
        while not self._stop.is_set():
            await self._sleep(30)
            if self._stop.is_set():
                return
            try:
                await self._authorized(self._active_join(), self._client.renew)
            except _RELAY_ERRORS as exc:
                if self._state == "live":
                    self._last_error = str(exc)

    async def _stream(self) -> None:
        replacement: Join | None = None
        retrying_ack = False
        while not self._stop.is_set():
            join = self._active_join()
            opened = False

            def stream_open(current: Join = join, pending_ack: bool = retrying_ack) -> None:
                nonlocal opened, replacement
                opened = True
                if not pending_ack:
                    replacement = None
                if not self._stop.is_set() and current is self._join and self._degraded_cursor is None:
                    self._state, self._last_error = "live", None

            try:
                async with aclosing(self._client.stream(join, on_open=stream_open)) as frames:
                    async for cursor, message in frames:
                        if self._stop.is_set() or join is not self._join:
                            break
                        if message.expires_at > self._now():
                            await self._import(cursor, message)
                        if self._stop.is_set() or join is not self._join:
                            break
                        await self._client.ack(join, cursor)
                        if self._degraded_cursor is not None and cursor >= self._degraded_cursor:
                            self._degraded_cursor = None
                        replacement = None
                        retrying_ack = False
                        self._backoff = 1
                        self._state, self._last_error = "live", None
                error = "relay stream ended"
            except _RECONNECT_ERRORS as exc:
                error = str(exc)
                if isinstance(exc, RelayError) and exc.status == 401:
                    try:
                        replacement = await self._recover_stream(join, replacement)
                        retrying_ack = opened
                    except _RELAY_ERRORS as rejoin_error:
                        error = str(rejoin_error)
                    else:
                        continue
            if not self._stop.is_set():
                self._state, self._last_error = "reconnecting", error
                await self._sleep(self._backoff)
                self._backoff = min(30, self._backoff * 2)

    async def _recover_stream(self, failed: Join, replacement: Join | None) -> Join | None:
        # A cursor is issued to one join only. Reopen before attempting its ack again.
        if failed is replacement and failed is self._join:
            self._revoke()
            return None
        if self._stop.is_set():
            return None
        return await self._reauthenticate(failed)

    async def _import(self, cursor: int, message: Message) -> None:
        worker = asyncio.create_task(asyncio.to_thread(self._publish, message))
        try:
            await asyncio.shield(worker)
        except InboxError:
            if self._degraded_cursor is None:
                self._degraded_cursor = cursor
                self._notice("import_degraded")
            raise
        except asyncio.CancelledError:
            await _drain(worker)
            raise

    def _publish(self, message: Message) -> None:
        if self._inbox.publish_relay_information(
            _inbox_message(message), recipient_project=self._project_id, recipient_session=self._session_id,
        ) == "imported":
            self._notify()
