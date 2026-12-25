"""One session's opt-in relay presence and durable inbox delivery."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import aclosing, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx

from ..project_inbox import InboxError, ProjectInbox
from .client import (
    ID,
    AddressPage,
    Join,
    Message,
    RelayClient,
    RelayError,
    RelayProtocolError,
    RelayTransportError,
)
from .credential import CredentialError, load_credential

_LOG = logging.getLogger(__name__)

_RELAY_ERRORS = (RelayError, RelayProtocolError, RelayTransportError)
_RECONNECT_ERRORS = (*_RELAY_ERRORS, InboxError)
_REVOKED = "relay authorization failed after rejoin; check machine enrollment"
_ENROLLMENT = "relay enrollment is unavailable or does not match the saved address"
_RETRYING = "cannot restore relay presence yet; retrying"
_LEASE_LOST = "relay lease expired before it could be renewed"

RelayNotice = Literal["revoked", "import_degraded", "rejoined"]


class RelayPersistenceError(RuntimeError):
    """The desired address could not be saved or cleared."""


class RelayNotEnrolled(CredentialError):
    """No relay credential exists for this machine."""


@dataclass
class _StreamAttempt:
    opened: bool = False
    acked: bool = False


_LeaseResult = Literal["healthy", "due", "renew_failed", "rejoin_due", "rejoin_failed", "revoked"]
_LeaseIO = Literal["renew", "rejoin", "validate"]
_LeaseOp = Literal["sleep", "revoke"] | _LeaseIO
_LeaseOutcome = Literal["ok", "failed", "unauthorized"]


@dataclass(frozen=True)
class _LeaseState:
    result: _LeaseResult = "healthy"
    backoff: int = 1
    validate_replacement: bool = False


def _lease_step(state: _LeaseState, remaining: float) -> tuple[_LeaseOp, float, _LeaseState]:
    if state.result == "revoked":
        return "revoke", 0, state
    if state.result == "rejoin_failed":
        return "sleep", state.backoff, replace(state, result="rejoin_due", backoff=min(5, state.backoff * 2))
    if state.result == "rejoin_due" or remaining <= 0:
        return "rejoin", 0, state
    if state.result == "due":
        return ("validate" if state.validate_replacement else "renew"), 0, state
    # Use at most half the time left so renewals are scheduled before expiry.
    if state.result == "renew_failed":
        delay = min(state.backoff, remaining / 2)
        return "sleep", delay, replace(state, result="due", backoff=min(5, state.backoff * 2))
    return "sleep", min(30, remaining / 2), replace(state, result="due")


def _lease_outcome(
    state: _LeaseState, op: _LeaseIO | Literal["replaced"], outcome: _LeaseOutcome | None,
) -> _LeaseState:
    if op == "replaced":
        return _LeaseState()
    if outcome == "ok":
        return _LeaseState("due", validate_replacement=True) if op == "rejoin" else _LeaseState()
    if outcome == "unauthorized":
        return _LeaseState("rejoin_due" if op == "renew" else "revoked")
    return replace(state, result="rejoin_failed" if op == "rejoin" else "renew_failed")


def _inbox_message(message: Message) -> dict[str, Any]:
    return {
        "id": message.id, "from": message.from_address, "from_session_id": message.from_session_id,
        "to": message.to, "to_session_id": message.to_session_id, "kind": message.kind,
        "title": message.title, "body": message.body, "in_reply_to": message.in_reply_to,
        "created_at": message.wire_created_at or _timestamp(message.created_at), "expires_at": _timestamp(message.expires_at),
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
        save_address: Callable[[str | None], Awaitable[None]] | None = None,
        start_task: Callable[[Coroutine[Any, Any, None]], asyncio.Task[None]] = asyncio.create_task,
        transport: httpx.AsyncBaseTransport | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        on_state_change: Callable[[], None] | None = None,
        recover_control: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._home = home
        self._inbox = inbox
        self._project_id = project_id
        self._session_id = session_id
        self._notify = notify
        self._notice = notice
        self._save_address = save_address
        self._start_task = start_task
        self._transport = transport
        self._now = now
        self._sleep = sleep
        self._on_state_change = on_state_change
        self._recover_control = recover_control
        self._control_wake = asyncio.Event()
        self._control_task: asyncio.Task[None] | None = None
        self._lifecycle = asyncio.Lock()
        self._auth = asyncio.Lock()
        self._stop = asyncio.Event()
        self._started = asyncio.Event()
        self._stream_checked = asyncio.Event()
        self._address: str | None = None
        self._owner: asyncio.Task[None] | None = None
        self._requests: set[asyncio.Task[Any]] = set()
        self._join: Join | None = None
        self._opened_join: Join | None = None
        self._lease_expires_at: datetime
        self._renew_error: str | None = None
        self._client: RelayClient
        self._name = ""
        self._state: Literal["off", "joining", "live", "reconnecting", "degraded", "closed"] = "off"
        self._last_error: str | None = None
        self._backoff = 1
        self._degraded_cursor: int | None = None

    def _emit_state_change(self) -> None:
        if self._on_state_change is not None:
            with suppress(Exception):
                self._on_state_change()

    def status(self) -> dict[str, str | None]:
        state, error = self._state, self._last_error
        if state == "live" and self._lease_remaining() <= 0:
            state, error = "reconnecting", _LEASE_LOST
        return {
            "state": state,
            "address": self._address,
            "last_error": error or self._renew_error,
        }

    async def restore(self, address: str) -> None:
        async with self._lifecycle:
            if self._state == "closed" or self._address is not None:
                return
            self._address = address
            self._prepare_join(address.rsplit("/", 1)[1])
            self._owner = self._start_task(self._restore_owner(address))
            self._owner.add_done_callback(lambda _: self._stream_checked.set())
            try:
                await self._stream_checked.wait()
                if self._owner.done():
                    self._owner.result()
            except asyncio.CancelledError:
                await self._stop_owner()
                raise

    async def _restore_owner(self, address: str) -> None:
        while not self._stop.is_set():
            try:
                join = await self._initial_join(self._name, address)
            except CredentialError:
                self._state, self._last_error = "degraded", _ENROLLMENT
                self._stream_checked.set()
                self._emit_state_change()
                return
            except _RELAY_ERRORS as exc:
                if isinstance(exc, RelayError) and exc.status in (401, 403):
                    self._revoke()
                    return
                if isinstance(exc, RelayError) and 400 <= exc.status < 500 and exc.status != 429:
                    self._state, self._last_error = "degraded", "relay rejected the saved address"
                    self._stream_checked.set()
                    self._emit_state_change()
                    return
                await self._reconnect(exc)
                continue
            if self._stop.is_set():
                self._install_join(join)
                await self._shutdown(())
                return
            self._install_join(join)
            await self._supervise()
            return

    async def join(self, name: str) -> str:
        async with self._lifecycle:
            if self._state == "closed":
                raise RuntimeError("relay bridge is closed")
            if self._address is not None and name != self._name:
                raise RuntimeError("leave the current relay address before joining another")
            if self._owner is not None and self._state != "degraded":
                if self._join is None:
                    raise RelayTransportError(_RETRYING)
                return self._join.address
            await self._stop_owner()
            self._prepare_join(name)
            try:
                self._install_join(await self._initial_join(name, self._address))
            except (*_RELAY_ERRORS, CredentialError):
                if self._address is not None:
                    self._state, self._last_error = "degraded", _ENROLLMENT
                else:
                    self._state, self._last_error = "off", None
                raise
            except asyncio.CancelledError:
                self._state = "degraded" if self._address else "off"
                raise
            assert self._join is not None
            address = self._join.address
            try:
                if self._address is None:
                    await self._set_address(address)
                self._owner = self._start_task(self._supervise())
                await self._started.wait()
            except BaseException:
                if self._owner is None:
                    await self._shutdown(())
                else:
                    await self._stop_owner()
                if self._address is not None:
                    self._state, self._last_error = "degraded", "relay join was interrupted"
                raise
            return address

    def _prepare_join(self, name: str) -> None:
        self._stop.clear()
        self._started.clear()
        self._stream_checked.clear()
        self._state, self._last_error = "joining", None
        self._degraded_cursor = None
        self._renew_error = None
        self._backoff = 1
        self._name = name
        self.start_control_recovery()

    def start_control_recovery(self) -> None:
        """Start the local custody owner independently of a relay address or join."""
        if self._state != "closed" and self._recover_control is not None and self._control_task is None:
            self._control_task = self._start_task(self._recover_controls())

    def _install_join(self, join: Join) -> None:
        self._join = join
        self._lease_expires_at = join.lease_expires_at

    async def _initial_join(self, name: str, expected: str | None) -> Join:
        credential = await asyncio.to_thread(load_credential, self._home)
        if credential is None:
            raise RelayNotEnrolled("this machine is not enrolled; henry runs `zeta relay enroll ...`")
        if expected is not None and expected != f"{credential.slug}/{self._project_id}/{name}":
            raise CredentialError(_ENROLLMENT)
        self._device = credential.slug
        self._client = RelayClient(credential, transport=self._transport)
        try:
            return await self._client.join(self._project_id, self._session_id, name)
        except BaseException:
            with suppress(*_RELAY_ERRORS):
                await self._client.aclose()
            raise

    async def _set_address(self, address: str | None) -> None:
        async def save() -> None:
            if self._save_address is not None:
                await self._save_address(address)
            self._address = address

        task = asyncio.create_task(save())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await _drain(task)
            raise

    async def leave(self) -> None:
        async with self._lifecycle:
            if self._state == "closed":
                return
            try:
                if self._address is not None:
                    await self._set_address(None)
            finally:
                if self._address is None:
                    await self._stop_owner()
                    self._state, self._last_error = "off", None

    async def aclose(self) -> None:
        async with self._lifecycle:
            try:
                try:
                    await self._stop_owner()
                finally:
                    if self._control_task is not None:
                        self._control_task.cancel()
                        await _drain(self._control_task)
                        if not self._control_task.cancelled():
                            self._control_task.result()
            finally:
                self._state, self._last_error = "closed", None
                self._renew_error = None
                self._emit_state_change()

    async def _stop_owner(self) -> None:
        self._stop.set()
        if self._owner is not None:
            if self._join is None and not self._owner.done():
                self._owner.cancel()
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
        *, message_id: str | None = None, authority_envelope: str | None = None,
        allow_unsigned_fallback: bool = False,
    ) -> dict[str, str | bool]:
        """Send a signed intent with its preselected id, or send ordinary information."""
        if authority_envelope is not None and message_id is None:
            raise RelayError(422, "invalid_request")
        if message_id is None:
            message_id = uuid4().hex
        elif type(message_id) is not str or not ID.fullmatch(message_id):
            raise RelayError(422, "invalid_request")
        signed = authority_envelope is not None

        async def deliver(join: Join):
            return await self._client.send(
                join, message_id, to, kind, title, body, in_reply_to, authority_envelope=authority_envelope,
            )

        try:
            result = await self._request(deliver)
        except RelayTransportError:
            # The relay may already have stored the signed intent. Retry exactly;
            # an unsupported response on this retry cannot authorize a downgrade.
            result = await self._request(deliver)
        except RelayError as exc:
            if (exc.status, exc.code) == (503, "busy"):
                result = await self._request(deliver)
            elif signed and allow_unsigned_fallback and (exc.status, exc.code) == (409, "capability_unavailable"):
                message_id, authority_envelope = uuid4().hex, None
                result = await self._request(deliver)
            else:
                raise
        response = {"id": result.id, "expires_at": _timestamp(result.expires_at), "retried": not result.created}
        if signed:
            response["authority_carried"] = authority_envelope is not None
        return response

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
            self._state = "reconnecting"
            try:
                self._join = await self._client.join(self._project_id, self._session_id, self._name)
            except RelayError as exc:
                if exc.status == 401:
                    self._revoke()
                raise
            self._opened_join = None
            self._lease_expires_at = self._join.lease_expires_at
            self._renew_error = None
            self._notice("rejoined")
            return self._join

    def _revoke(self) -> None:
        if self._state == "degraded":
            return
        self._state, self._last_error = "degraded", _REVOKED
        self._stop.set()
        self._stream_checked.set()
        self._emit_state_change()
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

    async def _recover_controls(self) -> None:
        assert self._recover_control is not None
        while True:
            self._control_wake.clear()
            try:
                await self._recover_control()
            except Exception:  # noqa: BLE001 - one failed pass must not end recovery for the session
                _LOG.exception("mesh control recovery failed; retrying on the next wake")
            try:
                async with asyncio.timeout(5):
                    await self._control_wake.wait()
            except TimeoutError:
                pass

    async def _shutdown(self, tasks: tuple[asyncio.Task[Any], ...]) -> None:
        for task in tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if self._join is not None and self._state != "degraded":
                with suppress(TimeoutError, *_RELAY_ERRORS):
                    async with asyncio.timeout(2):
                        await self._client.leave(self._join)
        finally:
            with suppress(*_RELAY_ERRORS):
                await self._client.aclose()
            self._join = self._opened_join = None
            self._renew_error = None
            if self._state != "degraded":
                self._state, self._last_error = "off", None

    def _lease_remaining(self) -> float:
        return (self._lease_expires_at - self._now()).total_seconds()

    async def _renew(self) -> None:
        state, join = _LeaseState(), self._active_join()
        while not self._stop.is_set():
            if join is not self._join:
                state, join = _lease_outcome(state, "replaced", None), self._active_join()
            op, delay, state = _lease_step(state, self._lease_remaining())
            if op == "sleep":
                await self._sleep(delay)
            elif op == "revoke":
                self._revoke()
                return
            else:
                outcome, join = await self._lease_io(join, op)
                state = _lease_outcome(state, op, outcome)

    async def _lease_io(self, join: Join, op: _LeaseIO) -> tuple[_LeaseOutcome, Join]:
        try:
            if op == "rejoin":
                if self._lease_remaining() <= 0:
                    self._state, self._renew_error = "reconnecting", _LEASE_LOST
                join = await self._reauthenticate(join)
            else:
                await self._renew_lease(join)
        except (*_RELAY_ERRORS, TimeoutError) as exc:
            if self._stream_current(join):
                self._state = "reconnecting"
                self._renew_error = "relay lease could not be renewed"
            outcome = "unauthorized" if isinstance(exc, RelayError) and exc.status == 401 else "failed"
            return outcome, join
        return "ok", join

    async def _renew_lease(self, join: Join) -> None:
        async with asyncio.timeout(min(5, self._lease_remaining())):
            expiry = await self._client.renew(join)
        if self._stream_current(join):
            self._lease_expires_at = expiry
            self._renew_error = None
            self._mark_live()

    def _stream_current(self, join: Join) -> bool:
        return not self._stop.is_set() and join is self._join

    def _mark_live(self) -> None:
        if self._stop.is_set() or self._opened_join is not self._join or self._renew_error is not None:
            return
        if self._degraded_cursor is None and self._lease_remaining() > 0:
            self._state, self._last_error = "live", None
            self._stream_checked.set()
            self._emit_state_change()

    async def _stream(self) -> None:
        replacement: Join | None = None
        retrying_ack = False
        while not self._stop.is_set():
            join = self._active_join()
            attempt = _StreamAttempt()
            error = await self._stream_once(join, attempt)
            if self._stop.is_set():
                return
            if attempt.acked or (attempt.opened and not retrying_ack):
                replacement = None
            if isinstance(error, RelayError) and error.status == 401:
                try:
                    replacement = await self._recover_stream(join, replacement)
                except _RELAY_ERRORS as exc:
                    error = exc
                else:
                    retrying_ack = attempt.opened
                    continue
            await self._reconnect(error)

    async def _reconnect(self, error: Exception) -> None:
        if not self._stop.is_set():
            self._state, self._last_error = "reconnecting", (
                "cannot import a message into the inbox"
                if isinstance(error, InboxError) else _RETRYING
            )
            self._stream_checked.set()
            self._emit_state_change()
            await self._sleep(self._backoff)
            self._backoff = min(30, self._backoff * 2)

    async def _stream_once(self, join: Join, attempt: _StreamAttempt) -> Exception:
        def on_open() -> None:
            attempt.opened = True
            if self._stream_current(join):
                self._opened_join = join
                self._mark_live()

        from ..mesh_status.transport import StatusImportDisposition

        try:
            async with aclosing(self._client.stream(join, on_open=on_open)) as frames:
                async for cursor, message in frames:
                    if not self._stream_current(join):
                        break
                    if await self._import(join, cursor, message) is StatusImportDisposition.TRANSIENT_RETRY:
                        return RelayTransportError("cannot prove mesh status import")
                    if not self._stream_current(join):
                        break
                    await self._client.ack(join, cursor)
                    attempt.acked = True
                    self._acked(cursor)
        except _RECONNECT_ERRORS as exc:
            return exc
        finally:
            self._opened_join = None
        return RelayTransportError("relay stream ended")

    def _acked(self, cursor: int) -> None:
        if self._degraded_cursor is not None and cursor >= self._degraded_cursor:
            self._degraded_cursor = None
        self._backoff = 1
        self._control_wake.set()
        self._mark_live()

    async def _recover_stream(self, failed: Join, replacement: Join | None) -> Join | None:
        # A cursor is issued to one join only. Reopen before attempting its ack again.
        if failed is replacement and failed is self._join:
            self._revoke()
            return None
        if self._stop.is_set():
            return None
        return await self._reauthenticate(failed)

    async def _import(self, join: Join, cursor: int, message: Message):
        worker = asyncio.create_task(asyncio.to_thread(self._publish, join, message))
        try:
            return await asyncio.shield(worker)
        except InboxError:
            if self._degraded_cursor is None:
                self._degraded_cursor = cursor
                self._notice("import_degraded")
            raise
        except asyncio.CancelledError:
            await _drain(worker)
            raise

    def _signed_receive_enabled(self) -> bool:
        from ..storage_format import StorageFeature, feature_enabled

        return feature_enabled(self._inbox.observed_epoch, StorageFeature.RELAY_INBOX_EFFECT)

    async def send_mesh_status(self, recipient, signed):
        from ..authority import wire as w
        from ..mesh_status.receiver import message_id
        from ..mesh_status.transport import TITLE

        raw = w.canonical(signed)
        address = signed["tbs"]["relay_address"]

        async def deliver(join):
            if join.address != address:
                raise RelayError(422, "invalid_request")
            return await self._client.send(join, message_id(raw), recipient, "info", TITLE, raw.decode("ascii"))

        await self._request(deliver)

    def _publish(self, join: Join, message: Message):
        from ..authority import AuthorityRefusal
        from ..authority.distribution import consume_authority_object
        from ..mesh_status.transport import StatusImportDisposition, consume_status
        from .authority import receive

        for consume in (consume_authority_object, consume_status):
            disposition = consume(self._inbox, join, self._session_id, self._project_id, message)
            if disposition is not StatusImportDisposition.NOT_STATUS:
                return disposition
        if message.to != join.address or message.to_session_id != self._session_id:
            raise RelayProtocolError("relay message target does not match the current join")
        if message.expires_at <= self._now() and not self._signed_receive_enabled():
            return None

        if not self._signed_receive_enabled():
            if message.authority_envelope is not None:
                raise InboxError("relay authority requires the relay inbox effect epoch")
            imported = self._inbox.publish_relay_information(
                _inbox_message(message), recipient_project=self._project_id, recipient_session=self._session_id,
            ) == "imported"
        else:
            try:
                imported = receive(
                    self._inbox, _inbox_message(message), message.authority_envelope, address=join.address,
                    device=self._device, project=self._project_id, session=self._session_id,
                    expired=message.expires_at <= self._now(),
                    launcher=self._recover_control is not None and self._save_address is not None,
                )
            except (AuthorityRefusal, OSError):
                raise InboxError("cannot prove relay authority effect") from None
        if imported:
            self._notify()
