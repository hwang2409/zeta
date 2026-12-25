"""Relay-only device join protocol (invite and join sides) and mesh/join.lock."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hmac
import os
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from .._unix_permissions import Absent, UnsafeDirectory, private_dir
from ..mesh_status.device_key import (
    commit_pending_key,
    configured_device_signer,
    ensure_device_key,
    verify_device_key_present,
    write_device_config,
)
from ..relay.address import SLUG, valid_address
from ..relay.credential import (
    Credential,
    CredentialError,
    load_credential,
    require_safe_credential,
    save_credential,
)
from ..storage_format import StorageFeature, feature_enabled, verify
from . import root_authorization as r
from . import store as s
from . import wire as w
from .autonomy_source import _secure_enclave_adapter
from .issuance import (
    MAX_POLICY_BYTES,
    _RootSigner,
    issue_device_certificate,
    read_issuer,
)
from .join_wire import (
    RELAY_TOKEN_RE,
    TITLE_CERTIFICATE,
    TITLE_CSR,
    TITLE_POLICY,
    TITLE_REFUSAL,
    authority_relay_session_id,
    certificate_message_id,
    compute_csr_mac,
    compute_pairing_code,
    compute_refusal_mac,
    compute_reply_mac,
    csr_message_id,
    decode_certificate_reply,
    decode_csr,
    decode_invite,
    decode_policy_reply,
    decode_refusal_reply,
    device_relay_session_id,
    encode_certificate_reply,
    encode_csr,
    encode_invite,
    encode_policy_reply,
    encode_refusal_reply,
    policy_message_id,
    refusal_message_id,
)
from .policy import AdmissionFacts, AuthorityPolicy, JoinPins, _decision

if TYPE_CHECKING:
    import httpx

    from ..relay.client import Join, Message, RelayClient

INVITE_TTL = timedelta(minutes=10)


JOIN_LOCK_FILENAME = "join.lock"
DEFAULT_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
DEFAULT_RENEW_INTERVAL = 30.0
DEFAULT_ADDRESS_BUSY_TIMEOUT = 90.0
DEFAULT_DEVICE_TIMEOUT = 600.0
STOLEN_INVITE_WARNING = (
    "invite already used: do not approve; revoke the unknown machine on /relay and make a new invite"
)
STATUS_GRANT_HINT = '{capability = "status.publish", projects = ["*"], machines = ["*"], conditions = []}'


@dataclass(eq=False, slots=True)
class JoinLock:
    """Capability proving mesh/join.lock is held by this process for one home."""

    home_dev: int
    home_ino: int
    _fd: int

    def matches(self, home: Path) -> bool:
        if self._fd < 0:
            return False
        try:
            directory = private_dir(home, create=False)
            if isinstance(directory, Absent):
                return False
            with directory:
                info = os.fstat(directory.fd)
                return (info.st_dev, info.st_ino) == (self.home_dev, self.home_ino)
        except (OSError, UnsafeDirectory):
            return False


@contextmanager
def join_lock(home: Path) -> Iterator[JoinLock]:
    """Acquire non-blocking exclusive flock on $ZETA_HOME/mesh/join.lock."""
    try:
        directory = private_dir(home, create=False)
    except (OSError, UnsafeDirectory):
        raise w.AuthorityRefusal("invalid_store") from None
    if isinstance(directory, Absent):
        raise w.AuthorityRefusal("setup_required")
    lock_fd = -1
    try:
        with directory:
            # mesh/ is epoch-gated state: a home without a manifest refuses here and gains no mesh/join.lock.
            verify(home)
            home_info = os.fstat(directory.fd)
            try:
                os.mkdir("mesh", 0o700, dir_fd=directory.fd)
            except FileExistsError:
                pass
            else:
                os.fsync(directory.fd)
            mesh_fd = os.open("mesh", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory.fd)
            try:
                s._qualify(os.fstat(mesh_fd), directory=True)
                flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
                lock_fd = os.open(JOIN_LOCK_FILENAME, flags, 0o600, dir_fd=mesh_fd)
                info = os.fstat(lock_fd)
                s._qualify(info, directory=False)
                w.require(info.st_size == 0, "invalid_store")
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        raise w.AuthorityRefusal("join_in_progress") from None
                    raise
                current = os.stat(JOIN_LOCK_FILENAME, dir_fd=mesh_fd, follow_symlinks=False)
                w.require(os.path.samestat(info, current), "invalid_store")
            finally:
                os.close(mesh_fd)
    except w.AuthorityRefusal:
        if lock_fd >= 0:
            os.close(lock_fd)
        raise
    except OSError:
        if lock_fd >= 0:
            os.close(lock_fd)
        raise w.AuthorityRefusal("invalid_store") from None

    held = JoinLock(home_info.st_dev, home_info.st_ino, lock_fd)
    try:
        yield held
    finally:
        held._fd = -1
        os.close(lock_fd)


@contextmanager
def use_or_acquire_join_lock(home: Path, held: JoinLock | None = None) -> Iterator[JoinLock]:
    """Reuse the caller's held JoinLock (no second flock), or acquire mesh/join.lock."""
    if held is not None:
        w.require(held.matches(home), "join_in_progress")
        yield held
        return
    with join_lock(home) as lock:
        yield lock


@dataclass(frozen=True, slots=True)
class InviteResult:
    invite_id: str
    device_id: str
    project_id: str
    certificate_id: str
    subject_key_id: str
    status_recipient: str
    authority_address: str
    node_address: str
    not_after: str
    resent: bool


@dataclass(frozen=True, slots=True)
class JoinResult:
    device_id: str
    project_id: str
    certificate_id: str
    subject_key_id: str
    status_recipient: str
    authority_address: str
    not_after: str
    already_joined: bool
    enrolled_relay: bool


def _backoff(attempt: int, retry_delays: tuple[float, ...]) -> float:
    return retry_delays[min(attempt, len(retry_delays) - 1)]


def _decoded(decode: Callable[[str], dict], raw: str) -> dict | None:
    try:
        return decode(raw)
    except w.AuthorityRefusal:
        return None


@dataclass(slots=True)
class _RelaySession:
    """One relay address joined until `remaining()` runs out; `join` is always the current join."""

    client: RelayClient
    project_id: str
    session_id: str
    name: str
    remaining: Callable[[], float]
    timeout_code: str
    address_busy_timeout: float
    retry_delays: tuple[float, ...]
    sleep: Callable[[float], Awaitable[None]]
    join: Join | None = None

    def time_left(self) -> float:
        rem = self.remaining()
        if rem <= 0:
            raise w.AuthorityRefusal(self.timeout_code)
        return rem

    async def _pause(self, attempt: int, limit: float | None = None) -> None:
        delay = min(_backoff(attempt, self.retry_delays), self.time_left())
        await self.sleep(delay if limit is None else min(delay, limit))

    async def connect(self) -> None:
        from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

        attempt = 0
        busy_started: float | None = None
        while True:
            self.time_left()
            try:
                self.join = await self.client.join(self.project_id, self.session_id, self.name)
                return
            except RelayError as exc:
                if exc.status == 409 and exc.code == "address_in_use":
                    busy_started = time.monotonic() if busy_started is None else busy_started
                    busy_left = self.address_busy_timeout - (time.monotonic() - busy_started)
                    if busy_left <= 0:
                        raise w.AuthorityRefusal("relay_address_busy") from None
                    await self._pause(attempt, busy_left)
                elif exc.status >= 500:
                    await self._pause(attempt)
                else:
                    raise w.AuthorityRefusal("relay_join_failed") from None
            except RelayTransportError:
                await self._pause(attempt)
            except RelayProtocolError:
                raise w.AuthorityRefusal("relay_join_failed") from None
            attempt += 1

    async def try_send(self, message_id: str, to: str, title: str, body: str) -> bool:
        """One info send (a 401 rejoins first): True when the relay stored it, False when it is worth a retry."""
        from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

        while True:
            self.time_left()
            try:
                await self.client.send(self.join, message_id, to, "info", title, body)
                return True
            except RelayError as exc:
                if exc.status == 409 and exc.code == "id_conflict":
                    raise w.AuthorityRefusal("relay_id_conflict") from None
                if exc.status == 401:
                    await self.connect()
                    continue
                if not (exc.status >= 500 or (exc.status == 409 and exc.code == "recipient_not_joined")):
                    raise w.AuthorityRefusal("relay_send_failed") from None
            except RelayTransportError:
                pass
            except RelayProtocolError:
                raise w.AuthorityRefusal("relay_send_failed") from None
            return False

    async def send(self, message_id: str, to: str, title: str, body: str) -> None:
        """Send one info message; retry with backoff until it is stored or time runs out."""
        attempt = 0
        while not await self.try_send(message_id, to, title, body):
            await self._pause(attempt)
            attempt += 1

    async def stream_until[T](
        self, handle: Callable[[int, Message], T | None], *, on_open: Callable[[], None] | None = None,
    ) -> T:
        """Stream this join's messages until `handle` returns a value; reconnect and rejoin as needed."""
        from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

        attempt = 0
        while True:
            self.time_left()
            try:
                result = await self._read_stream(handle, on_open)
            except RelayError as exc:
                if exc.status == 401:
                    await self.connect()
                    continue
                if exc.status < 500:
                    raise w.AuthorityRefusal("relay_stream_failed") from None
            except (RelayTransportError, RelayProtocolError):
                pass
            else:
                if result is not None:
                    return result
            await self._pause(attempt)
            attempt += 1

    async def _read_stream[T](
        self, handle: Callable[[int, Message], T | None], on_open: Callable[[], None] | None,
    ) -> T | None:
        messages = self.client.stream(self.join, on_open=on_open).__aiter__()
        try:
            while True:
                try:
                    cursor, message = await asyncio.wait_for(messages.__anext__(), timeout=self.time_left())
                except StopAsyncIteration:
                    return None
                except TimeoutError:
                    raise w.AuthorityRefusal(self.timeout_code) from None
                result = handle(cursor, message)
                if result is not None:
                    return result
        finally:
            with suppress(Exception):
                await messages.aclose()

    async def ack_quietly(self, cursor: int) -> None:
        """Ack after the work is done: a relay error leaves the cursor unacked for a later rerun."""
        from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

        with suppress(RelayError, RelayTransportError, RelayProtocolError):
            await self.client.ack(self.join, cursor)

    async def _renew_forever(self, interval: float) -> None:
        from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

        while True:
            await self.sleep(interval)
            with suppress(RelayError, RelayTransportError, RelayProtocolError):
                await self.client.renew(self.join)

    async def _leave_quietly(self) -> None:
        from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

        with suppress(RelayError, RelayTransportError, RelayProtocolError):
            await self.client.leave(self.join)

    @asynccontextmanager
    async def joined(self, renew_interval: float) -> AsyncIterator[_RelaySession]:
        """Join, renew the lease in the background, and leave on exit."""
        await self.connect()
        renew_task = asyncio.create_task(self._renew_forever(renew_interval))
        try:
            yield self
        finally:
            renew_task.cancel()
            with suppress(asyncio.CancelledError):
                await renew_task
            await self._leave_quietly()


def check_invite_preconditions(
    policy: AuthorityPolicy,
    *,
    device_id: str,
    project_id: str,
    status_recipient: str | None,
) -> tuple[object, dict, str, Credential]:
    w.require(type(device_id) is str and SLUG.fullmatch(device_id) is not None)
    w.device(device_id)
    w.project(project_id)
    if status_recipient is not None:
        w.require(type(status_recipient) is str and valid_address(status_recipient))

    snapshot = policy.prepare_device_issuance()
    # Grant precondition (section 6.2): active policy must grant status.publish for (D, P).
    env = {
        "principal": "device",
        "capability": "status.publish",
        "target": {"device_id": device_id, "project_id": project_id},
    }
    result, reason = _decision(env, snapshot.active_policy, AdmissionFacts())
    w.require((result, reason) == ("permit", "policy_grant"), "status_grant_missing")

    # Refuse policies over 60 KiB before issuer cache lookup so operators get the exact refusal.
    w.require(len(w.canonical(snapshot.active_policy)) <= MAX_POLICY_BYTES, "policy_too_large_for_relay")

    # Issuer cache precondition (review note m6): cached issuer.json policy digest == policy_head.
    issuer = read_issuer(policy.home)
    pinned_policy = issuer["policies"].get(snapshot.policy_head_digest)
    w.require(pinned_policy is not None, "issuer_unavailable")
    w.require(len(w.canonical(pinned_policy)) <= MAX_POLICY_BYTES, "policy_too_large_for_relay")

    resolved_recipient = status_recipient if status_recipient is not None else issuer["status_recipient"]
    w.require(resolved_recipient is not None, "status_recipient_required")

    return snapshot, pinned_policy, resolved_recipient, relay_credential(policy.home)


def relay_credential(home: Path) -> Credential:
    """This home's relay credential, or the refusal that tells the operator to enroll it."""
    try:
        cred = load_credential(home)
    except CredentialError:
        raise w.AuthorityRefusal("relay_credential_unavailable") from None
    w.require(cred is not None, "relay_not_enrolled")
    return cred


def _valid_csr(message: Message, *, invite: dict, secret_key: bytes, expected_sender: str) -> dict | None:
    if message.kind != "info" or message.title != TITLE_CSR or message.from_address != expected_sender:
        return None
    csr = _decoded(decode_csr, message.body)
    if csr is None or (csr["invite_id"], csr["device_id"], csr["project_id"]) != (
        invite["invite_id"], invite["device_id"], invite["project_id"],
    ):
        return None
    expected_mac = compute_csr_mac(
        secret_key,
        invite_id=csr["invite_id"],
        device_id=csr["device_id"],
        project_id=csr["project_id"],
        device_public_key=csr["device_public_key"],
        sender_address=expected_sender,
        renew=csr["renew"],
    )
    return csr if hmac.compare_digest(csr["mac"], expected_mac) else None


async def _refuse(
    relay: _RelaySession, *, secret_key: bytes, invite_id: str, reason: str, to: str, csr_cursor: int,
) -> w.AuthorityRefusal:
    """Best-effort signed refusal to the device, then ack the CSR; returns the refusal to raise."""
    refusal_body = encode_refusal_reply(secret_key, invite_id=invite_id, reason=reason)
    with suppress(w.AuthorityRefusal):
        await relay.send(refusal_message_id(invite_id), to, TITLE_REFUSAL, refusal_body)
    await relay.ack_quietly(csr_cursor)
    return w.AuthorityRefusal(reason)


async def run_invite(
    policy: AuthorityPolicy,
    *,
    device_id: str,
    project_id: str,
    status_recipient: str | None = None,
    relay_token: str | None = None,
    emit_invite: Callable[[str], None],
    confirm: Callable[[str], Awaitable[bool]],
    adapter_factory: Callable[[], _RootSigner] = _secure_enclave_adapter,
    transport: httpx.AsyncBaseTransport | None = None,
    held_lock: JoinLock | None = None,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
    renew_interval: float = DEFAULT_RENEW_INTERVAL,
    address_busy_timeout: float = DEFAULT_ADDRESS_BUSY_TIMEOUT,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_stream_open: Callable[[], None] | None = None,
) -> InviteResult:
    """Authority side of relay-only device join (ends at certificate sent).

    The caller reads `relay_token` (None: the device is already enrolled) before the event loop starts.
    """
    with use_or_acquire_join_lock(policy.home, held_lock):
        snapshot, pinned_policy, resolved_recipient, cred = await asyncio.to_thread(
            check_invite_preconditions,
            policy, device_id=device_id, project_id=project_id, status_recipient=status_recipient,
        )
        if relay_token is not None:
            w.require(type(relay_token) is str and RELAY_TOKEN_RE.fullmatch(relay_token) is not None, "invalid_schema")

        now = policy._now()
        expires_at = now + INVITE_TTL
        invite_id = secrets.token_hex(16)
        secret_key = secrets.token_bytes(32)
        authority_address = f"{cred.slug}/mesh/authority"
        w.require(valid_address(authority_address))

        invite = {
            "v": 1,
            "invite_id": invite_id,
            "secret": r.b64(secret_key),
            "expires_at": w.ts(expires_at),
            "relay_origin": cred.server,
            "relay_token": relay_token,
            "device_id": device_id,
            "project_id": project_id,
            "authority_address": authority_address,
            "operator_root_key_id": snapshot.operator_key_id,
            "recovery_root_key_id": snapshot.recovery_key_id,
            "policy_id": snapshot.policy_id,
            "policy_revision": snapshot.policy_revision,
            "policy_digest": snapshot.policy_head_digest,
        }
        emit_invite(encode_invite(invite))

        expected_sender = f"{device_id}/{project_id}/join"

        def remaining() -> float:
            return (expires_at - policy._now()).total_seconds()

        from ..relay.client import RelayClient

        async with RelayClient(cred, transport=transport) as client:
            session = _RelaySession(
                client, "mesh", authority_relay_session_id(snapshot.operator_key_id), "authority",
                remaining, "expired", address_busy_timeout, retry_delays, sleep,
            )
            async with session.joined(renew_interval) as relay:

                def accept_csr(cursor: int, message: Message) -> tuple[int, dict] | None:
                    relay.time_left()
                    csr = _valid_csr(message, invite=invite, secret_key=secret_key, expected_sender=expected_sender)
                    return None if csr is None else (cursor, csr)

                csr_cursor, csr = await relay.stream_until(accept_csr, on_open=on_stream_open)

                async def refuse(reason: str) -> w.AuthorityRefusal:
                    return await _refuse(
                        relay, secret_key=secret_key, invite_id=invite_id, reason=reason,
                        to=expected_sender, csr_cursor=csr_cursor,
                    )

                code = compute_pairing_code(
                    secret_key,
                    invite_id=invite_id,
                    device_id=device_id,
                    device_public_key=csr["device_public_key"],
                    sender_address=expected_sender,
                )
                prompt = (
                    f"device {device_id} at {expected_sender} shows {code}? "
                    "approve only if the device shows the same code [y/N] "
                )
                if not await confirm(prompt):
                    raise await refuse("operator_declined")

                try:
                    issuance = await asyncio.to_thread(
                        issue_device_certificate,
                        policy,
                        device_id=device_id,
                        project_id=project_id,
                        subject_public_key=csr["device_public_key"],
                        renew=csr["renew"],
                        status_recipient=resolved_recipient,
                        adapter_factory=adapter_factory,
                    )
                except w.AuthorityRefusal as exc:
                    await refuse("key_revoked" if exc.code == "key_revoked" else "rule_refused")
                    raise

                # Fail-safe head == pin check before sending replies (section 4.3).
                post_snapshot = await asyncio.to_thread(policy.prepare_device_issuance)
                if post_snapshot.policy_head_digest != invite["policy_digest"]:
                    raise await refuse("policy_changed")

                await relay.send(
                    policy_message_id(invite_id, invite["policy_digest"]), expected_sender, TITLE_POLICY,
                    encode_policy_reply(secret_key, invite_id=invite_id, rooted_policy=pinned_policy),
                )
                cert_body = encode_certificate_reply(
                    secret_key,
                    invite_id=invite_id,
                    operator_root=snapshot.operator_root,
                    recovery_root=snapshot.recovery_root,
                    certificate=issuance.certificate,
                    status_recipient=resolved_recipient,
                )
                await relay.send(
                    certificate_message_id(invite_id, issuance.certificate_id), expected_sender,
                    TITLE_CERTIFICATE, cert_body,
                )
                await relay.ack_quietly(csr_cursor)
                return InviteResult(
                    invite_id=invite_id,
                    device_id=device_id,
                    project_id=project_id,
                    certificate_id=issuance.certificate_id,
                    subject_key_id=issuance.certificate["tbs"]["subject_key_id"],
                    status_recipient=resolved_recipient,
                    authority_address=authority_address,
                    node_address=f"{device_id}/{project_id}/node",
                    not_after=issuance.certificate["tbs"]["not_after"],
                    resent=issuance.resent,
                )


def _device_config_epoch(home: Path) -> int:
    epoch = verify(home).writer_epoch
    w.require(feature_enabled(epoch, StorageFeature.MESH_DEVICE_CONFIG), "feature_disabled")
    return epoch


def already_joined(policy: AuthorityPolicy, *, held_lock: JoinLock | None = None) -> JoinResult | None:
    """The current join when mesh/device.json names an active, valid certificate; None: `run_join` needs an invite."""
    with use_or_acquire_join_lock(policy.home, held_lock):
        return _already_joined_result(policy, _device_config_epoch(policy.home))


def _already_joined_result(policy: AuthorityPolicy, epoch: int) -> JoinResult | None:
    config, signer = configured_device_signer(policy.home, epoch)
    if config is None or signer is None:
        return None
    try:
        with s.locked(policy.home, epoch) as tx:
            state = tx.read()
        if state is None:
            return None
        cert = next((row for row in state["certificates"] if row["certificate_id"] == config["certificate_id"]), None)
        if cert is None or cert["status"] != "active":
            return None
        revoked = s.revocation_map(state["policy_head"]["revocations"])
        if s.matched_revocations(cert, revoked):
            return None
        w.valid_at(s.root_bounds(cert["tbs"]), policy._now())
        return JoinResult(
            device_id=config["device_id"],
            project_id=config["project_id"],
            certificate_id=config["certificate_id"],
            subject_key_id=cert["tbs"]["subject_key_id"],
            status_recipient=config["status_recipient"],
            authority_address=config["authority_address"],
            not_after=cert["tbs"]["not_after"],
            already_joined=True,
            enrolled_relay=False,
        )
    except (OSError, w.AuthorityRefusal):
        return None

async def _ensure_device_relay_credential(
    home: Path,
    invite: dict,
    *,
    transport: httpx.AsyncBaseTransport | None,
    emit_warning: Callable[[str], None],
) -> tuple[Credential, bool]:
    try:
        existing = load_credential(home)
    except CredentialError:
        raise w.AuthorityRefusal("relay_credential_unavailable") from None
    if existing is not None:
        w.require(
            existing.slug == invite["device_id"] and existing.server == invite["relay_origin"],
            "relay_credential_mismatch",
        )
        return existing, False

    token = invite["relay_token"]
    w.require(token is not None, "relay_token_required")
    try:
        require_safe_credential(home)
    except CredentialError:
        raise w.AuthorityRefusal("relay_credential_unavailable") from None

    from ..relay.client import (
        RelayError,
        RelayProtocolError,
        RelayTransportError,
        exchange_enrollment,
    )

    try:
        cred = await exchange_enrollment(invite["relay_origin"], invite["device_id"], token, transport=transport)
    except RelayError as exc:
        if exc.status == 401:
            emit_warning(STOLEN_INVITE_WARNING)
            raise w.AuthorityRefusal("invite_already_used") from None
        if exc.status == 409 and exc.code == "machine_slug_in_use":
            raise w.AuthorityRefusal("relay_enrollment_lost") from None
        raise w.AuthorityRefusal("relay_enrollment_failed") from None
    except (RelayTransportError, RelayProtocolError, CredentialError):
        raise w.AuthorityRefusal("relay_enrollment_failed") from None

    try:
        save_credential(home, cred, replace=False)
    except CredentialError:
        raise w.AuthorityRefusal("relay_credential_unavailable") from None
    return cred, True


def _validate_policy_pin(invite: dict, policy_obj: dict) -> None:
    tbs = policy_obj["tbs"]
    digest = w.object_digest("policy", tbs)
    w.require(
        (tbs["policy_id"], tbs["revision"], digest)
        == (invite["policy_id"], invite["policy_revision"], invite["policy_digest"]),
        "pin_mismatch",
    )


def _validate_certificate_reply(invite: dict, body: dict, *, subject_key_id: str, subject_public_key: str) -> None:
    op = r.descriptor(body["operator_root"])
    rec = body["recovery_root"]
    w.root(rec, "recovery_root")
    w.require(
        op["root_key_id"] == invite["operator_root_key_id"] and rec["key_id"] == invite["recovery_root_key_id"],
        "pin_mismatch",
    )
    tbs = body["certificate"]["tbs"]
    w.require(
        tbs["kind"] == "device"
        and tbs["principal"] == "device"
        and tbs["subject_key_id"] == subject_key_id
        and tbs["subject_public_key"] == subject_public_key
        and tbs["issuer_root_key_id"] == invite["operator_root_key_id"]
        and tbs["authority_ceiling"] == ["trusted_agent"]
        and tbs["source_ceiling"] == ["mesh_device"]
        and tbs["capability_ceiling"] == ["status.publish"]
        and tbs["target_ceiling"] == {"device_ids": [invite["device_id"]], "project_ids": [invite["project_id"]]},
        "certificate_binding",
    )

_REPLY_CODECS: dict[str, tuple[Callable[[str], dict], Callable[[bytes, dict], str]]] = {
    TITLE_REFUSAL: (decode_refusal_reply, compute_refusal_mac),
    TITLE_POLICY: (decode_policy_reply, compute_reply_mac),
    TITLE_CERTIFICATE: (decode_certificate_reply, compute_reply_mac),
}


def _authentic_reply(message: Message, *, invite: dict, secret_key: bytes) -> dict | None:
    """The decoded reply when it is from the authority, for this invite, and its MAC verifies."""
    codec = _REPLY_CODECS.get(message.title)
    if codec is None or message.kind != "info" or message.from_address != invite["authority_address"]:
        return None
    decode, compute_mac = codec
    body = _decoded(decode, message.body)
    if body is None or body["invite_id"] != invite["invite_id"]:
        return None
    expected = compute_mac(secret_key, {k: v for k, v in body.items() if k != "mac"})
    return body if hmac.compare_digest(body["mac"], expected) else None


async def _wait_for_join_replies(
    relay: _RelaySession,
    *,
    invite: dict,
    secret_key: bytes,
    subject_key_id: str,
    subject_public_key: str,
) -> tuple[dict, dict, int]:
    """Policy reply, certificate reply, and the highest cursor of the two; a refusal is acked and raised."""
    replies: dict[str, dict] = {}
    highest = 0

    def take(cursor: int, message: Message) -> tuple[str | None, int] | None:
        nonlocal highest
        body = _authentic_reply(message, invite=invite, secret_key=secret_key)
        if body is None:
            return None
        if message.title == TITLE_REFUSAL:
            return body["reason"], cursor
        if message.title == TITLE_POLICY:
            _validate_policy_pin(invite, body["policy"])
            replies["policy"] = body["policy"]
        else:
            _validate_certificate_reply(
                invite, body, subject_key_id=subject_key_id, subject_public_key=subject_public_key,
            )
            replies["certificate"] = body
        highest = max(highest, cursor)
        return (None, highest) if len(replies) == 2 else None

    refusal, cursor = await relay.stream_until(take)
    if refusal is not None:
        await relay.ack_quietly(cursor)
        raise w.AuthorityRefusal(refusal)
    return replies["policy"], replies["certificate"], cursor


async def run_join(
    policy: AuthorityPolicy,
    *,
    invite: str,
    renew: bool = False,
    emit_pairing_code: Callable[[str], None],
    emit_warning: Callable[[str], None] = lambda _msg: None,
    transport: httpx.AsyncBaseTransport | None = None,
    held_lock: JoinLock | None = None,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
    renew_interval: float = DEFAULT_RENEW_INTERVAL,
    address_busy_timeout: float = DEFAULT_ADDRESS_BUSY_TIMEOUT,
    device_timeout: float = DEFAULT_DEVICE_TIMEOUT,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    before_install: Callable[[], None] | None = None,
) -> JoinResult:
    """Device side of relay-only device join (ends after trust install, device.json, and ack).

    The caller checks `already_joined` and reads the pasted `invite` before the event loop starts.
    """
    with use_or_acquire_join_lock(policy.home, held_lock):
        await asyncio.to_thread(_device_config_epoch, policy.home)
        decoded = decode_invite(invite.strip())
        secret_key = w.binary(decoded["secret"], 32)

        cred, enrolled = await _ensure_device_relay_credential(
            policy.home, decoded, transport=transport, emit_warning=emit_warning,
        )
        pub = await asyncio.to_thread(ensure_device_key, policy.home, decoded["device_id"], renew=renew)
        sender_address = f"{decoded['device_id']}/{decoded['project_id']}/join"
        deadline = time.monotonic() + device_timeout

        from ..relay.client import RelayClient

        async with RelayClient(cred, transport=transport) as client:
            # Review note m5: under --renew, derive device relay session from the CSR's key id (pending).
            session = _RelaySession(
                client, decoded["project_id"], device_relay_session_id(pub.key_id), "join",
                lambda: deadline - time.monotonic(), "join_timeout", address_busy_timeout, retry_delays, sleep,
            )
            async with session.joined(renew_interval) as relay:
                # Section 2.1: print pairing code BEFORE sending the CSR.
                emit_pairing_code(compute_pairing_code(
                    secret_key,
                    invite_id=decoded["invite_id"],
                    device_id=decoded["device_id"],
                    device_public_key=pub.public_key,
                    sender_address=sender_address,
                ))
                csr_body = encode_csr(
                    secret_key,
                    invite_id=decoded["invite_id"],
                    device_id=decoded["device_id"],
                    project_id=decoded["project_id"],
                    device_public_key=pub.public_key,
                    sender_address=sender_address,
                    renew=renew,
                )
                # The replies queue on this join's cursor, so the CSR is sent to completion before streaming.
                await relay.send(
                    csr_message_id(decoded["invite_id"], pub.key_id), decoded["authority_address"], TITLE_CSR, csr_body,
                )
                got_policy, got_cert, ack_cursor = await _wait_for_join_replies(
                    relay,
                    invite=decoded,
                    secret_key=secret_key,
                    subject_key_id=pub.key_id,
                    subject_public_key=pub.public_key,
                )

                if before_install is not None:
                    before_install()

                await asyncio.to_thread(verify_device_key_present, policy.home, decoded["device_id"], pub.key_id)
                pins = JoinPins(
                    operator_key_id=decoded["operator_root_key_id"],
                    recovery_key_id=decoded["recovery_root_key_id"],
                    policy_id=decoded["policy_id"],
                    policy_revision=decoded["policy_revision"],
                    policy_digest=decoded["policy_digest"],
                )
                await asyncio.to_thread(
                    policy.install_joined,
                    {"operator_root": got_cert["operator_root"], "recovery_root": got_cert["recovery_root"]},
                    got_policy,
                    pins,
                )
                cert_id = await asyncio.to_thread(policy.install_certificate, got_cert["certificate"])
                device_config = {
                    "version": 1,
                    "device_id": decoded["device_id"],
                    "project_id": decoded["project_id"],
                    "certificate_id": cert_id,
                    "status_recipient": got_cert["status_recipient"],
                    "authority_address": decoded["authority_address"],
                }
                await asyncio.to_thread(write_device_config, policy.home, device_config)
                if renew:
                    await asyncio.to_thread(commit_pending_key, policy.home, decoded["device_id"], pub.key_id)
                await relay.ack_quietly(ack_cursor)
                return JoinResult(
                    device_id=decoded["device_id"],
                    project_id=decoded["project_id"],
                    certificate_id=cert_id,
                    subject_key_id=pub.key_id,
                    status_recipient=got_cert["status_recipient"],
                    authority_address=decoded["authority_address"],
                    not_after=got_cert["certificate"]["tbs"]["not_after"],
                    already_joined=False,
                    enrolled_relay=enrolled,
                )
