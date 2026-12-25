"""Relay-only device join protocol, invite/message codecs, HMACs, pairing code, and join.lock."""

from __future__ import annotations

import asyncio
import base64
import binascii
import errno
import fcntl
import hashlib
import hmac
import os
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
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
    validate_origin,
)
from ..storage_format import StorageFeature, feature_enabled, verify
from . import root_authorization as r
from . import store as s
from . import wire as w
from .autonomy_source import _secure_enclave_adapter
from .issuance import (
    MAX_CERT_BYTES,
    MAX_POLICY_BYTES,
    _RootSigner,
    issue_device_certificate,
    read_issuer,
)
from .policy import AdmissionFacts, AuthorityPolicy, JoinPins, _decision

if TYPE_CHECKING:
    import httpx

    from ..relay.client import Join, RelayClient

INVITE_PREFIX = "zeta-invite-1."
MAX_INVITE_BYTES = 2048
INVITE_TTL = timedelta(minutes=10)

TITLE_CSR = "zeta.mesh.join.csr.v1"
TITLE_POLICY = "zeta.mesh.join.policy.v1"
TITLE_CERTIFICATE = "zeta.mesh.join.certificate.v1"
TITLE_REFUSAL = "zeta.mesh.join.refusal.v1"

MAX_CSR_BYTES = 1024
MAX_POLICY_MSG_BYTES = 64 << 10
MAX_CERT_MSG_BYTES = 40 << 10
MAX_REFUSAL_BYTES = 512

REFUSAL_REASONS = frozenset({"operator_declined", "key_revoked", "rule_refused", "expired", "policy_changed"})
_INVITE_ID_RE = re.compile(r"[0-9a-f]{32}")
_RELAY_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{43}")
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

_DOMAIN_CSR_MAC = b"zeta.mesh.join-csr.v1\0"
_DOMAIN_PAIRING = b"zeta.mesh.join-pairing.v1\0"
_DOMAIN_REPLY_MAC = b"zeta.mesh.join-reply.v1\0"
_DOMAIN_REFUSAL_MAC = b"zeta.mesh.join-refusal.v1\0"

_DOMAIN_DEVICE_SESSION = b"zeta.mesh.join-relay-session.v1\0"
_DOMAIN_AUTHORITY_SESSION = b"zeta.mesh.authority-relay-session.v1\0"
_DOMAIN_CSR_ID = b"zeta.mesh.join-csr-id.v1\0"
_DOMAIN_POLICY_ID = b"zeta.mesh.join-policy-id.v1\0"
_DOMAIN_CERT_ID = b"zeta.mesh.join-cert-id.v1\0"
_DOMAIN_REFUSAL_ID = b"zeta.mesh.join-refusal-id.v1\0"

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


def _hex32(domain: bytes, *parts: str) -> str:
    data = domain + b"".join(part.encode("ascii") for part in parts)
    return w.sha(data)[7:39]


def device_relay_session_id(key_id: str) -> str:
    w.digest(key_id)
    return _hex32(_DOMAIN_DEVICE_SESSION, key_id)


def authority_relay_session_id(operator_root_key_id: str) -> str:
    w.digest(operator_root_key_id)
    return _hex32(_DOMAIN_AUTHORITY_SESSION, operator_root_key_id)


def csr_message_id(invite_id: str, subject_key_id: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    w.digest(subject_key_id)
    return _hex32(_DOMAIN_CSR_ID, invite_id, subject_key_id)


def policy_message_id(invite_id: str, policy_digest: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    w.digest(policy_digest)
    return _hex32(_DOMAIN_POLICY_ID, invite_id, policy_digest)


def certificate_message_id(invite_id: str, certificate_id: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    w.digest(certificate_id)
    return _hex32(_DOMAIN_CERT_ID, invite_id, certificate_id)


def refusal_message_id(invite_id: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    return _hex32(_DOMAIN_REFUSAL_ID, invite_id)


def _hmac_b64(secret_key: bytes, domain: bytes, obj: dict) -> str:
    digest = hmac.new(secret_key, domain + w.canonical(obj), hashlib.sha256).digest()
    return r.b64(digest)


def compute_csr_mac(
    secret_key: bytes,
    *,
    invite_id: str,
    device_id: str,
    project_id: str,
    device_public_key: str,
    sender_address: str,
    renew: bool,
) -> str:
    return _hmac_b64(
        secret_key,
        _DOMAIN_CSR_MAC,
        {
            "invite_id": invite_id,
            "device_id": device_id,
            "project_id": project_id,
            "device_public_key": device_public_key,
            "sender_address": sender_address,
            "renew": renew,
        },
    )


def compute_pairing_code(
    secret_key: bytes,
    *,
    invite_id: str,
    device_id: str,
    device_public_key: str,
    sender_address: str,
) -> str:
    digest = hmac.new(
        secret_key,
        _DOMAIN_PAIRING
        + w.canonical({
            "invite_id": invite_id,
            "device_id": device_id,
            "device_public_key": device_public_key,
            "sender_address": sender_address,
        }),
        hashlib.sha256,
    ).digest()
    # First 60 bits as 12 Crockford base32 characters, formatted XXXX-XXXX-XXXX.
    bits = int.from_bytes(digest[:8], "big") >> 4
    chars = "".join(_CROCKFORD[(bits >> (5 * i)) & 0x1F] for i in range(11, -1, -1))
    return f"{chars[0:4]}-{chars[4:8]}-{chars[8:12]}"


def compute_reply_mac(secret_key: bytes, body_without_mac: dict) -> str:
    return _hmac_b64(secret_key, _DOMAIN_REPLY_MAC, body_without_mac)


def compute_refusal_mac(secret_key: bytes, body_without_mac: dict) -> str:
    return _hmac_b64(secret_key, _DOMAIN_REFUSAL_MAC, body_without_mac)


def _validate_invite_payload(data: object) -> dict:
    row = w.exact(
        data,
        "v invite_id secret expires_at relay_origin relay_token device_id project_id "
        "authority_address operator_root_key_id recovery_root_key_id "
        "policy_id policy_revision policy_digest",
    )
    w.require(w.integer(row["v"]) == 1)
    w.require(type(row["invite_id"]) is str and _INVITE_ID_RE.fullmatch(row["invite_id"]) is not None)
    w.binary(row["secret"], 32)
    w.timestamp(row["expires_at"])
    try:
        validate_origin(row["relay_origin"])
    except CredentialError:
        raise w.AuthorityRefusal("invalid_schema") from None
    token = row["relay_token"]
    if token is not None:
        w.require(type(token) is str and _RELAY_TOKEN_RE.fullmatch(token) is not None)
    w.require(type(row["device_id"]) is str and SLUG.fullmatch(row["device_id"]) is not None)
    w.device(row["device_id"])
    w.project(row["project_id"])
    w.require(type(row["authority_address"]) is str and valid_address(row["authority_address"]))
    op_id = w.digest(row["operator_root_key_id"])
    rec_id = w.digest(row["recovery_root_key_id"])
    w.require(op_id != rec_id)
    w.oid(row["policy_id"])
    w.integer(row["policy_revision"], 1)
    w.digest(row["policy_digest"])
    return row


def encode_invite(payload: dict) -> str:
    validated = _validate_invite_payload(w.decode(payload))
    encoded = INVITE_PREFIX + r.b64(w.canonical(validated))
    w.require(len(encoded.encode("ascii")) <= MAX_INVITE_BYTES, "invite_too_large")
    return encoded


def decode_invite(text: str) -> dict:
    w.require(type(text) is str)
    try:
        raw_ascii = text.encode("ascii")
    except UnicodeEncodeError:
        raise w.AuthorityRefusal("invalid_schema") from None
    w.require(len(raw_ascii) <= MAX_INVITE_BYTES, "invite_too_large")
    w.require(text.startswith(INVITE_PREFIX))
    b64_part = text[len(INVITE_PREFIX):]
    w.require(bool(b64_part) and re.fullmatch(r"[A-Za-z0-9_-]+", b64_part) is not None)
    try:
        raw_json = base64.b64decode(b64_part + "=" * (-len(b64_part) % 4), altchars=b"-_", validate=True)
    except binascii.Error:
        raise w.AuthorityRefusal("invalid_schema") from None
    w.require(r.b64(raw_json) == b64_part)
    data = w.decode(raw_json)
    w.require(w.canonical(data) == raw_json)
    return _validate_invite_payload(data)


def encode_csr(
    secret_key: bytes,
    *,
    invite_id: str,
    device_id: str,
    project_id: str,
    device_public_key: str,
    sender_address: str,
    renew: bool,
) -> str:
    w.require(type(renew) is bool)
    mac = compute_csr_mac(
        secret_key,
        invite_id=invite_id,
        device_id=device_id,
        project_id=project_id,
        device_public_key=device_public_key,
        sender_address=sender_address,
        renew=renew,
    )
    body = {
        "v": 1,
        "invite_id": invite_id,
        "device_id": device_id,
        "project_id": project_id,
        "device_public_key": device_public_key,
        "renew": renew,
        "mac": mac,
    }
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_CSR_BYTES, "object_too_large")
    return raw.decode("ascii")


def decode_csr(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_CSR_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id device_id project_id device_public_key renew mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    w.require(type(body["device_id"]) is str and SLUG.fullmatch(body["device_id"]) is not None)
    w.device(body["device_id"])
    w.project(body["project_id"])
    w.binary(body["device_public_key"], 32)
    w.require(type(body["renew"]) is bool)
    w.binary(body["mac"], 32)
    return body


def encode_policy_reply(secret_key: bytes, *, invite_id: str, rooted_policy: dict) -> str:
    policy_obj = r.rooted_object("policy", rooted_policy)
    w.require(len(w.canonical(policy_obj)) <= MAX_POLICY_BYTES, "policy_too_large_for_relay")
    without_mac = {"v": 1, "invite_id": invite_id, "policy": policy_obj}
    body = {**without_mac, "mac": compute_reply_mac(secret_key, without_mac)}
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_POLICY_MSG_BYTES, "object_too_large")
    return raw.decode("utf-8")


def decode_policy_reply(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_POLICY_MSG_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id policy mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    policy_obj = r.rooted_object("policy", body["policy"])
    w.require(len(w.canonical(policy_obj)) <= MAX_POLICY_BYTES, "object_too_large")
    w.binary(body["mac"], 32)
    return body


def encode_certificate_reply(
    secret_key: bytes,
    *,
    invite_id: str,
    operator_root: dict,
    recovery_root: dict,
    certificate: dict,
    status_recipient: str,
) -> str:
    op = r.descriptor(operator_root)
    w.root(recovery_root, "recovery_root")
    cert = r.rooted_object("certificate", certificate)
    w.require(len(w.canonical(cert)) <= MAX_CERT_BYTES, "object_too_large")
    w.require(type(status_recipient) is str and valid_address(status_recipient))
    without_mac = {
        "v": 1,
        "invite_id": invite_id,
        "operator_root": op,
        "recovery_root": recovery_root,
        "certificate": cert,
        "status_recipient": status_recipient,
    }
    body = {**without_mac, "mac": compute_reply_mac(secret_key, without_mac)}
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_CERT_MSG_BYTES, "object_too_large")
    return raw.decode("utf-8")


def decode_certificate_reply(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_CERT_MSG_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id operator_root recovery_root certificate status_recipient mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    r.descriptor(body["operator_root"])
    w.root(body["recovery_root"], "recovery_root")
    cert = r.rooted_object("certificate", body["certificate"])
    w.require(len(w.canonical(cert)) <= MAX_CERT_BYTES, "object_too_large")
    w.require(type(body["status_recipient"]) is str and valid_address(body["status_recipient"]))
    w.binary(body["mac"], 32)
    return body


def encode_refusal_reply(secret_key: bytes, *, invite_id: str, reason: str) -> str:
    w.enum(reason, REFUSAL_REASONS)
    without_mac = {"v": 1, "invite_id": invite_id, "reason": reason}
    body = {**without_mac, "mac": compute_refusal_mac(secret_key, without_mac)}
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_REFUSAL_BYTES, "object_too_large")
    return raw.decode("ascii")


def decode_refusal_reply(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_REFUSAL_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id reason mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    w.enum(body["reason"], REFUSAL_REASONS)
    w.binary(body["mac"], 32)
    return body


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


async def _join_with_retry(
    client: RelayClient,
    project_id: str,
    session_id: str,
    name: str,
    *,
    remaining_fn: Callable[[], float],
    address_busy_timeout: float,
    retry_delays: tuple[float, ...],
    sleep: Callable[[float], Awaitable[None]],
    timeout_code: str,
) -> Join:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    attempt = 0
    busy_started: float | None = None
    while True:
        rem = remaining_fn()
        if rem <= 0:
            raise w.AuthorityRefusal(timeout_code)
        try:
            return await client.join(project_id, session_id, name)
        except RelayError as exc:
            if exc.status == 409 and exc.code == "address_in_use":
                now_mono = time.monotonic()
                if busy_started is None:
                    busy_started = now_mono
                busy_rem = address_busy_timeout - (now_mono - busy_started)
                if busy_rem <= 0:
                    raise w.AuthorityRefusal("relay_address_busy") from None
                delay = min(_backoff(attempt, retry_delays), rem, busy_rem)
                attempt += 1
                await sleep(delay)
                continue
            if exc.status >= 500:
                delay = min(_backoff(attempt, retry_delays), rem)
                attempt += 1
                await sleep(delay)
                continue
            raise w.AuthorityRefusal("relay_join_failed") from None
        except RelayTransportError:
            delay = min(_backoff(attempt, retry_delays), rem)
            attempt += 1
            await sleep(delay)
        except RelayProtocolError:
            raise w.AuthorityRefusal("relay_join_failed") from None


async def _send_with_retry(
    client: RelayClient,
    join: Join,
    *,
    message_id: str,
    to: str,
    title: str,
    body: str,
    remaining_fn: Callable[[], float],
    retry_delays: tuple[float, ...],
    sleep: Callable[[float], Awaitable[None]],
    timeout_code: str,
) -> None:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    attempt = 0
    while True:
        rem = remaining_fn()
        if rem <= 0:
            raise w.AuthorityRefusal(timeout_code)
        try:
            await client.send(join, message_id, to, "info", title, body)
            return
        except RelayError as exc:
            if exc.status == 409 and exc.code == "id_conflict":
                raise w.AuthorityRefusal("relay_id_conflict") from None
            if (exc.status == 409 and exc.code == "recipient_not_joined") or exc.status >= 500:
                delay = min(_backoff(attempt, retry_delays), rem)
                attempt += 1
                await sleep(delay)
                continue
            raise w.AuthorityRefusal("relay_send_failed") from None
        except RelayTransportError:
            delay = min(_backoff(attempt, retry_delays), rem)
            attempt += 1
            await sleep(delay)
        except RelayProtocolError:
            raise w.AuthorityRefusal("relay_send_failed") from None


async def _renew_loop(
    client: RelayClient,
    join_holder: list[Join],
    *,
    interval: float,
    sleep: Callable[[float], Awaitable[None]],
) -> None:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    while True:
        await sleep(interval)
        with suppress(RelayError, RelayTransportError, RelayProtocolError):
            await client.renew(join_holder[0])


async def _leave_quietly(client: RelayClient, join: Join | None) -> None:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    if join is None:
        return
    with suppress(RelayError, RelayTransportError, RelayProtocolError):
        await client.leave(join)


def _check_invite_preconditions(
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

    try:
        cred = load_credential(policy.home)
    except CredentialError:
        raise w.AuthorityRefusal("relay_credential_unavailable") from None
    w.require(cred is not None, "relay_not_enrolled")
    return snapshot, pinned_policy, resolved_recipient, cred


async def _wait_for_valid_csr(
    client: RelayClient,
    join_holder: list[Join],
    *,
    authority_session_id: str,
    invite: dict,
    secret_key: bytes,
    expected_sender: str,
    remaining_fn: Callable[[], float],
    address_busy_timeout: float,
    retry_delays: tuple[float, ...],
    sleep: Callable[[float], Awaitable[None]],
    on_stream_open: Callable[[], None] | None = None,
) -> tuple[int, dict]:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    attempt = 0
    while True:
        rem = remaining_fn()
        if rem <= 0:
            raise w.AuthorityRefusal("expired")
        try:
            stream = client.stream(join_holder[0], on_open=on_stream_open)
            ait = stream.__aiter__()
            try:
                while True:
                    rem = remaining_fn()
                    if rem <= 0:
                        raise w.AuthorityRefusal("expired")
                    try:
                        cursor, message = await asyncio.wait_for(ait.__anext__(), timeout=rem)
                    except StopAsyncIteration:
                        break
                    except TimeoutError:
                        raise w.AuthorityRefusal("expired") from None
                    if remaining_fn() <= 0:
                        raise w.AuthorityRefusal("expired")
                    if message.kind != "info" or message.title != TITLE_CSR or message.from_address != expected_sender:
                        continue
                    try:
                        csr = decode_csr(message.body)
                    except w.AuthorityRefusal:
                        continue
                    if (
                        csr["invite_id"] != invite["invite_id"]
                        or csr["device_id"] != invite["device_id"]
                        or csr["project_id"] != invite["project_id"]
                    ):
                        continue
                    expected_mac = compute_csr_mac(
                        secret_key,
                        invite_id=csr["invite_id"],
                        device_id=csr["device_id"],
                        project_id=csr["project_id"],
                        device_public_key=csr["device_public_key"],
                        sender_address=expected_sender,
                        renew=csr["renew"],
                    )
                    if not hmac.compare_digest(csr["mac"], expected_mac):
                        continue
                    return cursor, csr
            finally:
                with suppress(Exception):
                    await ait.aclose()
        except RelayError as exc:
            if exc.status == 401:
                join_holder[0] = await _join_with_retry(
                    client, "mesh", authority_session_id, "authority",
                    remaining_fn=remaining_fn,
                    address_busy_timeout=address_busy_timeout,
                    retry_delays=retry_delays,
                    sleep=sleep,
                    timeout_code="expired",
                )
                continue
            if exc.status < 500:
                raise w.AuthorityRefusal("relay_stream_failed") from None
        except (RelayTransportError, RelayProtocolError):
            pass
        rem = remaining_fn()
        if rem <= 0:
            raise w.AuthorityRefusal("expired")
        await sleep(min(_backoff(attempt, retry_delays), rem))
        attempt += 1


async def run_invite(
    policy: AuthorityPolicy,
    *,
    device_id: str,
    project_id: str,
    status_recipient: str | None = None,
    read_relay_token: Callable[[], str] = lambda: "",
    emit_invite: Callable[[str], None],
    confirm: Callable[[str], bool],
    adapter_factory: Callable[[], _RootSigner] = _secure_enclave_adapter,
    transport: httpx.AsyncBaseTransport | None = None,
    held_lock: JoinLock | None = None,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
    renew_interval: float = DEFAULT_RENEW_INTERVAL,
    address_busy_timeout: float = DEFAULT_ADDRESS_BUSY_TIMEOUT,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_stream_open: Callable[[], None] | None = None,
) -> InviteResult:
    """Authority side of relay-only device join (ends at certificate sent)."""
    with use_or_acquire_join_lock(policy.home, held_lock):
        snapshot, pinned_policy, resolved_recipient, cred = await asyncio.to_thread(
            _check_invite_preconditions,
            policy, device_id=device_id, project_id=project_id, status_recipient=status_recipient,
        )

        raw_token = (await asyncio.to_thread(read_relay_token)).strip()
        relay_token: str | None = None
        if raw_token:
            w.require(_RELAY_TOKEN_RE.fullmatch(raw_token) is not None, "invalid_schema")
            relay_token = raw_token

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
        invite_str = encode_invite(invite)
        emit_invite(invite_str)

        expected_sender = f"{device_id}/{project_id}/join"
        authority_session_id = authority_relay_session_id(snapshot.operator_key_id)

        def remaining() -> float:
            return (expires_at - policy._now()).total_seconds()

        from ..relay.client import RelayClient

        async with RelayClient(cred, transport=transport) as client:
            join = await _join_with_retry(
                client, "mesh", authority_session_id, "authority",
                remaining_fn=remaining,
                address_busy_timeout=address_busy_timeout,
                retry_delays=retry_delays,
                sleep=sleep,
                timeout_code="expired",
            )
            join_holder = [join]
            renew_task = asyncio.create_task(_renew_loop(client, join_holder, interval=renew_interval, sleep=sleep))
            try:
                csr_cursor, csr = await _wait_for_valid_csr(
                    client,
                    join_holder,
                    authority_session_id=authority_session_id,
                    invite=invite,
                    secret_key=secret_key,
                    expected_sender=expected_sender,
                    remaining_fn=remaining,
                    address_busy_timeout=address_busy_timeout,
                    retry_delays=retry_delays,
                    sleep=sleep,
                    on_stream_open=on_stream_open,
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
                approved = await asyncio.to_thread(confirm, prompt)
                if not approved:
                    await _send_refusal_and_ack(
                        client, join_holder[0], secret_key=secret_key, invite_id=invite_id,
                        reason="operator_declined", to=expected_sender, csr_cursor=csr_cursor,
                        remaining_fn=remaining, retry_delays=retry_delays, sleep=sleep,
                    )
                    raise w.AuthorityRefusal("operator_declined")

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
                    refusal_reason = "key_revoked" if exc.code == "key_revoked" else "rule_refused"
                    await _send_refusal_and_ack(
                        client, join_holder[0], secret_key=secret_key, invite_id=invite_id,
                        reason=refusal_reason, to=expected_sender, csr_cursor=csr_cursor,
                        remaining_fn=remaining, retry_delays=retry_delays, sleep=sleep,
                    )
                    raise

                # Fail-safe head == pin check before sending replies (section 4.3).
                post_snapshot = await asyncio.to_thread(policy.prepare_device_issuance)
                if post_snapshot.policy_head_digest != invite["policy_digest"]:
                    await _send_refusal_and_ack(
                        client, join_holder[0], secret_key=secret_key, invite_id=invite_id,
                        reason="policy_changed", to=expected_sender, csr_cursor=csr_cursor,
                        remaining_fn=remaining, retry_delays=retry_delays, sleep=sleep,
                    )
                    raise w.AuthorityRefusal("policy_changed")

                policy_body = encode_policy_reply(secret_key, invite_id=invite_id, rooted_policy=pinned_policy)
                await _send_with_retry(
                    client, join_holder[0],
                    message_id=policy_message_id(invite_id, invite["policy_digest"]),
                    to=expected_sender,
                    title=TITLE_POLICY,
                    body=policy_body,
                    remaining_fn=remaining,
                    retry_delays=retry_delays,
                    sleep=sleep,
                    timeout_code="expired",
                )
                cert_body = encode_certificate_reply(
                    secret_key,
                    invite_id=invite_id,
                    operator_root=snapshot.operator_root,
                    recovery_root=snapshot.recovery_root,
                    certificate=issuance.certificate,
                    status_recipient=resolved_recipient,
                )
                await _send_with_retry(
                    client, join_holder[0],
                    message_id=certificate_message_id(invite_id, issuance.certificate_id),
                    to=expected_sender,
                    title=TITLE_CERTIFICATE,
                    body=cert_body,
                    remaining_fn=remaining,
                    retry_delays=retry_delays,
                    sleep=sleep,
                    timeout_code="expired",
                )
                await client.ack(join_holder[0], csr_cursor)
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
            finally:
                renew_task.cancel()
                with suppress(asyncio.CancelledError):
                    await renew_task
                await _leave_quietly(client, join_holder[0])


async def _send_refusal_and_ack(
    client: RelayClient,
    join: Join,
    *,
    secret_key: bytes,
    invite_id: str,
    reason: str,
    to: str,
    csr_cursor: int,
    remaining_fn: Callable[[], float],
    retry_delays: tuple[float, ...],
    sleep: Callable[[float], Awaitable[None]],
) -> None:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    refusal_body = encode_refusal_reply(secret_key, invite_id=invite_id, reason=reason)
    with suppress(w.AuthorityRefusal):
        await _send_with_retry(
            client, join,
            message_id=refusal_message_id(invite_id),
            to=to,
            title=TITLE_REFUSAL,
            body=refusal_body,
            remaining_fn=remaining_fn,
            retry_delays=retry_delays,
            sleep=sleep,
            timeout_code="expired",
        )
    with suppress(RelayError, RelayTransportError, RelayProtocolError):
        await client.ack(join, csr_cursor)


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


def _process_join_message(
    message,
    cursor: int,
    *,
    invite: dict,
    secret_key: bytes,
    subject_key_id: str,
    subject_public_key: str,
) -> tuple[str, dict | str, int] | None:
    if message.kind != "info" or message.from_address != invite["authority_address"]:
        return None
    if message.title == TITLE_REFUSAL:
        try:
            body = decode_refusal_reply(message.body)
        except w.AuthorityRefusal:
            return None
        if body["invite_id"] != invite["invite_id"]:
            return None
        expected = compute_refusal_mac(secret_key, {k: v for k, v in body.items() if k != "mac"})
        if not hmac.compare_digest(body["mac"], expected):
            return None
        return ("refusal", body["reason"], cursor)
    if message.title == TITLE_POLICY:
        try:
            body = decode_policy_reply(message.body)
        except w.AuthorityRefusal:
            return None
        if body["invite_id"] != invite["invite_id"]:
            return None
        expected = compute_reply_mac(secret_key, {k: v for k, v in body.items() if k != "mac"})
        if not hmac.compare_digest(body["mac"], expected):
            return None
        _validate_policy_pin(invite, body["policy"])
        return ("policy", body["policy"], cursor)
    if message.title == TITLE_CERTIFICATE:
        try:
            body = decode_certificate_reply(message.body)
        except w.AuthorityRefusal:
            return None
        if body["invite_id"] != invite["invite_id"]:
            return None
        expected = compute_reply_mac(secret_key, {k: v for k, v in body.items() if k != "mac"})
        if not hmac.compare_digest(body["mac"], expected):
            return None
        _validate_certificate_reply(
            invite, body, subject_key_id=subject_key_id, subject_public_key=subject_public_key,
        )
        return ("certificate", body, cursor)
    return None


async def _wait_for_join_replies(
    client: RelayClient,
    join_holder: list[Join],
    *,
    invite: dict,
    secret_key: bytes,
    device_session_id: str,
    subject_key_id: str,
    subject_public_key: str,
    remaining_fn: Callable[[], float],
    address_busy_timeout: float,
    retry_delays: tuple[float, ...],
    sleep: Callable[[float], Awaitable[None]],
    send_csr: Callable[[], Awaitable[None]],
) -> tuple[dict, dict, int]:
    from ..relay.client import RelayError, RelayProtocolError, RelayTransportError

    got_policy: dict | None = None
    got_cert: dict | None = None
    max_cursor = 0
    attempt = 0
    sender_task: asyncio.Task[None] | None = asyncio.create_task(send_csr())

    try:
        while True:
            rem = remaining_fn()
            if rem <= 0:
                raise w.AuthorityRefusal("join_timeout")
            try:
                stream = client.stream(join_holder[0])
                ait = stream.__aiter__()
                try:
                    while True:
                        rem = remaining_fn()
                        if rem <= 0:
                            raise w.AuthorityRefusal("join_timeout")
                        next_task = asyncio.create_task(ait.__anext__())
                        try:
                            waiters: set[asyncio.Task] = {next_task}
                            if sender_task is not None and not sender_task.done():
                                waiters.add(sender_task)
                            done, _ = await asyncio.wait(waiters, timeout=rem, return_when=asyncio.FIRST_COMPLETED)
                            if not done:
                                raise w.AuthorityRefusal("join_timeout")
                            if sender_task is not None and sender_task in done:
                                sender_task.result()
                                sender_task = None
                                if next_task not in done:
                                    try:
                                        cursor, message = await asyncio.wait_for(next_task, timeout=max(remaining_fn(), 0.0))
                                    except StopAsyncIteration:
                                        break
                                    except TimeoutError:
                                        raise w.AuthorityRefusal("join_timeout") from None
                                else:
                                    try:
                                        cursor, message = next_task.result()
                                    except StopAsyncIteration:
                                        break
                            else:
                                try:
                                    cursor, message = next_task.result()
                                except StopAsyncIteration:
                                    break
                        finally:
                            if not next_task.done():
                                next_task.cancel()
                                with suppress(asyncio.CancelledError, StopAsyncIteration):
                                    await next_task

                        processed = _process_join_message(
                            message, cursor,
                            invite=invite,
                            secret_key=secret_key,
                            subject_key_id=subject_key_id,
                            subject_public_key=subject_public_key,
                        )
                        if processed is None:
                            continue
                        kind, payload, msg_cursor = processed
                        if kind == "refusal":
                            with suppress(RelayError, RelayTransportError, RelayProtocolError):
                                await client.ack(join_holder[0], msg_cursor)
                            raise w.AuthorityRefusal(payload)
                        if kind == "policy":
                            got_policy = payload
                            max_cursor = max(max_cursor, msg_cursor)
                        elif kind == "certificate":
                            got_cert = payload
                            max_cursor = max(max_cursor, msg_cursor)
                        if got_policy is not None and got_cert is not None:
                            return got_policy, got_cert, max_cursor
                finally:
                    with suppress(Exception):
                        await ait.aclose()
            except w.AuthorityRefusal:
                raise
            except RelayError as exc:
                if exc.status == 401:
                    join_holder[0] = await _join_with_retry(
                        client, invite["project_id"], device_session_id, "join",
                        remaining_fn=remaining_fn,
                        address_busy_timeout=address_busy_timeout,
                        retry_delays=retry_delays,
                        sleep=sleep,
                        timeout_code="join_timeout",
                    )
                    continue
                if exc.status < 500:
                    raise w.AuthorityRefusal("relay_stream_failed") from None
            except (RelayTransportError, RelayProtocolError):
                pass
            rem = remaining_fn()
            if rem <= 0:
                raise w.AuthorityRefusal("join_timeout")
            await sleep(min(_backoff(attempt, retry_delays), rem))
            attempt += 1
    finally:
        if sender_task is not None and not sender_task.done():
            sender_task.cancel()
            with suppress(asyncio.CancelledError):
                await sender_task


async def run_join(
    policy: AuthorityPolicy,
    *,
    renew: bool = False,
    read_invite: Callable[[], str],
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
    """Device side of relay-only device join (ends after trust install, device.json, and ack)."""
    with use_or_acquire_join_lock(policy.home, held_lock):
        observed_epoch = (await asyncio.to_thread(verify, policy.home)).writer_epoch
        w.require(feature_enabled(observed_epoch, StorageFeature.MESH_DEVICE_CONFIG), "feature_disabled")

        if not renew:
            existing_result = await asyncio.to_thread(_already_joined_result, policy, observed_epoch)
            if existing_result is not None:
                return existing_result

        invite_raw = (await asyncio.to_thread(read_invite)).strip()
        invite = decode_invite(invite_raw)
        secret_key = w.binary(invite["secret"], 32)

        cred, enrolled = await _ensure_device_relay_credential(
            policy.home, invite, transport=transport, emit_warning=emit_warning,
        )
        pub = await asyncio.to_thread(ensure_device_key, policy.home, invite["device_id"], renew=renew)
        # Review note m5: under --renew, derive device relay session from the CSR's key id (pending).
        device_session_id = device_relay_session_id(pub.key_id)
        sender_address = f"{invite['device_id']}/{invite['project_id']}/join"

        deadline = time.monotonic() + device_timeout

        def remaining() -> float:
            return deadline - time.monotonic()

        from ..relay.client import RelayClient

        async with RelayClient(cred, transport=transport) as client:
            join = await _join_with_retry(
                client, invite["project_id"], device_session_id, "join",
                remaining_fn=remaining,
                address_busy_timeout=address_busy_timeout,
                retry_delays=retry_delays,
                sleep=sleep,
                timeout_code="join_timeout",
            )
            join_holder = [join]
            renew_task = asyncio.create_task(_renew_loop(client, join_holder, interval=renew_interval, sleep=sleep))
            try:
                code = compute_pairing_code(
                    secret_key,
                    invite_id=invite["invite_id"],
                    device_id=invite["device_id"],
                    device_public_key=pub.public_key,
                    sender_address=sender_address,
                )
                # Section 2.1: print pairing code BEFORE sending the CSR.
                emit_pairing_code(code)

                csr_body = encode_csr(
                    secret_key,
                    invite_id=invite["invite_id"],
                    device_id=invite["device_id"],
                    project_id=invite["project_id"],
                    device_public_key=pub.public_key,
                    sender_address=sender_address,
                    renew=renew,
                )
                csr_id = csr_message_id(invite["invite_id"], pub.key_id)

                async def _send_csr() -> None:
                    await _send_with_retry(
                        client, join_holder[0],
                        message_id=csr_id,
                        to=invite["authority_address"],
                        title=TITLE_CSR,
                        body=csr_body,
                        remaining_fn=remaining,
                        retry_delays=retry_delays,
                        sleep=sleep,
                        timeout_code="join_timeout",
                    )

                got_policy, got_cert, ack_cursor = await _wait_for_join_replies(
                    client,
                    join_holder,
                    invite=invite,
                    secret_key=secret_key,
                    device_session_id=device_session_id,
                    subject_key_id=pub.key_id,
                    subject_public_key=pub.public_key,
                    remaining_fn=remaining,
                    address_busy_timeout=address_busy_timeout,
                    retry_delays=retry_delays,
                    sleep=sleep,
                    send_csr=_send_csr,
                )

                if before_install is not None:
                    before_install()

                await asyncio.to_thread(verify_device_key_present, policy.home, invite["device_id"], pub.key_id)
                pins = JoinPins(
                    operator_key_id=invite["operator_root_key_id"],
                    recovery_key_id=invite["recovery_root_key_id"],
                    policy_id=invite["policy_id"],
                    policy_revision=invite["policy_revision"],
                    policy_digest=invite["policy_digest"],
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
                    "device_id": invite["device_id"],
                    "project_id": invite["project_id"],
                    "certificate_id": cert_id,
                    "status_recipient": got_cert["status_recipient"],
                    "authority_address": invite["authority_address"],
                }
                await asyncio.to_thread(write_device_config, policy.home, device_config)
                if renew:
                    await asyncio.to_thread(commit_pending_key, policy.home, invite["device_id"], pub.key_id)
                await client.ack(join_holder[0], ack_cursor)
                return JoinResult(
                    device_id=invite["device_id"],
                    project_id=invite["project_id"],
                    certificate_id=cert_id,
                    subject_key_id=pub.key_id,
                    status_recipient=got_cert["status_recipient"],
                    authority_address=invite["authority_address"],
                    not_after=got_cert["certificate"]["tbs"]["not_after"],
                    already_joined=False,
                    enrolled_relay=enrolled,
                )
            finally:
                renew_task.cancel()
                with suppress(asyncio.CancelledError):
                    await renew_task
                await _leave_quietly(client, join_holder[0])
