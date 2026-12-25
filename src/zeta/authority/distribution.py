"""Authority objects over the relay: `run_distribute` on the authority home, `consume_authority_object` on receivers.

The authority home sends each live issued device certificate to the status recipient, and the current rooted
policy to the recipient and to every unexpired, unrevoked device's node session. A receiver installs only device certificates
and adopts only newer policies, both proved by the operator root it already trusts.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from . import root_authorization as r
from . import store as s
from . import wire as w
from .issuance import MAX_CERT_BYTES, MAX_POLICY_BYTES, read_issuer
from .join import (
    DEFAULT_ADDRESS_BUSY_TIMEOUT,
    DEFAULT_RENEW_INTERVAL,
    DEFAULT_RETRY_DELAYS,
    JoinLock,
    _RelaySession,
    relay_credential,
    use_or_acquire_join_lock,
)
from .join_wire import authority_relay_session_id
from .policy import AuthorityPolicy

if TYPE_CHECKING:
    import httpx

    from ..mesh_status.transport import StatusImportDisposition
    from ..relay.client import Join, Message
    from ..relay.credential import Credential

TITLE = "zeta.mesh.authority-object.v1"
MAX_BODY = 64 << 10
DEFAULT_DISTRIBUTE_TIMEOUT = 120.0
_DOMAIN_ID = b"zeta.mesh.authority-object-id.v1\0"
_TIMEOUT = "distribute_timeout"
# Local failures leave the row unacked so the bridge retries it; every other refusal is final for that copy.
_LOCAL_REFUSALS = frozenset({"operation_in_progress", "authority_lock_order", "authority_lock_reentry",
                             "state_unavailable"})


@dataclass(frozen=True, slots=True)
class DistributeResult:
    sent: int
    pending: tuple[str, ...]
    # False when the head policy is not cached (over 60 KiB): only certificates went out.
    policy_sent: bool


@dataclass(frozen=True, slots=True)
class _Outgoing:
    message_id: str
    to: str
    body: str


def object_message_id(run_nonce: bytes, object_digest: str, target: str) -> str:
    """One id per (run, object, target): retries in a run dedupe at the relay, and a rerun queues a new copy."""
    w.require(type(run_nonce) is bytes and len(run_nonce) == 16)
    w.digest(object_digest)
    return w.sha(_DOMAIN_ID + run_nonce + object_digest.encode("ascii") + target.encode("ascii"))[7:39]


def encode_object(kind: str, rooted: dict) -> str:
    w.require(len(w.canonical(rooted)) <= (MAX_CERT_BYTES if kind == "certificate" else MAX_POLICY_BYTES),
              "object_too_large")
    raw = w.canonical({"v": 1, "kind": kind, "object": rooted})
    w.require(len(raw) <= MAX_BODY, "object_too_large")
    return raw.decode("utf-8")


def decode_object(body: bytes) -> tuple[str, dict]:
    row = w.exact(w.decode(body), "v kind object")
    w.require(w.integer(row["v"], 1) == 1)
    kind = w.enum(row["kind"], ("certificate", "policy"))
    rooted = r.rooted_object(kind, row["object"])
    w.require(len(w.canonical(rooted)) <= (MAX_CERT_BYTES if kind == "certificate" else MAX_POLICY_BYTES),
              "object_too_large")
    return kind, rooted


def _messages(issuer: dict, rooted_policy: dict | None, policy_digest: str, revocations: dict, run_nonce: bytes,
              now: datetime, *, skip_node: str | None = None) -> list[_Outgoing]:
    recipient = issuer["status_recipient"]
    certificates, nodes = [], set()
    for item in issuer["issued"]:
        tbs = item["certificate"]["tbs"]
        if w.timestamp(tbs["not_after"]) <= now:
            continue
        cid = w.object_digest("certificate", tbs)
        if s.matched_revocations({"certificate_id": cid, "tbs": tbs}, revocations):
            continue
        certificates.append((cid, item["certificate"]))
        target = tbs["target_ceiling"]
        node = f"{target['device_ids'][0]}/{target['project_ids'][0]}/node"
        if node != skip_node:
            nodes.add(node)
    # The policy goes first: a receiver applies its revocations before it sees the certificates.
    outgoing: list[_Outgoing] = []
    if rooted_policy is not None:
        policy_body = encode_object("policy", rooted_policy)
        outgoing = [_Outgoing(object_message_id(run_nonce, policy_digest, to), to, policy_body)
                    for to in sorted(nodes | ({recipient} if recipient is not None else set()))]
    if recipient is not None:
        outgoing += [_Outgoing(object_message_id(run_nonce, cid, recipient), recipient,
                               encode_object("certificate", cert)) for cid, cert in certificates]
    return outgoing


def _prepare(
    policy: AuthorityPolicy,
    run_nonce: bytes,
    *,
    skip_node: str | None = None,
) -> tuple[list[_Outgoing], bool, str | None, Credential | None]:
    issuer = read_issuer(policy.home)
    if issuer["status_recipient"] is None and not issuer["issued"]:
        return [], True, None, None
    snapshot = policy.prepare_device_issuance()
    rooted_policy = issuer["policies"].get(snapshot.policy_head_digest)
    messages = _messages(issuer, rooted_policy, snapshot.policy_head_digest, snapshot.revocations, run_nonce,
                         policy._now(), skip_node=skip_node)
    if not messages:
        return [], rooted_policy is not None, None, None
    return messages, rooted_policy is not None, snapshot.operator_key_id, relay_credential(policy.home)


async def run_distribute(
    policy: AuthorityPolicy,
    *,
    held_lock: JoinLock | None = None,
    skip_node: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = DEFAULT_DISTRIBUTE_TIMEOUT,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
    renew_interval: float = DEFAULT_RENEW_INTERVAL,
    address_busy_timeout: float = DEFAULT_ADDRESS_BUSY_TIMEOUT,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> DistributeResult:
    """Send the authority objects once per run; targets still offline after `timeout` come back as pending."""
    with use_or_acquire_join_lock(policy.home, held_lock):
        messages, policy_sent, operator_key_id, credential = await asyncio.to_thread(
            _prepare, policy, secrets.token_bytes(16), skip_node=skip_node,
        )
        if not messages:
            return DistributeResult(0, (), policy_sent)
        from ..relay.client import RelayClient

        deadline = time.monotonic() + timeout
        pending = list(messages)
        async with RelayClient(credential, transport=transport) as client:
            session = _RelaySession(
                client, "mesh", authority_relay_session_id(operator_key_id), "authority",
                lambda: deadline - time.monotonic(), _TIMEOUT, address_busy_timeout, retry_delays, sleep,
            )
            try:
                async with session.joined(renew_interval) as relay:
                    attempt = 0
                    while True:
                        for item in list(pending):
                            if await relay.try_send(item.message_id, item.to, TITLE, item.body):
                                pending.remove(item)
                        if not pending:
                            break
                        await relay.pause(attempt)
                        attempt += 1
            except w.AuthorityRefusal as exc:
                if exc.code != _TIMEOUT:
                    raise
        return DistributeResult(len(messages) - len(pending), tuple(sorted({item.to for item in pending})), policy_sent)


def consume_authority_object(inbox, join: Join, session: str, project: str, message: Message) -> StatusImportDisposition:
    """Install a distributed device certificate or adopt a newer policy from an allowed sender."""
    from ..mesh_status.transport import StatusImportDisposition, gated_body

    result = StatusImportDisposition
    if (message.kind, message.title) != ("info", TITLE):
        return result.NOT_STATUS
    try:
        body = gated_body(inbox, join, session, project, message, MAX_BODY)
        if body is None:
            return result.TERMINAL_REJECT
        kind, rooted = decode_object(body)
        policy = AuthorityPolicy(inbox.registry.root.parent)
        if kind == "certificate":
            # Only what `invite` issues travels this path.
            w.require(rooted["tbs"]["kind"] == "device", "certificate_kind_refused")
            policy.install_certificate(rooted)
        else:
            policy.adopt_policy(rooted)
    except w.AuthorityRefusal as exc:
        if exc.code in _LOCAL_REFUSALS:
            return result.TRANSIENT_RETRY
        logging.getLogger(__name__).info("mesh_authority_object_refused: %s", exc.code)
        return result.TERMINAL_REJECT
    except Exception:  # noqa: BLE001 - uncertain local failures must never ack
        return result.TRANSIENT_RETRY
    return result.COMMIT
