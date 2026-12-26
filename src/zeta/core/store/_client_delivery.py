"""Durable lifecycle for idempotent client delivery and live steering."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeGuard

from ...protocol.types import (
    ImageContent,
    Message,
    MessageRole,
    TextContent,
    require_new_message_origin,
)
from ...storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    reject_unknown_keys,
)
from ..checkpoints import ConversationIntegrityError
from ..delivery_tool_policy import PolicyRevision
from ._async_writes import (
    _AppendClientDeliveryCommand,
    _DeliverClientSteeringCommand,
    _DropClientSteeringCommand,
)

if TYPE_CHECKING:
    from ..checkpoints import ConversationEntry
    from ._store import ConversationStore

CLIENT_DELIVERY_METADATA = "zeta_client_delivery_id"
CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA = "zeta_client_delivery_payload_digest"
MAX_RECENT_CLIENT_DELIVERIES = 1_000
DELIVERY_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")

DeliveryMethod = Literal["send", "steer"]
DeliveryStatus = Literal["queued", "delivered", "dropped"]
DeliveryDropReason = Literal[
    "restart", "abort", "clear", "disconnect", "turn_end", "failed"
]

_OUTCOME_BYTES: dict[DeliveryStatus, bytes] = {
    "queued": b"q",
    "delivered": b"d",
    "dropped": b"x",
}
_BYTE_OUTCOMES = {value: key for key, value in _OUTCOME_BYTES.items()}


@dataclass(frozen=True, slots=True)
class ClientDelivery:
    delivery_id: str
    method: DeliveryMethod
    status: DeliveryStatus
    outcome: dict[str, object]
    payload_digest: str | None = None
    reason: DeliveryDropReason | None = None
    policy_request_digest: str | None = None
    delivery_tool_policy: PolicyRevision | None = None


@dataclass(frozen=True, slots=True)
class _QueuedSteering:
    message: Message
    delivery_id: str | None


@dataclass(frozen=True, slots=True, eq=False)
class ClientSteeringClaim:
    """The exact queued prefix reserved for one provider request."""

    _queued: tuple[_QueuedSteering, ...]

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(
            without_client_delivery_marker(item.message) for item in self._queued
        )


def valid_client_delivery_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and DELIVERY_ID_PATTERN.fullmatch(value) is not None


def validate_client_delivery_data(data: Mapping[str, object], session_id: str) -> None:
    """Validate one acceptance or terminal transition record."""

    delivery_id = data.get("delivery_id")
    method = data.get("method")
    status = data.get("status")
    if not valid_client_delivery_id(delivery_id) or method not in {"send", "steer"}:
        raise ValueError("invalid client delivery")

    if "outcome" in data:
        outcome = data.get("outcome")
        expected: dict[str, object] = {"accepted": True}
        policy = _validate_policy_acceptance(data, session_id)
        if policy is not None:
            expected["delivery_tool_policy"] = policy.overlay.stored_outcome_summary()
        if method == "send":
            expected["session_id"] = session_id
            reject_unknown_keys(data, "client_delivery_send_acceptance")
            if isinstance(outcome, Mapping):
                reject_unknown_keys(outcome, "client_delivery_accepted_outcome")
            valid_acceptance = (
                status == "delivered"
                and outcome == expected
            )
        else:
            if "accepted_message" in data:
                reject_unknown_keys(
                    data, "client_delivery_queued_steer_acceptance_message"
                )
            else:
                reject_unknown_keys(data, "client_delivery_steer_acceptance")
            if isinstance(outcome, Mapping):
                reject_unknown_keys(outcome, "client_delivery_steer_accepted_outcome")
            valid_acceptance = status == "queued" and outcome == expected
        if "accepted_message" in data:
            accepted_message = data["accepted_message"]
            if method != "steer" or status != "queued" or not isinstance(accepted_message, dict):
                raise ValueError("invalid accepted steering message")
            message = require_new_message_origin(Message.from_dict(accepted_message))
            if message.role is not MessageRole.USER:
                raise ValueError("invalid accepted steering message")
        if not valid_acceptance:
            raise ValueError("invalid client delivery")
        return

    reason = data.get("reason")
    if status == "delivered":
        reject_unknown_keys(data, "client_delivery_delivered_transition")
        valid_transition = method == "steer" and reason is None
    else:
        reject_unknown_keys(data, "client_delivery_dropped_transition")
        valid_transition = (
            method == "steer"
            and status == "dropped"
            and reason
            in {"restart", "abort", "clear", "disconnect", "turn_end", "failed"}
        )
    if not valid_transition:
        raise ValueError("invalid client delivery")


def _validate_policy_acceptance(
    data: Mapping[str, object], session_id: str,
) -> PolicyRevision | None:
    digest = data.get("policy_request_digest")
    if "policy_request_digest" in data and (
        type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise ValueError("invalid delivery request digest")
    if "delivery_tool_policy" not in data:
        return None
    policy = PolicyRevision.from_stored(data["delivery_tool_policy"])
    method = data["method"]
    if (
        digest is None
        or policy.root_session_id != session_id
        or (method == "send" and (policy.revision != 1 or digest != policy.policy_request_digest))
        or (method == "steer" and "accepted_message" not in data)
    ):
        raise ValueError("invalid delivery policy acceptance")
    outcome = data.get("outcome")
    summary = outcome.get("delivery_tool_policy") if isinstance(outcome, Mapping) else None
    if type(summary) is not dict or summary.get("active") is not True:
        raise ValueError("invalid delivery policy summary")
    return policy


def _add_policy_acceptance(
    data: dict[str, object], *, digest: str | None, policy: PolicyRevision | None,
    session_id: str, home_epoch: int, message: Message | None,
) -> None:
    if digest is None and policy is None:
        return
    if not feature_enabled(home_epoch, StorageFeature.DELIVERY_TOOL_POLICY_ACCEPTANCE):
        raise StorageFormatError("delivery tool policy requires an advanced storage epoch")
    data["policy_request_digest"] = digest
    if policy is not None:
        data["delivery_tool_policy"] = policy.to_stored()
        if data["method"] == "send" and (message is None or message.role is not MessageRole.USER):
            raise ValueError("policy send requires its accepted user message")
    _validate_policy_acceptance(data, session_id)


def _accepted_delivery(
    data: dict, status: DeliveryStatus, *, payload_digest: str | None = None,
) -> ClientDelivery:
    return ClientDelivery(
        data["delivery_id"], data["method"], status, dict(data["outcome"]),
        payload_digest=payload_digest,
        policy_request_digest=data.get("policy_request_digest"),
        delivery_tool_policy=(
            PolicyRevision.from_stored(data["delivery_tool_policy"])
            if "delivery_tool_policy" in data else None
        ),
    )


def _accepted_outcome_pointer(
    entry: ConversationEntry, user_message_ids: Mapping[int, str],
) -> bytes:
    data = entry.data
    if (
        data["method"] == "send" and "delivery_tool_policy" in data
        and user_message_ids.get(entry.seq + 1) != data["delivery_id"]
    ):
        raise ConversationIntegrityError("missing policy delivery user message")
    status = _OUTCOME_BYTES[data["status"]]
    return status + entry.seq.to_bytes(8) if "policy_request_digest" in data else status


class ClientDeliveryMixin:
    """Own acceptance, queue state, transitions, and bounded O(1) lookup."""

    def _initialize_client_delivery_lifecycle(self: ConversationStore) -> None:
        self._rebuild_client_deliveries(())
        self._client_steering: list[_QueuedSteering] = []
        self._client_steering_claim: ClientSteeringClaim | None = None

    def _rebuild_client_deliveries(
        self: ConversationStore, entries: Iterable[ConversationEntry]
    ) -> None:
        self._client_deliveries: OrderedDict[str, ClientDelivery] = OrderedDict()
        self._client_delivery_outcomes: dict[bytes, bytes] = {}
        self._record_client_delivery_entries(entries)

    def _record_client_delivery_entries(
        self: ConversationStore, entries: Iterable[ConversationEntry]
    ) -> None:
        payload_digests: dict[str, str] = {}
        user_message_ids: dict[int, str] = {}
        delivery_entries: list[ConversationEntry] = []
        for entry in entries:
            if entry.type == "message":
                message = Message.from_dict(entry.data["message"])
                marker = message.metadata.get(CLIENT_DELIVERY_METADATA)
                if valid_client_delivery_id(marker) and message.role is MessageRole.USER:
                    user_message_ids[entry.seq] = marker
                digest = _message_image_payload_digest(message)
                if valid_client_delivery_id(marker) and digest is not None:
                    payload_digests[marker] = digest
            elif entry.type == "client_delivery":
                delivery_entries.append(entry)
        for entry in delivery_entries:
            data = entry.data
            delivery_id = data["delivery_id"]
            if "outcome" in data:
                self._client_delivery_outcomes[_delivery_digest(delivery_id)] = (
                    _accepted_outcome_pointer(entry, user_message_ids)
                )
                self._client_deliveries[delivery_id] = _accepted_delivery(
                    data, data["status"], payload_digest=payload_digests.get(delivery_id),
                )
                self._client_deliveries.move_to_end(delivery_id)
                while len(self._client_deliveries) > MAX_RECENT_CLIENT_DELIVERIES:
                    self._client_deliveries.popitem(last=False)
                continue
            digest = _delivery_digest(delivery_id)
            if digest not in self._client_delivery_outcomes:
                continue
            self._client_delivery_outcomes[digest] = (
                _OUTCOME_BYTES[data["status"]] + self._client_delivery_outcomes[digest][1:]
            )
            accepted = self._client_deliveries.get(delivery_id)
            if accepted is not None:
                self._client_deliveries[delivery_id] = replace(
                    accepted, status=data["status"], reason=data.get("reason")
                )

    def recover_client_deliveries(self: ConversationStore) -> int:
        """Mark accepted steering with no live owner as dropped after restart."""

        ids = [
            entry.data["delivery_id"]
            for entry in self._resident_rows.stream_rows(
                ref for ref in self._resident_rows.rows if ref.type == "client_delivery"
            )
            if "outcome" in entry.data
            and entry.data["method"] == "steer"
            and self.client_delivery_outcome(entry.data["delivery_id"]) == "queued"
        ]
        if not ids:
            return 0
        with self._append_lock():
            ids = [
                delivery_id
                for delivery_id in ids
                if self.client_delivery_outcome(delivery_id) == "queued"
            ]
            if ids:
                self._append_many_unlocked(
                    [
                        _transition_row(delivery_id, "dropped", "restart")
                        for delivery_id in ids
                    ]
                )
        return len(ids)

    def client_delivery(
        self: ConversationStore, delivery_id: str
    ) -> ClientDelivery | None:
        """Return one detail-retained delivery without reading the conversation log."""

        return self._client_deliveries.get(delivery_id)

    async def replay_client_delivery(self: ConversationStore, delivery_id: str) -> ClientDelivery | None:
        """Resolve policy-aware acceptance after detail eviction from its durable row."""
        if (recent := self.client_delivery(delivery_id)) is not None:
            return recent
        pointer = self._client_delivery_outcomes.get(_delivery_digest(delivery_id), b"")
        if len(pointer) == 1 or not pointer:
            return None
        seq = int.from_bytes(pointer[1:])
        ref = self._resident_rows.rows[seq - 1]
        (entry,) = await asyncio.to_thread(lambda: tuple(self.stream_rows((ref,))))
        data = entry.data
        if entry.type != "client_delivery" or data.get("delivery_id") != delivery_id or "outcome" not in data:
            raise ConversationIntegrityError("missing policy delivery acceptance")
        return _accepted_delivery(data, _BYTE_OUTCOMES[pointer[:1]])

    def client_delivery_acceptance_seq(self: ConversationStore, delivery_id: str) -> int | None:
        """Locate the durable acceptance for a policy change replay frame."""
        pointer = self._client_delivery_outcomes.get(_delivery_digest(delivery_id), b"")
        return int.from_bytes(pointer[1:]) if len(pointer) > 1 else None

    def client_delivery_outcome(
        self: ConversationStore, delivery_id: str
    ) -> DeliveryStatus | None:
        """Return the compact lifetime outcome without retaining the delivery ID."""

        value = self._client_delivery_outcomes.get(_delivery_digest(delivery_id))
        return _BYTE_OUTCOMES.get(value[:1]) if value is not None else None

    def append_client_delivery(
        self: ConversationStore,
        delivery_id: str,
        method: DeliveryMethod,
        status: DeliveryStatus,
        outcome: dict[str, object],
        *,
        message: Message | None = None,
        accepted_message: Message | None = None,
        policy_request_digest: str | None = None,
        delivery_tool_policy: PolicyRevision | None = None,
    ) -> ClientDelivery:
        """Atomically append one acceptance and its optional user message."""

        if message is not None and accepted_message is not None:
            raise ValueError("message and accepted_message are mutually exclusive")
        if accepted_message is not None and (
            method != "steer"
            or status != "queued"
            or accepted_message.role is not MessageRole.USER
        ):
            raise ValueError("invalid accepted steering message")
        if accepted_message is not None:
            require_new_message_origin(accepted_message)
        data: dict[str, object] = {
            "delivery_id": delivery_id, "method": method, "status": status, "outcome": dict(outcome),
        }
        if accepted_message is not None:
            data["accepted_message"] = accepted_message.to_dict()
        _add_policy_acceptance(
            data, digest=policy_request_digest, policy=delivery_tool_policy, message=message,
            session_id=self.session_id, home_epoch=self._storage_lease.observed_epoch,
        )
        with self._append_lock():
            if self.client_delivery_outcome(delivery_id) is not None:
                raise ValueError(f"client delivery already exists: {delivery_id}")
            rows = [("client_delivery", data)]
            if message is not None:
                rows.append(
                    (
                        "message",
                        {
                            "message": tag_client_delivery(
                                message, delivery_id
                            ).to_dict()
                        },
                    )
                )
            self._append_many_unlocked(rows)
        delivery = self.client_delivery(delivery_id)
        assert delivery is not None
        return delivery

    async def append_client_delivery_async(
        self: ConversationStore,
        delivery_id: str,
        method: DeliveryMethod,
        status: DeliveryStatus,
        outcome: dict[str, object],
        *,
        message: Message | None = None,
        accepted_message: Message | None = None,
        policy_request_digest: str | None = None,
        delivery_tool_policy: PolicyRevision | None = None,
        on_persisted: Callable[[], None] | None = None,
    ) -> ClientDelivery:
        """Append off-loop, then run the effect callback after publication."""

        return await self._commit_storage_command(
            _AppendClientDeliveryCommand(
                delivery_id=delivery_id,
                method=method,
                status=status,
                outcome=outcome,
                message=message,
                accepted_message=accepted_message,
                policy_request_digest=policy_request_digest,
                delivery_tool_policy=delivery_tool_policy,
                callback=on_persisted,
            )
        )

    def queue_client_steering(
        self: ConversationStore, message: Message, delivery_id: str | None = None
    ) -> None:
        if message.role is not MessageRole.USER:
            raise ValueError("steering message must have the user role")
        marker = message.metadata.get(CLIENT_DELIVERY_METADATA)
        if delivery_id is None and valid_client_delivery_id(marker):
            delivery_id = marker
        self._client_steering.append(
            _QueuedSteering(require_new_message_origin(message), delivery_id)
        )

    @property
    def has_pending_client_steering(self: ConversationStore) -> bool:
        return bool(self._client_steering)

    def pending_client_steering(self: ConversationStore) -> tuple[Message, ...]:
        """Inspect pending input without reserving it for dispatch."""

        return tuple(without_client_delivery_marker(item.message) for item in self._client_steering)

    def pending_client_steering_ids(self: ConversationStore) -> frozenset[str]:
        return frozenset(
            item.delivery_id
            for item in self._client_steering
            if item.delivery_id is not None
        )

    @property
    def client_steering_claim(self: ConversationStore) -> ClientSteeringClaim | None:
        return self._client_steering_claim

    def claim_client_steering(self: ConversationStore) -> ClientSteeringClaim | None:
        if self._client_steering_claim is not None:
            raise RuntimeError("client steering is already claimed")
        if self._client_steering:
            self._client_steering_claim = ClientSteeringClaim(tuple(self._client_steering))
        return self._client_steering_claim

    def _require_client_steering_claim(self: ConversationStore, claim: ClientSteeringClaim) -> None:
        if self._client_steering_claim is not claim:
            raise RuntimeError("client steering claim is not active")

    def release_client_steering_claim(self: ConversationStore, claim: ClientSteeringClaim) -> None:
        self._require_client_steering_claim(claim)
        self._client_steering_claim = None

    def _consume_client_steering(
        self: ConversationStore, queued: tuple[_QueuedSteering, ...]
    ) -> None:
        # A synchronous terminal drop may have already removed this prefix.
        count = 0
        for expected, current in zip(queued, self._client_steering):
            if current is not expected:
                break
            count += 1
        if count:
            del self._client_steering[:count]
            self._client_steering_claim = None

    async def deliver_client_steering(
        self: ConversationStore, claim: ClientSteeringClaim
    ) -> None:
        """Consume the exact claim on durable provider-start publication."""

        require_active = partial(self._require_client_steering_claim, claim)
        async with self._async_write_lock:
            require_active()
            await self._commit_storage_command_unlocked(_DeliverClientSteeringCommand(
                claim=claim,
                require_active=require_active,
                consume=partial(self._consume_client_steering, claim._queued),
            ))

    def _deliver_client_steering(
        self: ConversationStore, claim: ClientSteeringClaim, require_active: Callable[[], None]
    ) -> None:
        with self._append_lock():
            # Order against synchronous terminal drops, including untagged steering.
            require_active()
            rows: list[tuple[str, dict[str, object]]] = []
            for queued in claim._queued:
                delivery_id = queued.delivery_id
                if (
                    delivery_id is not None
                    and self.client_delivery_outcome(delivery_id) != "queued"
                ):
                    raise ValueError(f"client delivery is not queued: {delivery_id}")
                rows.append(
                    (
                        "message",
                        {
                            "message": (
                                tag_client_delivery(queued.message, delivery_id)
                                if delivery_id is not None
                                else queued.message
                            ).to_dict()
                        },
                    )
                )
                if delivery_id is not None:
                    rows.append(_transition_row(delivery_id, "delivered"))
            if rows:
                self._append_many_unlocked(rows)

    def drop_client_steering(
        self: ConversationStore, reason: DeliveryDropReason
    ) -> int:
        """Clear the unclaimed suffix, or drop all input at terminal cleanup."""

        claim = self._client_steering_claim
        start = len(claim._queued) if reason == "clear" and claim is not None else 0
        queued = tuple(self._client_steering[start:])
        if not queued:
            return 0
        durable = any(item.delivery_id is not None for item in queued)
        with self._append_lock() if durable else nullcontext():
            if durable:
                self._drop_client_steering_unlocked(queued, reason)
            if reason != "clear":
                self._client_steering_claim = None
            del self._client_steering[start:]
        return len(queued)

    def _drop_client_steering_unlocked(
        self: ConversationStore,
        queued: tuple[_QueuedSteering, ...],
        reason: DeliveryDropReason,
    ) -> list[ConversationEntry]:
        rows = [
            _transition_row(item.delivery_id, "dropped", reason)
            for item in queued
            if item.delivery_id is not None and self.client_delivery_outcome(item.delivery_id) == "queued"
        ]
        if not rows:
            return []
        return [
            self._snapshot_entry(entry)
            for entry in self._append_many_unlocked(rows)
        ]

    async def drop_client_steering_async(
        self: ConversationStore, reason: Literal["abort", "disconnect", "turn_end", "failed"]
    ) -> tuple[tuple[ConversationEntry, Message], ...]:
        """Commit terminal drops off-loop before releasing queue ownership."""

        async with self._async_write_lock:
            queued = tuple(self._client_steering)
            if not queued:
                return ()
            entries = await self._commit_storage_command_unlocked(_DropClientSteeringCommand(
                queued=queued, reason=reason,
                consume=partial(self._consume_client_steering, queued),
            ))
        messages = {
            item.delivery_id: without_client_delivery_marker(item.message)
            for item in queued
            if item.delivery_id is not None
        }
        return tuple((entry, messages[entry.data["delivery_id"]]) for entry in entries)


def image_payload_digest(text: str, images: list[tuple[str, str, bytes]]) -> str:
    """Fingerprint the semantic payload of one ``send_images`` request."""

    digest = hashlib.sha256()
    values = [text.encode()]
    for name, media_type, data in images:
        values.extend((name.encode(), media_type.encode(), data))
    for value in values:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def _message_image_payload_digest(message: Message) -> str | None:
    stored_digest = message.metadata.get(CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA)
    if isinstance(stored_digest, str):
        return stored_digest
    if (
        message.role is not MessageRole.USER
        or not message.content
        or not isinstance(message.content[0], TextContent)
    ):
        return None
    images: list[tuple[str, str, bytes]] = []
    for block in message.content[1:]:
        if not isinstance(block, ImageContent) or block.path is None:
            return None
        try:
            data = base64.b64decode(block.data, validate=True)
        except (ValueError, binascii.Error):
            return None
        images.append((Path(block.path).name, block.mime_type, data))
    if not images:
        return None
    return image_payload_digest(message.content[0].text, images)


def _delivery_digest(delivery_id: str) -> bytes:
    return hashlib.sha256(delivery_id.encode("ascii")).digest()[:16]


def _transition_row(
    delivery_id: str,
    status: Literal["delivered", "dropped"],
    reason: DeliveryDropReason | None = None,
) -> tuple[str, dict[str, object]]:
    data: dict[str, object] = {
        "delivery_id": delivery_id,
        "method": "steer",
        "status": status,
    }
    if reason is not None:
        data["reason"] = reason
    return "client_delivery", data


def tag_client_delivery(
    message: Message, delivery_id: str, payload_digest: str | None = None
) -> Message:
    """Attach private durable-delivery markers without changing message content."""

    metadata = {**message.metadata, CLIENT_DELIVERY_METADATA: delivery_id}
    if payload_digest is not None:
        metadata[CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA] = payload_digest
    return Message(
        message.role,
        message.content,
        tool_result=message.tool_result,
        metadata=metadata,
    )


def without_client_delivery_marker(message: Message) -> Message:
    """Remove protocol bookkeeping before exposing a message outside the store."""

    if CLIENT_DELIVERY_METADATA not in message.metadata:
        return message
    metadata = dict(message.metadata)
    del metadata[CLIENT_DELIVERY_METADATA]
    metadata.pop(CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA, None)
    return Message(
        message.role,
        message.content,
        tool_result=message.tool_result,
        metadata=metadata,
    )
