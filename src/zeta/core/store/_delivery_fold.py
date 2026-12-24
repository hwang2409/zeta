"""One incrementally folded projection of the notification/prompt/receipt family.

The fold answers every hot delivery read (active notifications, presentations,
pending prompts, receipts, tool results, the terminal transition) in O(1) off
one resident object, instead of the O(n) branch scans used before. It is branch-scoped: a branch switch or rewind rebuilds it from the
selected branch, exactly where the store rebuilt the old per-field indexes.

Immutable after install
-----------------------
An installed fold is never mutated in place. Every change builds a new fold with
``staged()`` (copied containers), applies the new entries to that working copy,
and swaps it in by one reference. ``__copy__``/``__deepcopy__`` return ``self``,
so there is no per-command deep copy of the whole fold. Equality is by value
behind an identity fast path, so the cross-instance worker patch protocol detects
an owner that swapped its fold to an equal-valued object as unchanged and still
installs the writer's fold on the ``replace_entries`` refresh route.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ...protocol.types import Message, MessageRole, ToolResult, ToolUseContent
from ..checkpoints import ConversationEntry, ConversationIntegrityError
from ..delivery_tool_policy import PolicyError, PolicyRevision
from ._validation import AGENT_COMPLETION_NOTIFICATION_KIND

if TYPE_CHECKING:
    from ._incremental_validation import _ApprovalValidationOverlay


_REPORT_STATUSES = frozenset({"done", "blocked", "failed"})


def staged_notification_ids(metadata: Mapping[str, object]) -> tuple[str, ...]:
    """Read ordered ids from the existing step-delivery receipt metadata."""
    identity = metadata.get("zeta.step_delivery")
    ids = identity.get("notification_ids") if isinstance(identity, Mapping) else None
    if not isinstance(ids, list) or any(type(item) is not str for item in ids):
        return ()
    return tuple(dict.fromkeys(ids))


@dataclass(frozen=True, slots=True)
class StagedNotificationBatch:
    message: Message
    notification_ids: tuple[str, ...]
    source: tuple[str, int]


@dataclass(frozen=True, slots=True)
class StagedNotificationBatches:
    """Active receipt remainders, in newest-first publication order."""

    newest_first: tuple[StagedNotificationBatch, ...] = ()

    def staged(self, message: Message, active_ids: AbstractSet[str], source: tuple[str, int]) -> StagedNotificationBatches:
        ids = tuple(
            item for item in staged_notification_ids(message.metadata) if item in active_ids
        )
        if not ids:
            return self
        represented = frozenset(ids)
        older = tuple(
            batch for batch in self.newest_first
            if not represented.issuperset(batch.notification_ids)
        )
        return StagedNotificationBatches((StagedNotificationBatch(message, ids, source), *older))

    def acknowledged(self, notification_id: str) -> StagedNotificationBatches:
        if not any(notification_id in batch.notification_ids for batch in self.newest_first):
            return self
        remaining: dict[tuple[str, ...], StagedNotificationBatch] = {}
        for batch in self.newest_first:
            ids = tuple(item for item in batch.notification_ids if item != notification_id)
            if ids and ids not in remaining:
                remaining[ids] = (
                    batch if ids == batch.notification_ids
                    else StagedNotificationBatch(batch.message, ids, batch.source)
                )
        return StagedNotificationBatches(tuple(remaining.values()))


class DeliveryFold:
    """Resident notification/prompt/receipt relations for one active branch."""

    __slots__ = (
        "_delivery_policy",
        "_inbox_delivery",
        "_validated_message",
        "active_notifications",
        "active_ordinary_updates",
        "active_prompts",
        "agent_call_ids",
        "agent_receipts",
        "child_questions",
        "completed_inbox_message_ids",
        "completions_by_child",
        "last_digest_at",
        "last_digested_update_by_child",
        "last_message",
        "last_terminal_transition",
        "last_turn_end",
        "latest_update_by_child",
        "notification_ids",
        "open_tool_calls",
        "presented",
        "prompt_ids",
        "prompt_messages",
        "question_cards",
        "queue_closed",
        "recoveries_by_id",
        "report_status_by_child",
        "staged_notification_batches",
        "tool_result_receipts",
        "tool_result_seqs",
        "wake_binding",
        "wake_notifications",
        "wake_result",
        "wake_retry_allowed",
        "wake_terminal",
    )

    def __init__(self) -> None:
        self.tool_result_seqs: dict[str, int] = {}
        self.tool_result_receipts: dict[str, tuple[str, str]] = {}
        self.open_tool_calls: set[str] = set()
        self.agent_call_ids: set[str] = set()
        self.agent_receipts: list[tuple[str, str]] = []
        self.notification_ids: set[str] = set()
        self.active_notifications: dict[str, ConversationEntry] = {}
        self.recoveries_by_id: dict[str, ConversationEntry] = {}
        self.completions_by_child: dict[str, ConversationEntry] = {}
        self.report_status_by_child: dict[str, str] = {}
        self.active_ordinary_updates: dict[str, ConversationEntry] = {}
        self.last_digest_at: datetime | None = None
        self.last_digested_update_by_child: dict[str, str] = {}
        self.latest_update_by_child: dict[str, str] = {}
        self.presented: set[str] = set()
        self.prompt_ids: set[str] = set()
        self.child_questions: dict[str, ConversationEntry] = {}
        self.question_cards: dict[tuple[str, str], ConversationEntry] = {}
        self.active_prompts: dict[str, ConversationEntry] = {}
        self.prompt_messages: dict[str, Message] = {}
        self.queue_closed = False
        self.staged_notification_batches = StagedNotificationBatches()
        self.last_message: Message | None = None
        self.last_turn_end: ConversationEntry | None = None
        self.wake_notifications = {}
        self.wake_retry_allowed = set()
        self.wake_binding = self.wake_terminal = self.wake_result = None
        self.completed_inbox_message_ids: frozenset[str] = frozenset()
        self._inbox_delivery: ConversationEntry | None = None
        self.last_terminal_transition: ConversationEntry | None = None
        self._validated_message: Message | None = None
        self._delivery_policy: PolicyRevision | None = None

    # An installed fold is immutable, so a copy is the same object. This removes
    # the per-command deep copy of the whole fold.
    def __copy__(self) -> DeliveryFold:
        return self

    def __deepcopy__(self, memo: object) -> DeliveryFold:
        return self

    # The worker patch protocol compares a baseline value to the resident one to
    # decide whether to install the writer's value (``_async_writes`` install
    # check). That comparison must be by value, not identity: the owner can swap
    # its fold to a new object with unchanged values while a command is in
    # flight, and an identity test would then drop the writer's fold (with an
    # external notification in it) on the replace route. The identity fast path
    # keeps the common "same object" case free.
    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, DeliveryFold):
            return NotImplemented
        return all(getattr(self, name) == getattr(other, name) for name in self.__slots__)

    __hash__ = None

    def staged(self) -> DeliveryFold:
        """Return a mutable working fold with its own containers for one change."""
        new = DeliveryFold.__new__(DeliveryFold)
        new.tool_result_seqs = dict(self.tool_result_seqs)
        new.tool_result_receipts = dict(self.tool_result_receipts)
        new.open_tool_calls = set(self.open_tool_calls)
        new.agent_call_ids = set(self.agent_call_ids)
        new.agent_receipts = list(self.agent_receipts)
        new.notification_ids = set(self.notification_ids)
        new.active_notifications = dict(self.active_notifications)
        new.recoveries_by_id = dict(self.recoveries_by_id)
        new.completions_by_child = dict(self.completions_by_child)
        new.report_status_by_child = dict(self.report_status_by_child)
        new.active_ordinary_updates = dict(self.active_ordinary_updates)
        new.last_digest_at = self.last_digest_at
        new.last_digested_update_by_child = dict(self.last_digested_update_by_child)
        new.latest_update_by_child = dict(self.latest_update_by_child)
        new.presented = set(self.presented)
        new.prompt_ids = set(self.prompt_ids)
        new.child_questions = dict(self.child_questions)
        new.question_cards = dict(self.question_cards)
        new.active_prompts = dict(self.active_prompts)
        new.prompt_messages = dict(self.prompt_messages)
        new.queue_closed = self.queue_closed
        new.staged_notification_batches = self.staged_notification_batches
        new.last_message = self.last_message
        new.last_turn_end = self.last_turn_end
        new.wake_notifications = dict(self.wake_notifications)
        new.wake_retry_allowed = set(self.wake_retry_allowed)
        new.wake_binding, new.wake_terminal, new.wake_result = self.wake_binding, self.wake_terminal, self.wake_result
        new.completed_inbox_message_ids = self.completed_inbox_message_ids
        new._inbox_delivery = self._inbox_delivery
        new.last_terminal_transition = self.last_terminal_transition
        new._validated_message = None
        new._delivery_policy = self._delivery_policy
        return new

    def apply(
        self,
        entry: ConversationEntry,
        approvals: _ApprovalValidationOverlay | None = None,
    ) -> None:
        """Record one active-branch entry into this (working) fold.

        Raises the same ``ConversationIntegrityError`` texts the store raised
        before for an unlinked or duplicate notification, presentation, or
        pending-prompt acknowledgement.
        """
        if approvals is not None:
            approvals.record(entry)
        entry_type = entry.type
        if entry_type == "client_delivery" and "outcome" in entry.data:
            self._apply_client_delivery_policy(entry.data)
        elif entry_type == "wake_occurrence":
            self.apply_wake_occurrence(entry)
        elif entry_type == "turn_end":
            self._apply_turn_end(entry)
        elif entry_type == "warning" and entry.data.get("kind") == "turn_inbox_delivery":
            self._inbox_delivery = entry
        elif entry_type == "message":
            self._apply_message(entry)
        elif entry_type in {"approval_request", "approval_resolution"}:
            pass
        elif entry_type == "notification":
            self._apply_notification(entry)
        elif entry_type == "notification_ack":
            notification_id = entry.data.get("notification_id")
            if notification_id not in self.notification_ids:
                raise ConversationIntegrityError(
                    f"notification acknowledgement is not linked: {notification_id}"
                )
            if notification_id not in self.active_notifications:
                raise ConversationIntegrityError(
                    f"duplicate notification acknowledgement: {notification_id}"
                )
            if (owner := self.wake_notifications.get(notification_id)) is not None:
                if owner["retry_state"] != "runnable":
                    raise ConversationIntegrityError("invalid wake notification acknowledgment")
                self.wake_notifications[notification_id] = owner | {"retry_state": "completed"}
            del self.active_notifications[notification_id]
            self.staged_notification_batches = self.staged_notification_batches.acknowledged(
                notification_id
            )
            if (ordinary := self.active_ordinary_updates.pop(notification_id, None)) is not None:
                self.last_digested_update_by_child[ordinary.data["child_instance_id"]] = ordinary.data["text"]
        elif entry_type == "notification_tui_presented":
            notification_id = entry.data.get("notification_id")
            if notification_id not in self.notification_ids:
                raise ConversationIntegrityError(
                    f"notification TUI presentation is not linked: {notification_id}"
                )
            if notification_id in self.presented:
                raise ConversationIntegrityError(
                    f"duplicate notification TUI presentation: {notification_id}"
                )
            self.presented.add(notification_id)
        elif entry_type == "child_question_state":
            self.child_questions[entry.data["question_id"]] = entry
        elif entry_type == "pending_prompt":
            self.prompt_ids.add(entry.id)
            self.active_prompts[entry.id] = entry
        elif entry_type == "pending_queue_closed":
            self.queue_closed = True
        elif entry_type == "pending_prompt_ack":
            prompt_id = entry.data.get("prompt_id")
            if prompt_id not in self.prompt_ids:
                raise ConversationIntegrityError(
                    f"pending prompt acknowledgement is not linked: {prompt_id}"
                )
            if prompt_id not in self.active_prompts:
                raise ConversationIntegrityError(
                    f"duplicate pending prompt acknowledgement: {prompt_id}"
                )
            del self.active_prompts[prompt_id]
            self.prompt_messages.pop(prompt_id, None)
        elif entry_type == "terminal_transition":
            self.last_terminal_transition = entry

    def _apply_client_delivery_policy(self, data: Mapping[str, object]) -> None:
        previous = self._delivery_policy
        if "delivery_tool_policy" not in data:
            if data["method"] == "send":
                self._delivery_policy = None
            return
        try:
            policy = PolicyRevision.from_stored(data["delivery_tool_policy"])
            if data["method"] == "send":
                policy.require_successor_of(None)
            elif previous is None:
                raise PolicyError
            elif data["policy_request_digest"] == policy.policy_request_digest:
                policy.require_successor_of(previous)
            elif policy != previous:
                raise PolicyError
        except PolicyError as exc:
            raise ConversationIntegrityError("invalid delivery policy chain") from exc
        self._delivery_policy = policy

    def apply_validated(
        self,
        entry: ConversationEntry,
        approvals: _ApprovalValidationOverlay | None,
        message: Message,
    ) -> None:
        self._validated_message = message
        try:
            self.apply(entry, approvals)
        finally:
            self._validated_message = None

    def apply_wake_occurrence(self, entry):
        row = entry.data
        if row["op"] == "begin":
            if self.wake_binding is not None and self.wake_binding["turn_id"] == row["turn_id"] and self.wake_binding != row:
                raise ConversationIntegrityError("occurrence_conflict")
            self.wake_binding = row
        elif row["op"] == "terminal":
            if self.wake_terminal is not None and self.wake_terminal["turn_id"] == row["turn_id"]:
                if self.wake_terminal["state"] != row["state"]:
                    raise ConversationIntegrityError("occurrence_conflict")
                return
            binding = self.wake_binding
            if binding is None or binding["turn_id"] != row["turn_id"]:
                raise ConversationIntegrityError("missing wake occurrence binding")
            self.wake_terminal = row | {key: binding[key] for key in ("request_source", "notify_on_complete")}
            end = self.last_turn_end
            if end is not None and end.data["turn_id"] == row["turn_id"]:
                from ...mesh_status.occurrence import STATES

                if end.id != entry.parent_id or STATES[end.data["reason"]] != row["state"]:
                    raise ConversationIntegrityError("occurrence_conflict")
                self._join_wake_terminal()
        elif row["kind"] == "notification":
            owner = self.wake_notifications.get(row["id"])
            if (owner is None or owner["origin_turn_id"] != row["turn_id"]
                    or owner["retry_state"] != row["outcome"]):
                raise ConversationIntegrityError("occurrence_conflict")
            key = row["id"]
            if row["outcome"] == "failed":
                self.active_notifications.pop(key, None)
                self.active_ordinary_updates.pop(key, None)
                self.staged_notification_batches = self.staged_notification_batches.acknowledged(key)
            del self.wake_notifications[key]
            if not any(o["origin_turn_id"] == row["turn_id"] for o in self.wake_notifications.values()):
                self.wake_retry_allowed.discard(row["turn_id"])

    def wake_retry_batch(self):
        from ...mesh_status.occurrence import RetryBatch

        for state in ("runnable", "waiting"):
            for batch in self.staged_notification_batches.newest_first:
                origin = None
                ids = []
                for key in batch.notification_ids:
                    owner = self.wake_notifications.get(key)
                    if owner is None or owner["retry_state"] != state:
                        continue
                    candidate = owner["origin_turn_id"]
                    if state == "waiting" and candidate not in self.wake_retry_allowed:
                        continue
                    origin = origin or candidate
                    if origin == candidate:
                        ids.append(key)
                if ids:
                    return RetryBatch(origin, tuple(ids), state)
        return None

    def has_split_wake_terminal(self) -> bool:
        end = self.last_turn_end
        return self.wake_terminal is not self.wake_result or (
            end is not None and self.wake_binding is not None
            and end.data["turn_id"] == self.wake_binding["turn_id"]
            and self.wake_result is None
        )

    def _apply_turn_end(self, entry: ConversationEntry) -> None:
        self.last_turn_end = entry
        terminal = self.wake_terminal
        if terminal is not None and terminal["turn_id"] == entry.data["turn_id"]:
            from ...mesh_status.occurrence import STATES

            if terminal["state"] != STATES[entry.data["reason"]]:
                raise ConversationIntegrityError("occurrence_conflict")
            self._join_wake_terminal()
        else:
            self.wake_result = None
        delivery, self._inbox_delivery = self._inbox_delivery, None
        # A torn append can retain the delivery row, but not commit it.
        if (
            delivery is not None and entry.parent_id == delivery.id
            and entry.data["reason"] == "completed"
            and entry.data["turn_id"] == delivery.data.get("turn_id")
            and isinstance(ids := delivery.data.get("message_ids"), list)
        ):
            self.completed_inbox_message_ids |= frozenset(
                message_id for message_id in ids if isinstance(message_id, str)
            )

    def _join_wake_terminal(self) -> None:
        terminal = self.wake_terminal
        assert terminal is not None
        self.wake_result = terminal
        origin = terminal["turn_id"]
        if terminal["state"] == "failed" and any(
            owner["origin_turn_id"] == origin for owner in self.wake_notifications.values()
        ):
            self.wake_retry_allowed.add(origin)

    def _apply_message(self, entry: ConversationEntry) -> None:
        message = self._validated_message or Message.from_dict(entry.data["message"])
        identity = message.metadata.get("zeta.step_delivery")
        if type(identity) is dict and "wake_retry" in identity:
            from ...mesh_status.occurrence import (
                notification_transition,
                retry_state_only,
                validate_notifications,
                validate_retry_state_metadata,
            )

            records = identity["wake_retry"]
            state_only = retry_state_only(message.metadata)
            if state_only:
                from ...storage_format import StorageFormatError

                try:
                    validate_retry_state_metadata(message.metadata)
                except StorageFormatError as exc:
                    raise ConversationIntegrityError("invalid wake retry record") from exc
                if message.role != MessageRole.SYSTEM or message.content or message.tool_result is not None:
                    raise ConversationIntegrityError("invalid wake retry record")
            else:
                validate_notifications(records)
            ids = set(staged_notification_ids(message.metadata))
            for record in records:
                key = record["notification_id"]
                if state_only:
                    prior = self.wake_notifications.get(key)
                    if prior is None:
                        if (record["retry_state"] != "reserved" or self.wake_binding is None
                                or self.wake_binding["turn_id"] != record["origin_turn_id"]
                                or not any(key in batch.notification_ids
                                           for batch in self.staged_notification_batches.newest_first)):
                            raise ConversationIntegrityError("invalid wake notification membership")
                    else:
                        notification_transition(prior, record)
                elif (key not in ids or key not in self.active_notifications or record["retry_state"] != "reserved"
                      or self.wake_binding is None or record["origin_turn_id"] != self.wake_binding["turn_id"]):
                    raise ConversationIntegrityError("invalid wake notification membership")
                elif self.wake_notifications.get(key, record) != record:
                    raise ConversationIntegrityError("occurrence_conflict")
                if key not in self.wake_notifications and len(self.wake_notifications) == 32:
                    raise ConversationIntegrityError("occurrence_capacity")
                self.wake_notifications[key] = record
            if state_only:
                return
        self.last_message = message
        prompt_id = message.metadata.get("zeta.pending_prompt_id")
        if type(prompt_id) is str:
            self.prompt_messages[prompt_id] = message
        self.staged_notification_batches = self.staged_notification_batches.staged(
            message, self.active_notifications.keys(), (entry.id, entry.seq)
        )
        if staged_notification_ids(message.metadata):
            from ...agent._delivery_notifications import update_digest_prepared_at

            prepared_at = update_digest_prepared_at(message)
            if prepared_at is not None and (self.last_digest_at is None or prepared_at > self.last_digest_at):
                self.last_digest_at = prepared_at
        tool_result = message.tool_result
        if tool_result is not None:
            self.tool_result_seqs[tool_result.tool_call_id] = entry.seq
            receipt = self._agent_receipt(tool_result)
            if receipt is not None:
                self.tool_result_receipts[tool_result.tool_call_id] = receipt
        for block in message.content:
            if not isinstance(block, ToolUseContent):
                continue
            # Track every open tool call so has_outstanding_tool_calls() is an
            # O(1) fold read. Add the ids first, then discard the result id
            # below, matching the per-message order of the branch scan it
            # replaces.
            self.open_tool_calls.add(block.tool_call.id)
            if block.tool_call.name.casefold() == "agent":
                self.agent_call_ids.add(block.tool_call.id)
                prior_receipt = self.tool_result_receipts.get(block.tool_call.id)
                if prior_receipt is not None:
                    self.agent_receipts.append(prior_receipt)
        if tool_result is not None:
            self.open_tool_calls.discard(tool_result.tool_call_id)
            if tool_result.tool_call_id in self.agent_call_ids:
                self._record_agent_receipt(tool_result)

    def _apply_notification(self, entry: ConversationEntry) -> None:
        handle = entry.data.get("child_instance_id")
        child_path = entry.data.get("child_session_path")
        kind = entry.data.get("kind")
        if kind == "child_question":
            self.question_cards[handle, entry.data["question_id"]] = entry
        elif kind == "child_question_withdrawn":
            self.question_cards.pop((handle, entry.data["question_id"]), None)
        if kind in {"child_recovered", "child_suspended"}:
            self.recoveries_by_id.setdefault(entry.data["logical_id"], entry)
        elif type(handle) is str and handle and type(child_path) is str and child_path:
            self.agent_receipts.append((handle, child_path))
        self.notification_ids.add(entry.id)
        self.active_notifications[entry.id] = entry
        if (
            entry.data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
            == AGENT_COMPLETION_NOTIFICATION_KIND
            and type(child_id := entry.data.get("child_instance_id")) is str
        ):
            self.completions_by_child.setdefault(child_id, entry)
        # The last explicit finish report per child, for agent_status: a
        # resumed child that completed twice shows its latest report.
        if (
            type(handle) is str
            and (report_status := entry.data.get("report_status")) in _REPORT_STATUSES
        ):
            self.report_status_by_child[handle] = report_status
        if kind == "child_idle" and type(handle) is str:
            self.latest_update_by_child[handle] = entry.data["text"]
            if entry.data.get("display_only") is True:
                self.active_ordinary_updates[entry.id] = entry

    @staticmethod
    def _agent_receipt(result: ToolResult) -> tuple[str, str] | None:
        structured = result.structured_content
        if structured is None:
            return None
        handle = structured.get("child_instance_id")
        child_path = structured.get("child_session_path")
        if type(handle) is str and handle and type(child_path) is str and child_path:
            return handle, child_path
        return None

    def _record_agent_receipt(self, result: ToolResult) -> None:
        receipt = self._agent_receipt(result)
        if receipt is not None:
            self.agent_receipts.append(receipt)
