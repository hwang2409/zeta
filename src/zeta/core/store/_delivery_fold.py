"""One incrementally folded projection of the notification/prompt/receipt family.

The fold answers every hot delivery read (active notifications, presentations,
pending prompts, receipts, tool results, the terminal transition) in O(1) off
one resident object. On branch switch or rewind the fold replays the selected
branch plus the fleet admission and settlement rows from all branches in
physical order. Other input and staged model requests remain branch-local.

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

from ...protocol.types import Message, MessageOrigin, ToolResult, ToolUseContent
from ..checkpoints import ConversationEntry, ConversationIntegrityError
from ..child_notice import board_only
from ..child_questions import answer_question_id
from ..delivery_tool_policy import PolicyError, PolicyRevision
from ._validation import (
    AGENT_COMPLETION_NOTIFICATION_KIND,
    CHILD_IDLE_NOTIFICATION_KIND,
    FLEET_NOTIFICATION_KIND,
)

if TYPE_CHECKING:
    from ._incremental_validation import _ApprovalValidationOverlay


_REPORT_STATUSES = frozenset({"done", "blocked", "failed"})
# The chain fields only prove which rows a fold covers (``covers_branch``); every
# fold is self-consistent with them and readers check them against the resident
# rows. They stay out of equality so a fold-neutral row (a checkpoint) still
# compares equal in the worker patch install check.
_PROOF_SLOTS = frozenset({"chain_intact", "chain_tip"})


def is_waking_notification(data: Mapping[str, object]) -> bool:
    """The one rule for whether a notification is pending input that wakes its owner.

    Producers mark every non-waking row ``display_only`` (routine child notes,
    recovery notices, root display mirrors); everything else must be read.
    """
    return data.get("display_only") is not True


def is_ordinary_child_update(data: Mapping[str, object]) -> bool:
    """An idle notice that belongs in the ordinary-update digest, not the wake batch."""
    return data.get("kind") == CHILD_IDLE_NOTIFICATION_KIND and not is_waking_notification(data)


def staged_notification_ids(metadata: Mapping[str, object]) -> tuple[str, ...]:
    """Read ordered ids from the existing step-delivery receipt metadata."""
    identity = metadata.get("zeta.step_delivery")
    ids = identity.get("notification_ids") if isinstance(identity, Mapping) else None
    if not isinstance(ids, list) or any(type(item) is not str for item in ids):
        return ()
    return tuple(dict.fromkeys(ids))


@dataclass(frozen=True, slots=True)
class StagedWatchInput:
    message: Message
    route: tuple[str, str]
    source: tuple[str, int]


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


@dataclass(frozen=True, slots=True)
class FleetNotificationReceipt:
    row_id: str
    fingerprint: bytes


class DeliveryFold:
    """Resident delivery: branch-local prompts/notifications and root-owned fleet sends."""

    __slots__ = (
        "_delivery_policy",
        "_inbox_delivery",
        "_validated_message",
        "active_notifications",
        "active_ordinary_updates",
        "active_prompts",
        "agent_call_ids",
        "agent_receipts",
        "approval_decisions",
        "approval_request_seqs",
        "chain_intact",
        "chain_tip",
        "child_questions",
        "completed_inbox_message_ids",
        "completions_by_child",
        "fleet_notification_ids",
        "fleet_notifications",
        "last_digest_at",
        "last_digested_update_by_child",
        "last_message",
        "last_terminal_transition",
        "last_turn_end",
        "latest_update_by_child",
        "notification_ids",
        "off_branch_fleet_acks",
        "open_tool_calls",
        "presented",
        "prompt_ids",
        "prompt_messages",
        "question_cards",
        "queue_closed",
        "recoveries_by_id",
        "report_status_by_child",
        "staged_notification_batches",
        "staged_watch_inputs",
        "tool_result_receipts",
        "tool_result_seqs",
        "watch_results",
    )

    def __init__(self) -> None:
        # request id -> decision (None while pending), and the request row seq
        self.approval_decisions: dict[str, str | None] = {}
        self.approval_request_seqs: dict[str, int] = {}
        self.tool_result_seqs: dict[str, int] = {}
        self.tool_result_receipts: dict[str, tuple[str, str]] = {}
        # Insertion-ordered (first call row first), so the open calls answer
        # unresolved_tool_call_ids() in branch order without a branch decode.
        self.open_tool_calls: dict[str, None] = {}
        # The fold proves it covers exactly the active branch when every
        # applied entry's parent was the previously applied entry, starting at
        # a root, and the last one is the branch tip (see covers_branch).
        self.chain_tip: str | None = None
        self.chain_intact = True
        self.agent_call_ids: set[str] = set()
        self.agent_receipts: list[tuple[str, str]] = []
        self.notification_ids: set[str] = set()
        self.fleet_notifications: dict[str, FleetNotificationReceipt] = {}
        self.fleet_notification_ids: set[str] = set()
        self.off_branch_fleet_acks: set[str] = set()
        self.active_notifications: dict[str, ConversationEntry] = {}
        self.recoveries_by_id: dict[str, ConversationEntry] = {}
        self.staged_watch_inputs: dict[str, StagedWatchInput] = {}
        self.watch_results: dict[str, ConversationEntry] = {}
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
        return all(
            getattr(self, name) == getattr(other, name) for name in self.__slots__
            if name not in _PROOF_SLOTS
        )

    __hash__ = None

    def staged(self) -> DeliveryFold:
        """Return a mutable working fold with its own containers for one change."""
        new = DeliveryFold.__new__(DeliveryFold)
        new.approval_decisions = dict(self.approval_decisions)
        new.approval_request_seqs = dict(self.approval_request_seqs)
        new.tool_result_seqs = dict(self.tool_result_seqs)
        new.tool_result_receipts = dict(self.tool_result_receipts)
        new.open_tool_calls = dict(self.open_tool_calls)
        new.chain_tip = self.chain_tip
        new.chain_intact = self.chain_intact
        new.agent_call_ids = set(self.agent_call_ids)
        new.agent_receipts = list(self.agent_receipts)
        new.notification_ids = set(self.notification_ids)
        new.fleet_notifications = dict(self.fleet_notifications)
        new.fleet_notification_ids = set(self.fleet_notification_ids)
        new.off_branch_fleet_acks = set(self.off_branch_fleet_acks)
        new.active_notifications = dict(self.active_notifications)
        new.recoveries_by_id = dict(self.recoveries_by_id)
        new.staged_watch_inputs = dict(self.staged_watch_inputs)
        new.watch_results = dict(self.watch_results)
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
        new.completed_inbox_message_ids = self.completed_inbox_message_ids
        new._inbox_delivery = self._inbox_delivery
        new.last_terminal_transition = self.last_terminal_transition
        new._validated_message = None
        new._delivery_policy = self._delivery_policy
        return new

    def undelivered(self, notification_id: str) -> bool:
        """True when a staged copy on this lineage is not delivered input.

        A fleet send is root-owned: a sibling ACK retires it, but does not make
        this branch's abandoned stage into history.
        """
        return notification_id in self.active_notifications or notification_id in self.off_branch_fleet_acks

    def apply_off_branch(self, entry: ConversationEntry) -> None:
        """Only fleet delivery follows physical order instead of branch ancestry."""
        if entry.type == "notification":
            if entry.data.get("kind") == FLEET_NOTIFICATION_KIND:
                self.apply(entry)
        elif (
            entry.type in {"notification_ack", "notification_tui_presented"}
            and entry.data.get("notification_id") in self.fleet_notification_ids
        ):
            self.apply(entry)
            if entry.type == "notification_ack":
                self.off_branch_fleet_acks.add(entry.data["notification_id"])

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
        if entry.parent_id != self.chain_tip:
            self.chain_intact = False
        self.chain_tip = entry.id
        entry_type = entry.type
        if entry_type == "client_delivery" and "outcome" in entry.data:
            self._apply_client_delivery_policy(entry.data)
        elif entry_type == "turn_end":
            self._apply_turn_end(entry)
        elif entry_type == "warning" and entry.data.get("kind") == "turn_inbox_delivery":
            self._inbox_delivery = entry
        elif entry_type == "message":
            if "watch_input" in entry.data:
                watch = entry.data["watch_input"]
                if entry.id in self.watch_results:
                    raise ConversationIntegrityError("duplicate committed watch input")
                self._apply_notification(ConversationEntry(
                    entry.seq, entry.id, entry.parent_id, entry.lane, "notification",
                    {**watch, "scope": {"audience": "host_owner"}},
                ))
            self._apply_message(entry)
            for request in entry.data.get("approval_requests", ()):
                request_id = request.get("request_id") if type(request) is dict else None
                if type(request_id) is str and request_id:
                    self.approval_decisions.setdefault(request_id, None)
                    self.approval_request_seqs.setdefault(request_id, entry.seq)
        elif entry_type == "approval_resolution":
            request_id = entry.data.get("request_id")
            if request_id in self.approval_decisions:
                self.approval_decisions[request_id] = entry.data.get("decision")
        elif entry_type == "approval_request":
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
            del self.active_notifications[notification_id]
            self.staged_watch_inputs.pop(notification_id, None)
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
            if entry.data["action"] == "finish":
                # Unhandled follow-ups leave the live queue, not the durable
                # history. Unlike an ack, this confers no delivery evidence.
                for prompt_id in self.unread_follow_ups():
                    del self.active_prompts[prompt_id]

    def covers_branch(self, tip_id: str | None) -> bool:
        """Whether this fold was applied along one unbroken chain ending at ``tip_id``.

        Parent ids are unique per row, so such a chain from a root to the tip is
        exactly the active branch, in branch order.
        """
        return self.chain_intact and self.chain_tip == tip_id

    def unresolved_tool_call_ids(self) -> list[str]:
        """Tool call ids with no result on the folded branch, first call first."""
        return [
            call_id for call_id in self.open_tool_calls
            if call_id not in self.tool_result_seqs
        ]

    def unread_follow_ups(self) -> tuple[str, ...]:
        """The accepted, unstaged sends eligible for return to the parent."""
        return tuple(
            prompt_id for prompt_id, entry in self.active_prompts.items()
            if prompt_id not in self.prompt_messages
            and entry.data.get("origin") in {MessageOrigin.AGENT_SEND.value, MessageOrigin.USER.value}
            # The same reply syntax is used by legacy (non-durable) questions.
            and answer_question_id(entry.data["text"]) is None
        )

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

    def _apply_turn_end(self, entry: ConversationEntry) -> None:
        self.last_turn_end = entry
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

    def _apply_message(self, entry: ConversationEntry) -> None:
        message = self._validated_message or Message.from_dict(entry.data["message"])
        if "watch_input" in entry.data:
            provider, model = entry.data["watch_route"]
            self.staged_watch_inputs[entry.id] = StagedWatchInput(message, (provider, model), (entry.id, entry.seq))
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
            self.open_tool_calls[block.tool_call.id] = None
            if block.tool_call.name.casefold() == "agent":
                self.agent_call_ids.add(block.tool_call.id)
                prior_receipt = self.tool_result_receipts.get(block.tool_call.id)
                if prior_receipt is not None:
                    self.agent_receipts.append(prior_receipt)
        if tool_result is not None:
            self.open_tool_calls.pop(tool_result.tool_call_id, None)
            if tool_result.tool_call_id in self.agent_call_ids:
                self._record_agent_receipt(tool_result)

    def _apply_notification(self, entry: ConversationEntry) -> None:
        handle = entry.data.get("child_instance_id")
        child_path = entry.data.get("child_session_path")
        kind = entry.data.get("kind")
        if kind == "watch_result":
            self.watch_results.setdefault(entry.data["result_id"], entry)
        if kind == FLEET_NOTIFICATION_KIND:
            from ...fleet.provenance import fleet_notification_fingerprint

            event_id = entry.data["event_id"]
            if event_id in self.fleet_notifications:
                raise ConversationIntegrityError("duplicate fleet notification event")
            self.fleet_notification_ids.add(entry.id)
            self.fleet_notifications[event_id] = FleetNotificationReceipt(
                entry.id, fleet_notification_fingerprint(entry.data),
            )
        if kind == "child_question":
            self.question_cards[handle, entry.data["question_id"]] = entry
        elif kind == "child_question_withdrawn":
            self.question_cards.pop((handle, entry.data["question_id"]), None)
        if kind in {"child_recovered", "child_suspended"}:
            self.recoveries_by_id.setdefault(entry.data["logical_id"], entry)
        elif type(handle) is str and handle and type(child_path) is str and child_path:
            self.agent_receipts.append((handle, child_path))
        self.notification_ids.add(entry.id)
        if not board_only(entry.data):
            self.active_notifications[entry.id] = entry
        if (
            entry.data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
            == AGENT_COMPLETION_NOTIFICATION_KIND
            and type(child_id := entry.data.get("child_instance_id")) is str
        ):
            previous = self.completions_by_child.setdefault(child_id, entry)
            if (
                previous.data.get("display_only") is True
                and previous.id not in self.active_notifications
                and entry.data.get("display_only") is not True
                and not (board_only(previous.data) and not board_only(entry.data))
            ):
                self.completions_by_child[child_id] = entry
        # The last explicit finish report per child, for agent_status: a
        # resumed child that completed twice shows its latest report.
        if (
            type(handle) is str
            and (report_status := entry.data.get("report_status")) in _REPORT_STATUSES
        ):
            self.report_status_by_child[handle] = report_status
        if kind == "child_idle" and type(handle) is str:
            self.latest_update_by_child[handle] = entry.data["text"]
            if is_ordinary_child_update(entry.data) and not board_only(entry.data):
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
