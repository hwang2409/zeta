"""Cancellation-safe coordination for typed off-loop store mutations."""

from __future__ import annotations

import asyncio
import copy
import threading
import weakref
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import TYPE_CHECKING, Any, ClassVar

from ....agent.receipt import encode_json
from ....protocol.terminal_error import TerminalError
from ...agent_progress import remove_live_agent_lifecycle
from ...checkpoints import ConversationIntegrityError
from ...checkpoints.mutation import (
    AppendConversationRows,
    CommittedDelta,
    ConversationDedupeKey,
    ConversationGenerationConflict,
    ConversationMutation,
    ConversationRow,
    MutationCancellationPolicy,
    _copy_patch_value,
    _cursor,
    _ResidentPatch,
    execute_mutation,
)
from ...session_tree_budget import WINDOW_EVENT_KEY, WINDOW_EVENT_ROW
from .._pending_prompts import (
    PendingPromptsClosedError,
    PendingPromptWriterReloadedError,
)
from .._step_delivery import TerminalTargetSealedError
from .._validation import _ValidatedAgentNotification
from ._write_gate import _MutationCancellation

if TYPE_CHECKING:
    from ...checkpoints import ConversationEntry
    from .._log import _DetachedLogState
    from .._mutation_effect import StoreMutationEffect
    from .._store import ConversationStore


_PATCH_FIELDS = (
    "cwd",
    "bash_cwd",
    "_todo_items",
    "_todo_dismissed",
    "_delivery_fold",
    "_task_notification_ids",
    "_sent_message_receipts",
    "_client_deliveries",
    "_client_delivery_outcomes",
    "_agent_counter",
    "_agent_parent",
    "_agent_canceled",
    "_agent_lifecycle",
)


def _snapshot_patch_fields(
    store: ConversationStore, fields: tuple[str, ...]
) -> dict[str, object]:
    return {field: copy.copy(getattr(store, field)) for field in fields}


@dataclass(frozen=True, slots=True, kw_only=True)
class _StoreMutationCommand:
    """Shared reconciliation facts; each subclass fixes one storage operation."""

    baseline_count: int | None = None
    baseline_digest: bytes | None = None
    baseline_patch: Mapping[str, object] | None = None
    cancellation_policy: ClassVar[MutationCancellationPolicy] = (
        MutationCancellationPolicy.FINALIZE_ONCE_SUBMITTED
    )
    patch_fields: ClassVar[tuple[str, ...]] = _PATCH_FIELDS
    accept_external_generation: bool = False
    # The caller delivers a deferred cancel itself, after its committed follow-up.
    return_committed_on_cancel: bool = False

    def apply(self, store: Any) -> Any:
        raise NotImplementedError

    def after_persisted(self, result: object) -> None:
        pass


@dataclass(frozen=True, slots=True, kw_only=True)
class _RefreshCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> None:
        store.refresh()


@dataclass(frozen=True, slots=True, kw_only=True)
class _BranchOperationCommand(_StoreMutationCommand):
    """One branch-changing append (checkpoint, fork, switch) run off the loop.

    The durable writer validates, appends, and rebuilds the active-branch
    sidecar and fold under the append lock; the owner loop only installs the
    result through the existing ``replace_entries`` route.
    """

    operation: str
    argument: str | None

    def apply(self, store: Any) -> Any:
        method = getattr(store, self.operation)
        return method() if self.argument is None else method(self.argument)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendMessageCommand(_StoreMutationCommand):
    message: Any
    parent_id: str | None
    callback: Callable[[], None] | None = None

    def apply(self, store: Any) -> Any:
        return store.append_message(self.message, parent_id=self.parent_id)

    def after_persisted(self, result: object) -> None:
        if self.callback is not None:
            self.callback()


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendMessageWithApprovalsCommand(_StoreMutationCommand):
    message: Any
    approval_requests: tuple[Any, ...]

    def apply(self, store: Any) -> Any:
        return store.append_message_with_approval_requests(
            self.message, self.approval_requests
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendChildRunStartedCommand(_StoreMutationCommand):
    run_id: str
    parent_run_id: str | None
    name: str | None
    task: str
    started_at: str
    callback: Callable[[], None] | None = None

    def apply(self, store: Any) -> Any:
        return store.append_child_run_started(
            self.run_id, self.parent_run_id, self.name, self.task, self.started_at
        )

    def after_persisted(self, result: object) -> None:
        if self.callback is not None:
            self.callback()


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendApprovalHistoryCommand(_StoreMutationCommand):
    payload: Mapping[str, Any]

    def apply(self, store: Any) -> Any:
        return store.append_approval_history(self.payload)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendClientDeliveryCommand(_StoreMutationCommand):
    delivery_id: str
    method: Any
    status: Any
    outcome: dict[str, object]
    message: Any = None
    accepted_message: Any = None
    policy_request_digest: str | None = None
    delivery_tool_policy: Any = None
    callback: Callable[[], None] | None = None

    def apply(self, store: Any) -> Any:
        return store.append_client_delivery(
            self.delivery_id,
            self.method,
            self.status,
            self.outcome,
            message=self.message,
            accepted_message=self.accepted_message,
            policy_request_digest=self.policy_request_digest,
            delivery_tool_policy=self.delivery_tool_policy,
        )

    def after_persisted(self, result: object) -> None:
        if self.callback is not None:
            self.callback()


@dataclass(frozen=True, slots=True, kw_only=True)
class _DeliverClientSteeringCommand(_StoreMutationCommand):
    claim: Any
    require_active: Callable[[], None]
    consume: Callable[[], None]

    def apply(self, store: Any) -> None:
        store._deliver_client_steering(self.claim, self.require_active)

    def after_persisted(self, result: object) -> None:
        self.consume()


@dataclass(frozen=True, slots=True, kw_only=True)
class _DropClientSteeringCommand(_StoreMutationCommand):
    queued: tuple[Any, ...]
    reason: Any
    consume: Callable[[], None]

    def apply(self, store: Any) -> Any:
        with store._append_lock():
            return store._drop_client_steering_unlocked(self.queued, self.reason)

    def after_persisted(self, result: object) -> None:
        self.consume()


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendWakeStartCommand(_StoreMutationCommand):
    data: dict[str, Any]
    turn_id: str | None

    def apply(self, store: Any) -> Any:
        with store._append_lock():
            return store._append_row_unlocked("warning", self.data, entry_id=self.turn_id)


def _occurrence_fence(store):
    from ....mesh_status.store import status_transaction

    lease = store._storage_lease
    return status_transaction(lease.home, lease.observed_epoch, pinned_fd=lease.directory_fd)


def _wake_notification_rows(store, ids, state, expected):
    from ....mesh_status.occurrence import notification_transition
    from ....protocol.types import Message, MessageRole

    records = []
    for key in sorted(set(ids)):
        row = store._delivery_fold.wake_notifications.get(key)
        if row is None or row["retry_state"] not in expected or row["retry_state"] == state:
            continue
        updated = row | {"retry_state": state}
        notification_transition(row, updated)
        records.append(updated)
    if not records:
        return []
    message = Message(MessageRole.SYSTEM, metadata={"zeta.step_delivery": {"wake_retry": records}})
    return [("message", {"message": message.to_dict()})]


@dataclass(frozen=True, slots=True, kw_only=True)
class _WakeNotificationStateCommand(_StoreMutationCommand):
    ids: tuple[str, ...]
    state: str
    expected: frozenset[str]
    origin: str | None = None

    def apply(self, store: Any) -> None:
        from ....authority import wire as w

        with _occurrence_fence(store), store._append_lock():
            fold = store._delivery_fold
            if self.state == "runnable":
                for key in self.ids:
                    owner = fold.wake_notifications.get(key)
                    w.require(owner is not None and (self.origin is None or owner["origin_turn_id"] == self.origin)
                              and owner["retry_state"] in self.expected, "wake_source_unavailable")
                    if owner["retry_state"] == "waiting":
                        w.require(owner["origin_turn_id"] in fold.wake_retry_allowed, "wake_source_unavailable")
            if rows := _wake_notification_rows(store, self.ids, self.state, self.expected):
                store._append_many_unlocked(rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class _RecoverWakeOccurrencesCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> None:
        from ....authority import wire as w
        from ....mesh_status.occurrence import STATES, settlement

        with _occurrence_fence(store), store._append_lock():
            fold = store._delivery_fold
            rows = []
            if fold.has_split_wake_terminal():
                binding, terminal, end = fold.wake_binding, fold.wake_terminal, fold.last_turn_end
                tip = store.entry(store._resident_rows.rows[-1])
                w.require(binding is not None, "wake_source_unavailable")
                turn_id = binding["turn_id"]
                if end is not None and end.data["turn_id"] == turn_id:
                    w.require(tip.id == end.id and (terminal is None or terminal["turn_id"] != turn_id),
                              "wake_source_unavailable")
                    rows.append(("wake_occurrence", {"op": "terminal", "turn_id": turn_id,
                                                     "state": STATES[end.data["reason"]]}))
                else:
                    # The closed failed state cannot distinguish error/disconnect.
                    # Current writers always leave the exact turn_end first.
                    reasons = {"completed": "completed", "cancelled": "user_stop"}
                    w.require(terminal is not None and terminal["turn_id"] == turn_id
                              and terminal["state"] in reasons
                              and tip.type == "wake_occurrence" and tip.data == {
                                  "op": "terminal", "turn_id": turn_id, "state": terminal["state"],
                              }, "wake_source_unavailable")
                    rows.append(("turn_end", {"turn_id": turn_id, "reason": reasons[terminal["state"]]}))
            for key, owner in fold.wake_notifications.items():
                state, turn_id = owner["retry_state"], owner["origin_turn_id"]
                if state in {"completed", "failed", "cancelled"}:
                    rows.append(("wake_occurrence", settlement(turn_id, "notification", key, state)))
                elif state == "reserved":
                    rows.extend(_wake_notification_rows(store, (key,), "cancelled", {"reserved"}))
                    rows.append(("wake_occurrence", settlement(turn_id, "notification", key, "cancelled")))
            if rows:
                store._append_many_unlocked(rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class _BeginWakeOccurrenceCommand(_StoreMutationCommand):
    row: dict[str, Any]
    ordinary: bool = False

    def apply(self, store: Any) -> None:
        with _occurrence_fence(store), store._append_lock():
            before = store._delivery_fold.wake_binding
            if before == self.row:
                return
            from ....mesh_status.occurrence import settlement

            fold = store._delivery_fold
            rows = []
            if self.ordinary or self.row["request_source"] in {"local", "imessage", "web"}:
                cancelled = [key for key, owner in fold.wake_notifications.items()
                             if owner["retry_state"] in {"waiting", "reserved"}]
                rows.extend(_wake_notification_rows(store, cancelled, "cancelled", {"waiting", "reserved"}))
                rows.extend(("wake_occurrence", settlement(fold.wake_notifications[key]["origin_turn_id"],
                                                           "notification", key, "cancelled")) for key in cancelled)
            store._append_many_unlocked([*rows, ("wake_occurrence", self.row)])


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendTurnEndCommand(_StoreMutationCommand):
    data: dict[str, Any]
    inbox_message_ids: tuple[str, ...]
    mesh: bool = False
    notification_retry: bool = False
    retry_batch: Any = None

    def apply(self, store: Any) -> None:
        if self.mesh:
            from ....mesh_status.occurrence import STATES

            with _occurrence_fence(store), store._append_lock():
                terminal = {"op": "terminal", "turn_id": self.data["turn_id"], "state": STATES[self.data["reason"]]}
                if (previous := store._delivery_fold.wake_result) is not None and previous["turn_id"] == terminal["turn_id"]:
                    from ...checkpoints import ConversationIntegrityError

                    if previous["state"] != terminal["state"]:
                        raise ConversationIntegrityError("occurrence_conflict")
                    return
                from ....mesh_status.occurrence import settlement

                fold = store._delivery_fold
                batch = self.retry_batch
                owned = {key: owner for key, owner in fold.wake_notifications.items()
                         if owner["origin_turn_id"] == terminal["turn_id"] or (
                             batch is not None and key in batch.ids and owner["origin_turn_id"] == batch.origin
                             and owner["retry_state"] == "runnable"
                         )}
                rows = []
                failed = terminal["state"] == "failed"
                for key, owner in owned.items():
                    origin, state = owner["origin_turn_id"], owner["retry_state"]
                    if failed and state == "runnable":
                        result = "waiting" if self.notification_retry and (
                            origin == terminal["turn_id"] or origin in fold.wake_retry_allowed
                        ) else "failed"
                    elif state == "reserved" or not failed and state in {"runnable", "waiting"}:
                        result = "cancelled"
                    else:
                        continue
                    rows.extend(_wake_notification_rows(store, (key,), result, {state}))
                    if result != "waiting":
                        rows.append(("wake_occurrence", settlement(origin, "notification", key, result)))
                store._append_many_unlocked([*rows, *self.rows(), ("wake_occurrence", terminal)])
            return
        if not self.inbox_message_ids:
            store._append_row("turn_end", self.data)
            return
        store.append_many(self.rows())

    def rows(self):
        if not self.inbox_message_ids:
            return [("turn_end", self.data)]
        return [
            ("warning", {
                "kind": "turn_inbox_delivery",
                "message": "inbox delivery completed by this turn",
                "turn_id": self.data["turn_id"],
                "message_ids": list(self.inbox_message_ids),
            }),
            ("turn_end", self.data),
        ]


@dataclass(frozen=True, slots=True, kw_only=True)
class _RecordNotificationDeliveryCommand(_StoreMutationCommand):
    notification_id: str
    presented: bool
    acknowledged: bool

    def apply(self, store: Any) -> Any:
        return store.record_agent_notification_delivery(
            self.notification_id,
            presented=self.presented,
            acknowledged=self.acknowledged,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _PresentNotificationsCommand(_StoreMutationCommand):
    notification_ids: list[str]

    def apply(self, store: Any) -> list[str]:
        return store.mark_agent_notifications_presented_to_tui(self.notification_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class _WarmStepDeliveryCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> None:
        store._warm_step_delivery_writer()


@dataclass(frozen=True, slots=True, kw_only=True)
class _CommitDeliveryInputCommand(_StoreMutationCommand):
    item: Any

    def apply(self, store: Any) -> Any:
        from contextlib import nullcontext

        from ....mesh_status.store import enabled

        lease = store._storage_lease
        completion = getattr(self.item, "kind", None) == "child_completion"
        with _occurrence_fence(store) if completion and enabled(lease.observed_epoch) else nullcontext():
            return store._commit_delivery_input(self.item)


@dataclass(frozen=True, slots=True, kw_only=True)
class _StageDeliveryRequestCommand(_StoreMutationCommand):
    notification_budget: int | None
    token_counter: Any
    notification_selector: Any
    ignore_prompts: bool = False
    prefer_question_answer: bool = False
    include_update_digest: bool = False
    occurrence_turn_id: str | None = None

    retry_batch: Any = None

    def apply(self, store: Any) -> Any:
        from contextlib import nullcontext

        with _occurrence_fence(store) if self.occurrence_turn_id is not None else nullcontext():
            return store._stage_delivery_request(
                self.notification_budget,
                self.token_counter,
                self.notification_selector,
                self.ignore_prompts,
                self.prefer_question_answer,
                self.include_update_digest, self.occurrence_turn_id, self.retry_batch,
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class _AcknowledgeStagedDeliveryCommand(_StoreMutationCommand):
    prompt_id: str | None
    notification_ids: tuple[str, ...]

    def apply(self, store: Any) -> Any:
        from contextlib import nullcontext

        from ....mesh_status.store import enabled

        with _occurrence_fence(store) if enabled(store._storage_lease.observed_epoch) else nullcontext():
            return store._acknowledge_staged_delivery(self.prompt_id, self.notification_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AdmitStepDeliveryTerminalCommand(_StoreMutationCommand):
    intent: Any

    def apply(self, store: Any) -> Any:
        return store._admit_step_delivery_terminal(self.intent)


@dataclass(frozen=True, slots=True, kw_only=True)
class _SettleStepDeliveryTerminalCommand(_StoreMutationCommand):
    suppressed_ids: frozenset[str]

    def apply(self, store: Any) -> Any:
        return store._settle_step_delivery_terminal(self.suppressed_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class _DrainStepDeliveryTerminalCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> Any:
        return store._drain_step_delivery_terminal()


@dataclass(frozen=True, slots=True, kw_only=True)
class _AcceptExplicitFinishCommand(_StoreMutationCommand):
    report: dict[str, object]
    notification_ids: frozenset[str]
    prompt_id: str | None
    question_settlement: bool = False

    def apply(self, store: Any) -> Any:
        return store._accept_explicit_finish(
            self.report, self.notification_ids, self.prompt_id, self.question_settlement
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _CancelExplicitChildCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> bool:
        return store._cancel_explicit_child()


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExplicitFinishReportCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> Any:
        return store._explicit_finish_report()


@dataclass(frozen=True, slots=True, kw_only=True)
class _TerminalTransitionCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> str | None:
        return store._terminal_transition()


@dataclass(frozen=True, slots=True, kw_only=True)
class _IdleNudgeEligibleCommand(_StoreMutationCommand):
    notification_ids: frozenset[str]

    def apply(self, store: Any) -> bool:
        return store._idle_nudge_eligible(self.notification_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ResolveApprovalCommand(_StoreMutationCommand):
    request_id: str
    decision: str
    reason: str | None

    def apply(self, store: Any) -> None:
        store.resolve_approval(self.request_id, self.decision, reason=self.reason)


@dataclass(frozen=True, slots=True, kw_only=True)
class _SetBashCwdCommand(_StoreMutationCommand):
    cwd: str

    def apply(self, store: Any) -> None:
        store.set_bash_cwd(self.cwd)


@dataclass(frozen=True, slots=True, kw_only=True)
class _MarkAgentCanceledCommand(_StoreMutationCommand):
    tool_call_id: str
    current_step: str | None = None

    def apply(self, store: Any) -> None:
        store.mark_agent_canceled(self.tool_call_id, current_step=self.current_step)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AllocateAgentIndexCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> int:
        return store.allocate_agent_index()


@dataclass(frozen=True, slots=True, kw_only=True)
class _ReserveChildSpawnOperationCommand(_StoreMutationCommand):
    operation: Any
    parent_identity: str
    target: Any = None
    before_mkdir: Callable[[Any], None] | None = None

    def apply(self, store: Any) -> Any:
        return self.operation.reserve_with_parent_store(
            store,
            parent_identity=self.parent_identity,
            target=self.target,
            before_mkdir=self.before_mkdir,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _EnsureReservedChildDirectoryCommand(_StoreMutationCommand):
    operation: Any
    record: Any

    def apply(self, store: Any) -> Any:
        return self.operation.ensure_reserved_child_directory(store, self.record)


@dataclass(frozen=True, slots=True, kw_only=True)
class _RegisterAgentChildCommand(_StoreMutationCommand):
    tool_call: Any
    child_session_path: str
    description: str
    agent_type: str | None
    background: bool
    child_instance_id: str | None
    accepts_follow_ups: bool
    explicit_finish: bool
    turns_used: int
    resume: dict[str, Any] | None = None
    wake_origin: dict[str, Any] | None = None

    def apply(self, store: Any) -> Any:
        return store.register_agent_child(
            self.tool_call,
            child_session_path=self.child_session_path,
            description=self.description,
            agent_type=self.agent_type,
            background=self.background,
            child_instance_id=self.child_instance_id,
            accepts_follow_ups=self.accepts_follow_ups,
            explicit_finish=self.explicit_finish,
            turns_used=self.turns_used,
            resume=self.resume, wake_origin=self.wake_origin,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _CheckpointExternalChildCommand(_StoreMutationCommand):
    run_id: str
    checkpoint: dict[str, Any]

    def apply(self, store: Any) -> None:
        store.checkpoint_external_child(self.run_id, self.checkpoint)


@dataclass(frozen=True, slots=True, kw_only=True)
class _SelectChildAccountsCommand(_StoreMutationCommand):
    run_id: str
    pins: dict[str, str]

    def apply(self, store: Any) -> None:
        store.select_child_accounts(self.run_id, self.pins)


@dataclass(frozen=True, slots=True, kw_only=True)
class _SwitchChildModelCommand(_StoreMutationCommand):
    run_id: str
    expected: tuple[str, str]
    provider: str
    model: str
    pins: dict[str, str]

    def apply(self, store: Any) -> None:
        store.switch_child_model(
            self.run_id, expected=self.expected, provider=self.provider, model=self.model, pins=self.pins,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _RecordProviderSwitchCommand(_StoreMutationCommand):
    model: str
    selected_accounts: dict[str, str]
    record: dict[str, str | None] | None
    current_step: str | None = None

    def apply(self, store: Any) -> None:
        store.record_agent_provider_switch(
            model=self.model, selected_accounts=self.selected_accounts,
            record=self.record, current_step=self.current_step,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _RecordWorktreeStateCommand(_StoreMutationCommand):
    state: str

    def apply(self, store: Any) -> None:
        store.record_agent_worktree_state(self.state)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ChildTurnsCommand(_StoreMutationCommand):
    run_id: str
    turns: int

    def apply(self, store: Any) -> None:
        store.persist_agent_child_turns(self.run_id, self.turns)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ReserveQuestionSettlementCommand(_StoreMutationCommand):
    question_ids: frozenset[str]
    turn: int

    def apply(self, store: ConversationStore) -> None:
        from ....protocol.types import Message, MessageRole, TextContent
        from .._pending_prompts import PENDING_PROMPT_ID_METADATA

        with store.pending_prompt_queue._lock():
            fold = store._delivery_fold
            rows = [
                ("child_question_state", {**fold.child_questions[q].data, "settlement_turn": self.turn})
                for q in self.question_ids
            ]
            # The single settlement turn must see the entire queued follow-up batch.
            for prompt in store.pending_prompt_queue._pending_unlocked():
                text = prompt.data["text"]
                if prompt.id not in fold.prompt_messages:
                    message = Message(MessageRole.USER, [TextContent(text)], metadata={
                        "zeta.origin": prompt.data["origin"], PENDING_PROMPT_ID_METADATA: prompt.id,
                    })
                    rows.append(("message", {"message": message.to_dict()}))
                rows.append(("pending_prompt_ack", {"prompt_id": prompt.id}))
            store._append_many_unlocked(rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ChildQuestionsCommand(_StoreMutationCommand):
    rows: tuple[dict[str, Any], ...]

    def apply(self, store: ConversationStore) -> None:
        if not store.child_question_hold_enabled:
            raise ValueError("child question state requires a newer home epoch")
        store.append_many(("child_question_state", data) for data in self.rows)


@dataclass(frozen=True, slots=True)
class _ChildActivityCommand(_StoreMutationCommand):
    state: str | None = None
    turns: int | None = None

    current_step: str | None = None

    def apply(self, store: Any) -> None:
        store.persist_child_activity(state=self.state, turns=self.turns, current_step=self.current_step)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ChildSuspensionCommand(_StoreMutationCommand):
    reason: str | None = None
    activate: int | None = None
    blocked: str | None = None

    provider_retry: dict[str, str | int] | None = None
    retry_progress: bool = False
    retry_schedule: tuple[str, int] | None = None
    activation_stopped: Callable[[], bool] | None = None

    def apply(self, store: Any) -> Any:
        return store.transition_agent_suspension(
            reason=self.reason, activate=self.activate, blocked=self.blocked,
            provider_retry=self.provider_retry, retry_progress=self.retry_progress, retry_schedule=self.retry_schedule,
            activation_stopped=self.activation_stopped,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _RepairChildInterruptionCommand(_StoreMutationCommand):
    # A call id maps to a longer canceled text that says what recovery did with its process.
    notes: Mapping[str, str] = dataclass_field(default_factory=dict)

    def apply(self, store: Any) -> None:
        from ....protocol.types import Message, MessageRole, TextContent
        from ....runtime.approval_recovery import recover_store_approvals
        from ...approval import canceled_result

        pending = store.unresolved_tool_call_ids()
        recover_store_approvals(store, store._storage_lease.observed_epoch)
        for call_id in pending:
            if store.tool_result(call_id) is None:
                result = canceled_result(call_id, self.notes.get(call_id))
                store.append_message(Message(
                    MessageRole.TOOL_RESULT, [TextContent(result.content)], tool_result=result,
                ))


@dataclass(frozen=True, slots=True, kw_only=True)
class _CloseChildApprovalHistoryCommand(_StoreMutationCommand):
    payload: dict[str, object]

    def apply(self, store: Any) -> None:
        store.append_approval_history_end_if_absent(self.payload)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendAgentNotificationIfAbsentCommand(_StoreMutationCommand):
    data: _ValidatedAgentNotification

    def apply(self, store: ConversationStore) -> tuple[ConversationEntry, bool]:
        return store._append_validated_agent_notification_if_absent(self.data)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendChildRecoveredCommand(_StoreMutationCommand):
    data: dict[str, Any]

    def apply(self, store: Any) -> Any:
        return store.append_child_recovered(self.data)


@dataclass(frozen=True, slots=True, kw_only=True)
class _FinishAgentChildCommand(_StoreMutationCommand):
    marker_key: str
    root: Any = None

    def apply(self, store: Any) -> None:
        store.finish_agent_child(self.marker_key, root=self.root)


@dataclass(frozen=True, slots=True, kw_only=True)
class _FinishAgentParentCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> None:
        store.finish_agent_parent()


@dataclass(frozen=True, slots=True, kw_only=True)
class _EnsureTurnLimitHandoffCommand(_StoreMutationCommand):
    content: bytes

    def apply(self, store: Any) -> bool:
        return store.ensure_turn_limit_handoff(self.content)


@dataclass(frozen=True, slots=True, kw_only=True)
class _FinishAgentLifecycleCommand(_StoreMutationCommand):
    state: str
    final_result: str
    turns_used: int | None
    killed_task_ids: list[str] | None
    killed_task_count: int | None
    killed_task_ids_truncated: bool | None
    canonical_receipt: bool
    current_step: str | None = None
    terminal_error: TerminalError | None = None

    def apply(self, store: Any) -> None:
        store.finish_agent_lifecycle(
            self.state,
            final_result=self.final_result,
            turns_used=self.turns_used,
            killed_task_ids=self.killed_task_ids,
            killed_task_count=self.killed_task_count,
            killed_task_ids_truncated=self.killed_task_ids_truncated,
            canonical_receipt=self.canonical_receipt,
            current_step=self.current_step,
            terminal_error=self.terminal_error,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _UpdateAgentLifecycleResultCommand(_StoreMutationCommand):
    final_result: str
    turns_used: int
    killed_task_ids: list[str] | None
    killed_task_count: int | None
    killed_task_ids_truncated: bool

    def apply(self, store: Any) -> None:
        store.update_agent_lifecycle_result(
            self.final_result,
            turns_used=self.turns_used,
            killed_task_ids=self.killed_task_ids,
            killed_task_count=self.killed_task_count,
            killed_task_ids_truncated=self.killed_task_ids_truncated,
            canonical_receipt=True,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendPendingPromptCommand(_StoreMutationCommand):
    text: str

    def apply(self, store: Any) -> Any:
        return store.append_pending_prompt(self.text)


def _mutation_cancellation_observed(
    policy: MutationCancellationPolicy,
) -> None:
    """Test seam after caller cancellation reaches the shared policy boundary."""


def _before_mutation_write_gate() -> None:
    """Test seam on the executor before the one mutation write gate."""


def _run_gated_mutation[DurableT](
    cancellation: _MutationCancellation,
    worker: Callable[[_MutationCancellation], DurableT],
    before_write: Callable[[], None] | None,
    submission_failed: Callable[[], None] | None,
) -> DurableT:
    try:
        _before_mutation_write_gate()
        if before_write is not None:
            before_write()
        cancellation.begin_write()
    except BaseException:
        if submission_failed is not None:
            submission_failed()
        raise
    return worker(cancellation)


async def _adopt_cancelled_mutation[ResultT](
    command: ConversationMutation[Any],
    cancellation: _MutationCancellation,
    operation: asyncio.Task[ResultT],
    cancelled: Callable[[MutationCancellationPolicy], None] | None,
) -> tuple[bool, ResultT | None]:
    policy = command.cancellation_policy
    _mutation_cancellation_observed(policy)
    if cancelled is not None:
        cancelled(policy)
    if (
        policy is MutationCancellationPolicy.ABORT_BEFORE_WRITE
        and cancellation.abort_before_write()
    ):
        # test-contract: durability submitted work must finish after cancellation
        return True, await asyncio.shield(operation)
    if operation.done():
        return True, operation.result()
    return False, None


async def _submit_durable_mutation[DurableT, ResultT](
    command: ConversationMutation[Any],
    worker: Callable[[_MutationCancellation], DurableT],
    finish: Callable[[DurableT], Awaitable[ResultT]],
    *,
    before_submit: Callable[[], None] | None = None,
    before_write: Callable[[], None] | None = None,
    worker_context: object | None = None,
    submission_failed: Callable[[], None] | None = None,
    cancelled: Callable[[MutationCancellationPolicy], None] | None = None,
    return_committed_on_cancel: bool = False,
    effect: StoreMutationEffect | None = None,
) -> ResultT:
    """Submit one durable mutation and enforce its cancellation policy."""
    cancellation = _MutationCancellation(worker_context)
    if before_submit is not None:
        try:
            before_submit()
        except BaseException:
            if effect is not None:
                effect.submission_failed()
            raise
    try:
        worker_future = asyncio.get_running_loop().run_in_executor(
            None,
            _run_gated_mutation,
            cancellation,
            worker,
            before_write,
            submission_failed,
        )
    except BaseException:
        if effect is not None:
            effect.submission_failed()
        if submission_failed is not None:
            submission_failed()
        raise

    async def finish_operation() -> ResultT:
        # test-contract: durability the submitted mutation owns this completion
        return await finish(await worker_future)

    operation = asyncio.create_task(finish_operation())
    was_cancelled = False
    while True:
        try:
            # test-contract: durability submitted work must finish after cancellation
            result = await asyncio.shield(operation)
            break
        except asyncio.CancelledError:
            was_cancelled = True
            finished, adopted = await _adopt_cancelled_mutation(
                command, cancellation, operation, cancelled
            )
            if finished:
                result = adopted
                break
    task = asyncio.current_task()
    if return_committed_on_cancel:
        # The caller reports a committed outcome instead of a lost cancellation.
        return result
    if was_cancelled or (task is not None and task.cancelling() > 0):
        raise asyncio.CancelledError
    return result


@dataclass(frozen=True, slots=True)
class _ResidentMutationBaseline:
    generation: int
    cursor: tuple[tuple[int, int, int] | None, int, int | None, bytes | None, bytes]
    patch: Mapping[str, object]
    child_markers: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _SubmittedMutationOutcome:
    prelude: CommittedDelta[Any] | None
    delta: CommittedDelta[Any] | None
    error: BaseException | None
    receipts: Any
    # The durable writer's child-marker changes; the owner merges them per key.
    child_markers: Mapping[str, Any] | None = None


class _AsyncWriteLock(asyncio.Lock):
    def __init__(self, queued: Callable[[], None]) -> None:
        super().__init__()
        self._queued = queued

    async def acquire(self) -> bool:
        if self.locked():
            self._queued()
        return await super().acquire()


class AsyncDurableWritesMixin:
    """Commit typed mutations off-loop and install only their deltas."""

    def _initialize_async_writes(self: ConversationStore) -> None:
        self._async_write_lock = _AsyncWriteLock(lambda: self._async_write_queued())
        self._mutation_lock = threading.RLock()
        self._durable_write_condition = threading.Condition()
        self._durable_writes_in_flight = 0
        self._durable_writer: ConversationStore | None = None
        self._durable_writer_snapshot: tuple[int, _DetachedLogState] | None = None
        self._address_commit_waiters = 0

    @property
    def conversation_generation(self: ConversationStore) -> int:
        return self._log_offset

    def _rebase_committed_entries(
        self: ConversationStore, delta: CommittedDelta[Any]
    ) -> tuple[ConversationEntry, ...] | None:
        entries = delta.entries_to_install
        if (
            self.conversation_generation == delta.generation_before
            or delta._resident_patch.replace_entries
        ):
            return entries
        existing_ids = {ref.id for ref in self._resident_rows.rows}
        missing = next(
            (
                index
                for index, entry in enumerate(entries)
                if entry.id not in existing_ids
            ),
            len(entries),
        )
        if missing == len(entries):
            return None
        if any(entry.id in existing_ids for entry in entries[missing:]):
            raise ConversationIntegrityError(
                "resident generation changed before committed delta installation"
            )
        return entries[missing:]

    def _install_delta_entries(
        self: ConversationStore,
        entries_to_install: tuple[ConversationEntry, ...],
        delta: CommittedDelta[Any],
    ) -> list[ConversationEntry]:
        entries = (
            list(entries_to_install)
            if delta._resident_patch.replace_entries
            else list(copy.deepcopy(entries_to_install))
        )
        original = delta.entries_to_install
        first = (
            next(
                (
                    index
                    for index, entry in enumerate(original)
                    if entry.id == entries[0].id
                ),
                len(original),
            )
            if entries
            else 0
        )
        encoded_lengths = [
            len(encode_json(entry.to_dict())) + 1 for entry in original
        ]
        start_offset = (
            delta.log_cursor.offset
            - sum(encoded_lengths)
            + sum(encoded_lengths[:first])
        )
        if entries and delta.resident_rows is not None:
            installed_ref = delta.resident_rows.row_by_id(entries[0].id)
            if installed_ref is not None:
                start_offset = installed_ref.offset
        if delta._resident_patch.replace_entries:
            self._before_incremental_state_install()
            self._reset_generation += 1
            if delta.resident_rows is None:
                raise ConversationIntegrityError(
                    "replace delta missing prepared resident rows"
                )
            self._resident_rows = delta.resident_rows.clone()
            self._resident_rows.bind_source(
                self.directory_fd,
                delta.log_cursor.identity,
                self._reset_generation,
                lambda: self._reset_generation,
            )
            self._entry_ids = {ref.id for ref in self._resident_rows.rows}
        elif entries:
            self._before_incremental_state_install()
            if delta._resident_patch.raw_entries:
                self._resident_rows.extend(entries, start_offset=start_offset)
                self._entry_ids.update(entry.id for entry in entries)
            else:
                self._install_validated_linear_entries(
                    entries, start_offset=start_offset
                )
                self._record_client_delivery_entries(entries)
        return entries

    def _install_patch_fields(self: ConversationStore, delta: CommittedDelta[Any]) -> None:
        for field, value in delta._resident_patch.values.items():
            current = getattr(self, field)
            if current == delta._resident_patch.expected[field]:
                setattr(self, field, _copy_patch_value(field, value))
            elif (
                field == "_agent_lifecycle" and value is not None and value.get("finished_at") is not None
                and (current or {}).get("finished_at") is None
            ):
                # A terminal lifecycle is final: live progress that raced its commit
                # must not hide it from child_ended or leave a live row behind.
                setattr(self, field, _copy_patch_value(field, value))
                remove_live_agent_lifecycle(self.agent_lifecycle_path)

    def _install_committed_delta(
        self: ConversationStore, delta: CommittedDelta[Any]
    ) -> None:
        self._assert_owner_thread()
        if delta.duplicate:
            return
        entries_to_install = self._rebase_committed_entries(delta)
        if entries_to_install is None:
            # The rows are resident and the owner's cursor is newer; the state fields still install.
            self._install_patch_fields(delta)
            return
        entries = self._install_delta_entries(entries_to_install, delta)
        self._install_patch_fields(delta)
        cursor = delta.log_cursor
        self._entry_prefix_digest = cursor.entry_prefix_digest
        self._log_identity = cursor.identity
        self._log_offset = cursor.offset
        self._log_mtime_ns = cursor.mtime_ns
        self._log_prefix_fingerprint = cursor.prefix_fingerprint
        if entries or delta._resident_patch.replace_entries:
            self._transcript_generation += 1

    def commit(
        self: ConversationStore,
        command: ConversationMutation[Any],
        expected_generation: int,
    ) -> CommittedDelta[Any]:
        self._assert_owner_thread()
        with self._mutation_lock:
            delta = execute_mutation(self, command, expected_generation)
        if isinstance(command, _StoreMutationCommand):
            command.after_persisted(delta.result)
        return delta

    def _before_committed_mutation(self: ConversationStore) -> None:
        """Test seam immediately before a dispatched mutation can write."""

    @staticmethod
    def _reload_durable_writer_if_changed(writer: ConversationStore) -> None:
        if not writer._log_metadata_matches():
            with writer._append_lock():
                pass

    def _materialization_prelude(
        self: ConversationStore,
        writer: ConversationStore,
        baseline: _ResidentMutationBaseline,
    ) -> CommittedDelta[Any] | None:
        cursor = _cursor(writer)
        current = (
            cursor.identity,
            cursor.offset,
            cursor.mtime_ns,
            cursor.prefix_fingerprint,
            cursor.entry_prefix_digest,
        )
        if current == baseline.cursor:
            return None
        # The resident may have written session state, or published live lifecycle progress, since the writer read them.
        with writer._append_lock():
            writer._load_session_state_with_live_lifecycle()
            cursor = _cursor(writer)  # the lock reloaded the log; keep the cursor of the rows below
        return CommittedDelta(
            generation_before=baseline.generation,
            generation_after=writer.conversation_generation,
            committed_entries=(),
            entries_to_install=(),
            _resident_patch=_ResidentPatch(
                {field: _copy_patch_value(field, getattr(writer, field)) for field in _PATCH_FIELDS},
                baseline.patch,
                replace_entries=True,
            ),
            result=None,
            log_cursor=cursor,
            dedupe_key=None,
            duplicate=False,
            resident_rows=writer._resident_rows.clone(),
        )

    def _run_committed_mutation(
        self: ConversationStore,
        command: ConversationMutation[Any],
        expected_generation: int,
        cancellation: _MutationCancellation,
    ) -> _SubmittedMutationOutcome:
        baseline = cancellation.context
        assert isinstance(baseline, _ResidentMutationBaseline)
        writer: ConversationStore | None = None
        prelude: CommittedDelta[Any] | None = None
        try:
            writer = self._durable_writer
            if writer is None:
                writer = self._new_persistent_durable_writer()
                self._durable_writer = writer
                # Another store (restart recovery) may have changed the file since this one loaded it.
                writer._child_markers.note_divergence(baseline.child_markers)
            else:
                self._reload_durable_writer_if_changed(writer)
            prelude = self._materialization_prelude(writer, baseline)
            self._after_committed_mutation_started()
            if (
                prelude is not None
                and isinstance(command, _CommitDeliveryInputCommand)
                and getattr(command.item, "deadline", None) is not None
            ):
                return _SubmittedMutationOutcome(
                    prelude,
                    None,
                    PendingPromptWriterReloadedError(),
                    writer.take_persisted_appends(),
                    writer._child_markers.take_changes(),
                )
            generation = (
                writer.conversation_generation
                if prelude is not None
                else expected_generation
            )
            durable_command = command
            if prelude is not None and isinstance(command, _StoreMutationCommand):
                durable_command = replace(
                    command,
                    baseline_count=len(writer._resident_rows.rows),
                    baseline_digest=writer._entry_prefix_digest,
                    baseline_patch=prelude._resident_patch.values,
                )
            try:
                delta = execute_mutation(writer, durable_command, generation)
                if delta._resident_patch.replace_entries:
                    delta = replace(
                        delta,
                        resident_rows=writer._resident_rows.clone(),
                    )
            except BaseException as error:
                if prelude is None:
                    raise
                return _SubmittedMutationOutcome(
                    prelude,
                    None,
                    error,
                    writer.take_persisted_appends(),
                    writer._child_markers.take_changes(),
                )
            return _SubmittedMutationOutcome(
                prelude,
                delta,
                None,
                writer.take_persisted_appends(),
                writer._child_markers.take_changes(),
            )
        except (
            ConversationGenerationConflict,
            PendingPromptWriterReloadedError,
            # A seal refusal writes nothing, so the writer stays valid.
            TerminalTargetSealedError,
            PendingPromptsClosedError,
        ):
            raise
        except BaseException:
            if writer is not None:
                writer.close()
                with self._durable_write_condition:
                    if self._durable_writer is writer:
                        self._durable_writer = None
            raise
        finally:
            with self._durable_write_condition:
                self._durable_writes_in_flight -= 1
                self._durable_write_condition.notify_all()

    def _before_mutation_submit(self: ConversationStore) -> None:
        with self._durable_write_condition:
            if self._closing or self._closed:
                raise ValueError("session store is closed")
            self._durable_writes_in_flight += 1

    def _mutation_submission_failed(self: ConversationStore) -> None:
        with self._durable_write_condition:
            self._durable_writes_in_flight -= 1
            self._durable_write_condition.notify_all()

    def _submitted_mutation_cancelled(
        self: ConversationStore, policy: MutationCancellationPolicy
    ) -> None:
        """Test seam after owner cancellation reaches the policy boundary."""

    def _async_write_queued(self: ConversationStore) -> None:
        """Test seam when a mutation joins the resident lock queue."""

    def _after_committed_mutation_started(self: ConversationStore) -> None:
        """Test seam after cancellation closes but before the durable operation."""

    async def commit_async(
        self: ConversationStore,
        command: ConversationMutation[Any],
        expected_generation: int,
    ) -> CommittedDelta[Any]:
        async with self._async_write_lock:
            return await self._commit_async_unlocked(command, expected_generation)

    async def append_budget_window_event_async(self: ConversationStore, data: dict[str, Any]) -> CommittedDelta[Any]:
        key = ConversationDedupeKey(namespace=WINDOW_EVENT_KEY, id=data["event_id"])
        command = AppendConversationRows((ConversationRow(WINDOW_EVENT_ROW, data),), key)
        async with self._async_write_lock:
            for _attempt in range(2):  # a resident sync append can race the commit; the dedupe key makes a retry safe
                with suppress(ConversationGenerationConflict):
                    return await self._commit_async_unlocked(command, self.conversation_generation)
            return await self._commit_async_unlocked(command, self.conversation_generation)

    async def _before_committed_install(self: ConversationStore) -> None:
        """Test seam after durability and before resident installation."""

    async def _finish_submitted_mutation(
        self: ConversationStore,
        command: ConversationMutation[Any],
        outcome: _SubmittedMutationOutcome,
        baseline: _ResidentMutationBaseline,
        effect: StoreMutationEffect | None = None,
    ) -> CommittedDelta[Any]:
        if effect is not None and outcome.error is None and outcome.delta is not None:
            effect.committed(outcome.delta)
        await self._before_committed_install()
        with self._durable_write_condition:
            if not self._closing and not self._closed:
                if outcome.prelude is not None:
                    self._install_committed_delta(outcome.prelude)
                if outcome.delta is not None:
                    self._install_committed_delta(outcome.delta)
                if outcome.child_markers:
                    self._child_markers.install(outcome.child_markers, baseline.child_markers)
            self._accept_persisted_appends(outcome.receipts)
        if outcome.error is not None:
            raise outcome.error
        assert outcome.delta is not None
        if isinstance(command, _StoreMutationCommand):
            command.after_persisted(outcome.delta.result)
        return outcome.delta

    async def _commit_async_unlocked(
        self: ConversationStore,
        command: ConversationMutation[Any],
        expected_generation: int,
        effect: StoreMutationEffect | None = None,
    ) -> CommittedDelta[Any]:
        baseline_patch = (
            dict(command.baseline_patch)
            if isinstance(command, _StoreMutationCommand)
            and command.baseline_patch is not None
            else _snapshot_patch_fields(self, _PATCH_FIELDS)
        )
        baseline = _ResidentMutationBaseline(
            expected_generation,
            (
                self._log_identity,
                self._log_offset,
                self._log_mtime_ns,
                self._log_prefix_fingerprint,
                self._entry_prefix_digest,
            ),
            baseline_patch,
            self._child_markers.baseline(),
        )
        return await _submit_durable_mutation(
            command,
            lambda cancellation: self._run_committed_mutation(
                command, expected_generation, cancellation
            ),
            lambda outcome: self._finish_submitted_mutation(command, outcome, baseline, effect),
            before_submit=self._before_mutation_submit,
            before_write=self._before_committed_mutation,
            worker_context=baseline,
            submission_failed=self._mutation_submission_failed,
            cancelled=self._submitted_mutation_cancelled,
            return_committed_on_cancel=isinstance(command, _StoreMutationCommand)
            and command.return_committed_on_cancel,
            effect=effect,
        )

    def _address_commit_queued(self: ConversationStore) -> None:
        """Test seam after an address commit joins the resident lock queue."""

    async def _commit_address_async(self: ConversationStore, command: ConversationMutation[Any]) -> CommittedDelta[Any]:
        self._address_commit_waiters += 1
        self._address_commit_queued()
        try:
            async with self._async_write_lock:
                return await self._commit_async_unlocked(command, self.conversation_generation)
        finally:
            self._address_commit_waiters -= 1

    async def _commit_storage_command(self: ConversationStore, command: _StoreMutationCommand) -> Any:
        # Telemetry reaches the tool registry; keep it out of store initialization.
        from .._mutation_effect import observe_storage_command

        return await observe_storage_command(self._async_write_lock, command, self._commit_storage_command_unlocked)

    async def _commit_storage_command_unlocked(
        self: ConversationStore, command: _StoreMutationCommand, effect: StoreMutationEffect | None = None,
    ) -> Any:
        command = replace(
            command,
            baseline_count=len(self._resident_rows.rows),
            baseline_digest=self._entry_prefix_digest,
            baseline_patch=_snapshot_patch_fields(self, command.patch_fields),
        )
        resident_generation = self.conversation_generation
        try:
            delta = await self._commit_async_unlocked(command, resident_generation, effect)
        except ConversationGenerationConflict:
            if command.accept_external_generation:
                raise
            if effect is not None:
                effect.retrying()
            if self.conversation_generation != resident_generation:
                command = replace(
                    command,
                    baseline_count=len(self._resident_rows.rows),
                    baseline_digest=self._entry_prefix_digest,
                    baseline_patch=_snapshot_patch_fields(self, command.patch_fields),
                )
            delta = await self._commit_async_unlocked(
                replace(command, accept_external_generation=True), self.conversation_generation, effect
            )
        return delta.result

    async def _refresh_off_loop(self: ConversationStore) -> None:
        await self._commit_storage_command(_RefreshCommand(accept_external_generation=True))

    async def warm_step_delivery_writer(self: ConversationStore) -> None:
        await self._commit_storage_command(_WarmStepDeliveryCommand())

    async def commit_delivery_input(
        self: ConversationStore, item: Any, *, return_committed_on_cancel: bool = False
    ) -> Any:
        return await self._commit_storage_command(
            _CommitDeliveryInputCommand(
                item=item, return_committed_on_cancel=return_committed_on_cancel
            )
        )

    async def stage_delivery_request(
        self: ConversationStore,
        notification_budget: int | None,
        token_counter: Any,
        notification_selector: Any,
        *,
        ignore_prompts: bool = False,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
        occurrence_turn_id: str | None = None,
        retry_batch: Any = None,
    ) -> Any:
        return await self._commit_storage_command(
            _StageDeliveryRequestCommand(
                notification_budget=notification_budget,
                token_counter=token_counter,
                notification_selector=notification_selector,
                ignore_prompts=ignore_prompts,
                prefer_question_answer=prefer_question_answer,
                include_update_digest=include_update_digest,
                occurrence_turn_id=occurrence_turn_id, retry_batch=retry_batch,
            )
        )

    async def update_wake_notifications(self, ids, state, *, expected, origin=None):
        await self._commit_storage_command(_WakeNotificationStateCommand(
            ids=tuple(ids), state=state, expected=frozenset(expected), origin=origin,
        ))

    async def acknowledge_staged_delivery(
        self: ConversationStore,
        prompt_id: str | None,
        notification_ids: tuple[str, ...],
    ) -> Any:
        return await self._commit_storage_command(
            _AcknowledgeStagedDeliveryCommand(
                prompt_id=prompt_id, notification_ids=notification_ids
            )
        )

    async def admit_step_delivery_terminal(self: ConversationStore, intent: Any) -> Any:
        return await self._commit_storage_command(
            _AdmitStepDeliveryTerminalCommand(intent=intent)
        )

    async def settle_step_delivery_terminal(
        self: ConversationStore, suppressed_ids: frozenset[str]
    ) -> Any:
        return await self._commit_storage_command(
            _SettleStepDeliveryTerminalCommand(suppressed_ids=suppressed_ids)
        )

    async def drain_step_delivery_terminal(
        self: ConversationStore,
    ) -> tuple[ConversationEntry, ...]:
        return await self._commit_storage_command(_DrainStepDeliveryTerminalCommand())

    async def accept_explicit_finish(
        self: ConversationStore,
        report: dict[str, object],
        notification_ids: frozenset[str],
        prompt_id: str | None,
        *,
        question_settlement: bool = False,
    ) -> Any:
        return await self._commit_storage_command(
            _AcceptExplicitFinishCommand(
                report=report,
                notification_ids=notification_ids,
                prompt_id=prompt_id,
                question_settlement=question_settlement,
            )
        )

    async def cancel_explicit_child(self: ConversationStore) -> bool:
        return await self._commit_storage_command(_CancelExplicitChildCommand())

    async def explicit_finish_report(self: ConversationStore) -> Any:
        return await self._commit_storage_command(_ExplicitFinishReportCommand())

    async def terminal_transition(self: ConversationStore) -> str | None:
        return await self._commit_storage_command(_TerminalTransitionCommand())

    async def mark_agent_canceled_async(
        self: ConversationStore, parent_tool_call_id: str, *, current_step: str
    ) -> None:
        await self._commit_storage_command(
            _MarkAgentCanceledCommand(tool_call_id=parent_tool_call_id, current_step=current_step)
        )

    async def idle_nudge_eligible(
        self: ConversationStore, notification_ids: frozenset[str]
    ) -> bool:
        # test-contract: seam this is the public async storage boundary
        return await self._commit_storage_command(
            _IdleNudgeEligibleCommand(notification_ids=notification_ids)
        )

    async def resolve_approval_async(
        self: ConversationStore,
        request_id: str,
        decision: str,
        *,
        reason: str | None = None,
    ) -> None:
        await self._commit_storage_command(
            _ResolveApprovalCommand(
                request_id=request_id, decision=decision, reason=reason
            )
        )

    async def set_bash_cwd_async(self: ConversationStore, cwd: str) -> None:
        """Persist the shell cwd on the durable writer; the session flock never blocks the loop."""
        await self._commit_storage_command(_SetBashCwdCommand(cwd=cwd))

    async def append_pending_prompt_async(self: ConversationStore, text: str) -> Any:
        return await self._commit_storage_command(
            _AppendPendingPromptCommand(text=text)
        )

    async def append_fork_async(
        self: ConversationStore, selector: str
    ) -> ConversationEntry:
        return await self._commit_storage_command(
            _BranchOperationCommand(operation="append_fork", argument=selector)
        )

    async def append_message_fork_async(
        self: ConversationStore, entry_id: str
    ) -> ConversationEntry:
        return await self._commit_storage_command(
            _BranchOperationCommand(operation="append_message_fork", argument=entry_id)
        )

    async def switch_to_branch_async(
        self: ConversationStore, head_entry_id: str
    ) -> ConversationEntry:
        return await self._commit_storage_command(
            _BranchOperationCommand(
                operation="switch_to_branch", argument=head_entry_id
            )
        )

    @staticmethod
    async def _await_store_worker(worker: asyncio.Future[Any]) -> tuple[Any, bool]:
        cancelled = False
        while True:
            try:
                # test-contract: durability submitted store work must finish
                return await asyncio.shield(worker), cancelled
            except asyncio.CancelledError:
                cancelled = True

    async def _to_thread_store(self: ConversationStore, function: Any, /) -> Any:
        """Run one resident-store lease operation off-loop despite cancellation."""
        worker = asyncio.get_running_loop().run_in_executor(None, function)
        result, cancelled = await self._await_store_worker(worker)
        if cancelled:
            raise asyncio.CancelledError
        return result

    def _prepare_durable_writer_snapshot(self: ConversationStore) -> None:
        """Detach one validated generation before the store becomes loop-owned."""
        snapshot = self._snapshot_log_state()
        with self._durable_write_condition:
            if self._closing or self._closed:
                return
            self._durable_writer_snapshot = (self._transcript_generation, snapshot)

    def _new_persistent_durable_writer(self: ConversationStore) -> ConversationStore:
        with self._durable_write_condition:
            prepared = self._durable_writer_snapshot
            if prepared is not None and prepared[0] != self._transcript_generation:
                prepared = None
        return type(self)(
            self.root_dir,
            session_id=self.session_id,
            _must_exist=True,
            _collect_persisted_appends=True,
            _validated_log_state=None if prepared is None else prepared[1],
            _storage_lease=self._storage_lease,
            _execution_lease=self.execution_lease,
            _mutation_target=True,
            _resident=weakref.ref(self),
            _history_index=self._history_index,
        )

    def _drain_durable_writes_for_close(self: ConversationStore) -> bool:
        with self._durable_write_condition:
            self._closing = True
            while self._durable_writes_in_flight:
                # test-contract: durability close must drain submitted writes
                self._durable_write_condition.wait()
            if self._closed:
                return False
            self._closed = True
            writer = self._durable_writer
            self._durable_writer = None
            self._durable_writer_snapshot = None
        if writer is not None:
            writer.close()
        return True
