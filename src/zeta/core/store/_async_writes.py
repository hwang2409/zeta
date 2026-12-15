"""Cancellation-safe coordination for typed off-loop store mutations."""

from __future__ import annotations

import asyncio
import copy
import threading
import weakref
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ...agent.receipt import encode_json
from ...protocol.terminal_error import TerminalError
from ..agent_progress import remove_live_agent_lifecycle
from ..checkpoints import ConversationIntegrityError
from ..checkpoints.mutation import (
    CommittedDelta,
    ConversationGenerationConflict,
    ConversationMutation,
    MutationCancellationPolicy,
    _copy_patch_value,
    _cursor,
    _ResidentPatch,
    execute_mutation,
)
from ._pending_prompts import (
    PendingPromptsClosedError,
    PendingPromptWriterReloadedError,
)
from ._step_delivery import TerminalTargetSealedError
from ._validation import _ValidatedAgentNotification

if TYPE_CHECKING:
    from ...telemetry.effects import EffectHandle, StoreMutationLabel
    from ..checkpoints import ConversationEntry
    from ._log import _DetachedLogState
    from ._store import ConversationStore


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

    def after_persisted(self) -> None:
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

    def after_persisted(self) -> None:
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

    def after_persisted(self) -> None:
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
    callback: Callable[[], None] | None = None

    def apply(self, store: Any) -> Any:
        return store.append_client_delivery(
            self.delivery_id,
            self.method,
            self.status,
            self.outcome,
            message=self.message,
            accepted_message=self.accepted_message,
        )

    def after_persisted(self) -> None:
        if self.callback is not None:
            self.callback()


@dataclass(frozen=True, slots=True, kw_only=True)
class _DeliverClientSteeringCommand(_StoreMutationCommand):
    claim: Any
    require_active: Callable[[], None]
    consume: Callable[[], None]

    def apply(self, store: Any) -> None:
        store._deliver_client_steering(self.claim, self.require_active)

    def after_persisted(self) -> None:
        self.consume()


@dataclass(frozen=True, slots=True, kw_only=True)
class _DropClientSteeringCommand(_StoreMutationCommand):
    queued: tuple[Any, ...]
    reason: Any
    consume: Callable[[], None]

    def apply(self, store: Any) -> Any:
        with store._append_lock():
            return store._drop_client_steering_unlocked(self.queued, self.reason)

    def after_persisted(self) -> None:
        self.consume()


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendWakeStartCommand(_StoreMutationCommand):
    data: dict[str, Any]

    def apply(self, store: Any) -> Any:
        return store._append_row("warning", self.data)


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendTurnEndCommand(_StoreMutationCommand):
    data: dict[str, Any]
    inbox_message_ids: tuple[str, ...]

    def apply(self, store: Any) -> None:
        if not self.inbox_message_ids:
            store._append_row("turn_end", self.data)
            return
        store.append_many([
            ("warning", {
                "kind": "turn_inbox_delivery",
                "message": "inbox delivery completed by this turn",
                "turn_id": self.data["turn_id"],
                "message_ids": list(self.inbox_message_ids),
            }),
            ("turn_end", self.data),
        ])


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
        return store._commit_delivery_input(self.item)


@dataclass(frozen=True, slots=True, kw_only=True)
class _StageDeliveryRequestCommand(_StoreMutationCommand):
    notification_budget: int | None
    token_counter: Any
    notification_selector: Any
    notification_context: Any
    ignore_prompts: bool = False
    prefer_question_answer: bool = False
    include_update_digest: bool = False

    def apply(self, store: Any) -> Any:
        return store._stage_delivery_request(
            self.notification_budget,
            self.token_counter,
            self.notification_selector,
            self.notification_context,
            self.ignore_prompts,
            self.prefer_question_answer,
            self.include_update_digest,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _AcknowledgeStagedDeliveryCommand(_StoreMutationCommand):
    prompt_id: str | None
    notification_ids: tuple[str, ...]

    def apply(self, store: Any) -> Any:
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
            resume=self.resume,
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
        from ...protocol.types import Message, MessageRole, TextContent
        from ._pending_prompts import PENDING_PROMPT_ID_METADATA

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
        from ...protocol.types import Message, MessageRole, TextContent
        from ...runtime.approval_recovery import recover_store_approvals
        from ..approval import canceled_result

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

    def apply(self, store: Any) -> None:
        store.finish_agent_child(self.marker_key)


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


_STORE_EFFECT_LABELS: dict[type[_StoreMutationCommand], StoreMutationLabel] = {
    _RefreshCommand: "refresh",
    _BranchOperationCommand: "branch_operation",
    _AppendMessageCommand: "append_message",
    _AppendMessageWithApprovalsCommand: "append_message_with_approvals",
    _AppendChildRunStartedCommand: "append_child_run_started",
    _AppendApprovalHistoryCommand: "append_approval_history",
    _AppendClientDeliveryCommand: "append_client_delivery",
    _DeliverClientSteeringCommand: "deliver_client_steering",
    _DropClientSteeringCommand: "drop_client_steering",
    _AppendWakeStartCommand: "append_wake_start",
    _AppendTurnEndCommand: "append_turn_end",
    _RecordNotificationDeliveryCommand: "record_notification_delivery",
    _PresentNotificationsCommand: "present_notifications",
    _WarmStepDeliveryCommand: "warm_step_delivery",
    _CommitDeliveryInputCommand: "commit_delivery_input",
    _StageDeliveryRequestCommand: "stage_delivery_request",
    _AcknowledgeStagedDeliveryCommand: "acknowledge_staged_delivery",
    _AdmitStepDeliveryTerminalCommand: "admit_step_delivery_terminal",
    _SettleStepDeliveryTerminalCommand: "settle_step_delivery_terminal",
    _DrainStepDeliveryTerminalCommand: "drain_step_delivery_terminal",
    _AcceptExplicitFinishCommand: "accept_explicit_finish",
    _CancelExplicitChildCommand: "cancel_explicit_child",
    _ExplicitFinishReportCommand: "explicit_finish_report",
    _TerminalTransitionCommand: "terminal_transition",
    _IdleNudgeEligibleCommand: "idle_nudge_eligible",
    _ResolveApprovalCommand: "resolve_approval",
    _SetBashCwdCommand: "set_bash_cwd",
    _MarkAgentCanceledCommand: "mark_agent_cancelled",
    _AllocateAgentIndexCommand: "allocate_agent_index",
    _RegisterAgentChildCommand: "register_agent_child",
    _CheckpointExternalChildCommand: "checkpoint_external_child",
    _SelectChildAccountsCommand: "select_child_accounts",
    _SwitchChildModelCommand: "switch_child_model",
    _RecordProviderSwitchCommand: "record_provider_switch",
    _RecordWorktreeStateCommand: "record_worktree_state",
    _ChildTurnsCommand: "child_turns",
    _ReserveQuestionSettlementCommand: "reserve_question_settlement",
    _ChildQuestionsCommand: "child_questions",
    _ChildActivityCommand: "child_activity",
    _ChildSuspensionCommand: "child_suspension",
    _RepairChildInterruptionCommand: "repair_child_interruption",
    _CloseChildApprovalHistoryCommand: "close_child_approval_history",
    _AppendAgentNotificationIfAbsentCommand: "append_agent_notification_if_absent",
    _AppendChildRecoveredCommand: "append_child_recovered",
    _FinishAgentChildCommand: "finish_agent_child",
    _FinishAgentParentCommand: "finish_agent_parent",
    _EnsureTurnLimitHandoffCommand: "ensure_turn_limit_handoff",
    _FinishAgentLifecycleCommand: "finish_agent_lifecycle",
    _UpdateAgentLifecycleResultCommand: "update_agent_lifecycle_result",
    _AppendPendingPromptCommand: "append_pending_prompt",
}


@dataclass(slots=True)
class _StoreEffect:
    handle: EffectHandle
    committed: bool = False
    submission_failed: bool = False
    retried: bool = False


class _MutationCancellation:
    def __init__(self, context: object | None = None) -> None:
        self.context = context
        self.cancelled = threading.Event()
        self.write_started = threading.Event()
        self._lock = threading.Lock()

    def abort_before_write(self) -> bool:
        with self._lock:
            if self.write_started.is_set():
                return False
            self.cancelled.set()
            return True

    def begin_write(self) -> None:
        with self._lock:
            if self.cancelled.is_set():
                raise asyncio.CancelledError
            self.write_started.set()

    def is_set(self) -> bool:
        return self.cancelled.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self.cancelled.wait(timeout)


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
    effect: _StoreEffect | None = None,
) -> ResultT:
    """Submit one durable mutation and enforce its cancellation policy."""
    cancellation = _MutationCancellation(worker_context)
    if before_submit is not None:
        try:
            before_submit()
        except BaseException:
            if effect is not None:
                effect.submission_failed = True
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
            effect.submission_failed = True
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
            command.after_persisted()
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

    async def _before_committed_install(self: ConversationStore) -> None:
        """Test seam after durability and before resident installation."""

    async def _finish_submitted_mutation(
        self: ConversationStore,
        command: ConversationMutation[Any],
        outcome: _SubmittedMutationOutcome,
        baseline: _ResidentMutationBaseline,
        effect: _StoreEffect | None = None,
    ) -> CommittedDelta[Any]:
        if effect is not None and not effect.committed and outcome.error is None and outcome.delta is not None:
            from ...telemetry.effects import StoreCommitted

            delta = outcome.delta
            effect.committed = True
            effect.handle.finish(StoreCommitted(
                "success", delta.generation_before, delta.generation_after,
                len(delta.committed_entries), delta.duplicate,
            ))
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
            command.after_persisted()
        return outcome.delta

    async def _commit_async_unlocked(
        self: ConversationStore,
        command: ConversationMutation[Any],
        expected_generation: int,
        effect: _StoreEffect | None = None,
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

    async def _commit_address_async(
        self: ConversationStore, command: ConversationMutation[Any]
    ) -> CommittedDelta[Any]:
        self._address_commit_waiters += 1
        self._address_commit_queued()
        try:
            async with self._async_write_lock:
                return await self._commit_async_unlocked(
                    command, self.conversation_generation
                )
        finally:
            self._address_commit_waiters -= 1

    async def _commit_storage_command(
        self: ConversationStore, command: _StoreMutationCommand
    ) -> Any:
        # Telemetry reaches the tool registry; keep it out of store initialization.
        from ...telemetry.effects import (
            StoreCancelledBeforeSubmission,
            StoreEffectSpec,
            StoreNoCommitFailed,
        )
        from ...telemetry.final_body import begin_current_effect, current_effect_link

        label = _STORE_EFFECT_LABELS.get(type(command)) if current_effect_link() is not None else None
        effect = _StoreEffect(begin_current_effect(StoreEffectSpec("store", "mutation", label))) if label is not None else None
        entered = False
        try:
            async with self._async_write_lock:
                entered = True
                return await self._commit_storage_command_unlocked(command, effect)
        except BaseException as exc:
            if effect is not None and not effect.committed:
                if not entered and isinstance(exc, asyncio.CancelledError):
                    effect.handle.finish(StoreCancelledBeforeSubmission("cancelled"))
                else:
                    failure: Literal["submission", "generation_conflict", "mutation"]
                    if effect.retried or isinstance(exc, ConversationGenerationConflict):
                        failure = "generation_conflict"
                    elif effect.submission_failed:
                        failure = "submission"
                    else:
                        failure = "mutation"
                    effect.handle.finish(StoreNoCommitFailed("failed", failure))
            raise

    async def _commit_storage_command_unlocked(
        self: ConversationStore, command: _StoreMutationCommand, effect: _StoreEffect | None = None,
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
                effect.retried = True
            if self.conversation_generation != resident_generation:
                command = replace(
                    command,
                    baseline_count=len(self._resident_rows.rows),
                    baseline_digest=self._entry_prefix_digest,
                    baseline_patch=_snapshot_patch_fields(
                        self, command.patch_fields
                    ),
                )
            delta = await self._commit_async_unlocked(
                replace(command, accept_external_generation=True),
                self.conversation_generation,
                effect,
            )
        return delta.result

    async def _refresh_off_loop(self: ConversationStore) -> None:
        await self._commit_storage_command(
            _RefreshCommand(accept_external_generation=True)
        )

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
        notification_context: Any,
        *,
        ignore_prompts: bool = False,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
    ) -> Any:
        return await self._commit_storage_command(
            _StageDeliveryRequestCommand(
                notification_budget=notification_budget,
                token_counter=token_counter,
                notification_selector=notification_selector,
                notification_context=notification_context,
                ignore_prompts=ignore_prompts,
                prefer_question_answer=prefer_question_answer,
                include_update_digest=include_update_digest,
            )
        )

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
