"""Observe one mapped store command from lock admission to durable outcome."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ....telemetry.effects import (
    StoreCancelledBeforeSubmission,
    StoreCommitted,
    StoreEffectSpec,
    StoreNoCommitFailed,
)
from ....telemetry.final_body import begin_current_effect, current_effect_link
from ...checkpoints.mutation import ConversationGenerationConflict
from .. import _async_writes

if TYPE_CHECKING:
    from ....telemetry.effects import EffectHandle, StoreMutationLabel
    from ...checkpoints.mutation import CommittedDelta


_STORE_EFFECT_LABELS: dict[type[_async_writes._StoreMutationCommand], StoreMutationLabel] = {
    _async_writes._RefreshCommand: "refresh",
    _async_writes._BranchOperationCommand: "branch_operation",
    _async_writes._AppendMessageCommand: "append_message",
    _async_writes._AppendMessageWithApprovalsCommand: "append_message_with_approvals",
    _async_writes._AppendChildRunStartedCommand: "append_child_run_started",
    _async_writes._AppendApprovalHistoryCommand: "append_approval_history",
    _async_writes._AppendClientDeliveryCommand: "append_client_delivery",
    _async_writes._DeliverClientSteeringCommand: "deliver_client_steering",
    _async_writes._DropClientSteeringCommand: "drop_client_steering",
    _async_writes._AppendWakeStartCommand: "append_wake_start",
    _async_writes._BeginWakeOccurrenceCommand: "begin_wake_occurrence",
    _async_writes._RecoverWakeOccurrencesCommand: "recover_wake_occurrences",
    _async_writes._WakeNotificationStateCommand: "wake_notification_state",
    _async_writes._AppendTurnEndCommand: "append_turn_end",
    _async_writes._RecordNotificationDeliveryCommand: "record_notification_delivery",
    _async_writes._PresentNotificationsCommand: "present_notifications",
    _async_writes._WarmStepDeliveryCommand: "warm_step_delivery",
    _async_writes._CommitDeliveryInputCommand: "commit_delivery_input",
    _async_writes._StageDeliveryRequestCommand: "stage_delivery_request",
    _async_writes._AcknowledgeStagedDeliveryCommand: "acknowledge_staged_delivery",
    _async_writes._AdmitStepDeliveryTerminalCommand: "admit_step_delivery_terminal",
    _async_writes._SettleStepDeliveryTerminalCommand: "settle_step_delivery_terminal",
    _async_writes._DrainStepDeliveryTerminalCommand: "drain_step_delivery_terminal",
    _async_writes._AcceptExplicitFinishCommand: "accept_explicit_finish",
    _async_writes._CancelExplicitChildCommand: "cancel_explicit_child",
    _async_writes._ExplicitFinishReportCommand: "explicit_finish_report",
    _async_writes._TerminalTransitionCommand: "terminal_transition",
    _async_writes._IdleNudgeEligibleCommand: "idle_nudge_eligible",
    _async_writes._ResolveApprovalCommand: "resolve_approval",
    _async_writes._SetBashCwdCommand: "set_bash_cwd",
    _async_writes._MarkAgentCanceledCommand: "mark_agent_cancelled",
    _async_writes._AllocateAgentIndexCommand: "allocate_agent_index",
    _async_writes._ReserveChildSpawnOperationCommand: "allocate_agent_index",
    _async_writes._EnsureReservedChildDirectoryCommand: "allocate_agent_index",
    _async_writes._RegisterAgentChildCommand: "register_agent_child",
    _async_writes._CheckpointExternalChildCommand: "checkpoint_external_child",
    _async_writes._SelectChildAccountsCommand: "select_child_accounts",
    _async_writes._SwitchChildModelCommand: "switch_child_model",
    _async_writes._RecordProviderSwitchCommand: "record_provider_switch",
    _async_writes._RecordWorktreeStateCommand: "record_worktree_state",
    _async_writes._ChildTurnsCommand: "child_turns",
    _async_writes._ReserveQuestionSettlementCommand: "reserve_question_settlement",
    _async_writes._ChildQuestionsCommand: "child_questions",
    _async_writes._ChildActivityCommand: "child_activity",
    _async_writes._ChildSuspensionCommand: "child_suspension",
    _async_writes._RepairChildInterruptionCommand: "repair_child_interruption",
    _async_writes._CloseChildApprovalHistoryCommand: "close_child_approval_history",
    _async_writes._AppendAgentNotificationIfAbsentCommand: "append_agent_notification_if_absent",
    _async_writes._AppendChildRecoveredCommand: "append_child_recovered",
    _async_writes._FinishAgentChildCommand: "finish_agent_child",
    _async_writes._FinishAgentParentCommand: "finish_agent_parent",
    _async_writes._EnsureTurnLimitHandoffCommand: "ensure_turn_limit_handoff",
    _async_writes._FinishAgentLifecycleCommand: "finish_agent_lifecycle",
    _async_writes._UpdateAgentLifecycleResultCommand: "update_agent_lifecycle_result",
    _async_writes._AppendPendingPromptCommand: "append_pending_prompt",
}


@dataclass(slots=True)
class StoreMutationEffect:
    _handle: EffectHandle
    _committed: bool = False
    _submission_failed: bool = False
    _retried: bool = False

    def submission_failed(self) -> None:
        self._submission_failed = True

    def retrying(self) -> None:
        self._retried = True

    def committed(self, delta: CommittedDelta[Any]) -> None:
        if not self._committed:
            self._committed = True
            self._handle.finish(StoreCommitted(
                "success", delta.generation_before, delta.generation_after,
                len(delta.committed_entries), delta.duplicate,
            ))

    def _failed(self, exc: BaseException, *, entered: bool) -> None:
        if self._committed:
            return
        if not entered and isinstance(exc, asyncio.CancelledError):
            self._handle.finish(StoreCancelledBeforeSubmission("cancelled"))
            return
        failure: Literal["submission", "generation_conflict", "mutation"]
        if self._retried or isinstance(exc, ConversationGenerationConflict):
            failure = "generation_conflict"
        elif self._submission_failed:
            failure = "submission"
        else:
            failure = "mutation"
        self._handle.finish(StoreNoCommitFailed("failed", failure))


async def observe_storage_command[Result](
    lock: asyncio.Lock,
    command: _async_writes._StoreMutationCommand,
    commit: Callable[[_async_writes._StoreMutationCommand, StoreMutationEffect | None], Awaitable[Result]],
) -> Result:
    label = _STORE_EFFECT_LABELS.get(type(command)) if current_effect_link() is not None else None
    effect = StoreMutationEffect(begin_current_effect(StoreEffectSpec("store", "mutation", label))) if label is not None else None
    entered = False
    try:
        async with lock:
            entered = True
            return await commit(command, effect)
    except BaseException as exc:
        if effect is not None:
            effect._failed(exc, entered=entered)
        raise
