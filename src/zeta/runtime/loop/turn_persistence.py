"""Persist completed and interrupted agent-turn state."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from uuid import uuid4

from ...agent.durable import durable_message
from ...agent.receipt import finalize_agent_results
from ...protocol.types import (
    ASSISTANT_RESPONSE_ABORTED,
    ASSISTANT_RESPONSE_FAILED,
    ASSISTANT_RESPONSE_STATE,
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    ContentBlock,
    ErrorInfo,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    harness_notice,
)
from ...providers.stream_diagnostics import fd_diagnostics
from ...telemetry.fact_versions import decision
from ...telemetry.facts import Decision, Kind, LinkFact, Result
from ._completion import InferenceObservation
from .empty_turn import annotate_turn_metadata

if TYPE_CHECKING:
    from .agent import AgentLoop


class TurnPersistenceMixin:
    """Own provider metadata and partial-turn durability."""

    _turn_inference: InferenceObservation | None = None

    def _reset_turn_annotations(self: AgentLoop) -> None:
        """Clear the provider facts of the previous model step before a new one starts."""
        self._turn_stop_reason = None
        self._turn_output_tokens = None
        self._turn_provider_retry_records = []
        self._turn_inference = None

    def _observe_inference(self: AgentLoop) -> InferenceObservation:
        """Open this step's model-call observation; its timing annotates the step's rows."""
        self._turn_inference = InferenceObservation()
        return self._turn_inference

    def _finalize_tool_results(
        self: AgentLoop,
        calls: Sequence[ToolCall],
        slots: Sequence[ToolResult | None],
    ) -> list[ToolResult]:
        try:
            results = finalize_agent_results(self, calls, slots)
        finally:
            for call in calls:
                self.store.complete_pending_approval_execution(call.id)
        self._publish_cwd_recovery()
        return results

    def _run_tool_post_effects(self: AgentLoop, call: ToolCall, result: ToolResult) -> None:
        if self.hooks is not None:
            self.hooks.post_tool(call.name, result.content)
        self._publish_cwd_recovery()

    async def _append_hook_notice(self: AgentLoop, label: str, text: str, event: str) -> None:
        """Give hook feedback to the model as zeta guidance, never as user text, and show it."""
        message = harness_notice(label, text, event=event)
        entry = await self._append_turn_message(message)
        self._publish_background_event(StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={"kind": "harness_notice", "notification_id": entry.id, "text": message.content[0].text},
            row_seq=entry.seq,
        ))

    def _publish_hook_diagnostic(self: AgentLoop, text: str) -> None:
        """Show a hook diagnostic live on every surface; it is not stored and not model context."""
        self._publish_background_event(StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={"kind": "hook_notice", "notification_id": f"hook-notice:{uuid4().hex}", "text": text},
        ))

    async def _begin_hook_turn(self: AgentLoop) -> None:
        if self.hooks is None:
            return
        for source, context in await self.hooks.begin_turn():
            await self._append_hook_notice(
                f"session_start hook context from {source}", context, "hook_session_context"
            )

    async def _apply_post_tool_feedback(self: AgentLoop) -> None:
        if self.hooks is None:
            return
        for tool, reason in await self.hooks.take_post_tool_feedback():
            await self._append_hook_notice(
                "post_tool hook",
                f"`{tool[:128]}` already ran and its result stands; this feedback does not "
                f"undo it. The hook reports: {reason}",
                "hook_post_tool_block",
            )

    def _publish_cwd_recovery(self: AgentLoop) -> None:
        for removed, fallback in self.tool_registry.take_cwd_recovery_notices():
            self.store.append_message(
                harness_notice(
                    "shell cwd",
                    f"{removed} was removed; continuing in {fallback}",
                    event="shell_cwd_recovered",
                )
            )

    def _annotate_current_turn(self: AgentLoop, message: Message) -> Message:
        """Apply provider metadata before any assistant message is persisted."""
        annotated = annotate_turn_metadata(
            message,
            stop_reason=self._turn_stop_reason,
            output_tokens=self._turn_output_tokens,
        )
        metadata = dict(annotated.metadata)
        model = getattr(self.backend, "model", None)
        if model:
            metadata["model"] = model
        account_context = getattr(self, "account_context", None)
        if account_context is not None and account_context.active_provider is not None:
            metadata["account_provider"] = account_context.active_provider
            metadata["account_switch_sequence"] = account_context.switch_sequence
        timing = None if self._turn_inference is None else self._turn_inference.request_timing()
        if timing is not None:
            metadata["request_timing"] = timing
        if metadata != annotated.metadata:
            annotated = Message(
                annotated.role,
                annotated.content,
                tool_result=annotated.tool_result,
                metadata=metadata,
            )
        if not self._turn_provider_retry_records:
            return annotated
        metadata = dict(annotated.metadata)
        metadata["provider_retries"] = [
            dict(record) for record in self._turn_provider_retry_records
        ]
        return Message(
            annotated.role,
            annotated.content,
            tool_result=annotated.tool_result,
            metadata=metadata,
        )

    def _persist_partial(
        self: AgentLoop,
        partial_blocks: list[ContentBlock],
        assistant_message: Message | None,
        *,
        failure: ErrorInfo | None = None,
    ) -> None:
        if assistant_message is None:
            durable_blocks = [
                block
                for block in partial_blocks
                if not isinstance(block, ThinkingContent)
                or not block.text
                or block.signature
            ]
            if not durable_blocks and failure is None:
                return
            assistant_message = Message(MessageRole.ASSISTANT, durable_blocks)
        assistant_message = self._annotate_current_turn(assistant_message)
        metadata = dict(assistant_message.metadata)
        metadata[ASSISTANT_RESPONSE_STATE] = (
            ASSISTANT_RESPONSE_FAILED
            if failure is not None
            else ASSISTANT_RESPONSE_ABORTED
        )
        if failure is not None:
            metadata[FAILED_TURN_MARKER] = True
            metadata[FAILED_TURN_ERROR] = failure.to_dict()
            metadata["fd_diagnostics"] = fd_diagnostics()
        assistant_message = Message(
            assistant_message.role,
            assistant_message.content,
            tool_result=assistant_message.tool_result,
            metadata=metadata,
        )
        self.store.append_message(durable_message(assistant_message))

    def _persist_partial_with_cancelled_tools(
        self: AgentLoop,
        partial_blocks: list[ContentBlock],
        assistant_message: Message | None,
        *,
        failure: ErrorInfo | None = None,
    ) -> None:
        self._persist_partial(partial_blocks, assistant_message, failure=failure)
        blocks = (
            assistant_message.content
            if assistant_message is not None
            else partial_blocks
        )
        calls = [
            block.tool_call for block in blocks if isinstance(block, ToolUseContent)
        ]
        results = self._finalize_tool_results(calls, [None] * len(calls))
        for result in results:
            if result.is_canceled:
                decision(self.capture_recorder, Kind.TOOL, Decision.CANCEL_PERSISTED, result=Result.CANCELLED,
                         link=LinkFact('tool', result.tool_call_id))
