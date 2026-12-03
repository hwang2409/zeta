"""Run durable tool approval and the optional pre-execution hook."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass

from ..core.abort import AbortSignal
from ..core.approval import (
    ApprovalCapability,
    ApprovalDecision,
    ApprovalOrigin,
    ApprovalPolicy,
    canceled_result,
)
from ..protocol.types import ToolCall, ToolResult
from ..telemetry import SpanHandle

_NO_SPAN = SpanHandle()

ApprovalHook = Callable[
    [str, dict[str, object]], bool | str | Awaitable[bool | str] | None
]
AdvanceGeneration = Callable[[AbortSignal], AbortSignal]


@dataclass(frozen=True, slots=True)
class ApprovalGateResult:
    result: ToolResult | None
    signal: AbortSignal
    origin: ApprovalOrigin

    def __iter__(self) -> Iterator[object]:
        yield self.result
        yield self.signal


@dataclass(slots=True)
class _ApprovalLifecycle:
    sink: Callable[[str], None] | None
    span: SpanHandle
    asked_at: float | None = None
    decision: ApprovalDecision | None = None

    def pending(self) -> None:
        # A listener may resolve or abort synchronously on this event.
        self.asked_at = time.monotonic()
        if self.sink is not None:
            self.sink("approval_start")
        self.span.approval_requested(decision=ApprovalDecision.ASK.value)

    def finish(self) -> None:
        if self.asked_at is None:
            return
        self.span.approval_resolved(
            decision=None if self.decision is None else str(self.decision),
            duration=round((time.monotonic() - self.asked_at) * 1000),
        )
        if self.sink is not None:
            self.sink("approval_end")


@dataclass(slots=True)
class ApprovalGate:
    """Run durable approval and the optional pre-execution hook."""

    policy: ApprovalPolicy | None
    hook: ApprovalHook | None

    async def request_external_approval(
        self, tool_call: ToolCall, signal: asyncio.Event, lifecycle: Callable[[str], None],
    ) -> ApprovalDecision | None:
        """Settle a fresh, non-executable approval without rules, hooks or grants."""
        if self.policy is None:
            raise ValueError("external approval requires a durable policy")
        publication = _ApprovalLifecycle(lifecycle, _NO_SPAN)
        try:
            publication.decision = await self.policy.authorize(
                tool_call, signal, capability=None, on_pending=publication.pending,
            )
        finally:
            publication.finish()
        if signal.is_set() and publication.decision is not ApprovalDecision.DENY:
            return None
        return publication.decision

    async def run(
        self,
        tool_call: ToolCall,
        arguments: dict[str, object],
        signal: AbortSignal,
        advance_generation: AdvanceGeneration,
        lifecycle: Callable[[str], None] | None = None,
        *,
        skip_approval: bool = False,
        persist_request: bool = True,
        execution_token: str | None = None,
        capability: ApprovalCapability,
        span: SpanHandle | None = None,
    ) -> ApprovalGateResult:
        execution_signal = signal
        span = span or _NO_SPAN
        approval_origin: ApprovalOrigin = "automatic"

        def done(result: ToolResult | None, signal: AbortSignal | None = None) -> ApprovalGateResult:
            return ApprovalGateResult(
                result, execution_signal if signal is None else signal, approval_origin
            )
        if self.policy is not None and not skip_approval:
            publication = _ApprovalLifecycle(lifecycle, span)

            def mark_resolved() -> None:
                nonlocal approval_origin
                approval_origin = "user"

            try:
                decision = publication.decision = await self.policy.authorize(
                    tool_call, signal, persist_request=persist_request,
                    execution_token=execution_token, capability=capability,
                    on_pending=publication.pending, on_resolved=mark_resolved,
                )
                if publication.asked_at is not None:
                    mark_resolved()
            except Exception as exc:  # noqa: BLE001 - report approval failures
                return done(ToolResult(
                    tool_call.id, f"approval failed: {exc}", True
                ))
            finally:
                publication.finish()
            if decision is None:
                return done(canceled_result(tool_call.id))
            if signal.is_set():
                durable_decision = await self.policy.durable_decision(tool_call.id)
                if durable_decision == ApprovalDecision.DENY.value:
                    return done(ToolResult(
                        tool_call.id, "tool execution denied", True
                    ))
                if durable_decision != ApprovalDecision.ALLOW.value:
                    return done(canceled_result(tool_call.id))
                execution_signal = advance_generation(signal)
                if execution_signal.is_set():
                    return done(canceled_result(tool_call.id))
            if decision is ApprovalDecision.DENY:
                message = "tool execution denied"
                denial_reason = getattr(self.policy, "denial_reason", None)
                if callable(denial_reason):
                    reason = denial_reason(tool_call.id)
                    if reason:
                        message = f"{message}: {reason}"
                return done(ToolResult(tool_call.id, message, True))
        if self.hook is None:
            if signal.is_set() and execution_signal is signal:
                return done(canceled_result(tool_call.id))
            return done(None)
        try:
            allowed = self.hook(tool_call.name, arguments)
            if inspect.isawaitable(allowed):
                allowed = await allowed
        except Exception as exc:  # noqa: BLE001 - report hook failures
            return done(ToolResult(
                tool_call.id, f"pre-execution hook failed: {exc}", True
            ))
        if isinstance(allowed, str):
            return done(ToolResult(tool_call.id, allowed, True))
        if allowed is False:
            return done(ToolResult(
                tool_call.id, "tool execution denied by hook", True
            ))
        if signal.is_set() and execution_signal is signal:
            return done(canceled_result(tool_call.id))
        return done(None)
