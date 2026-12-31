"""Run durable tool approval and the optional pre-execution hook."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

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


def _denied(tool_call_id: str, reason: str | None) -> ToolResult:
    message = f"tool execution denied: {reason}" if reason else "tool execution denied"
    return ToolResult(tool_call_id, message, True)


@dataclass(frozen=True, slots=True)
class ApprovalGateResult:
    result: ToolResult | None
    signal: AbortSignal
    origin: ApprovalOrigin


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
        warning: str | None = None,
        span: SpanHandle | None = None,
        floor: str = "allow", check: Callable[[], bool] | None = None,
    ) -> ApprovalGateResult:
        outcome = await self.authorize(
            tool_call, signal, advance_generation, lifecycle,
            skip_approval=skip_approval, persist_request=persist_request,
            execution_token=execution_token, capability=capability, warning=warning, span=span, floor=floor, check=check,
        )
        if outcome.result is not None:
            return outcome
        if check is not None and not check():
            return replace(outcome, result=_denied(tool_call.id, "delivery tool policy changed"))
        result = await self.run_hook(tool_call, arguments, outcome.signal)
        return replace(outcome, result=result) if result is not None else outcome

    async def authorize(
        self,
        tool_call: ToolCall,
        signal: AbortSignal,
        advance_generation: AdvanceGeneration,
        lifecycle: Callable[[str], None] | None = None,
        *,
        skip_approval: bool = False,
        persist_request: bool = True,
        execution_token: str | None = None,
        capability: ApprovalCapability,
        warning: str | None = None,
        span: SpanHandle | None = None,
        floor: str = "allow", check: Callable[[], bool] | None = None,
    ) -> ApprovalGateResult:
        execution_signal = signal
        span = span or _NO_SPAN
        approval_origin: ApprovalOrigin = "automatic"

        def done(result: ToolResult | None, signal: AbortSignal | None = None) -> ApprovalGateResult:
            return ApprovalGateResult(
                result, execution_signal if signal is None else signal, approval_origin
            )
        if floor == "deny" or (floor == "ask" and self.policy is None) or (check is not None and not check()):
            return done(_denied(tool_call.id, "delivery tool policy"))
        skip_approval = skip_approval and floor != "ask"
        if self.policy is not None and skip_approval:
            denied = await self.policy.explicit_deny(capability)
            if denied is not None:
                return done(_denied(tool_call.id, denied.reason))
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
                    **({"warning": warning} if warning is not None else {}),
                    **({"force_ask": floor == "ask", "check": check} if check is not None else {}),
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
                denial_reason = getattr(self.policy, "denial_reason", None)
                reason = denial_reason(tool_call.id) if callable(denial_reason) else None
                return done(_denied(tool_call.id, reason))
        if execution_signal.is_set():
            return done(canceled_result(tool_call.id))
        return done(None)

    async def run_hook(
        self, tool_call: ToolCall, arguments: dict[str, object], signal: AbortSignal,
    ) -> ToolResult | None:
        if self.hook is not None:
            try:
                allowed = self.hook(tool_call.name, arguments)
                if inspect.isawaitable(allowed):
                    allowed = await allowed
            except Exception as exc:  # noqa: BLE001 - report hook failures
                return ToolResult(tool_call.id, f"pre-execution hook failed: {exc}", True)
            if isinstance(allowed, str):
                return ToolResult(tool_call.id, allowed, True)
            if allowed is False:
                return ToolResult(tool_call.id, "tool execution denied by hook", True)
        if signal.is_set():
            return canceled_result(tool_call.id)
        return None
