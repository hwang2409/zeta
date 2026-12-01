"""Run durable tool approval and the optional pre-execution hook."""

from __future__ import annotations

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
            # Ephemeral approvals do not need a store read. Durable approvals
            # need the log-synced pre-check to see a resolution written through
            # another store instance.
            already_decided = (
                persist_request
                and await self.policy.durable_decision(tool_call.id) is not None
            )
            will_ask = (
                not already_decided
                and await self.policy.decide_async(capability) is ApprovalDecision.ASK
            )
            slot_acquired = await self.policy.acquire_approval_slot() if will_ask else False
            decision: ApprovalDecision | None = None
            asked_at: float | None = None

            def announce_pending() -> None:
                nonlocal asked_at
                # A listener may resolve or abort synchronously on this event.
                asked_at = time.monotonic()
                if lifecycle is not None:
                    lifecycle("approval_start")
                span.approval_requested(decision=ApprovalDecision.ASK.value)

            try:
                authorize = self.policy.authorize
                parameters = inspect.signature(authorize).parameters
                kwargs: dict[str, object] = {}
                if not persist_request and "persist_request" in parameters:
                    kwargs["persist_request"] = False
                if execution_token is not None and "execution_token" in parameters:
                    kwargs["execution_token"] = execution_token
                if capability is not None and "capability" in parameters:
                    kwargs["capability"] = capability
                if "on_pending" in parameters:
                    kwargs["on_pending"] = announce_pending
                elif will_ask:
                    announce_pending()
                decision = await authorize(tool_call, signal, **kwargs)
                if asked_at is not None or already_decided:
                    approval_origin = "user"
            except Exception as exc:  # noqa: BLE001 - report approval failures
                return done(ToolResult(
                    tool_call.id, f"approval failed: {exc}", True
                ))
            finally:
                if asked_at is not None:
                    span.approval_resolved(
                        decision=None if decision is None else str(decision),
                        duration=round((time.monotonic() - asked_at) * 1000),
                    )
                    if lifecycle is not None:
                        lifecycle("approval_end")
                if slot_acquired:
                    self.policy.release_approval_slot()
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
