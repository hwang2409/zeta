"""Observe only the branch selected by the approval owner."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from ...telemetry.facts import (
    ApprovalBinding,
    ApprovalScope,
    Decision,
    DecisionFact,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    PhaseFact,
    Result,
)

if TYPE_CHECKING:
    from . import ApprovalDecision, ApprovalPolicy


_OUTCOMES = {'ask': Result.ASK_REQUIRED, 'allow': Result.AUTHORIZED, 'deny': Result.REFUSED}


def approval_fact(policy, trigger: str, value, call_id: str | None, *,
                  binding: str = 'none', scoped: bool | None = False):
    recorder = policy.capture_recorder
    if recorder is not None:
        result = _OUTCOMES[value.value] if value is not None else Result.CANCELLED
        try:
            binding_kind = ApprovalBinding(binding)
        except ValueError:
            binding_kind = ApprovalBinding.OTHER
        op = recorder.begin_operation(Operation(Kind.APPROVAL))
        if call_id is not None:
            op.link(LinkFact('tool', call_id))
        op.decision(DecisionFact(Decision(trigger), binding=binding_kind,
                                 scope=ApprovalScope.OTHER if scoped is None else ApprovalScope.SCOPED if scoped else ApprovalScope.UNSCOPED))
        op.finish(OperationOutcome(Kind.APPROVAL, result))
    return value


async def observe_wait(
    policy: ApprovalPolicy, request_id: str,
    poll: Callable[[Callable[[], Awaitable[ApprovalDecision | None]]], Awaitable[ApprovalDecision | None]],
    abort_or_winner: Callable[[], Awaitable[ApprovalDecision | None]],
) -> ApprovalDecision | None:
    recorder = policy.capture_recorder
    if recorder is None:
        return await poll(abort_or_winner)
    operation = recorder.begin_operation(Operation(Kind.APPROVAL))
    operation.link(LinkFact('tool', request_id))
    start = operation.offset_ns()
    trigger = Decision.USER_RESOLUTION

    async def settle() -> ApprovalDecision | None:
        nonlocal trigger
        trigger = Decision.ABORT_RACE
        return await abort_or_winner()

    result = Result.FAILED
    try:
        resolved = await poll(settle)
        result = _OUTCOMES[resolved.value] if resolved is not None else Result.CANCELLED
        if resolved is not None or trigger is Decision.ABORT_RACE:
            operation.decision(DecisionFact(trigger))
        return resolved
    except asyncio.CancelledError:
        result = Result.CANCELLED
        raise
    finally:
        operation.phase(PhaseFact('wait', start, operation.offset_ns()))
        operation.finish(OperationOutcome(Kind.APPROVAL, result))
