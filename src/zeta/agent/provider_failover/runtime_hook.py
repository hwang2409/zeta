"""The runtime's one hook into recovery from a provider failure (ZETA-630 S3).

``AgentLoop`` calls ``provider_recovery`` when a provider call failed for good. A
child with failover first runs Deciding for a limit, a refused login, or an
unavailable model; a commit redispatches through the new backend. With no
target, a background child wakes its parent once and waits (Waiting): it decides
again when the pool wakes or the earliest pool mark ends, and never retries the
refused account before Deciding. A root session with failover (``root``) runs the
same Deciding on its own account context; with no target a logged-out user turn waits for
the pool the same way. Otherwise a retryable failure suspends the child for
provider recovery, as before.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from ...protocol.terminal_error import MODEL_NOT_FOUND
from ...protocol.types import ErrorInfo, StreamEvent, StreamEventType
from .engine import Cause

if TYPE_CHECKING:
    from ...providers.completion import CompletionRetryBudget
    from ..conversation_channel import HoldWake
    from . import ChildFailover, SwitchOutcome
    from .root import RootFailover

# the Waiting notice's hold ``limit`` per cause (a usage limit holds in the provider instead)
_WAIT_LIMITS = {"account_limit": "subscription", "login_required": "login", "model_unavailable": "model"}


@dataclass(frozen=True, slots=True)
class Recovery:
    events: Callable[..., AsyncIterator[StreamEvent]]
    redispatch: Literal["account", "provider"]


def failover_cause(error: ErrorInfo, source: object) -> Cause | None:
    """The failover cause of one final provider failure; None for every other failure."""
    if error.code == "subscription_limit":
        return "account_limit"
    if error.code == MODEL_NOT_FOUND:
        return "model_unavailable"
    from ...resident.backend import provider_failure_cause

    cause = provider_failure_cause(source if isinstance(source, BaseException) else error)
    return "login_required" if cause is not None and cause.code == "logged_out" else None


async def provider_recovery(
    loop: Any, budget: CompletionRetryBudget | None, error: ErrorInfo, source: object,
) -> Recovery | None:
    owner = getattr(loop, "_child_run_owner", None)
    root: RootFailover | None = getattr(loop, "root_failover", None)
    if root is not None and owner is None and (cause := failover_cause(error, source)) is not None:
        return await _root_recovery(root, budget, cause)
    hold_wake: HoldWake | None = getattr(owner, "hold_wake", None)
    failover = hold_wake.failover if hold_wake is not None else None
    cause = failover_cause(error, source) if failover is not None else None
    if cause is not None:
        assert hold_wake is not None and failover is not None
        stamp = failover.wake_stamp()
        outcome = await failover.attempt(cause, None)
        if outcome is not None and outcome.continues:
            await hold_wake.switched(outcome)
            return Recovery(_reset_only, "account")
        if (
            outcome is not None and outcome.record["reason"] == "exhausted"
            and owner.provider_recovery_enabled and await _waits(failover)
        ):
            return Recovery(partial(_wait_for_account, hold_wake, failover, cause, outcome, stamp), "account")
    if _recovers(owner, budget):
        assert budget is not None
        return Recovery(partial(_suspend, owner, budget), "provider")
    return None


async def _root_recovery(root: RootFailover, budget: CompletionRetryBudget | None, cause: Cause) -> Recovery | None:
    """A root's refusal: Deciding commits a target, or a logged-out user turn (one that holds) waits for the pool."""
    stamp = root.wake_stamp()
    outcome = await root.attempt(cause)
    if outcome is not None and outcome.state in ("moved", "switched"):
        return Recovery(partial(_announce, outcome.event), "account")
    # only a login can bring a refused account back: other refusals keep their error path (serve's model fallback)
    if (
        outcome is not None and outcome.state == "exhausted" and cause == "login_required"
        and budget is not None and budget.hold_rate_limit and root.can_wait()
    ):
        return Recovery(partial(_root_wait, root, cause, stamp), "account")
    return None


async def _announce(event: StreamEvent | None, *, reset: bool) -> AsyncIterator[StreamEvent]:
    async for reset_event in _reset_only(reset=reset):
        yield reset_event
    if event is not None:
        yield event


async def _root_wait(root: RootFailover, cause: Cause, stamp: object, *, reset: bool) -> AsyncIterator[StreamEvent]:
    """Waiting at a root: a held notice, then Deciding again on each pool wake or reset until a target runs."""
    from . import CAUSE_TEXT

    async for event in _reset_only(reset=reset):
        yield event
    while True:
        deadline, _known = await root.wait_bound()
        yield StreamEvent(StreamEventType.RETRY, data={
            "kind": "account_wait", "reason": cause, "until": deadline,
            "text": f"waiting for an account ({CAUSE_TEXT[cause]}); log in to resume",
        })
        await root.wait_for_pool(deadline, stamp)
        stamp = root.wake_stamp()
        # the refused account may serve again once the pool says so (a login, a mark clear, a reset)
        retried = await root.attempt(cause, exclude_held=False)
        if retried is not None and retried.continues:
            if retried.event is not None:
                yield retried.event
            return


def _recovers(owner: Any, budget: CompletionRetryBudget | None) -> bool:
    """A background child's retryable failure that outlived its retries suspends for provider recovery."""
    return (
        owner is not None and owner.provider_recovery_enabled and budget is not None
        and budget.exhausted and budget.first_failure_retryable and not budget.committed
    )


async def _waits(failover: ChildFailover) -> bool:
    return await asyncio.to_thread(failover.waits)


async def _reset_only(*, reset: bool) -> AsyncIterator[StreamEvent]:
    if reset:
        yield StreamEvent(StreamEventType.ASSISTANT_RESET)


async def _suspend(owner: Any, budget: CompletionRetryBudget, *, reset: bool) -> AsyncIterator[StreamEvent]:
    async for event in _reset_only(reset=reset):
        yield event
    await owner.provider_suspend(budget.first_failure_code, budget.failure_elapsed)


async def _wait_for_account(
    hold_wake: HoldWake, failover: ChildFailover, cause: Cause, outcome: SwitchOutcome, stamp: object, *,
    reset: bool,
) -> AsyncIterator[StreamEvent]:
    """Waiting: wake the parent once, then decide again on each pool wake or reset until a target runs."""
    from . import CAUSE_TEXT

    async for event in _reset_only(reset=reset):
        yield event
    deadline, known = await failover.wait_bound()
    await hold_wake.waiting(f"waiting for an account ({CAUSE_TEXT[cause]})")
    await hold_wake.publish_waiting(
        outcome, provider=failover.provider or "account", limit=_WAIT_LIMITS[cause], until=deadline, reset_known=known,
    )
    while True:
        await failover.wait_for_pool(deadline, stamp)
        stamp = failover.wake_stamp()
        # the refused account may serve again once the pool says so (a login, a mark clear, a reset)
        retried = await failover.attempt(cause, None, exclude_held=False)
        if retried is not None and retried.continues:
            # a move or a resume on the child's own account ends the wait: no longer held
            await hold_wake.switched(retried)
            return
        deadline, _known = await failover.wait_bound()
