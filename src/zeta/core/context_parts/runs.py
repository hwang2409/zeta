"""Steps every compaction run shares, and the idle run between turns.

The idle run is one deterministic eviction to a target below the hard trigger.
It makes no provider call and never summarizes. It commits one eviction marker
only when the plan is still current (head CAS) and makes real progress: it
reaches the target, or it frees at least ``min_freed_tokens``. The caller
cancels it at any await, and after a cancel it cannot reach the commit.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ...context_eviction import TARGET_RATIO
from ...context_eviction.notification_lanes import (
    current_unresolved_tokens,
    plan_bounded_reuse,
)
from ...telemetry.facts import Kind, Operation, OperationOutcome, PhaseFact, Result
from ...telemetry.operation import OperationHandle
from .admission import RequestBudgetExceeded

if TYPE_CHECKING:
    from ..context import ContextAssembler
    from ..store import ConversationEntry
    from .types import _AssemblyPreparation, _EvictionPlan

IdleOutcome = Literal["not_needed", "committed", "floor_above_target", "stale"]
# a plan that ends within 5% of its target counts as reaching it
FLOOR_TOLERANCE = 1.05


@dataclass(frozen=True, slots=True)
class IdleCompactionResult:
    outcome: IdleOutcome
    # assembled context tokens (estimator units) the next request starts from
    token_count: int | None = None
    # the same size as a whole request (tool schemas included), in the units of the target
    request_tokens: int | None = None
    # the smallest whole request the plan could reach, when it was not committed
    floor_tokens: int | None = None


@dataclass(slots=True)
class CompactionCount:
    count: int | None = None


async def take_preparation(
    assembler: ContextAssembler, *, force: bool, reserved_estimator_tokens: int, system_append: str,
) -> tuple[int, tuple[ConversationEntry, ...], _AssemblyPreparation, bool] | None:
    """Take one current preparation and whether its notification bundles are fresh.

    ``None`` means the notification stamp moved while it was read: take again.
    """
    owner = assembler._preparation_owner
    assembly_budget = owner.budget(reserved_estimator_tokens)
    branch, preparation = await owner.prepare_and_take(
        force=force, reserved_estimator_tokens=reserved_estimator_tokens, system_append=system_append,
    )
    store = assembler.store
    bundles = preparation.notification_bundles
    represented = bundles[0] if len(bundles) == 1 else None
    has_tokens = represented is not None and bool(represented.unresolved)
    lifecycle = assembler.notification_lifecycle(has_tokens)
    if bundles and not lifecycle.recovery_ready:
        raise RuntimeError("notification recovery is not ready for context assembly")
    tokens = (
        current_unresolved_tokens(*store.unresolved_notification_evidence(lifecycle.pending_ids))
        if has_tokens else frozenset()
    )
    stamp = store.notification_generation(), lifecycle.recovery_generation, lifecycle.lifecycle_generation
    fresh = bool(bundles) and represented is None
    if has_tokens:
        fresh = not await asyncio.to_thread(plan_bounded_reuse, represented, tokens)
    if not assembler._notification_stamp_matches(stamp):
        return None
    return assembly_budget, branch, preparation, fresh


@contextmanager
def compaction_operation(
    assembler: ContextAssembler, *, emergency: bool, tokens_before: int,
) -> Iterator[tuple[OperationHandle | None, CompactionCount]]:
    """The one compaction span and capture operation for every compaction path."""
    with assembler.telemetry.context_span(emergency=emergency, tokens_before=tokens_before) as span:
        recorder = assembler.capture_recorder
        op = recorder.begin_operation(Operation(Kind.COMPACTION)) if recorder is not None else None
        started = op.offset_ns() if op is not None else 0
        result = Result.SUCCESS
        done = CompactionCount()
        try:
            yield op, done
        except asyncio.CancelledError:
            result = Result.CANCELLED
            raise
        except RequestBudgetExceeded:
            result = Result.REFUSED
            raise
        except BaseException:
            result = Result.FAILED
            raise
        finally:
            if op is not None:
                op.phase(PhaseFact('execute', started, op.offset_ns()))
                op.finish(OperationOutcome(Kind.COMPACTION, result, done.count))
        # telemetry only records values the code already has: no store reads here
        span.set_compaction(tokens_after=done.count)


async def compact_idle(
    assembler: ContextAssembler,
    *,
    threshold_tokens: int | None,
    target_tokens: int,
    min_freed_tokens: int,
    reserved_estimator_tokens: int,
    on_start: Callable[[int], None],
) -> IdleCompactionResult:
    """Evict the current branch down to ``target_tokens`` (provider tokens, whole request).

    ``threshold_tokens`` is the size the request must exceed first; ``None``
    (an explicit request) runs whenever the context is above the target.
    A plan that cannot reach the target still commits when it frees at least
    ``min_freed_tokens`` (same units). ``on_start`` gets the current token
    count once work starts.
    """
    task = asyncio.current_task()
    assembler.idle_task = task
    try:
        taken = await take_preparation(
            assembler, force=False, reserved_estimator_tokens=reserved_estimator_tokens, system_append="",
        )
        if taken is None:
            return IdleCompactionResult("stale")
        assembly_budget, branch, preparation, _ = taken
        before = preparation.context.token_count
        budget = assembler._request_budget
        whole_request = budget.calibrated_tokens(before + reserved_estimator_tokens)
        if whole_request <= (target_tokens if threshold_tokens is None else threshold_tokens):
            return IdleCompactionResult("not_needed", before, whole_request)
        # the target is a whole request: the tool schemas take their part of it
        target = min(
            assembly_budget, max(1, budget.estimator_budget(target_tokens) - reserved_estimator_tokens),
        )
        ratio = budget.ratio

        def request_tokens(estimator_tokens: int) -> int:
            return math.ceil((estimator_tokens + reserved_estimator_tokens) * ratio)

        def progress(plan: _EvictionPlan) -> bool:
            after = plan.context.token_count
            return (
                after <= target * FLOOR_TOLERANCE
                or whole_request - request_tokens(after) >= min_freed_tokens
            )

        on_start(before)
        with compaction_operation(assembler, emergency=False, tokens_before=before) as (op, done):
            done.count = before
            plan = await assembler.plan_and_commit_eviction(
                operation=op,
                accept=progress,
                branch=branch,
                branch_id=assembler._branch_id(branch),
                items=preparation.items,
                active_source_seqs=preparation.active_source_seqs,
                pinned_source_seqs=preparation.pinned_source_seqs,
                sources=preparation.sources,
                latest_user=preparation.latest_user,
                system_messages=preparation.system_messages,
                bypass_hysteresis=True,
                target_ratio=TARGET_RATIO,
                assembly_budget=assembly_budget,
                reserved_estimator_tokens=reserved_estimator_tokens,
                target_tokens=target,
            )
            if plan is None:
                return IdleCompactionResult("stale")
            if plan.outcome == "marker":
                done.count = plan.context.token_count
                after = plan.context.token_count
                return IdleCompactionResult("committed", after, request_tokens(after))
        # a plan that evicts nothing new, or frees too little, leaves the context as it was
        floor = plan.context.token_count if plan.context is not None else before
        return IdleCompactionResult("floor_above_target", before, whole_request, request_tokens(floor))
    finally:
        if assembler.idle_task is task:
            assembler.idle_task = None
