"""Observe the admission and setup of a linked child spawn."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...core.agent_progress import publish_child_started
from ...telemetry.effects import (
    ChildAdmissionRefusalSpec,
    ChildAdmissionRefused,
    ChildAllocated,
    ChildRefusalClass,
    ChildSpawnCancelled,
    ChildSpawnFailed,
    ChildSpawnPartial,
    ChildSpawnSuccess,
    ChildStarted,
    ChildSubmittedSpawnSpec,
    EffectHandle,
)
from ...telemetry.fact_versions import decision
from ...telemetry.facts import (
    Decision,
    DecisionFact,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    PhaseFact,
    Result,
)
from ...telemetry.final_body import (
    begin_current_effect,
    current_effect_link,
    current_tool_recorder,
)

if TYPE_CHECKING:
    from ...core.checkpoints import ConversationEntry
    from ...core.store import ConversationStore
    from ...telemetry.operation import OperationHandle
    from ..presets import AgentPreset


def child_observed(recorder, child_id: str | None, trigger: Decision, result: Result = Result.SUCCESS) -> None:
    decision(recorder, Kind.CHILD, trigger, result=result, link=LinkFact('child', child_id) if child_id else None)


def child_held(child_loop, *, outwaited: bool) -> bool:
    """Record a child's rate-limit hold; return whether the foreground caller is outwaited."""
    trigger = Decision.HOLD_OUTWAITED if outwaited else Decision.HOLD
    child_observed(getattr(child_loop, 'capture_recorder', None), child_loop.agent_instance_id, trigger)
    return outwaited


def child_stalled(recorder, child_id: str | None) -> None:
    child_observed(recorder, child_id, Decision.STALL)


_CHILD_TERMINAL = {'completed': Result.SUCCESS, 'failed': Result.FAILED, 'canceled': Result.CANCELLED}


def child_terminal(recorder, child_id: str | None, state: str, turns: int) -> None:
    if recorder is not None and state in _CHILD_TERMINAL:
        operation = recorder.begin_operation(Operation(Kind.CHILD))
        if child_id:
            operation.link(LinkFact('child', child_id))
        operation.finish(OperationOutcome(Kind.CHILD, _CHILD_TERMINAL[state], count=turns))


@dataclass(slots=True)
class ChildSpawnObservation:
    _effect: EffectHandle | None = None
    _operation: OperationHandle | None = None
    _submitted_ns: int = 0
    _started: bool = False
    _foreground_installed: bool = False

    def refuse(self, refusal: ChildRefusalClass) -> None:
        if (recorder := current_tool_recorder()) is not None:
            operation = recorder.begin_operation(Operation(Kind.CHILD))
            operation.decision(DecisionFact(Decision.POLICY_REFUSED, child_refusal=refusal))
            operation.finish(OperationOutcome(Kind.CHILD, Result.REFUSED))
        begin_current_effect(ChildAdmissionRefusalSpec(
            "child", "spawn", "admission_refusal", refusal,
        )).finish(ChildAdmissionRefused("refused", refusal))

    def submit(self, preset: AgentPreset, background: bool, model: str, depth: int) -> None:
        if (recorder := current_tool_recorder()) is not None:
            self._operation = recorder.begin_operation(Operation(Kind.CHILD))
            self._operation.decision(DecisionFact(Decision.ACCEPTED))
            self._submitted_ns = self._operation.offset_ns()
        self._effect = begin_current_effect(ChildSubmittedSpawnSpec(
            "child", "spawn", "submitted_spawn", preset.name, background,
            model, preset.harness, depth,
        ))

    def allocated(self, child_id: str) -> None:
        if self._operation is not None:
            self._operation.link(LinkFact('child', child_id))
        if self._effect is not None:
            self._effect.observe(ChildAllocated(child_id))

    def started(self) -> None:
        self._started = True
        if self._operation is not None:
            self._operation.phase(PhaseFact('dispatch', self._submitted_ns, self._operation.offset_ns()))
        if self._effect is not None:
            self._effect.observe(ChildStarted("running"))

    def installed(self, *, background: bool) -> None:
        self._foreground_installed = not background

    def _finish(self, result: dict[str, object] | None = None, *, cancelled: bool = False) -> None:
        if self._effect is None:
            return
        if result is not None and result.get("isError") is not True and result.get("isCanceled") is not True:
            structured = result.get("structuredContent")
            running = isinstance(structured, dict) and structured.get("status") == "running"
            facts = ChildSpawnSuccess("success", "running" if running else "completed")
        elif self._started and not self._foreground_installed:
            facts = ChildSpawnPartial("partial", "child_committed_setup_incomplete", "running")
        elif cancelled or (result is not None and result.get("isCanceled") is True):
            facts = ChildSpawnCancelled("cancelled", "cancelled")
        else:
            facts = ChildSpawnFailed("failed", "failed", "foreground" if self._foreground_installed else "setup")
        self._effect.finish(facts)
        if self._operation is not None:
            terminal = (Result.SUCCESS if isinstance(facts, ChildSpawnSuccess) else
                        Result.CANCELLED if isinstance(facts, ChildSpawnCancelled) else
                        Result.INTERRUPTED if isinstance(facts, ChildSpawnPartial) else Result.FAILED)
            self._operation.finish(OperationOutcome(Kind.CHILD, terminal))
            self._operation = None


async def observe_child_setup(
    run: Callable[[ChildSpawnObservation | None], Awaitable[dict[str, object] | str]],
) -> dict[str, object]:
    observation = ChildSpawnObservation() if current_effect_link() is not None else None
    try:
        result = await run(observation)
    except BaseException as exc:
        if observation is not None:
            observation._finish(cancelled=isinstance(exc, asyncio.CancelledError))
        raise
    assert isinstance(result, dict)
    if observation is not None:
        observation._finish(result)
    return result


async def publish_child_start(
    store: ConversationStore, child_id: str, entry: ConversationEntry,
    observation: ChildSpawnObservation | None,
) -> None:
    def publish(lifecycle: dict[str, Any]) -> None:
        publish_child_started(
            child_id,
            entry.seq,
            entry.data,
            lifecycle=lifecycle,
            accepts_follow_ups=store.accepts_follow_ups,
        )

    published = False

    def announce_start() -> None:
        nonlocal published
        store.announce_agent_lifecycle_start(publish)
        published = True

    try:
        await store._to_thread_store(announce_start)
    finally:
        # The offload joins before re-delivering caller cancellation.
        if published and observation is not None:
            observation.started()
