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
from ...telemetry.final_body import (
    begin_current_effect,
    current_effect_link,
)

if TYPE_CHECKING:
    from ...core.checkpoints import ConversationEntry
    from ...core.store import ConversationStore
    from ..presets import AgentPreset


@dataclass(slots=True)
class ChildSpawnObservation:
    _effect: EffectHandle | None = None
    _started: bool = False
    _foreground_installed: bool = False

    def refuse(self, refusal: ChildRefusalClass) -> None:
        begin_current_effect(ChildAdmissionRefusalSpec(
            "child", "spawn", "admission_refusal", refusal,
        )).finish(ChildAdmissionRefused("refused", refusal))

    def submit(self, preset: AgentPreset, background: bool, model: str, depth: int) -> None:
        self._effect = begin_current_effect(ChildSubmittedSpawnSpec(
            "child", "spawn", "submitted_spawn", preset.name, background,
            model, preset.harness, depth,
        ))

    def allocated(self, child_id: str) -> None:
        if self._effect is not None:
            self._effect.observe(ChildAllocated(child_id))

    def started(self) -> None:
        if self._effect is not None:
            self._started = True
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
