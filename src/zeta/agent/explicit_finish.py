"""Shared rules for explicit completion of background children."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Literal

from .finish_gate import kill_tasks_past_bound, next_task_bound
from .presets import AgentPreset

if TYPE_CHECKING:
    from ..tools._shared.process import BackgroundTaskRegistry
    from .child_run_owner import ChildRunTransitionOwner


IDLE_CHILD_FD_FLOOR = 3
IDLE_CHILD_WARNING_THRESHOLD = 16

IdleAction = Literal["external_input", "nudge"]


async def _wait_for_idle_wake(
    wait: Callable[[], Awaitable[None]], timeout: float | None
) -> bool:
    """Return true for an external wake and false for the nudge deadline."""
    if timeout is None:
        await wait()
        return True
    try:
        await asyncio.wait_for(wait(), timeout=max(0.0, timeout))
    except TimeoutError:
        return False
    return True


class IdleNudgeLifecycle:
    """Own idle-period timing, lifetime limits, and atomic nudge admission."""

    def __init__(
        self,
        *,
        clock: Callable[[], float],
        wait: Callable[
            [Callable[[], Awaitable[None]], float | None], Awaitable[bool]
        ]
        | None = None,
        nudge_seconds: float | None = None,
        nudge_limit: int = 3,
    ) -> None:
        self._clock = clock
        self._wait = wait or _wait_for_idle_wake
        self._nudge_seconds = 10 * 60 if nudge_seconds is None else nudge_seconds
        self._nudge_limit = nudge_limit
        self._idle_started: float | None = None
        self._nudge_count = 0
        self._immediate_reminded = False

    async def reserve_immediate_reminder(
        self, owner: ChildRunTransitionOwner
    ) -> bool:
        """Reserve one immediate reminder, sharing the nudge limit and owner."""
        if self._immediate_reminded or self._nudge_count >= self._nudge_limit:
            return False
        if not await owner.reserve_idle_nudge():
            return False
        self._nudge_count += 1
        self._immediate_reminded = True
        return True

    def reset_idle_period(self) -> None:
        self._immediate_reminded = False

    async def wait_for_idle_action(
        self,
        wake: Callable[[], Awaitable[None]],
        owner: ChildRunTransitionOwner,
        *,
        display_only: bool = False,
    ) -> IdleAction:
        eligible = display_only or await owner.idle_nudge_eligible()
        if eligible and self._nudge_count < self._nudge_limit:
            now = self._clock()
            if self._idle_started is None:
                self._idle_started = now
            timeout = self._nudge_seconds - (now - self._idle_started)
        else:
            self._idle_started = None
            timeout = None

        if await self._wait(wake, timeout):
            self._idle_started = None
            return "external_input"
        if not display_only and not await owner.reserve_idle_nudge():
            self._idle_started = None
            return "external_input"

        if not display_only:
            self._nudge_count += 1
        self._idle_started = None
        return "nudge"


def idle_resource_usage(states: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Return the known resource floor for one root agent tree."""

    idle_count = sum(
        1
        for state in states
        if isinstance(state, dict) and state.get("state") == "idle"
    )
    fd_floor = idle_count * IDLE_CHILD_FD_FLOOR
    return {
        "idle_child_count": idle_count,
        "idle_child_fd_floor": fd_floor,
        "idle_child_warning": idle_count > IDLE_CHILD_WARNING_THRESHOLD,
    }


def format_idle_resource_usage(usage: dict[str, object]) -> str:
    """Format one stable status line for tools and agent cards."""

    count = usage["idle_child_count"]
    floor = usage["idle_child_fd_floor"]
    warning = "; warning: more than 16 idle children" if usage["idle_child_warning"] else ""
    return f"idle children: {count}; known fd floor: {floor}{warning}"


def eligible(*, global_enabled: bool, preset: AgentPreset, background: bool) -> bool:
    """Return whether one spawned child must finish explicitly."""

    if preset.harness is not None:
        # An external child finishes with a closing zeta-report block; there is no tool to opt into.
        return background and preset.accepts_follow_ups
    return (
        global_enabled
        and preset.explicit_finish
        and background
        and preset.accepts_follow_ups
    )


def owned_work_descriptions(child_loop: object, *, wake_sources_only: bool = False) -> tuple[str, ...]:
    """Describe tasks, live children and pending watches directly owned by one child.

    With ``wake_sources_only`` a stalled idle child is left out: it cannot wake
    its owner, so the owner must not park on it.
    """

    owner = child_loop._background_owner
    instance_id = child_loop.agent_instance_id
    children = (
        owner.owned_wake_sources(instance_id) if wake_sources_only else owner.owned_running(instance_id)
    )
    tasks = tuple(
        (task.task_id, task.headline)
        for task in child_loop.tool_registry.background_tasks.snapshot()
        if task.running
    )
    watches = getattr(child_loop, "_runtime_watches", None)
    pending = watches.pending_count if watches is not None else 0
    return tuple(description for _, description in (*children, *tasks)) + ("watch",) * pending


def register_handoff(child_loop: object) -> None:
    """Register the existing child-adoption operation for an explicit finisher."""

    from .adoption import adopt_agent_children
    from .finish_gate import _register_handoff

    async def handoff(arguments: dict[str, object]) -> str:
        owner = child_loop._background_owner
        child_id = child_loop.agent_instance_id
        parent_store, parent_id = owner.parent_edge(child_id, child_loop.store, None)
        adopt_agent_children(
            child_loop.store,
            parent_store,
            background_owner=owner,
            parent_instance_id=parent_id,
        )
        return (
            "background child agents handed off; "
            f"reason: {arguments['reason']}; outputs: {arguments['outputs']}"
        )

    _register_handoff(child_loop, handoff)


async def kill_tasks_after_deadline(
    registry: BackgroundTaskRegistry, timeout: float
) -> None:
    """Kill each task when it outlives its own safety bound; stop when none runs."""

    loop = asyncio.get_running_loop()
    while (deadline := next_task_bound(registry, timeout)) != float("inf"):
        await asyncio.sleep(max(0.0, deadline - loop.time()))
        await kill_tasks_past_bound(registry, timeout, loop.time())
