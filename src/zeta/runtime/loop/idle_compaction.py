"""Idle-time compaction for a root loop: when one run starts, and how it reports.

A root that stays under the hard compaction trigger never compacts, so a
long-lived resident root grows without bound. With ``idle_compaction_tokens``
(T) set, a turn end arms one wait; when it expires on an idle root whose
context is over T, one deterministic eviction run takes it toward T/2 and
commits when it reaches T/2 or frees at least T/4. A serve owner can also ask
for a run with ``session_compact``. Every size here is a whole request in
provider tokens, the units of T.

Every foreground entry (a turn start, context assembly, a store mutation,
close) cancels the run first; the run is parked at an await then, so it
settles in one loop hop and never reaches its commit. Requests live in memory
only: close and restart drop them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Literal

from ...core.context_parts.runs import compact_idle
from ...protocol.types import StreamEvent, StreamEventType

if TYPE_CHECKING:
    from .agent import AgentLoop

logger = logging.getLogger(__name__)

IDLE_DELAY_SECONDS = 300.0
Cause = Literal["idle", "request"]
RunOutcome = Literal["committed", "floor_above_target", "cancelled", "stale"]


class IdleCompaction:
    """Own at most one idle compaction task for one root loop."""

    def __init__(self, loop: AgentLoop) -> None:
        self._loop = loop
        # T, in the units of ``token_budget``; 0 is off
        self.tokens = 0
        self.delay_seconds = IDLE_DELAY_SECONDS
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._requested = False
        self._closed = False
        # provider tokens right after the last completed run: the repeat gate
        self._last_after: int | None = None
        self._floor: int | None = None

    def _live(self) -> int | None:
        return self._loop.context_assembler.request_context_tokens

    def _root(self) -> bool:
        return self._loop.agent_depth == 0 and self._loop.agent_instance_id is None

    def _over_trigger(self) -> bool:
        return self.tokens >= self._loop.context_assembler.trigger_token_budget

    @property
    def enabled(self) -> bool:
        return self.tokens > 0 and self._root() and not self._over_trigger() and not self._closed

    @property
    def status(self) -> str:
        """The ``/status`` text."""
        if self.tokens <= 0 or not self._root():
            return "off"
        if self._over_trigger():
            return "off: above hard trigger"
        if self._running:
            return "running"
        floor = "" if self._floor is None else f"; floor above target ({self._floor})"
        return f"at {self.tokens}, to {self.tokens // 2}{floor}"

    def _idle(self) -> bool:
        loop = self._loop
        flow = loop.step_delivery
        return (
            not loop._closed
            and loop.notification_turn_state == "idle"
            and not loop.has_pending_steering
            and (flow is None or not flow.has_pending_edge)
        )

    def turn_ended(self) -> None:
        """Arm one run: a queued request runs now, the idle check after the delay."""
        if not self.enabled:
            return
        if self._requested:
            self._start("request", 0.0)
        else:
            self._start("idle", self.delay_seconds)

    def request(self) -> dict[str, Any]:
        """Start or queue one run for an owner; the reply returns at once."""
        if not self.enabled:
            return {"state": "disabled"}
        live = self._live()
        sizes = {"token_count": live or 0, "target_tokens": self.tokens // 2}
        if self._running:
            return {"state": "running", **sizes}
        if not self._idle():
            self._requested = True
            return {"state": "queued", **sizes}
        if live is not None and live <= self.tokens // 2:
            return {"state": "not_needed", **sizes}
        self._start("request", 0.0)
        return {"state": "started", **sizes}

    async def preempt(self) -> None:
        """Cancel the waiting or running task and wait the one hop it takes to settle."""
        task = self._task
        self._task = None
        if task is None or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        await asyncio.wait({task})

    async def close(self) -> None:
        self._closed = True
        self._requested = False
        await self.preempt()

    def _start(self, cause: Cause, delay: float) -> None:
        previous = self._task
        if previous is not None and not previous.done():
            # only a waiting task: a running one keeps ``_running`` and is never replaced
            previous.cancel()
        self._task = asyncio.create_task(self._run(cause, delay))

    async def _run(self, cause: Cause, delay: float) -> None:
        loop = self._loop
        while True:
            if delay:
                await asyncio.sleep(delay)
            if not self.enabled or not self._idle():
                return  # the next turn end arms it again; a request stays queued
            # background children and tasks may run for days: wait again, do not drop the run
            if cause == "idle" and loop.has_running_work:
                delay = self.delay_seconds
                continue
            break
        assembler = loop.context_assembler
        threshold: int | None = None
        if cause == "idle":
            live = self._live()
            if live is None or live <= self.tokens:
                return
            if self._last_after is not None and live < self._last_after + max(self.tokens // 2, 1):
                return
            threshold = self.tokens
        self._requested = False
        self._running = True
        started: list[int] = []

        def publish(kind: StreamEventType, **data: object) -> None:
            loop._publish_background_event(StreamEvent(kind, data={"turn": 0, "cause": cause, **data}))

        def on_start(before: int) -> None:
            started.append(before)
            publish(StreamEventType.COMPACTION_START)

        outcome: RunOutcome = "cancelled"
        token_count: int | None = None
        request_tokens: int | None = None
        try:
            schemas = loop._active_tool_schemas()
            flow = loop.step_delivery
            reserve = (
                await flow.reserved_tool_tokens(schemas) if flow is not None
                else await asyncio.to_thread(assembler.estimate_tool_schemas, schemas)
            )
            result = await compact_idle(
                assembler, threshold_tokens=threshold, target_tokens=self.tokens // 2,
                min_freed_tokens=max(self.tokens // 4, 1), reserved_estimator_tokens=reserve,
                on_start=on_start,
            )
            token_count, request_tokens = result.token_count, result.request_tokens
            if result.outcome == "stale":
                outcome = "stale"
            else:
                # every completed run closes the repeat gate, whatever it reached
                self._last_after = self._live()
                if result.outcome == "committed":
                    outcome = "committed"
                    self._floor = None
                elif result.outcome == "floor_above_target":
                    outcome = "floor_above_target"
                    self._floor = result.floor_tokens
        except asyncio.CancelledError:
            raise
        except Exception:
            # an idle run is optional work: log it, leave the context as it was
            logger.exception("idle compaction failed")
        finally:
            self._running = False
            if started:
                # a cancelled or failed run still ends, so no client stays in "compacting"
                # token_count keeps the in-turn meaning (estimator units); request_tokens is in T's units
                sizes = {} if request_tokens is None else {"request_tokens": request_tokens}
                publish(
                    StreamEventType.COMPACTION_END,
                    token_count=started[0] if token_count is None else token_count, outcome=outcome, **sizes,
                )
