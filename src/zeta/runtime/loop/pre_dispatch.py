"""One turn budget shared by the phases before provider dispatch."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from ...agent.pending_delivery import PreparedRequest, RequestCause, StepDeliveryFlow
from ...agent.plan_mode import plan_mode_messages
from ...core.context import BudgetExceeded
from ...core.delivery_tool_policy import DeliveryPolicyBinding
from ...protocol.types import StreamEvent, StreamEventType
from ...providers.must_complete_close import DeadlineClock
from ._completion import ensure_context_reduced
from .nested_tools import authority_snapshot

if TYPE_CHECKING:
    from .agent import AgentLoop

PRE_DISPATCH_TIMEOUT_SECONDS = 15 * 60


class PreDispatchTimeout(TimeoutError):
    code = "pre_dispatch_timeout"
    provider_error = False


class PreDispatchWatchdog:
    def __init__(
        self, clock: DeadlineClock, stalled: Callable[[str, str], None]
    ) -> None:
        self._clock = clock
        self._stalled = stalled
        self._deadline = clock.now() + PRE_DISPATCH_TIMEOUT_SECONDS
        self._timer: asyncio.Task[None] | None = None

    async def wait[T](
        self,
        stage: str,
        description: str,
        operation: Callable[[], Coroutine[Any, Any, T]],
    ) -> T:
        if self._clock.now() >= self._deadline:
            raise self._timeout(stage, description)
        if self._timer is None:
            self._timer = asyncio.create_task(self._clock.wait_until(self._deadline))
        work = asyncio.create_task(operation())
        try:
            # test-contract: seam the injected deadline bounds the owned stage
            done, _ = await asyncio.wait(
                (self._timer, work), return_when=asyncio.FIRST_COMPLETED
            )
            if self._timer in done or self._clock.now() >= self._deadline:
                raise self._timeout(stage, description)
            return work.result()
        finally:
            if not work.done():
                work.cancel()
            # test-contract: durability a submitted write must settle before the next turn
            await asyncio.gather(work, return_exceptions=True)

    def _timeout(self, stage: str, description: str) -> PreDispatchTimeout:
        minutes = PRE_DISPATCH_TIMEOUT_SECONDS // 60
        message = f"turn stalled for {minutes} min while {description} (stage: {stage})"
        self._stalled(f"stalled {minutes}m in {stage}, cancelling", message)
        return PreDispatchTimeout(message)

    async def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            await asyncio.gather(self._timer, return_exceptions=True)
            self._timer = None


@dataclass(frozen=True, slots=True)
class DeliveryPreparation:
    cause: RequestCause
    turn: int
    host_instruction: str
    include_update_digest: bool
    retrying_context: bool
    overflow_context_tokens: int | None
    fleet_only: bool = False


async def prepare_delivery(
    loop: AgentLoop,
    flow: StepDeliveryFlow,
    watchdog: PreDispatchWatchdog,
    scope: ExitStack,
    foreground: DeliveryPolicyBinding | None,
    options: DeliveryPreparation,
) -> AsyncIterator[StreamEvent | PreparedRequest]:
    """Bind registry work to one exact claim, including any context rebuilds."""
    assembler = loop.context_assembler
    if (owner := getattr(loop, "_child_run_owner", None)) is not None:
        await owner.repair_before_replay()
    loop._set_pre_dispatch_step("claiming delivery")
    claim = await watchdog.wait(
        "delivery claim", "claiming delivery",
        partial(flow.claim_request, options.cause, foreground=foreground,
                include_update_digest=options.include_update_digest, fleet_only=options.fleet_only),
    )
    if (event := flow.announce_notification_context(claim)) is not None:
        yield event
    loop._set_pre_dispatch_step("preparing context")
    await watchdog.wait("MCP setup", "preparing context", loop.ensure_mcp_servers_for_dispatch)
    while True:
        if loop.tool_registry.delivery_policy is not claim.binding:
            scope.close()
            scope.enter_context(loop.tool_registry.delivery_turn(claim.binding))
        loop._viewed_delivery_binding = claim.binding
        schemas = loop._active_tool_schemas()
        code_authority = authority_snapshot(loop.tool_registry, schemas, headless=loop.one_shot)
        reserve = await flow.reserved_claim_tokens(claim, schemas)
        try:
            should_compact = await watchdog.wait(
                "context preparation", "preparing context",
                partial(assembler.prepare_context, force=options.retrying_context,
                        reserved_estimator_tokens=reserve, system_append=options.host_instruction),
            )
            if should_compact:
                loop._set_pre_dispatch_step("compacting context")
                yield StreamEvent(StreamEventType.COMPACTION_START, data={"turn": options.turn})
            args = {"backend": loop.backend, "reserved_estimator_tokens": reserve, "system_append": options.host_instruction}
            try:
                messages = await watchdog.wait(
                    "eviction" if should_compact else "context assembly",
                    "compacting context" if should_compact else "assembling context",
                    partial(assembler.assemble, force=options.retrying_context, emergency=options.retrying_context, **args),
                )
            except BudgetExceeded:
                if options.retrying_context:
                    raise
                messages = await watchdog.wait(
                    "eviction", "compacting context",
                    partial(assembler.assemble, force=True, emergency=True, **args),
                )
        except BudgetExceeded as exc:
            prepared = await flow.assembly_overflow(claim, str(exc))
        else:
            context = assembler.last_context
            if options.retrying_context:
                ensure_context_reduced(None if context is None else context.token_count, options.overflow_context_tokens)
            if context is not None and context.compacted:
                yield StreamEvent(StreamEventType.COMPACTION_END, data={"turn": options.turn, "token_count": context.token_count})
            if loop._plan_mode:
                messages = plan_mode_messages(messages)
            loop._set_pre_dispatch_step("admitting request")
            prepared = await watchdog.wait(
                "request admission", "admitting request",
                partial(flow.materialize_claim, claim, loop._account_safe_context(messages), schemas),
            )
        finally:
            assembler.discard_prepared_context()
        if prepared.overflow_message is None:
            yield replace(prepared, code_authority=code_authority)
            return
        fallback = flow.defer_claim(claim, foreground)
        if fallback is None:
            yield prepared
            return
        claim = fallback
