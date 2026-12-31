"""Logical serve turn and approval lifetime."""

from __future__ import annotations

import asyncio
import functools
import logging
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import ExitStack, aclosing, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from ..core.approval import (
    ApprovalPolicy,
    ApprovalRequest,
    SessionGrantChange,
)
from ..core.commands.slash_registry import SlashLock
from ..core.permission_grants import session_grant_change
from ..core.store import ConversationStore
from ..protocol.types import (
    ErrorInfo,
    Message,
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from ..runtime.foreground_events import (
    ForegroundEventPublisher,
    ServeEvent,
    SessionEventSource,
)
from ..submission.notification_retry import NotificationFailure, stops_automatic_retry
from . import abort_scope, event_contract, model_selection
from .approval_lifecycle import (
    ApprovalKey,
    ApprovalLifecycle,
    BeginGrace,
    Cancel,
    Decide,
    Expire,
    ExternalEnd,
    Ready,
    Reclaim,
    Start,
    Terminate,
)
from .delivery import DeliveryRequests, PendingModelInputs, TurnOutcome
from .handlers.resources.session_grants import event_data
from .host_commands import SessionHostCommands
from .protocol import (
    ApprovalDecision,
    ErrorDescriptor,
    EventDescriptor,
    ProtocolError,
    bound_reconnect_approvals,
    bounded,
)
from .session_replay.in_flight import InFlightReply
from .session_replay.rows import RowFacts, notification_row_facts

if TYPE_CHECKING:
    from ..agent.pending_delivery import WakeInputs
    from ..core.tool_dispatch import ToolBatchOutcome
    from ..mcp import MCPServerConfig
    from .connections import Admission
    from .runtime import ServerRuntime
    from .server import ZetaServer
    from .session_controllers import SessionUse

USER_MESSAGE_MAX_BYTES = 262_144
CONTROLLER_HANDOFF_DEADLINE_SECONDS = 10.0

logger = logging.getLogger(__name__)


class ServeControl:
    """Own the active semantic lifetime independently of physical clients."""

    def __init__(
        self,
        server: ZetaServer,
        runtime: ServerRuntime,
        foreground_event_publisher: ForegroundEventPublisher,
    ) -> None:
        self.server = server
        self.runtime = runtime
        # this control's unfinished reply; a join reads the attached control's
        self.in_flight = InFlightReply()
        self.foreground_event_publisher = foreground_event_publisher
        self._turn_generation = 0
        self._turn_deliveries: frozenset[str] = frozenset()
        self._turn_task: asyncio.Task[None] | None = None
        # The scheduled notification turn; a send may preempt it before it starts.
        self._notification_task: asyncio.Task[None] | None = None
        self._background_wake_pending: str | None = None
        # (session id, wake inputs) of a wake whose automatic retry stopped; only new input wakes it
        self._stopped_wake: tuple[str, WakeInputs] | None = None
        self._turn_handoff_task: asyncio.Task[None] | None = None
        self._turn_end_published = False
        self._notification_turn_started = False
        self._wake_start: tuple[StreamEvent, str, str] | None = None
        self._wake_start_peer: object | None = None
        self._wake_attach_done: asyncio.Event | None = None
        # a wake past this gate may be in setup before its turn_start; state
        # changes then count it as busy, and a running state change holds the gate.
        self._wake_admitted = False
        self._state_changes = 0
        self._no_state_change = asyncio.Event()
        self._no_state_change.set()
        self._session_swap_active = False
        self._announced_associations: set[tuple[str, str]] = set()
        self._binding_transitions = 0
        self._binding_clear_task: asyncio.Task[None] | None = None
        self._session_swap_id: str | None = None
        self._turn_cancel_outcome: TurnOutcome | None = None
        self._grace_task: asyncio.Task[None] | None = None
        # the grace deadline; under a turn grace it also bounds held bound MCP
        # calls, so it outlives a hello reclaim until the bindings return.
        self._grace_deadline_task: asyncio.Task[None] | None = None
        self._controller_release_task: asyncio.Task[None] | None = None
        self._grace_expiring = False
        # a controller holds the slot; the end-of-turn step starts no turn without one.
        self._controller_attached = False
        self._model_inputs = PendingModelInputs()
        self.deliveries = DeliveryRequests(self)
        # Serve reads requests serially per connection and has one controller,
        # so this lock never contends today; status projects its holder.
        self.slash_lock = SlashLock(offload=self._run_blocking)
        self._active_host_commands: SessionHostCommands | None = None
        self._active_mcp_bindings: dict[str, dict[str, str]] = {}
        self._mcp_binding_servers: frozenset[str] = frozenset()
        self._mcp_binding_required = False
        self._host_binding_required = False
        self._approvals = ApprovalLifecycle(
            admit=lambda *args, **kwargs: self._admit_controller(*args, **kwargs),
            request_turn_failure=self.request_turn_failure,
            policy=lambda: self.runtime.policy,
            session_id=lambda: self.runtime.session_id
            if self.runtime.opened is not None
            else None,
            parent_store=lambda: self.runtime.opened.store
            if self.runtime.opened is not None
            else None,
            offload=lambda job: self._run_blocking(job),
            is_closing=lambda: self.server.controllers.is_closing(self),
            grant_published=self._publish_session_grant,
        )
        self._turn_abort = abort_scope.TurnAbort(
            session_id=lambda: self.runtime.session_id,
            loop=lambda: self.runtime.loop,
            terminate_approvals=lambda **kwargs: self._terminate_pending_approvals(
                reason="turn_canceled", **kwargs
            ),
            mark_canceled=self._mark_turn_canceled,
            # a wake still at the start gate has nothing to keep; cancel it, as
            # waiting for it would hold this request's gate forever.
            cancel_task=lambda task: not any(
                isinstance(key, str) for key in self._approvals.active_keys()
            )
            or (task is self._notification_task and not self._wake_admitted),
            notify=lambda *args: self._notify(*args),
        )

    def start_turn(
        self,
        text: str,
        user_message: Message | None = None,
        *,
        origin: MessageOrigin = MessageOrigin.USER,
        persist_user_message: bool = True,
        allow_assistant_reset: bool = True,
        deliveries: frozenset[str] = frozenset(),
    ) -> None:
        host_commands = self._active_host_commands
        loop = self.runtime.loop
        if (
            self._turn_end_published
            and loop is not None
            and loop.notification_turn_state != "idle"
        ):
            notification_task = self._notification_task
            loop.cancel_scheduled_notification_turn()
            if notification_task is not None and not notification_task.done():
                notification_task.cancel()
        self._begin_generation(deliveries)
        self._turn_task = asyncio.create_task(
            self._run_turn(
                text,
                user_message,
                origin=origin,
                persist_user_message=persist_user_message,
                host_commands=host_commands,
                turn_id=uuid.uuid4().hex,
                allow_assistant_reset=allow_assistant_reset,
            )
        )
        self._turn_task.add_done_callback(self._turn_done)
        connections = self.server.connections
        session_id = self.runtime.session_id
        if connections is not None and session_id is not None:
            connections.close_deferred_replay_when_done(session_id, self._turn_task)

    def _begin_generation(self, deliveries: frozenset[str] = frozenset()) -> None:
        # The only increment per turn start: delivery.py predicts generation + 1.
        self._turn_generation += 1
        self._turn_abort.reset()
        self._turn_deliveries = deliveries

    def unhealthy(self) -> bool:
        return self._approvals.state.health is not None

    @property
    def attached(self) -> bool:
        """This pair is the client's session; a parked pair sends no frame."""
        return self.server.controllers.is_attached(self)

    def pair_state(self) -> str:
        state = self.runtime.state
        return (
            "idle"
            if self.unhealthy() or state is None
            else "running" if self.state_change_busy() else state.status
        )

    def parked_row(self) -> dict[str, object]:
        """This pair's row in ``status.parked_sessions``."""
        return {
            "session_id": self.runtime.session_id,
            "state": self.pair_state(),
            "pending_approvals": len(self.pending_approvals_now()),
        }

    def holds_work(self) -> bool:
        """Closing this pair now would cut work: a turn, a wake, an approval, a
        background child or task, or a task exit not yet delivered."""
        loop = self.runtime.loop
        if loop is None:
            return False
        return (
            any(
                task is not None and not task.done()
                for task in (self._turn_task, self._turn_handoff_task)
            )
            or loop.notification_turn_state != "idle"
            or self.has_pending_approvals()
            or loop.has_running_work
            # not ``receipt_pending``: it stays set after a failed delivery, so the
            # next open recovers the exit; closing the pair is the way to that retry
            or loop.tool_registry.background_tasks.exit_delivery_pending
        )

    def wake_can_start(self) -> bool:
        """A wake turn needs the host commands its binding requires."""
        return not (self._host_binding_required and self._active_host_commands is None)

    def _turn_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (exc := task.exception()) is not None:
            logger.error("serve turn task failed", exc_info=exc)
        if (session_id := self._background_wake_pending) is not None:
            self._background_wake_pending = None
            self._schedule_background_wake(session_id)
        self._maybe_idle()

    def _maybe_idle(self) -> None:
        """Ask the server to report this parked pair's state and close it once
        idle; loop thread only."""
        self.server.parking.changed(self)

    def _reject_if_unhealthy(self) -> None:
        self._approvals.reject_if_unhealthy()

    def controller_present(self) -> bool:
        """A controller is attached, or one may still reclaim within the grace."""
        return self._controller_attached or (
            self._grace_task is not None and not self._grace_expiring
        )

    def client_turn_detached(self) -> bool:
        return (
            (self._host_binding_required and self._active_host_commands is None)
            or (self._mcp_binding_required and not self._active_mcp_bindings)
        )

    def reject_client_turn_if_detached(self) -> None:
        if self.client_turn_detached():
            raise ProtocolError(
                ErrorDescriptor.HOST_BINDING_REQUIRED,
                "session is not attached",
            )

    def request_turn_failure(self) -> None:
        """Request whole-session cancellation without joining teardown."""
        loop = self.runtime.loop
        if loop is not None:
            loop.abort(steering_drop_reason=None)
        task = self._turn_task
        if task is not None and not task.done():
            self._turn_cancel_outcome = TurnOutcome.SESSION_CANCELED

    def turn_busy(self) -> bool:
        loop = self.runtime.loop
        return (
            self._session_swap_active
            or (
                self._turn_task is not None
                and not self._turn_task.done()
                and (
                    self._turn_task is not self._notification_task
                    or loop is None
                    or loop.notification_turn_state == "idle"
                    or self._notification_turn_started
                    or not self._turn_end_published
                )
            )
            or (
                self._turn_handoff_task is not None
                and not self._turn_handoff_task.done()
                and not self._turn_end_published
            )
        )

    def account_snapshot_transition(self) -> bool:
        context = getattr(self.runtime.loop, "account_context", None)
        return bool(
            self._session_swap_active or self._binding_transitions
            or (context is not None and context.transition_active())
            or (self._binding_clear_task is not None and not self._binding_clear_task.done())
        )

    @contextmanager
    def hold_binding_transition(self) -> Iterator[None]:
        self._binding_transitions += 1
        try:
            yield
        finally:
            self._binding_transitions -= 1

    def state_change_busy(self) -> bool:
        """Report a turn a state-changing request must wait for."""
        task = self._turn_task
        return self.turn_busy() or (
            self._wake_admitted
            and task is not None
            and task is self._notification_task
            and not task.done()
        )

    @contextmanager
    def hold_wake_start(self) -> Iterator[None]:
        """Keep a scheduled wake from starting until this state change ends."""
        self._state_changes += 1
        self._no_state_change.clear()
        try:
            yield
        finally:
            self._state_changes -= 1
            if not self._state_changes:
                self._no_state_change.set()

    async def require_idle(self) -> None:
        if self.state_change_busy():
            raise ProtocolError(
                ErrorDescriptor.OPERATION_BUSY, "a turn is already running"
            )

    def idle_state_change(self, *, busy_error: Callable[[], ProtocolError]):
        return self.deliveries.idle_state_change(busy_error=busy_error)

    @contextmanager
    def resident_budget_guard(self) -> Iterator[Callable[[], bool]]:
        """Hold wakes for a resident budget create; yield its idle-tree check (always busy if not idle)."""
        with self.hold_wake_start():
            idle = not (self.holds_work() or self._session_swap_active)
            with self.reserve_session_swap() if idle else nullcontext():
                yield self.holds_work if idle else (lambda: True)

    @contextmanager
    def reserve_session_swap(self, *, check_busy: bool = True) -> Iterator[None]:
        if check_busy and (self.state_change_busy() or (
            self._turn_handoff_task is not None
            and not self._turn_handoff_task.done()
        )):
            raise ProtocolError(
                ErrorDescriptor.OPERATION_BUSY, "a turn is already running"
            )
        state = self.runtime.state
        session_id = None if state is None else state.session_id
        self._session_swap_active = True
        self._session_swap_id = session_id
        try:
            yield
        finally:
            self._session_swap_active = False
            self._session_swap_id = None
            if session_id is not None:
                self._schedule_background_wake(session_id)

    def model_input_registrar(self, features: frozenset[str]):
        return self._model_inputs.registrar(
            self.runtime.session_id,
            enabled="model_input_ids" in features,
        )

    def bind_policy(self, policy: ApprovalPolicy) -> None:
        """Bind one serve policy to this control for its complete lifetime."""

        policy.bind_serve_control(self)

    def pending_approvals_now(
        self,
        *,
        reconnect: bool = False,
        include_truncated: bool = False,
    ) -> list[dict[str, object]] | tuple[list[dict[str, object]], bool]:
        return self._approvals.pending_approvals_now(
            reconnect=reconnect, include_truncated=include_truncated
        )

    def pending_approval_labels(self) -> tuple[str, ...]:
        return self._approvals.pending_approval_labels()

    def has_pending_approvals(self) -> bool:
        return self._approvals.has_pending_approvals()

    async def pending_approvals(self) -> list[dict[str, object]]:
        return await self._approvals.pending_approvals()

    async def reconnect_baseline(self) -> tuple[list[dict[str, object]], bool]:
        """Pending approvals a reconnecting client sees: the loop-owned live records
        merged with the durable store projection, keyed by request_id so a live row
        wins on overlap (keeping its resolution_pending). The durable projection covers
        a resumed idle session with no in-memory records yet, and also any approval that
        is only durable while another is settling live. Bounds the merged rows the same
        way the live projection does."""

        live, _ = self._approvals.pending_approvals_now(
            reconnect=True, include_truncated=True
        )
        durable = await self._approvals.pending_approvals()
        seen = {row["request_id"] for row in live}
        merged = live + [row for row in durable if row["request_id"] not in seen]
        return bound_reconnect_approvals(merged)

    def clear_approvals(self) -> None:
        self._approvals.clear_approvals()

    def session_replaced(self) -> None:
        self._approvals.session_replaced()

    async def wait_for_approval_settlement(self, timeout: float | None = None) -> None:
        if timeout is None:
            await self._approvals.wait_for_approval_settlement()
        else:
            await self._approvals.wait_for_approval_settlement(timeout)

    @property
    def reconnect_grace_task(self) -> asyncio.Task[None] | None:
        """The current grace work, for admission to observe its settlement."""
        return self._grace_task

    def begin_controller_release(
        self, *, reconnect: bool = False, keep_turn: bool = False, preserve_grace: bool = False
    ) -> asyncio.Task[None]:
        previous = self._controller_release_task
        # A parked turn may already be released with a live work deadline.
        if (preserve_grace and reconnect and not self._controller_attached
                and self._grace_task is not None and previous is not None):
            return previous
        # Establish approval grace before the physical controller slot is released.
        operation = (
            None
            if previous is not None and not previous.done()
            else self._controller_release(reconnect, keep_turn=keep_turn)
        )

        async def release() -> None:
            if previous is not None:
                await asyncio.shield(previous)
            if operation is None:
                await self.controller_released(reconnect=reconnect)
            else:
                await operation

        task = asyncio.create_task(release())
        self._controller_release_task = task
        return task

    async def controller_claimed(
        self, *, reconnect: bool = False, require_host_binding: bool = False,
        deadline: float | None = None,
    ) -> bool:
        if deadline is None:
            deadline = CONTROLLER_HANDOFF_DEADLINE_SECONDS
        release = self._controller_release_task
        if release is not None:
            try:
                await asyncio.wait_for(asyncio.shield(release), deadline)
            except TimeoutError:
                return False
            if self._controller_release_task is release:
                self._controller_release_task = None
        self._host_binding_required |= require_host_binding
        self._controller_attached = True
        task = self._grace_task
        if task is None:
            return True
        if self._grace_expiring:
            await asyncio.shield(task)
            return True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._grace_task = None
        if reconnect:
            await self._approvals.transition(Reclaim())
        else:
            self._end_grace_deadline()
            await self._approvals.transition(Expire())
            await self._disconnect_turn()
        return True

    async def reattach_mcp_bindings(
        self,
        headers: dict[str, dict[str, str]],
        configs: dict[str, MCPServerConfig],
    ) -> None:
        """Re-bind the active session's released MCP headers for a returning client."""
        loop = self.runtime.loop
        assert loop is not None
        with self.hold_binding_transition():
            await loop.rebind_mcp(headers, configs)
            self._end_grace_deadline()
            await loop._ensure_mcp_servers()
            self._active_mcp_bindings = headers

    async def controller_ready(self, *, reconnect: bool = False) -> None:
        if reconnect:
            await self._approvals.transition(Ready())
        await self._attach_pending_notifications()

    async def controller_released(self, *, reconnect: bool = False) -> None:
        await self._controller_release(reconnect)

    def _controller_release(
        self, reconnect: bool, *, keep_turn: bool = False
    ) -> Awaitable[None]:
        self._controller_attached = False
        self._active_host_commands = None
        had_mcp_bindings = bool(self._active_mcp_bindings)
        self._active_mcp_bindings = {}
        grace_running = reconnect and self._grace_task is not None
        begin_grace = not grace_running and reconnect and (
            self._approvals.has_pending_approvals()
            or (keep_turn and bool(self._grace_protected(self._notification_task)))
        )
        if begin_grace:
            self._end_grace_deadline()
            self._grace_deadline_task = asyncio.create_task(self._grace_deadline())
        # under a turn grace a bound MCP call waits for the client's return.
        hold = (
            self._grace_deadline_task
            if keep_turn and (begin_grace or grace_running)
            else None
        )

        async def clear_mcp() -> None:
            loop = self.runtime.loop
            if loop is not None:
                await loop.clear_mcp_bindings(hold=hold)
        clear_task = asyncio.create_task(clear_mcp()) if had_mcp_bindings else None
        if clear_task is not None:
            self._binding_clear_task = clear_task
        if grace_running:

            async def wait_for_grace() -> None:
                if clear_task is not None:
                    await asyncio.shield(clear_task)
                assert self._grace_task is not None
                await asyncio.shield(self._grace_task)

            return wait_for_grace()
        if begin_grace:
            self._approvals.transition(BeginGrace())
            self._grace_task = asyncio.create_task(self._expire_grace())

            async def start_grace() -> None:
                if clear_task is not None:
                    await asyncio.shield(clear_task)
                if self.server.approval_reconnect_grace == 0:
                    assert self._grace_task is not None
                    await self._grace_task

            return start_grace()

        async def disconnect() -> None:
            if clear_task is not None:
                await asyncio.shield(clear_task)
            await self._disconnect_controller_work()

        return disconnect()

    async def _disconnect_controller_work(self) -> None:
        await self._terminate_pending_approvals(suppress_write_errors=True)
        await self._disconnect_turn()

    def _grace_protected(
        self, wake: asyncio.Task[None] | None = None
    ) -> set[asyncio.Task[None]]:
        """The client's running turn or its end-of-turn step, which may start the next.

        A background wake turn is protected only when it ran at the disconnect
        (``wake``); one that starts later is not the gone client's work.
        """
        return {
            task
            for task in (self._turn_task, self._turn_handoff_task)
            if task is not None
            and not task.done()
            and (task is not self._notification_task or task is wake)
        }

    async def _grace_deadline(self) -> None:
        await asyncio.sleep(self.server.approval_reconnect_grace)

    def _end_grace_deadline(self) -> None:
        """End the deadline; held bound MCP calls get the detached result."""
        task = self._grace_deadline_task
        self._grace_deadline_task = None
        if task is not None:
            task.cancel()

    async def _expire_grace(self) -> None:
        deadline = self._grace_deadline_task
        assert deadline is not None
        wake = self._notification_task
        try:
            # the grace ends early once no client turn runs and no approval
            # waits, so a later wake is not cancelled by this old deadline.
            while not deadline.done():
                protected = self._grace_protected(wake)
                if not protected and not self._approvals.has_pending_approvals():
                    self._end_grace_deadline()
                    return
                await asyncio.wait(
                    {deadline, *protected}, return_when=asyncio.FIRST_COMPLETED
                )
            self._grace_expiring = True
            expiry = asyncio.create_task(self._approvals.transition(Expire()))
            try:
                await asyncio.shield(expiry)
            except asyncio.CancelledError:
                await expiry
                raise
            await self._disconnect_turn()
            if self._grace_deadline_task is deadline:
                self._grace_deadline_task = None
        finally:
            self._grace_expiring = False
            if self._grace_task is asyncio.current_task():
                self._grace_task = None

    async def _disconnect_turn(self) -> None:
        if self._turn_task is not None and not self._turn_task.done():
            loop = self.runtime.loop
            if loop is not None:
                loop.abort(steering_drop_reason=None)
            self._turn_cancel_outcome = TurnOutcome.DISCONNECTED
            self._turn_task.cancel()
            await asyncio.gather(self._turn_task, return_exceptions=True)
        self._turn_task = None
        self._approvals.prune_ended()

    async def close(self) -> None:
        task = self._grace_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._grace_task = None
        self._end_grace_deadline()
        release = self._controller_release_task
        if (not self._controller_attached and release is not None and release.done()
                and not release.cancelled() and release.exception() is None):
            # Grace or a later background wake can still have work to terminate.
            await self._disconnect_controller_work()
        else:
            await self.controller_released()
        await self._finish_turn_handoff()

    async def _finish_turn_handoff(self) -> None:
        # the finished turn's end-of-turn step may still drop steering; it must
        # write before the runtime closes.
        task = self._turn_handoff_task
        if task is not None and task is not asyncio.current_task():
            await asyncio.gather(task, return_exceptions=True)

    async def user_message(
        self,
        text: str,
        mode: str,
        features: frozenset[str],
        attachments: list[dict[str, object]] | None = None,
        delivery_id: str | None = None,
        origin: MessageOrigin = MessageOrigin.USER,
        *,
        attachment_row: tuple[int, str] | None = None,
        host_context: dict[str, Any] | None = None,
    ) -> None:
        """Echo an accepted user message so observers can rebuild the transcript."""
        fields: dict[str, object] = {
            "text": bounded(text, USER_MESSAGE_MAX_BYTES),
            "mode": mode,
            "attachments": attachments or [],
        }
        if delivery_id is not None:
            fields["delivery_id"] = delivery_id
        if host_context is not None:
            fields["host_context"] = host_context  # the host_context.wire() row shape
        if attachment_row is not None:
            seq, row_id = attachment_row
            fields["_attachment_row_id"] = row_id
            row = RowFacts(variant="committed", seq=seq, delivery_id=delivery_id)
        elif delivery_id is not None:
            row = RowFacts(delivery_id=delivery_id)
        else:
            row = RowFacts(seq=self._row_mark(), origin=origin)
        await self._notify(
            event_contract.AUXILIARY_WIRE_EVENTS[
                event_contract.AuxiliaryEvent.USER_MESSAGE
            ],
            self.runtime.session_id, replay_row=row, **fields,
        )

    def _row_mark(self) -> int | None:
        """The newest resident row seq; a publish-first row installs after it."""
        opened = self.runtime.opened
        return None if opened is None else opened.store.active_branch_head_sequence()

    def _close_deferred_replay(self, session_id: str | None) -> None:
        """At a turn's end, admit deferred replay copies; rows not found never install.

        The turn's unfinished reply ends too: a cancel publishes no agent_end.
        """
        self.in_flight.end_run()
        connections = self.server.connections
        if connections is not None and session_id is not None:
            connections.release_deferred_replay(session_id, close=True)

    async def _run_blocking(self, job: Callable[[], object]) -> object:
        registry = self.server.connections
        if self.server.controllers.is_closing(self) or (registry is not None and registry.frozen):
            return await asyncio.to_thread(job)
        if registry is None:
            raise RuntimeError("serve control worker is unavailable")
        return await registry.run_blocking(job)

    def register_delegated(
        self, request: ApprovalRequest, store: ConversationStore, child_instance_id: str
    ) -> None:
        self._approvals.register_delegated(request, store, child_instance_id)

    def cleanup_delegated(self, child_instance_id: str) -> Awaitable[object] | None:
        return self._approvals.cleanup_delegated(child_instance_id)

    async def resolve_approval(
        self, use: SessionUse, method: ApprovalDecision, request_id: str, scope: str = "once"
    ) -> dict[str, object]:
        loop = self.runtime.loop
        policy = self.runtime.policy
        if loop is None or policy is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        # the decision's settlement owns the request's use from its start
        result, core_key = await self._approvals.transition(
            Decide(ApprovalDecision(method), request_id, scope, use.transfer_to)
        )
        assert isinstance(result, dict)
        # The Decide just wrote on this thread, so the memoized `*_now` seam has
        # the resolution without an await (and without the B1 stale-read risk of
        # an off-loop read here). Resume only a request the Decide resolved.
        state = (
            loop.store.approval_state_now(core_key)
            if isinstance(core_key, str)
            else None
        )
        if (
            (self._turn_task is None or self._turn_task.done())
            and state is not None
            and state[1] in ("allow", "deny")
            and (batch := loop.prepare_resume_pending_tool(state[0])) is not None
        ):
            host_commands = self._active_host_commands
            if self.runtime.state is not None:
                self.runtime.state.tool_started()
            self._begin_generation()
            self._turn_task = asyncio.create_task(
                self._resume_tool(batch, host_commands, turn_id=uuid.uuid4().hex)
            )
            self._turn_task.add_done_callback(batch.settle_if_stopped)
            self._turn_task.add_done_callback(self._turn_done)
        return result

    async def _publish_session_grant(self, tool: str) -> None:
        policy = self.runtime.policy
        if policy is not None:
            await self.publish_session_grant_change(
                session_grant_change(policy, "grant", (tool,))
            )

    async def publish_session_grant_change(self, change: SessionGrantChange) -> None:
        session_id = self.runtime.session_id
        await self._notify(EventDescriptor.SESSION_GRANTS_CHANGED, session_id, data=event_data(change, session_id))

    async def publish_session_grant_reset(self) -> None:
        policy = self.runtime.policy
        if policy is not None:
            await self.publish_session_grant_change(
                session_grant_change(policy, "reset")
            )

    def request_approval_abort(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[object]:
        return asyncio.create_task(
            self._approvals.transition(Cancel(request_id, child_instance_id, reason))
        )

    def request_approval_abort_gate(
        self, request_id: str, *, child_instance_id: str | None = None, reason: str = "turn_canceled",
    ) -> Awaitable[object]:
        return self._approvals.request_approval_abort(
            request_id, child_instance_id=child_instance_id, reason=reason,
        )

    def request_rule_allow(self, request_id: str) -> Awaitable[dict[str, str] | None]:
        return self._approvals.settle_rule_allow(request_id)

    async def abort(
        self,
        scope: abort_scope.AbortScope = "session",
        *,
        expected_delivery_id: str | None = None,
        use: SessionUse | None = None,
    ) -> dict[str, object]:
        return await self._turn_abort.abort(
            self._turn_generation,
            self._turn_task,
            scope,
            owned=None
            if expected_delivery_id is None
            else expected_delivery_id in self._turn_deliveries,
            use=use,
        )

    def _mark_turn_canceled(self, outcome: TurnOutcome) -> None:
        self._turn_cancel_outcome = outcome

    async def _run_turn(
        self,
        text: str,
        user_message: Message | None = None,
        *,
        origin: MessageOrigin = MessageOrigin.USER,
        persist_user_message: bool = True,
        host_commands: SessionHostCommands | None = None,
        turn_id: str,
        allow_assistant_reset: bool = True,
    ) -> None:
        loop = self.runtime.loop
        state = self.runtime.state
        if loop is None or state is None:
            return
        session_id = state.session_id
        source = self.event_source(session_id)
        state.turn_started()
        outcome = TurnOutcome.COMPLETED
        terminal_events: list[ServeEvent] = []
        pending_turn_end: ServeEvent | None = None
        terminal_error: dict[str, object] | None = None
        agent_end: ServeEvent | None = None
        with loop.inbox_turn_delivery() as inbox_delivery:
            try:
                events = loop.run_turn(
                    text,
                    origin=origin,
                    user_message=user_message,
                    persist_user_message=persist_user_message,
                    host_environment=host_commands.environment if host_commands is not None else None,
                    host_instruction=host_commands.instruction if host_commands is not None else "",
                    allow_assistant_reset=allow_assistant_reset,
                    inbox_delivery=inbox_delivery,
                )
                async with aclosing(self.foreground_event_publisher.serve_events(source, events)) as event_stream:
                    async for envelope in event_stream:
                        event = envelope.event
                        if pending_turn_end is not None:
                            if event.type is StreamEventType.AGENT_END:
                                terminal_events.append(pending_turn_end)
                            else:
                                await self.server.route_serve_event(pending_turn_end, turn_id=turn_id)
                            pending_turn_end = None
                        if event.type is StreamEventType.TURN_END:
                            pending_turn_end = envelope
                        elif event.type is StreamEventType.ERROR:
                            outcome = TurnOutcome.FAILED
                            terminal_events.append(envelope)
                        elif event.type is StreamEventType.AGENT_END:
                            agent_end = envelope
                        else:
                            await self.server.route_serve_event(envelope, turn_id=turn_id)
            except asyncio.CancelledError:
                outcome = self._turn_cancel_outcome or TurnOutcome.SESSION_CANCELED
                raise
            except Exception as exc:  # noqa: BLE001 - serialize all turn failures
                outcome = TurnOutcome.FAILED
                terminal_error = {"code": "server_error", "message": str(exc)}
            finally:
                if self._turn_cancel_outcome is not None:
                    outcome = self._turn_cancel_outcome
                    terminal_events.clear()
                    terminal_error = None
                    agent_end = None
                self._close_deferred_replay(session_id)
                outcome = await self.deliveries.finalize_or_fail(
                    session_id, state, turn_id, outcome,
                    agent_end=None if agent_end is None else agent_end.event,
                )
        if terminal_error is not None:
            await self._notify(
                event_contract.STREAM_EVENT_WIRE_EVENTS[StreamEventType.ERROR],
                session_id,
                error=terminal_error,
                data={},
            )
        for envelope in terminal_events:
            await self.server.route_serve_event(envelope, turn_id=turn_id)
        if agent_end is not None:
            await self.server.route_serve_event(agent_end, turn_id=turn_id)
        if outcome is TurnOutcome.COMPLETED:
            await self.deliveries.continue_after_turn(
                session_id, state, allow_assistant_reset=allow_assistant_reset
            )

    def _schedule_background_wake(self, session_id: str) -> None:
        if self.server.controllers.is_closing(self) or self._session_swap_id == session_id:
            return
        loop = self.runtime.loop
        state = self.runtime.state
        if loop is None or state is None or state.session_id != session_id:
            return
        if self._turn_task is not None and not self._turn_task.done():
            # Stream cleanup can signal a wake while this slot is still finalizing.
            self._background_wake_pending = session_id
            return
        self._background_wake_pending = None
        if self._wake_stopped(session_id):
            return
        host_commands = self._active_host_commands
        if not self.wake_can_start() or not loop.schedule_notification_turn():
            return
        self._notification_turn_started = False
        self._begin_generation()
        self._turn_cancel_outcome = None
        self._turn_task = self._notification_task = asyncio.create_task(
            self._run_notification_turn(
                session_id, host_commands, turn_id=uuid.uuid4().hex
            )
        )
        self._turn_task.add_done_callback(self._turn_done)

    def _wake_stopped(self, session_id: str) -> bool:
        """As in the TUI, a wake that failed without automatic retry waits for new input."""
        stopped = self._stopped_wake
        flow = None if self.runtime.loop is None else self.runtime.loop.step_delivery
        if stopped is None or flow is None or stopped[0] != session_id:
            return False
        return flow.wake_inputs() <= stopped[1]

    @contextmanager
    def hold_wake_attach(self, peer: object) -> Iterator[None]:
        """Keep an attaching peer's wake boundary ahead of subsequent live events."""
        if not self._wake_admitted or self._wake_start_peer is peer:
            yield
            return
        done = asyncio.Event()
        self._wake_attach_done = done
        try:
            yield
        finally:
            self._wake_attach_done = None
            done.set()

    def replay_wake_start(self, peer: object) -> None:
        """Offer the current durable start only to the owner that just attached."""
        if self._wake_start is None or self._wake_start_peer is peer:
            return
        event, session_id, turn_id = self._wake_start
        if self.server.controllers.event_owner(self.event_source(session_id)) is peer:
            self._publish_turn_start(event, session_id, turn_id, attach_replay=True)

    async def _run_notification_turn(
        self,
        session_id: str,
        host_commands: SessionHostCommands | None = None,
        *,
        turn_id: str,
    ) -> None:
        loop = self.runtime.loop
        state = self.runtime.state
        if loop is None or state is None or state.session_id != session_id:
            return
        outcome = TurnOutcome.FAILED
        started = False
        failure: NotificationFailure | None = None
        agent_end: StreamEvent | None = None
        terminal_events: list[StreamEvent] = []

        async def publish(
            event: StreamEvent,
            *,
            session_id: str | None = None,
            background: bool = False,
        ) -> None:
            nonlocal started, turn_id
            if event.type is StreamEventType.TURN_START and event.row_seq is not None:
                turn_id = event.data["turn_id"]
            if event.type in {StreamEventType.TURN_END, StreamEventType.ERROR}:
                terminal_events.append(event)
            else:
                while (attach_done := self._wake_attach_done) is not None:
                    await attach_done.wait()
                if event.type is StreamEventType.TURN_START and event.row_seq is not None:
                    self._wake_start = (event, state.session_id, turn_id)
                await self._event(
                    event,
                    session_id=session_id,
                    background=background,
                    turn_id=turn_id,
                )
                if event.type is StreamEventType.TURN_START:
                    # After _event publishes, update busy state before the caller settles.
                    self._notification_turn_started = True
                    started = True
                    state.turn_started()

        with ExitStack() as turn_scope:
            try:
                # a second change can take the hold before this wake resumes
                while self._state_changes:
                    await self._no_state_change.wait()
                if self.runtime.loop is not loop:
                    return  # a session change ran while this wake waited
                self._wake_admitted = True
                inbox_delivery = turn_scope.enter_context(loop.inbox_turn_delivery())
                success = True
                async with aclosing(loop.run_notification_turn(
                    inbox_delivery=inbox_delivery,
                    host_environment=None
                    if host_commands is None
                    else host_commands.environment,
                    host_instruction=""
                    if host_commands is None
                    else host_commands.instruction,
                )) as events:
                    async for event in events:
                        if event.type is StreamEventType.ERROR:
                            success = False
                            failure = NotificationFailure(
                                event.error or ErrorInfo("unknown", "unknown error"), event.data
                            )
                        if event.type is StreamEventType.AGENT_END:
                            agent_end = event
                        else:
                            await publish(event, session_id=session_id)
                outcome = TurnOutcome.COMPLETED if success else TurnOutcome.FAILED
            except asyncio.CancelledError:
                outcome = self._turn_cancel_outcome or TurnOutcome.SESSION_CANCELED
                raise
            except Exception as exc:  # noqa: BLE001 - serialize all turn failures
                outcome = TurnOutcome.FAILED
                failure = NotificationFailure(exc)
                terminal_events.append(
                    StreamEvent(
                        StreamEventType.ERROR,
                        error=ErrorInfo("server_error", str(exc)),
                    )
                )
            finally:
                if not started and loop.notification_turn_state == "scheduled":
                    loop.cancel_scheduled_notification_turn()
                if (
                    outcome is TurnOutcome.FOREGROUND_CANCELED
                    and loop.notification_system_message() is not None
                ):
                    self._schedule_background_wake(session_id)
                self._notification_turn_started = False
                self._wake_start = None
                self._wake_start_peer = None
                self._wake_admitted = False
                if started:
                    self._close_deferred_replay(session_id)
                    outcome = await self.deliveries.finalize_or_fail(
                        session_id, state, turn_id, outcome,
                        agent_end=agent_end,
                    )
        if started and (flow := loop.step_delivery) is not None:
            stopped = (
                outcome is TurnOutcome.FAILED and failure is not None
                and stops_automatic_retry(failure, gated=loop.notification_gated)
            )
            self._stopped_wake = (session_id, flow.wake_inputs()) if stopped else None
        for event in terminal_events:
            await self._event(event, session_id=session_id, turn_id=turn_id)
        if agent_end is not None:
            await self._event(agent_end, session_id=session_id, turn_id=turn_id)
        if outcome is TurnOutcome.COMPLETED:
            await self.deliveries.continue_after_turn(session_id, state)

    async def _attach_pending_notifications(self) -> None:
        runtime = self.runtime
        loop = runtime.loop
        if loop is None or runtime.state is None:
            return
        if loop.notification_system_message() is not None:
            self._schedule_background_wake(runtime.session_id)

    async def _resume_tool(
        self,
        batch: ToolBatchOutcome,
        host_commands: SessionHostCommands | None = None,
        *,
        turn_id: str,
    ) -> None:
        loop = self.runtime.loop
        state = self.runtime.state
        if loop is None or state is None:
            return
        session_id = state.session_id
        event_tasks: list[asyncio.Task[None]] = []
        agent_end: StreamEvent | None = None

        def emit(event: StreamEvent) -> None:
            nonlocal agent_end
            if event.type is StreamEventType.AGENT_END:
                agent_end = event
            else:
                event_tasks.append(
                    asyncio.create_task(
                        self._event(event, session_id=session_id, turn_id=turn_id)
                    )
                )

        outcome = TurnOutcome.COMPLETED
        try:
            await loop.resume_pending_tool(
                batch,
                event_sink=emit,
                host_environment=None
                if host_commands is None
                else host_commands.environment,
            )
        except asyncio.CancelledError:
            outcome = self._turn_cancel_outcome or TurnOutcome.SESSION_CANCELED
            raise
        except BaseException:
            outcome = TurnOutcome.FAILED
            raise
        finally:
            if event_tasks:
                await asyncio.gather(*event_tasks, return_exceptions=True)
            self._close_deferred_replay(session_id)
            outcome = await self.deliveries.finalize_or_fail(
                session_id, state, turn_id, outcome
            )
        if agent_end is not None:
            await self._event(agent_end, session_id=session_id, turn_id=turn_id)
        if outcome is TurnOutcome.COMPLETED:
            await self.deliveries.continue_after_turn(session_id, state)

    async def _publish_config_changed(
        self, event: StreamEvent, session_id: str | None
    ) -> None:
        if self.server.connections is None:
            return
        self._end_stale_approvals(session_id)
        await self._notify(
            event_contract.STREAM_EVENT_WIRE_EVENTS[event.type],
            session_id,
            **event_contract.config_changed_wire_fields(event),
        )

    async def _event(
        self,
        event: StreamEvent,
        *,
        session_id: str | None = None,
        background: bool = False,
        turn_id: str | None = None,
    ) -> None:
        state = self.runtime.state
        if session_id is None and not background and state is not None:
            session_id = state.session_id
        foreground = (
            not background
            and state is not None
            and session_id is not None
            and state.session_id == session_id
        )
        kind = event.type
        if kind is StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED:
            if session_id is not None and (data := self._new_associations(session_id, event.data)):
                from ..core.store.notification_context import claim_projection

                row = RowFacts(seq=event.row_seq)
                # Admit both projections before waiting for either writer.
                claim = self._admit_event(
                    EventDescriptor.NOTIFICATION_CONTEXT_CLAIMED, session_id,
                    data=claim_projection(data), replay_row=row,
                )
                association = self._admit_event(
                    EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED, session_id,
                    data=data, replay_row=row,
                )
                await claim.delivered()
                await association.delivered()
            return
        if kind is StreamEventType.DELIVERY_TOOL_POLICY_CHANGED:
            return  # Delivery admission owns publication with the committed row sequence.
        if await event_contract.publish_owned_event(event, session_id, state.session_id if state else None, self):
            return
        if kind is StreamEventType.CONFIG_CHANGED:
            await self._publish_config_changed(event, session_id)
            return
        if foreground:
            state.usage_tracker.record(kind, state.model)
        wire_event = event_contract.STREAM_EVENT_WIRE_EVENTS[kind]
        # updated in the loop step that publishes, so a join's snapshot is exact
        in_flight = self.in_flight if foreground else None
        if in_flight is not None:
            if kind is StreamEventType.AGENT_START:
                in_flight.start_run(session_id)
            elif kind in {StreamEventType.MESSAGE_START, StreamEventType.ASSISTANT_RESET}:
                in_flight.end_message()
        if kind not in {
            StreamEventType.TOOL_APPROVAL_START,
            StreamEventType.TOOL_APPROVAL_END,
        }:
            self._end_stale_approvals(session_id)
        if kind is StreamEventType.MESSAGE_UPDATE:
            delta = event.delta
            stream_kind = "assistant"
            if isinstance(event.content, TextContent):
                delta = event.content.text
            elif event.content is not None:
                delta = getattr(event.content, "text", None)
                stream_kind = str(getattr(event.content, "type", "content"))
            if delta:
                delta = bounded(delta)
                if in_flight is not None:
                    in_flight.delta(session_id, delta, stream_kind)
                await self._notify(
                    wire_event,
                    session_id,
                    delta=delta,
                    kind=stream_kind,
                )
            return
        if kind is StreamEventType.MESSAGE_END:
            if foreground and not event.data.get("truncated"):
                await model_selection.confirm(self.runtime)
            usage = event.data.get("usage")
            if foreground and isinstance(usage, Mapping) and usage:
                state.usage.update(usage)
                await self._notify(
                    event_contract.AUXILIARY_WIRE_EVENTS[
                        event_contract.AuxiliaryEvent.USAGE
                    ],
                    session_id,
                    usage=dict(usage),
                )
            if in_flight is not None:
                in_flight.end_message()
            if event.message is not None:
                await self._notify(
                    wire_event,
                    session_id,
                    replay_row=RowFacts(seq=self._row_mark()),
                    **event_contract.assistant_message(event),
                )
            return
        if kind is StreamEventType.TURN_START:
            await self._publish_turn_start(event, session_id, turn_id).delivered()
            return
        if kind is StreamEventType.TOOL_EXECUTION_UPDATE:
            fields = event_contract.tool_output(event)
            if in_flight is not None:
                in_flight.tool_output(session_id, fields)
            await self._notify(
                wire_event, session_id, **fields,
                feature_fields={"session_history_fidelity": event_contract.tool_output(event, fidelity=True)},
            )
            return
        if kind is StreamEventType.TOOL_EXECUTION_START:
            if foreground:
                state.tool_started()
            await self._notify(
                wire_event, session_id, **event_contract.tool_start(event, approval_origin=True),
                feature_fields={"session_history_fidelity": event_contract.tool_start(event, fidelity=True, approval_origin=True)},
            )
            return
        if kind is StreamEventType.TOOL_EXECUTION_END:
            if foreground:
                state.tool_finished()
            fields = event_contract.tool_end(event)
            if in_flight is not None:
                in_flight.end_tool(fields)
            if not foreground and self._approvals.release_or_hold_terminal(
                _approval_key(event), session_id, fields
            ):
                return
            await self._notify(
                wire_event, session_id, replay_row=RowFacts(seq=event.row_seq), **fields,
                feature_fields={"session_history_fidelity": event_contract.tool_end(event, fidelity=True)},
            )
            return
        if kind is StreamEventType.TOOL_APPROVAL_END:
            await self._end_approval(
                _approval_key(event), session_id, data=dict(event.data)
            )
            return
        if kind is StreamEventType.TOOL_APPROVAL_START:
            if foreground:
                state.tool_started()
            await self._start_approval(event, session_id, wire_event)
            return
        if kind is StreamEventType.AGENT_NOTIFICATION:
            notification_event = event_contract.notification_wire_event(
                event.data.get("kind", "agent_completion"), self._protocol_version()
            )
            opened = getattr(self.runtime, "opened", None)
            await self._notify(
                notification_event,
                session_id,
                data=event_contract.notification_payload(event.data),
                replay_row=notification_row_facts(event, opened.store if opened else None),
            )
            return
        if kind is StreamEventType.ERROR:
            error = (
                {"code": event.error.code, "message": event.error.message}
                if event.error
                else {"code": "unknown", "message": "unknown error"}
            )
            login_provider = None
            if foreground and event.error is not None:
                failed_provider = self.runtime.metadata.provider
                offers_login = event.error.provider_auth_failure
                recovered = await model_selection.recover_async(
                    self.runtime, event.error
                )
                if self._protocol_version() != "1.0":
                    error = recovered
                    if offers_login:
                        login_provider = failed_provider
            login_hint = {"login_provider": login_provider} if login_provider else {}
            overrides = event_contract.auth_error_feature_fields(event, login_hint)
            notify = self._notify
            if overrides:
                notify = functools.partial(notify, feature_fields=overrides)
            await notify(wire_event, session_id, error=error, data={**event.data, **login_hint})
            return
        if kind is StreamEventType.COMPACTION_START:
            await self._notify(wire_event, session_id, data=dict(event.data))
            return
        if kind is StreamEventType.COMPACTION_END:
            await self._notify(wire_event, session_id, data=dict(event.data))
            return
        if foreground and kind is StreamEventType.AGENT_END:
            state.turn_finished()
        await self._notify(wire_event, session_id, data=dict(event.data))
        if kind is StreamEventType.TURN_END:
            self._turn_end_published = True

    async def _start_approval(
        self, event: StreamEvent, session_id: str | None, wire_event: EventDescriptor
    ) -> None:
        await self._approvals.transition(Start(event, session_id, wire_event))

    def event_source(self, session_id: str | None) -> SessionEventSource:
        return SessionEventSource(self.server.controllers.record_for(self).generation, session_id)

    def _protocol_version(self) -> str:
        owner = self.server.controllers.event_owner(self.event_source(
            self.runtime.session_id if self.runtime.opened is not None else None
        ))
        return owner.protocol_version if owner is not None else "1.0"

    def _publish_background_event(self, session_id: str, event: StreamEvent) -> None:
        """Schedule child events from the loop's synchronous sink."""
        self._maybe_idle()
        kind = "approval" if event.type in {
            StreamEventType.TOOL_APPROVAL_START, StreamEventType.TOOL_APPROVAL_END,
        } else "child"
        self.server.controllers.admit_publisher(
            self, self._event(event, session_id=session_id, background=True), kind,
        )

    def _publish_run_work_event(self, session_id: str, event: EventDescriptor, fields: dict[str, object]) -> None:
        connections = self.server.connections
        if connections is None:
            return
        def publish(event: EventDescriptor = event) -> None:
            # the sink may run on a worker thread; check idleness on the loop
            self._maybe_idle()
            if not self.server.controllers.is_closing(self):
                self.server.publish_session_event(self.event_source(session_id), event, **fields)
        try:
            connections.loop.call_soon_threadsafe(publish)
        except RuntimeError:
            if not connections.loop.is_closed():
                raise

    def _publish_memory_notice(self, session_id: str, message: str) -> None:
        """Publish updates only when the client negotiated the optional feature."""
        if self.server.connections is not None:
            self.server.controllers.admit_publisher(
                self,
                self._notify(EventDescriptor.MEMORY_UPDATED, session_id, message=message),
                "memory",
            )

    def _admit_controller(
        self, event: EventDescriptor, session_id: str | None = None, **fields: object
    ) -> object:
        if not self.attached:
            self._maybe_idle()  # a parked approval can change the summary without a live frame
        return self.server.publish_session_event(
            self.event_source(session_id), event, finalizer=event in {
                EventDescriptor.APPROVAL_END, EventDescriptor.TOOL_END,
            }, **fields,
        )

    def _publish_turn_start(
        self, event: StreamEvent, session_id: str | None, turn_id: str | None,
        *, attach_replay: bool = False,
    ) -> Admission:
        data = dict(event.data)
        data.pop("turn_id", None)
        data.setdefault("cause", None)
        overrides = {"served_turn_end": {"data": {**data, "turn_id": turn_id}}} if turn_id is not None else None
        admission = self._admit_event(
            EventDescriptor.TURN_START, session_id,
            data=data, feature_fields=overrides, replay_row=RowFacts(seq=event.row_seq),
            wait_for_write=not attach_replay, owner_only=attach_replay,
        )
        if self._wake_start is not None and self._wake_start[0] is event and admission.kind == "admitted":
            self._wake_start_peer = admission.connection
        return admission

    async def _notify(
        self, event: EventDescriptor, session_id: str | None = None, *, admitted: bool = False,
        feature_fields: event_contract.FeatureFields | None = None, **fields: object,
    ) -> bool:
        if admitted:
            return True
        return await self._admit_event(event, session_id, feature_fields=feature_fields, **fields).delivered()

    def _new_associations(self, session_id: str, data: dict) -> dict | None:
        items = []
        for item in data["items"]:
            key = (session_id, item["source"]["notification_id"])
            if key not in self._announced_associations:
                self._announced_associations.add(key)
                items.append(item)
        return {"items": items} if items else None

    def publish_terminal_association(self, session_id: str, data: dict, seq: int) -> None:
        if fresh := self._new_associations(session_id, data):
            self._admit_event(
                EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED, session_id,
                wait_for_write=False, data=fresh, replay_row=RowFacts(seq=seq),
            )

    def _admit_event(
        self, event: EventDescriptor, session_id: str | None, *, wait_for_write: bool = True,
        feature_fields: event_contract.FeatureFields | None = None, **fields: object,
    ) -> Admission:
        if session_id is None and self.runtime.opened is not None:
            session_id = self.runtime.session_id
        if not self.attached:
            self._maybe_idle()
        return self.server.publish_session_event(
            self.event_source(session_id), event, wait_for_write=wait_for_write, feature_fields=feature_fields,
            keep_admitted=self.server.controllers.is_publisher(self), **fields,
        )

    async def _end_approval(
        self,
        key: ApprovalKey,
        session_id: str | None,
        *,
        data: dict[str, object],
        suppress_write_errors: bool = False,
    ) -> None:
        await self._approvals.transition(
            ExternalEnd(key, session_id, data, suppress_write_errors)
        )

    def _end_stale_approvals(self, session_id: str | None) -> None:
        self._approvals._end_stale_approvals(session_id)

    async def _terminate_pending_approvals(
        self,
        *,
        foreground_only: bool = False,
        suppress_write_errors: bool = False,
        reason: str = "controller_disconnected",
    ) -> None:
        await self._approvals.transition(
            Terminate(foreground_only, suppress_write_errors, reason)
        )


def _approval_key(event: StreamEvent) -> ApprovalKey:
    raw_request_id = event.tool_call.id if event.tool_call is not None else ""
    child_id = event.data.get("agent_instance_id")
    if isinstance(child_id, str) and raw_request_id:
        return child_id, raw_request_id
    return raw_request_id
