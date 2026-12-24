"""Run a scheduled serve wake through its durable terminal and event publication."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, aclosing
from typing import TYPE_CHECKING

from ..protocol.types import ErrorInfo, StreamEvent, StreamEventType
from .delivery import TurnOutcome

if TYPE_CHECKING:
    from .control import ServeControl
    from .host_commands import SessionHostCommands


async def run_notification_turn(
    self: ServeControl,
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
    mesh = getattr(loop, "mesh_status_owner", None)
    agent_end: StreamEvent | None = None
    terminal_events: list[StreamEvent] = []
    notification_retry = False
    retry_batch = None
    owns_notifications = False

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
            if mesh:
                from ..mesh_status.occurrence import TurnBinding

                retry_batch = loop.store.delivery_fold.wake_retry_batch()
                # Format support alone does not change ordinary serve delivery.
                # A persisted claim retains its owner even if signing is unavailable.
                owns_notifications = retry_batch is not None or mesh.signing_configured
                await loop.store.begin_wake_occurrence(TurnBinding(turn_id, None))
            async with aclosing(loop.run_notification_turn(
                occurrence_turn_id=turn_id if mesh else None, retry_batch=retry_batch,
                own_notifications=owns_notifications,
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
                        if owns_notifications and event.error is not None:
                            from ..submission.notification_retry import (
                                NotificationFailure,
                                retryable_notification_failure,
                            )

                            notification_retry = (
                                getattr(event.error, "code", None) == "subscription_limit"
                                or retryable_notification_failure(NotificationFailure(event.error, event.data))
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
                    agent_end=agent_end, notification_retry=notification_retry, retry_batch=retry_batch,
                )
    if notification_retry:
        self._schedule_background_wake(session_id)
    for event in terminal_events:
        await self._event(event, session_id=session_id, turn_id=turn_id)
    if agent_end is not None:
        await self._event(agent_end, session_id=session_id, turn_id=turn_id)
    if outcome is TurnOutcome.COMPLETED:
        await self.deliveries.continue_after_turn(session_id, state)
