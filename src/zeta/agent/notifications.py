"""Agent-loop integration for the single step-delivery flow."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Literal

from ..core.abort import AbortSignal as ToolAbortSignal
from ..core.store import ConversationStore
from ..core.store._child_runs import run_row_identity
from ..protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from ..providers.rate_limit_hold import RATE_LIMIT_PROBE_SECONDS
from ..telemetry import SpanHandle
from ..telemetry.fact_versions import decision
from ..telemetry.facts import (
    Decision,
    Kind,
    LinkFact,
    NotificationKind,
    Operation,
    OperationOutcome,
    Result,
)
from .pending_delivery import (
    DeliveryPublications,
    PreparedRequest,
    StepDeliveryFlow,
    delivery_preview,
)
from .turn_limit import project_notification_data

WakeState = Literal["idle", "scheduled", "running"]


def _now() -> datetime:
    return datetime.now(UTC)


class _NotificationHold:
    """The one owner of "may a root notification turn start now": not while the
    active account holds a rate or subscription limit. A refusal keeps one release timer
    armed, so the notification starts once after the reset, a switch, or a success."""

    def __init__(self) -> None:
        self._timer: asyncio.TimerHandle | None = None

    def admits(self, loop: Any) -> bool:
        """Refusing arms the release timer as a side effect."""
        if loop.agent_instance_id is not None:
            return True
        until = self._held_until(loop)
        if until is None:
            self.close()
            return True
        self._arm(loop, min((until - _now()).total_seconds(), RATE_LIMIT_PROBE_SECONDS))
        return False

    def refresh(self, loop: Any) -> None:
        """Arm the release timer when pending notifications wait for a held account; never wakes."""
        flow = loop.step_delivery
        if loop.agent_instance_id is None and flow is not None and flow.has_pending_edge:
            self.admits(loop)

    def gated(self, loop: Any) -> bool:
        """Pending notifications wait for a held account; no side effect."""
        flow = loop.step_delivery
        return (
            loop.agent_instance_id is None
            and flow is not None
            and flow.has_pending_edge
            and (self._timer is not None or self._held_until(loop) is not None)
        )

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    @staticmethod
    def _held_until(loop: Any) -> datetime | None:
        held_until = getattr(getattr(loop, "account_context", None), "held_until", None)
        return None if held_until is None else held_until(_now())

    def _arm(self, loop: Any, delay: float) -> None:
        flow = loop.step_delivery
        if self._timer is not None or flow is None or flow.owner_loop.is_closed():
            return
        self._timer = flow.owner_loop.call_later(max(delay, 0.0), self._fire, loop)

    def _fire(self, loop: Any) -> None:
        self._timer = None
        flow = loop.step_delivery
        # a held account re-arms inside admits; the wall clock is read again on each fire
        if loop._closed or flow is None or not flow.has_pending_edge or not self.admits(loop):
            return
        if loop._turn_active:
            loop._delivery_wake_pending = True
        else:
            loop._background_owner.notify_wake()


class _NotificationBackoff:
    """A wake timer only. The staged fold decides which attempt may run."""

    def __init__(self) -> None:
        self._timer: asyncio.TimerHandle | None = None
        self._ready = False
        self._delay = 1.0

    def admits(self, loop: Any) -> bool:
        batch = loop.store.delivery_fold.wake_retry_batch()
        if batch is None:
            self.close()
            return True
        if batch.state == "runnable" or self._ready:
            return True
        if self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(self._delay, self._fire, loop)
            self._delay = min(self._delay * 2, 30.0)
        return False

    def dispatched(self) -> None:
        self._ready = False

    def _fire(self, loop: Any) -> None:
        self._timer = None
        self._ready = True
        if not loop._closed:
            loop._background_owner.notify_wake()

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._ready = False
        self._delay = 1.0


class AgentNotificationMixin:
    """Route idle notification turns through ``StepDeliveryFlow``."""

    _notification_turn_scheduled: bool = False
    step_delivery: StepDeliveryFlow | None = None
    _notification_hold: _NotificationHold
    _notification_backoff: _NotificationBackoff
    _inbox_delivery_in_flight: set[str] | None

    def _initialize_step_delivery(self, store: ConversationStore) -> None:
        self.tool_registry.delivery_flow = self._ensure_step_delivery
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        flow = StepDeliveryFlow(
            store,
            wake_sink=self._on_step_delivery_edge,
            context_assembler=self.context_assembler,
            causal_episodes=self._background_owner.causal_episodes,
            deferred_policies=self._background_owner.deferred_policies,
        )
        flow.initialize_resident_edges()
        self._background_owner.conversation_channel.register_delivery_flow(
            self.agent_instance_id, flow
        )
        self.step_delivery = flow

    def _delivery_fact(self, trigger: Decision, notification_id: str | None = None,
                       source_kind: object = None) -> None:
        kind = None
        if notification_id is not None:
            try:
                kind = NotificationKind(source_kind)
            except ValueError:
                kind = NotificationKind.OTHER
        decision(getattr(self, 'capture_recorder', None), Kind.NOTIFICATION, trigger,
                 link=LinkFact('notification', notification_id) if notification_id is not None else None,
                 notification_kind=kind)

    def _delivery_publication_events(
        self, publications: object
    ) -> tuple[StreamEvent, ...]:
        if not isinstance(publications, DeliveryPublications):
            return ()
        events = [
            StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data={
                    "notification_id": notification.id,
                    **project_notification_data(notification.data),
                    "kind": notification.data.get("kind", "agent_completion"),
                    "tui_presented": self.store.is_agent_notification_presented_to_tui(
                        notification.id
                    ),
                },
                row_seq=notification.seq,
            )
            for notification in publications.notifications
        ]
        for notification in publications.notifications:
            self._delivery_fact(Decision.PUBLISH, notification.id, notification.data.get("kind", "agent_completion"))
        prompt = publications.delivered_prompt
        if prompt is not None and self.agent_instance_id is not None:
            events.append(
                StreamEvent(
                    StreamEventType.CHILD_MESSAGE_DELIVERED,
                    data={
                        "agent_instance_id": self.agent_instance_id,
                        "child_session_id": self.store.session_id,
                        "prompt_id": prompt.id,
                        "child_label": self.agent_instance_id,
                        "preview": delivery_preview(str(prompt.data["text"])),
                    },
                )
            )
        return tuple(events)

    async def _acknowledge_step_delivery(
        self, flow: StepDeliveryFlow, inbox_delivery: set[str],
    ) -> DeliveryPublications:
        for entry in flow.active_publications.notifications:
            if entry.data.get("kind") == "project_inbox":
                inbox_delivery.update(entry.data.get("message_ids", ()))
        publications = await flow.acknowledge_active()
        self._delivering_prompt_id = None
        for notification in publications.notifications:
            self._delivery_fact(Decision.ACKNOWLEDGE, notification.id, notification.data.get("kind", "agent_completion"))
        return publications

    def _on_step_delivery_edge(self, _source: str) -> None:
        self._schedule_transcript_index()
        if self.agent_instance_id is not None:
            self._background_owner.conversation_channel.wake(self.agent_instance_id)
        elif self._turn_active:
            self._delivery_wake_pending = True
        else:
            self._background_owner.notify_wake()

    async def _ensure_step_delivery(self) -> StepDeliveryFlow:
        flow = self.step_delivery
        if flow is not None:
            await flow.initialize()
            return flow
        flow = StepDeliveryFlow(
            self.store,
            wake_sink=self._on_step_delivery_edge,
            context_assembler=self.context_assembler,
            causal_episodes=self._background_owner.causal_episodes,
            deferred_policies=self._background_owner.deferred_policies,
        )
        await flow.initialize()
        self._background_owner.conversation_channel.register_delivery_flow(
            self.agent_instance_id, flow
        )
        flow.initialize_resident_edges()
        self.step_delivery = flow
        await flow.admit_terminal("idle_wake")
        return flow

    def notify_background_persisted(self) -> None:
        """Arm an external durable notification and wake only an idle loop."""

        flow = self.step_delivery
        if flow is not None:
            flow.wake("notification")
        elif self.agent_depth > 0 and self.agent_instance_id is not None:
            self._background_owner.conversation_channel.wake(self.agent_instance_id)
        else:
            self._background_owner.notify_wake()
        self._schedule_transcript_index()

    def run_harness_notice_turn(
        self,
        notice: Message,
        *,
        task_deadline: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Run one zeta-authored notice without representing it as user input."""

        if notice.role is not MessageRole.SYSTEM:
            raise ValueError("harness notice must have the system role")
        self._abort_admitted = False
        return self._run_turn(
            "",
            origin=MessageOrigin.HARNESS_NUDGE,
            system_message=notice,
            task_deadline=task_deadline,
        )

    def run_turn(
        self,
        user_text: str,
        *,
        origin: MessageOrigin,
        user_message: Message | None = None,
        persist_user_message: bool = True,
        abort_signal: ToolAbortSignal | None = None,
        host_environment: Mapping[str, str] | None = None,
        host_instruction: str = "",
        allow_assistant_reset: bool = True,
        inbox_delivery: set[str] | None = None,
        occurrence_turn_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self._abort_admitted = False
        wake_request = None
        if inbox_delivery is None and getattr(self, "mesh_status_owner", None) is not None:
            from ..mesh_status.wake_facts import RequestWake

            wake_request = RequestWake("local" if origin is MessageOrigin.USER else None)
        return self._run_turn(
            user_text,
            wake_request=wake_request, occurrence_turn_id=occurrence_turn_id,
            origin=origin,
            user_message=user_message,
            persist_user_message=persist_user_message,
            abort_signal=abort_signal,
            host_environment=host_environment,
            host_instruction=host_instruction,
            allow_assistant_reset=allow_assistant_reset,
            inbox_delivery=inbox_delivery,
        )

    async def _run_turn(
        self,
        user_text: str,
        *,
        origin: MessageOrigin,
        user_message: Message | None = None,
        persist_user_message: bool = True,
        abort_signal: ToolAbortSignal | None = None,
        notification_turn: bool = False,
        wake_request=None,
        system_message: Message | None = None,
        host_environment: Mapping[str, str] | None = None,
        host_instruction: str = "",
        allow_assistant_reset: bool = True,
        task_deadline: float | None = None,
        inbox_delivery: set[str] | None = None,
        occurrence_turn_id: str | None = None,
        retry_batch=None,
        own_notifications: bool = True,
        before_dispatch: Callable[[PreparedRequest, StepDeliveryFlow], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self._notification_turn_scheduled = False
        self._turn_active = True
        mesh = getattr(self, "mesh_status_owner", None)
        if mesh is not None and occurrence_turn_id is None:
            from ..mesh_status.occurrence import TurnBinding

            occurrence_turn_id = uuid.uuid4().hex
            try:
                await self.store.begin_wake_occurrence(TurnBinding(
                    occurrence_turn_id, wake_request.source if wake_request is not None else None,
                    wake_request.notify if wake_request is not None else False,
                ))
            except BaseException:
                self._turn_active = False
                mesh.changed()
                raise
        if mesh is not None:
            mesh.changed()
        self._mesh_occurrence_id = occurrence_turn_id if mesh is not None and own_notifications else None
        self._mesh_retry_batch = retry_batch
        turn_id = occurrence_turn_id
        telemetry = self.telemetry
        turn_span: SpanHandle | None = None
        turn_operation = None
        recorder = getattr(self, "capture_recorder", None)
        run_id = self.agent_instance_id
        outcome = "finished"
        failure: object | None = None
        notification_retry = False

        def settle(span: SpanHandle, span_outcome: str) -> None:
            span.set_outcome(span_outcome)
            # a stream ERROR fails the turn without an exception; turn_limit is a designed stop, not an error
            if span_outcome == "failed" and failure is not None:
                span.fail(failure)

        def close_turn(turn_outcome: str, exc: BaseException | None = None) -> None:
            nonlocal turn_operation
            if turn_operation is not None:
                result = {
                    "finished": Result.SUCCESS, "failed": Result.FAILED, "turn_limit": Result.TURN_LIMIT,
                    "cancelled": Result.CANCELLED, "redispatched": Result.INTERRUPTED,
                    "interrupted": Result.INTERRUPTED,
                }[turn_outcome]
                turn_operation.finish(OperationOutcome(Kind.TURN, result))
                turn_operation = None
            if turn_span is not None:
                settle(turn_span, turn_outcome)
                turn_span.__exit__(None if exc is None else type(exc), exc, None)

        with self._inbox_delivery_scope(inbox_delivery) as receipt, telemetry.agent_span(
            self.agent_profile,
            agent_name=self.agent_profile,
            conversation_id=self.conversation_id,
            model=getattr(self.backend, "model", ""),
            depth=self.agent_depth,
            background=self.agent_background,
            run_id=run_id,
            parent_run_id=None if run_id is None else run_row_identity(run_id)[1],
        ) as agent_span, ExitStack() as delivery_scope:
            stream = self._run_turn_impl(
                user_text,
                origin=origin,
                user_message=user_message,
                persist_user_message=persist_user_message,
                abort_signal=abort_signal,
                system_message=system_message,
                notification_turn=notification_turn,
                host_environment=host_environment,
                host_instruction=host_instruction,
                allow_assistant_reset=allow_assistant_reset,
                task_deadline=task_deadline,
                inbox_delivery=receipt,
                delivery_scope=delivery_scope,
                occurrence_turn_id=occurrence_turn_id,
                before_dispatch=before_dispatch,
            )
            try:
                try:
                    async for event in stream:
                        # turn spans follow the loop's own turn events, so the
                        # inference span the loop opens next is their child
                        if event.type is StreamEventType.TURN_START:
                            if occurrence_turn_id is None and event.row_seq is not None:
                                turn_id = event.data["turn_id"]
                            close_turn("redispatched")  # a redispatch starts a turn without TURN_END
                            turn_span = telemetry.turn_span(
                                conversation_id=self.conversation_id,
                                turn_number=event.data.get("turn", 0),
                                notification=notification_turn,
                            )
                            turn_span.__enter__()
                            if recorder is not None:
                                turn_operation = recorder.begin_operation(Operation(
                                    Kind.TURN, turn_id=turn_id, turn_number=event.data.get("turn", 0),
                                ))
                        elif event.type is StreamEventType.TURN_END and turn_span is not None:
                            turn_span.set_tool_count(tool_count=event.data.get("tool_calls", 0))
                            close_turn("finished")
                            turn_span = None
                        elif event.type is StreamEventType.ERROR:
                            failure = event.error
                            if mesh is not None and notification_turn and own_notifications and failure is not None:
                                from ..submission.notification_retry import (
                                    NotificationFailure,
                                    retryable_notification_failure,
                                )

                                notification_retry = (
                                    getattr(failure, "code", None) == "subscription_limit"
                                    or retryable_notification_failure(NotificationFailure(failure, event.data))
                                )
                            outcome = "turn_limit" if getattr(failure, "code", None) == "max_turns" else "failed"
                        elif event.type is StreamEventType.AGENT_END:
                            event = await self._complete_inbox_delivery(
                                event, turn_id, outcome, receipt, defer_turn_end=inbox_delivery is not None,
                                notification_retry=notification_retry, retry_batch=retry_batch,
                            )
                        yield event
                finally:
                    try:
                        await stream.aclose()
                    except BaseException:  # noqa: BLE001, S110 - preserve turn cleanup
                        pass
                    if self.child_turn_control is not None:
                        self.child_turn_control.abandon_completion()
                    self.store.retire_terminal_approval_executions()
                    self._viewed_delivery_binding = None
                    self._turn_active = False
                    self._mesh_occurrence_id = None
                    self._mesh_retry_batch = None
                    if mesh is not None:
                        terminal = outcome if outcome in {"failed", "cancelled"} else "completed"
                        mesh.changed(terminal)
                    self._delivering_prompt_id = None
                    flow = self.step_delivery
                    if flow is not None:
                        flow.release_active()
                    # a turn that ended on a held account arms the release with no frontend query
                    self._notification_hold.refresh(self)
                    if mesh is not None and notification_turn and inbox_delivery is None:
                        self._notification_retry_admits()
                    if self.agent_instance_id is None and self._delivery_wake_pending:
                        self._delivery_wake_pending = False
                        self._background_owner.notify_wake()
            except BaseException as exc:
                outcome = "cancelled" if isinstance(exc, (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)) else "failed"
                settle(agent_span, outcome)
                close_turn(outcome, exc)
                raise
            if self._abort_admitted:
                outcome = "interrupted"
            elif self.child_turn_control is not None and self.child_turn_control.exhausted:
                outcome = "turn_limit"
            settle(agent_span, outcome)
            close_turn(outcome)

    async def _complete_inbox_delivery(
        self, event: StreamEvent, turn_id: str | None, outcome: str,
        receipt: set[str], *, defer_turn_end: bool, notification_retry: bool, retry_batch=None,
    ) -> StreamEvent:
        completed = outcome == "finished" and not self._abort_admitted and not (
            self.child_turn_control and self.child_turn_control.exhausted
        )
        message_ids = tuple(sorted(receipt)) if completed else ()
        if defer_turn_end:
            return replace(event, inbox_message_ids=message_ids) if message_ids else event
        if message_ids or getattr(self, "mesh_status_owner", None) is not None:
            reason = "completed" if completed else "user_stop" if self._abort_admitted else "error"
            await self.store.append_turn_end_async(turn_id or uuid.uuid4().hex, reason, inbox_message_ids=message_ids,
                                                 notification_retry=notification_retry, retry_batch=retry_batch)
        return event

    @contextmanager
    def inbox_turn_delivery(self) -> Iterator[set[str]]:
        """Expose this turn’s consumed ids to the inbox scanner until settlement."""
        receipt: set[str] = set()
        previous = self._inbox_delivery_in_flight
        self._inbox_delivery_in_flight = receipt
        try:
            yield receipt
        finally:
            self._inbox_delivery_in_flight = previous

    def _inbox_delivery_scope(self, served: set[str] | None) -> AbstractContextManager[set[str]]:
        return self.inbox_turn_delivery() if served is None else nullcontext(served)

    def set_background_wake_callback(self, callback: Callable[[], None] | None) -> None:
        if callback is None:
            self._background_owner.set_wake_callback(None)
            return
        self._background_owner.set_wake_callback(
            lambda: callback() if not self._turn_active and not self._closed else None
        )

    def _notification_retry_admits(self) -> bool:
        return self.mesh_status_owner is None or self._notification_backoff.admits(self)

    def notification_system_message(self) -> Message | None:
        """The pending wake, or None; a refusal by the account gate arms its release timer."""
        if self.step_delivery is None:
            self._initialize_step_delivery(self.store)
        flow = self.step_delivery
        if flow is not None:
            flow.initialize_resident_edges()
        if flow is None or not flow.has_pending_edge or not self._notification_hold.admits(self) or not self._notification_retry_admits():
            return None
        return Message(MessageRole.SYSTEM, [TextContent("background updates pending")])

    def schedule_notification_turn(self) -> bool:
        if self._turn_active or self._notification_turn_scheduled:
            return False
        flow = self.step_delivery
        if flow is not None:
            flow.initialize_resident_edges()
        if flow is None or not flow.has_pending_edge or not self._notification_hold.admits(self) or not self._notification_retry_admits():
            return False
        self._notification_turn_scheduled = True
        self._notification_backoff.dispatched()
        self._delivery_fact(Decision.SCHEDULE)
        return True

    def cancel_scheduled_notification_turn(self) -> None:
        if self._notification_turn_scheduled:
            self._delivery_fact(Decision.CANCEL)
        self._notification_turn_scheduled = False

    def schedule_notification_history_retry(self) -> None:
        flow = self.step_delivery
        if flow is not None:
            flow.wake("notification")

    @property
    def notification_gated(self) -> bool:
        """Pending notifications wait for a held account; serve parking and the TUI notification retry read it."""
        return self._notification_hold.gated(self)

    def _account_succeeded(self, account: object) -> None:
        """A request on ``account`` succeeded: release notifications its limit held."""
        clear = getattr(getattr(self, "account_context", None), "clear_limit_hold", None)
        flow = self.step_delivery
        if (
            clear is not None and clear(account) and self.agent_instance_id is None
            and flow is not None and flow.has_pending_edge
        ):
            # the turn is active; its finally wakes the frontend, which asks the gate again
            self._delivery_wake_pending = True

    @property
    def notification_turn_state(self) -> WakeState:
        if self._turn_active:
            return "running"
        if self._notification_turn_scheduled:
            return "scheduled"
        return "idle"

    def has_pending_notification_turn(self, notification_turn: bool) -> bool:
        flow = self.step_delivery
        return bool(
            flow is not None
            and flow.has_pending_edge
            and (notification_turn or self.agent_depth > 0)
        )

    def run_notification_turn(
        self,
        *,
        abort_signal: ToolAbortSignal | None = None,
        host_environment: Mapping[str, str] | None = None,
        host_instruction: str = "",
        task_deadline: float | None = None,
        inbox_delivery: set[str] | None = None,
        occurrence_turn_id: str | None = None,
        retry_batch=None,
        own_notifications: bool = True,
        before_dispatch: Callable[[PreparedRequest, StepDeliveryFlow], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if (
            not self._notification_turn_scheduled
            and not self.schedule_notification_turn()
        ):
            raise RuntimeError("no pending agent notifications")
        if own_notifications and retry_batch is None and getattr(self, "mesh_status_owner", None) is not None:
            retry_batch = self.store.delivery_fold.wake_retry_batch()
        self._abort_admitted = False
        return self._run_turn(
            "",
            origin=MessageOrigin.NOTIFICATION,
            persist_user_message=False,
            abort_signal=abort_signal,
            notification_turn=True,
            inbox_delivery=inbox_delivery,
            occurrence_turn_id=occurrence_turn_id, retry_batch=retry_batch,
            own_notifications=own_notifications,
            host_environment=host_environment,
            host_instruction=host_instruction,
            task_deadline=task_deadline,
            before_dispatch=before_dispatch,
        )
