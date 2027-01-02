"""Agent-loop integration for the single step-delivery flow."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Literal

from ..core.abort import AbortSignal as ToolAbortSignal
from ..core.store import ConversationStore
from ..core.store._child_runs import run_row_identity
from ..core.store._delivery_fold import is_waking_notification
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
from ..upgrade import hooks as upgrade_hooks
from ..watch.reader import list_watches
from ..watch.runtime import RuntimeWatches
from .pending_delivery import (
    DeliveryPublications,
    PreparedRequest,
    StepDeliveryFlow,
    delivery_preview,
)
from .turn_limit import project_notification_data

# Operator notifications: one closed signal when a root session needs the operator.
# The kind is the only data; every surface (terminal, serve, hooks) shows a fixed text
# for it, so no tool, provider, or user text reaches a terminal escape.

OperatorNotifyKind = Literal["completion", "approval", "error"]

OPERATOR_NOTIFY_TEXT: dict[OperatorNotifyKind, str] = {
    "completion": "zeta: turn finished",
    "approval": "zeta: approval needed",
    "error": "zeta: turn failed",
}


def turn_end_kind(outcome: str, *, settled: bool) -> OperatorNotifyKind | None:
    """The one signal for a root turn's AGENT_END, or None when the turn did not end its work.

    ``outcome`` is the turn's failure state; ``settled`` says its latest model step
    reached TURN_END. An error turn never also reports completion, and a
    turn stopped before its step (a wake deferred for context capacity, a refused dispatch)
    is not a completion: it resumes later and signals then.
    """

    if outcome != "finished":
        return "error"
    return "completion" if settled else None


WakeState = Literal["idle", "scheduled", "running"]


def _now() -> datetime:
    return datetime.now(UTC)


logger = logging.getLogger(__name__)


class _NotificationHold:
    """The one owner of "may a root notification turn start now": not while an upgrade
    holds admission, nor while the active account holds a rate or subscription limit.
    A refusal keeps one release armed (the upgrade's reopen, or a timer), so the
    notification starts once after the reopen, the reset, a switch, or a success."""

    def __init__(self) -> None:
        self._timer: asyncio.TimerHandle | None = None
        self._upgrade_armed = False

    def admits(self, loop: Any) -> bool:
        """Refusing arms the release as a side effect."""
        if loop.agent_instance_id is not None:
            return True
        if upgrade_hooks.admission_closed():
            # Durable already: wake once the drain fails or the relaunch restores this root.
            if not self._upgrade_armed:
                self._upgrade_armed = True
                upgrade_hooks.when_open(lambda: self._upgrade_release(loop))
            return False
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
        return flow is not None and flow.has_pending_edge and self.waiting(loop)

    def waiting(self, loop: Any) -> bool:
        # An acknowledged inbox row may not be pending again until a rescan.
        return loop.agent_instance_id is None and (self._timer is not None or self._held_until(loop) is not None)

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

    def _upgrade_release(self, loop: Any) -> None:
        self._upgrade_armed = False
        self._wake(loop)

    def _fire(self, loop: Any) -> None:
        self._timer = None
        self._wake(loop)

    def _wake(self, loop: Any) -> None:
        flow = loop.step_delivery
        # a held account re-arms inside admits; the wall clock is read again on each fire
        if loop._closed or flow is None or not flow.has_pending_edge or not self.admits(loop):
            return
        if loop._turn_active:
            flow.owe_wake()
        else:
            loop._background_owner.notify_wake()


class AgentNotificationMixin:
    """Route idle notification turns through ``StepDeliveryFlow``."""

    _notification_turn_scheduled: bool = False
    step_delivery: StepDeliveryFlow | None = None
    _runtime_watches: RuntimeWatches | None = None
    _notification_hold: _NotificationHold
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
        if (supervisor := getattr(self, "_lane_supervisor", None)) is not None:
            supervisor.delivery_edge()
        flow = self.step_delivery
        if self.agent_instance_id is None and self._turn_active and flow is not None:
            # the root frontend ignores wakes while a turn runs; the turn end pays this one
            flow.owe_wake()
        else:
            self._wake_consumer()

    def _wake_consumer(self) -> None:
        """Root: the frontend wake. Child: its consumer loop's channel wake."""
        if self.agent_instance_id is not None:
            self._background_owner.conversation_channel.wake(self.agent_instance_id)
        else:
            self._background_owner.notify_wake()

    async def _ensure_step_delivery(self) -> StepDeliveryFlow:
        flow = self.step_delivery
        if flow is not None:
            await flow.initialize()
            await self._start_runtime_watches(flow)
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
        await self._start_runtime_watches(flow)
        return flow

    async def _start_runtime_watches(self, flow: StepDeliveryFlow) -> None:
        if self._closed or not self.store.child_park_enabled or self._runtime_watches is not None:
            return
        instance_id = self.agent_instance_id
        session_id = run_row_identity(instance_id)[0] if instance_id else self.store.session_id
        opened = getattr(self, "_role_opened", None) if instance_id is None else None
        role_watches = opened.watches if opened is not None else None
        watches = RuntimeWatches(
            flow, session_id, instance_id, self._wake_consumer,
            on_change=self._background_owner.watch_changed,
            effects=role_watches.effects if role_watches is not None else self._background_owner.watch_effects,
            incoming=role_watches.incoming() if role_watches is not None else None,
        )
        self._runtime_watches = watches
        await watches.start()

    async def watch_action(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        if arguments.get("action") == "list":
            if not set(arguments) <= {"action", "child_run_id"}:
                raise ValueError("invalid watch action")
            own_run_id = self.agent_instance_id
            session_id = run_row_identity(own_run_id)[0] if own_run_id else self.store.session_id
            if "child_run_id" in arguments:
                target = arguments["child_run_id"]
                if type(target) is not str:
                    raise ValueError("invalid child run id")
            else:
                target = own_run_id
            return list(await list_watches(
                self.store, session_id, target,
                caller_run_id=own_run_id,
                owner=getattr(self, "_background_owner", None),
            ))
        if "child_run_id" in arguments:
            raise ValueError("invalid watch action")
        await self._ensure_step_delivery()
        watches = self._runtime_watches
        if watches is None:
            raise ValueError("watches are unavailable for this session")
        return await watches.action(arguments)

    def notify_background_persisted(self) -> None:
        """Arm an external durable notification and wake only an idle loop."""

        flow = self.step_delivery
        if flow is not None:
            if flow.has_waking_notifications:
                flow.wake("notification")
        elif any(
            is_waking_notification(entry.data)
            for entry in self.store.delivery_fold.active_notifications.values()
        ):
            if self.agent_depth > 0 and self.agent_instance_id is not None:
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
    ) -> AsyncIterator[StreamEvent]:
        self._abort_admitted = False
        return self._run_turn(
            user_text,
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
        system_message: Message | None = None,
        host_environment: Mapping[str, str] | None = None,
        host_instruction: str = "",
        allow_assistant_reset: bool = True,
        task_deadline: float | None = None,
        inbox_delivery: set[str] | None = None,
        before_dispatch: Callable[[PreparedRequest, StepDeliveryFlow], Awaitable[bool]] | None = None,
        fleet_only: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        self._notification_turn_scheduled = False
        self._turn_active = True
        flow = self.step_delivery
        attempted_wake = (
            flow.wake_inputs()
            if notification_turn and self.agent_instance_id is None
            and before_dispatch is None and flow is not None
            else None
        )
        # an idle compaction never runs beside a turn: cancel it before the turn reads context
        try:
            await self.idle_compaction.preempt()
        except BaseException:
            self._turn_active = False
            raise
        turn_id = None
        telemetry = self.telemetry
        turn_span: SpanHandle | None = None
        turn_operation = None
        recorder = getattr(self, "capture_recorder", None)
        run_id = self.agent_instance_id
        outcome = "finished"
        failure: object | None = None
        operator_notified = False
        step_ended = False  # the latest model step reached TURN_END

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
        ) as agent_span, ExitStack() as delivery_scope, ExitStack() as watch_scope:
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
                watch_scope=watch_scope,
                before_dispatch=before_dispatch,
                fleet_only=fleet_only,
            )
            try:
                try:
                    async for event in stream:
                        # turn spans follow the loop's own turn events, so the
                        # inference span the loop opens next is their child
                        if event.type is StreamEventType.TURN_START:
                            if event.row_seq is not None:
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
                            outcome = "turn_limit" if getattr(failure, "code", None) == "max_turns" else "failed"
                            # input the turn claimed but no provider accepted still shows its card once
                            if (flow := self.step_delivery) is not None:
                                for card in self._delivery_publication_events(
                                    flow.unaccepted_publications(woken=notification_turn)
                                ):
                                    yield card
                        elif event.type is StreamEventType.AGENT_END:
                            event = await self._complete_inbox_delivery(
                                event, turn_id, outcome, receipt, defer_turn_end=inbox_delivery is not None,
                            )
                            # one signal per root turn; the operator's own interrupt needs none
                            kind = turn_end_kind(outcome, settled=step_ended)
                            if (kind is not None and not operator_notified and self.agent_depth == 0
                                    and not self._abort_admitted):
                                operator_notified = True
                                self._notify_operator(kind)
                        if event.type in (StreamEventType.TURN_START, StreamEventType.TURN_END):
                            step_ended = event.type is StreamEventType.TURN_END
                        yield event
                finally:
                    try:
                        await stream.aclose()
                    except BaseException:  # noqa: BLE001, S110 - preserve turn cleanup
                        pass
                    watch_scope.close()
                    if self.child_turn_control is not None:
                        self.child_turn_control.abandon_completion()
                    self.store.retire_terminal_approval_executions()
                    self._viewed_delivery_binding = None
                    self._turn_active = False
                    self._delivering_prompt_id = None
                    flow = self.step_delivery
                    if flow is not None:
                        flow.release_active()
                    # a turn that ended on a held account arms the release with no frontend query
                    self._notification_hold.refresh(self)
                    if attempted_wake is not None and flow is not None:
                        flow.settle_wake(
                            attempted_wake,
                            acknowledged_inbox_ids=receipt,
                            account_held=self._notification_hold.waiting(self),
                        )
                    if flow is not None and flow.settle_owed_wake():
                        self._wake_consumer()
                    self.idle_compaction.turn_ended()
            except BaseException as exc:
                outcome = "cancelled" if isinstance(exc, (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)) else "failed"
                # a raised root failure is the turn's error signal; a cancellation stays silent
                if (outcome == "failed" and not operator_notified and self.agent_depth == 0
                        and not self._abort_admitted):
                    operator_notified = True
                    self._notify_operator("error")
                settle(agent_span, outcome)
                close_turn(outcome, exc)
                raise
            if self._abort_admitted:
                outcome = "interrupted"
            elif self.child_turn_control is not None and self.child_turn_control.exhausted:
                outcome = "turn_limit"
            settle(agent_span, outcome)
            close_turn(outcome)

    def _notify_operator(self, kind: OperatorNotifyKind) -> None:
        """Signal one live root event: the frontends get a live-only event, hooks get ``notification``.

        Best effort: a failing hook or frontend sink never fails the turn or approval that signals.
        """

        if self.hooks is not None:
            try:
                self.hooks.notification(kind)
            except Exception:
                logger.exception("notification hook dispatch failed")
        try:
            self._publish_background_event(
                StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": kind})
            )
        except Exception:
            logger.exception("operator notification publication failed")

    async def _complete_inbox_delivery(
        self, event: StreamEvent, turn_id: str | None, outcome: str,
        receipt: set[str], *, defer_turn_end: bool,
    ) -> StreamEvent:
        if (
            not receipt or outcome != "finished" or self._abort_admitted
            or (self.child_turn_control and self.child_turn_control.exhausted)
        ):
            return event
        message_ids = tuple(sorted(receipt))
        if defer_turn_end:
            return replace(event, inbox_message_ids=message_ids)
        await self.store.append_turn_end_async(
            turn_id or uuid.uuid4().hex, "completed", inbox_message_ids=message_ids,
        )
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

    def notification_system_message(self) -> Message | None:
        """The pending wake, or None; a refusal by the account gate arms its release timer."""
        if self.step_delivery is None:
            self._initialize_step_delivery(self.store)
        if not self._notification_wake_admitted():
            return None
        return Message(MessageRole.SYSTEM, [TextContent("background updates pending")])

    def schedule_notification_turn(self, *, history_retry: bool = False) -> bool:
        if self._turn_active or self._notification_turn_scheduled:
            return False
        if not self._notification_wake_admitted(history_retry=history_retry):
            return False
        self._notification_turn_scheduled = True
        self._delivery_fact(Decision.SCHEDULE)
        return True

    def _notification_wake_admitted(self, *, history_retry: bool = False) -> bool:
        flow = self.step_delivery
        if flow is None:
            return False
        flow.initialize_resident_edges()
        return flow.admits_wake(history_retry=history_retry) and self._notification_hold.admits(self)

    def cancel_scheduled_notification_turn(self) -> None:
        if self._notification_turn_scheduled:
            self._delivery_fact(Decision.CANCEL)
        self._notification_turn_scheduled = False

    def admit_notification_history_retry(self) -> bool:
        """Schedule one classified retry without unlocking automatic wakes."""
        self.rearm_notification_history_retry()
        return self.schedule_notification_turn(history_retry=True)

    def rearm_notification_history_retry(self) -> None:
        flow = self.step_delivery
        if flow is not None and flow.has_waking_notifications:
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
            # the turn is active; its end wakes the frontend, which asks the gate again
            flow.owe_wake()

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
        before_dispatch: Callable[[PreparedRequest, StepDeliveryFlow], Awaitable[bool]] | None = None,
        fleet_only: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        if (
            not self._notification_turn_scheduled
            and not self.schedule_notification_turn()
        ):
            raise RuntimeError("no pending agent notifications")
        self._abort_admitted = False
        return self._run_turn(
            "",
            origin=MessageOrigin.NOTIFICATION,
            persist_user_message=False,
            abort_signal=abort_signal,
            notification_turn=True,
            inbox_delivery=inbox_delivery,
            host_environment=host_environment,
            host_instruction=host_instruction,
            task_deadline=task_deadline,
            before_dispatch=before_dispatch,
            fleet_only=fleet_only,
        )
