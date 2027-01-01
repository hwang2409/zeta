"""Replay output transitions of the one connection output owner."""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from .. import event_contract
from ..handlers import validation
from ..handlers.history import LegacyJoinCaller, replay_history
from ..protocol import (
    Access,
    ErrorDescriptor,
    EventDescriptor,
    FrameCodec,
    ProtocolError,
    _Frame,
)
from . import (
    DROP,
    EVICT,
    ChargeKey,
    DeferredFrame,
    DeferredOutput,
    PendingReplayJoin,
    ReplayEnd,
    ReplayScopeId,
    _Subscription,
    history_features,
    rows,
)

if TYPE_CHECKING:
    from ..session_controllers import SessionUse

# a peer whose pending write drains nothing for this long has stopped reading
WRITER_STALL_SECONDS = 1.0

logger = logging.getLogger(__name__)


def _write_buffer_size(writer: Any) -> int | None:
    """Bytes the transport still holds for the peer; None without a transport."""
    transport = getattr(writer, "transport", None)
    try:
        return None if transport is None else transport.get_write_buffer_size()
    except (AttributeError, RuntimeError):
        return None


@dataclass
class _OutputFrame:
    payload: _Frame
    future: asyncio.Future[bool] | None = None
    replay_stream_id: str | None = None
    replay_scope: ReplayScopeId | None = None
    replay_size: int = 0
    receipt: tuple[str, str] | None = None


class ReplayOutput:
    """ConnectionRegistry's replay transitions: reserve, evict, admit, discard, release."""

    def publish_notice(self, owner: Any | None, session_id: str, data: dict[str, object]) -> None:
        """Offer the operator notice to the owner and peers joined to this root.

        A sideband beside the event stream: no replay coverage, seq, ledger charge, or
        queue charge, so it cannot change what mandatory frames are admitted or when.
        Each peer holds one: a newer notice replaces an unsent one. The writer sends it
        only when its queue is empty and the peer is still ready, so it never waits
        ahead of a mandatory frame, and overflow, release, or close drops it.
        """
        event, scope = EventDescriptor.OPERATOR_NOTIFICATION, ReplayScopeId.top(session_id)
        for state in tuple(self._connections.values()):
            connection, output = state.connection, state.output
            if connection is not owner and (
                self.replay.scope_for(connection) != scope or self.replay.is_pending(connection)
            ):
                continue
            if (state.paused or state.role is None or output is None or output.phase != "ready"
                    or output.overflowed or self._feature_rejected(state, event, None, {})):
                continue
            frame = connection.codec.notification(event, session_id, data=data)
            if frame is not None:
                output.notice = frame
                output.wake.set()

    async def _write_notice(self, state: Any, output: Any) -> bool:
        """Write the held notice if the peer is ready with an empty queue; else drop it."""
        notice, output.notice = output.notice, None
        if notice is None or output.queue or output.phase != "ready" or output.overflowed or output.released:
            return False
        await self._write_physical(state.connection, notice)
        return True

    def _publish_replay_subscribers(
        self,
        event: EventDescriptor,
        session_id: str | None,
        required_feature: str | None,
        fields: dict[str, object],
        covers: rows.Covers,
        replay_row: rows.RowFacts | None = None,
        *,
        exclude: Any = None,
        scope: ReplayScopeId | None = None,
        legacy_observers: bool = False,
        feature_fields: event_contract.FeatureFields | None = None,
        released: bool = False,
    ) -> None:
        replay_allowed = event.access is Access.READ
        if not replay_allowed and not legacy_observers:
            return
        for state in tuple(self._connections.values()):
            connection = state.connection
            if (connection is exclude or state.paused or state.role is None
                    or self._feature_rejected(state, event, required_feature, fields)):
                continue
            shaped = self._fields_for_connection(state, event, fields, feature_fields=feature_fields)
            if self.replay.scope_for(connection) is not None and self._publish_replay(
                state, event, session_id, shaped, covers, scope=scope, replay_row=replay_row,
                released=released,
            ):
                continue
            if legacy_observers and state.role == "observer" and state.output is not None:
                frame = connection.codec.notification(event, session_id, **shaped)
                if frame is not None and state.output.phase == "ready":
                    self._publish_local(state, state.output, frame, wait_for_write=False)

    def _replay_covers(
        self,
        event: EventDescriptor,
        session_id: str | None,
        fields: dict[str, object],
        replay_row: rows.RowFacts | None,
        required_feature: str | None = None,
    ) -> rows.Covers | DeferredFrame:
        """Find the history row one publication presents, once for every stream.

        Run first for every replay admission: deferred copies whose rows have
        installed go out before this frame. A publish-first frame returns its
        deferred record instead: its replay copies wait for the row.
        """
        if session_id is None:
            return None
        self.release_deferred_replay(session_id)
        if rows.always_live(event):
            return None
        scope = ReplayScopeId.top(session_id)
        store = self._replay_store(scope)
        # a publish-first record is kept with no stream: a join can start before its row
        if store is None and event not in rows.PUBLISH_FIRST_EVENTS:
            return None
        facts = replay_row or rows.RowFacts()
        try:
            source = rows.route(event, fields, facts)
        except rows.UnroutedEvent as exc:
            logger.error("replay event has no route table entry: %s", exc)
            self.invalidate_replay_scope(scope, "evicted")
            return None
        if isinstance(source, rows.PublishFirst) and facts.seq is not None:
            return self._defer_replay(
                scope, DeferredFrame(
                    event, session_id, dict(fields), required_feature,
                    source.key(facts), FrameCodec().serialized_size(fields),
                )
            )
        if store is None:
            return None
        return rows.covers(event, source, store, fields, facts)

    def _defer_replay(self, scope: ReplayScopeId, frame: DeferredFrame) -> DeferredFrame:
        for old in self.replay.deferred(scope):
            if isinstance(old, DeferredFrame) and old.event is frame.event:
                # Its row will not install, but its live copy still has its original place.
                old.key = None
        self.release_deferred_replay(scope.value)
        frame.charged = self._reserve_replay(scope, frame.size)
        self.replay.defer(scope, frame)
        return frame

    def _reserve_replay(self, key: ChargeKey, size: int) -> bool:
        """Charge key, evicting the chosen victims; False once key itself was evicted."""
        while (victim := self.replay.reserve(key, size, self._stream_keeps_up)) is not None:
            if isinstance(victim, ReplayScopeId):
                self.invalidate_replay_scope(victim, "evicted")
            elif (connection := self.replay.connection_for(victim)) is not None:
                self.invalidate_replay_connection(connection, reason="evicted")
            else:
                # an ended stream left charges behind (a failed join activation): free them
                self.replay.drop_charges(victim)
            if victim == key:
                return False
        return True

    def _stream_keeps_up(self, key: ChargeKey) -> bool:
        """An active stream whose ready writer keeps up: its backlog is one burst, not a slow peer.

        Writes start eagerly, so each writer turn drains the whole queue while the
        peer reads. A write that drained nothing for WRITER_STALL_SECONDS of polled
        loop time means it stopped (see ``_watch_write_progress``).
        """
        if not isinstance(key, str):
            return False
        connection = self.replay.connection_for(key)
        if connection is None or self.replay.is_pending(connection):
            return False
        state = self._connections.get(connection)
        output = None if state is None else state.output
        if output is None or output.phase != "ready" or output.overflowed:
            return False
        write = output.current_write
        return write is None or write.done() or output.stalled_write is not write

    def _watch_write_progress(self, writer: Any, output: Any, write: asyncio.Task[Any], buffered: int | None = None) -> None:
        """Mark write stalled once one check interval passes with no bytes drained.

        The check is a loop timer, so it runs only after the loop polls and handles
        the peer's pending I/O: time the loop spent busy elsewhere (a fan-out turn,
        a descheduled process on a loaded host) never counts as a stopped peer.
        """
        if buffered is None:
            buffered = _write_buffer_size(writer)

        def check() -> None:
            if output.current_write is not write or write.done():
                return
            now = _write_buffer_size(writer)
            if now is not None and buffered is not None and now < buffered:
                self._watch_write_progress(writer, output, write, now)
            else:
                output.stalled_write = write

        self.loop.call_later(WRITER_STALL_SECONDS, check)

    def close_deferred_replay_when_done(
        self, session_id: str, task: asyncio.Task[Any]
    ) -> None:
        """A task canceled before its first step runs no pump end."""
        held = frozenset(
            frame for frame in self.replay.deferred(ReplayScopeId.top(session_id))
            if isinstance(frame, DeferredFrame)
        )
        if held:
            task.add_done_callback(
                lambda _: self.release_deferred_replay(session_id, close=True, only=held)
            )

    def release_deferred_replay(
        self,
        session_id: str,
        *,
        close: bool = False,
        only: frozenset[DeferredFrame] | None = None,
    ) -> None:
        """Drain the ready prefix in publication order, not row-install order."""
        scope = ReplayScopeId.top(session_id)
        record = self.replay.first_deferred(scope)
        if record is None:
            return
        store = self._replay_store(scope)
        while record is not None:
            if isinstance(record, DeferredFrame):
                seq = None
                if record.key is not None:
                    seq = None if store is None else store.recent_row_seq(record.key)
                    if seq is None and store is not None and record.key.seq + 1 < store.recent_row_floor():
                        # The lookup window passed this mark: do not guess at coverage.
                        for held in self.replay.deferred(scope):
                            self.replay.take_deferred(scope, held)
                        self.invalidate_replay_scope(scope, "evicted")
                        return
                    if seq is None and not (close and (only is None or record in only)):
                        return
                self.replay.take_deferred(scope, record)
                self._admit_deferred(record, scope, seq)
            else:
                self.replay.take_deferred(scope, record)
                state = self._connections.get(record.connection)
                if state is not None:
                    self._publish_replay(
                        state, record.event, record.session_id, record.fields, record.covers,
                        scope=scope, receipt=record.receipt, released=True,
                    )
            record = self.replay.first_deferred(scope)

    def _admit_deferred(self, record: DeferredFrame, scope: ReplayScopeId, covers: rows.Covers) -> None:
        """Send a publish-first copy even to streams that joined while its row was held."""
        fields = record.fields
        if record.event is EventDescriptor.USER_MESSAGE and fields.get("attachments") and isinstance(covers, int):
            store = self._replay_store(scope)
            if store is not None:
                fields = {**fields, "_attachment_row_id": store.row_id_at(covers)}
        self._publish_replay_subscribers(
            record.event, record.session_id, record.required_feature, fields, covers,
            scope=scope, released=True,
        )

    def _replay_store(self, scope: ReplayScopeId) -> Any:
        """The scope's store while a replay stream or join needs it, else None."""
        if scope.kind == "child":
            return self.child_runs.live_store(scope.value)
        for connection in self._connections:
            if self.replay.scope_for(connection) == scope:
                runtime = self.replay.controller_for(connection).runtime
                if runtime.opened is not None and runtime.session_id == scope.value:
                    return runtime.opened.store
        return None

    def begin_replay_join(
        self, connection: Any, scope: ReplayScopeId, controller: SessionUse,
        *, interaction_generation: int | None = None,
    ) -> PendingReplayJoin:
        """Begin a join on ``controller``, the use the request selected; the
        stream keeps its record, not the use."""
        if self.frozen:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
        if scope.kind == "child":
            store = self.child_runs.live_store(scope.value)
        else:
            store = validation.active(controller.runtime, {"session_id": scope.value})
        if connection.role == "observer" and connection.server.controllers.controller_mode == "multi":
            self.require_observer_room(controller.runtime.session_id)
        return self.replay.begin_join(
            connection,
            scope,
            None if store is None else store.reset_generation(),
            {},
            controller.record,
            interaction_generation,
        )

    @contextmanager
    def guard_replay_join(self, pending: PendingReplayJoin) -> Iterator[None]:
        try:
            yield
        except BaseException:
            if self.replay.is_current_join(pending):
                self.invalidate_replay_connection(pending.connection, reason="rejoined")
            raise

    def finish_replay_join(
        self,
        pending: PendingReplayJoin,
        history: dict[str, object],
        frontier_seq: int,
        frontier_row_id: str | None,
    ) -> dict[str, object]:
        if not self.replay.is_current_join(pending):
            raise ProtocolError(ErrorDescriptor.STALE_EVENT_SEQUENCE, "replay continuity was invalidated")
        connection, scope = pending.connection, pending.scope
        if not self._frontier_holds(connection, scope):
            self.replay.mark_pending_stale(connection)
        elif (
            scope.kind == "top"
            and "in_flight_replay" in self._connections[connection].features
        ):
            self._hold_in_flight(connection, scope)
        return self.replay.finish_join(connection, history, frontier_seq, frontier_row_id)

    def _hold_in_flight(self, connection: Any, scope: ReplayScopeId) -> None:
        """Hold the whole in-flight state in place of the live frames it carries.

        A pending join never holds those live frames (``_publish_replay``). This
        runs in the same loop step as the join's seq assignment, so each frame
        published before it is in these frames and each one after gets a later seq.
        """
        state = self._connections[connection]
        stream_id = self.replay.pending_stream_id(connection)
        for event, fields in self.replay.controller_for(connection).control.in_flight.frames(scope.value):
            shaped = self._fields_for_connection(state, event, fields)
            # the largest seq bounds the frame size the stream sends
            frame = connection.codec.notification(
                event, scope.value, stream_id=stream_id, seq=2**53, **shaped
            )
            if frame is None:
                self.replay.mark_pending_stale(connection)
                return
            if not self._reserve_replay(stream_id, len(frame)):
                return
            self.replay.hold(
                connection, event, scope.value, shaped, len(frame)
            )

    def _frontier_holds(
        self,
        connection: Any,
        scope: ReplayScopeId,
    ) -> bool:
        """Check a generation change against the stream or pending join."""
        generation = self.replay.reset_generation(connection)
        store = self._replay_store(scope)
        if generation is None:
            return True
        if store is None:
            # the child scope's store is gone only because the run ended; an ended
            # run's rows are frozen and cannot renumber, so the stream holds until it
            # ends. a replaced or evicted scope is invalidated directly, not here.
            return scope.kind == "child"
        current = store.reset_generation()
        if current == generation:
            return True
        if self.replay.is_pending(connection):
            return False
        frontier = self.replay.frontier(connection)
        if frontier is None:
            return False
        if frontier.seq == 0:
            self.replay.refresh_reset_generation(connection, current)
            return True
        if (
            frontier.row_id is None
            or store.row_id_at(frontier.seq) != frontier.row_id
        ):
            return False
        self.replay.refresh_reset_generation(connection, current)
        return True

    def invalidate_replay_connection(
        self,
        connection: Any,
        stream_id: str | None = None,
        *,
        reason: str | None = None,
    ) -> None:
        """End one connection's replay stream; with stream_id, only that generation.

        Without a reason the connection is closing or failed, so it gets no end event.
        """
        if stream_id is not None and self.replay.stream_id(connection) != stream_id:
            return
        ended = self.replay.connection_closed(connection)
        self._discard_connection_replay(connection)
        if ended is not None:
            self._finish_replay_end(ended, reason)

    def invalidate_replay_scope(self, scope: ReplayScopeId, reason: str | None) -> None:
        # a replaced session renumbers rows, so its held records' marks are void
        ended = self.replay.invalidate_scope(
            scope, keep_deferred=reason not in (None, "session_replaced")
        )
        self._discard_replay_scope(scope)
        for end in ended:
            self._finish_replay_end(end, reason)

    def _finish_replay_end(self, end: ReplayEnd, reason: str | None) -> None:
        if end.interaction_generation is not None:
            end.connection.server.controllers.complete_interaction_generation(
                end.connection, end.interaction_generation
            )
        if end.subscription is not None and reason is not None:
            self._send_stream_ended(end.connection, end.subscription, reason)

    def _send_stream_ended(
        self, connection: Any, ended: _Subscription, reason: str
    ) -> None:
        """The one place an active stream's end is announced, once per stream_id.

        Callers discard the stream's queued frames first, so the event follows every
        frame already written or in flight and precedes any later frame.
        """
        self.publish_connection(
            connection, EventDescriptor.REPLAY_STREAM_ENDED, ended.scope.value,
            stream_id=ended.stream_id, reason=reason,
        )

    def clear_replay_scopes(self) -> None:
        for scope in self.replay.scopes():
            self.invalidate_replay_scope(scope, None)

    def replay_session_replaced(self) -> None:
        for scope in self.replay.scopes():
            self.invalidate_replay_scope(scope, "session_replaced")

    def _discard_connection_replay(self, connection: Any) -> None:
        state = self._connections.get(connection)
        if state is None or state.output is None:
            return
        output = state.output
        kept: deque[_OutputFrame] = deque()
        while output.queue:
            item = output.queue.popleft()
            if item.replay_scope is not None:
                self._finish_frame_accounting(output, item)
                self._finish_future(item.future, False)
            else:
                kept.append(item)
        output.queue = kept
        self._assert_retained_accounting(output)

    def _discard_replay_scope(self, scope: ReplayScopeId) -> None:
        for state in tuple(self._connections.values()):
            output = state.output
            if output is None:
                continue
            kept: deque[_OutputFrame] = deque()
            while output.queue:
                item = output.queue.popleft()
                if item.replay_scope == scope:
                    self._finish_frame_accounting(output, item)
                    self._finish_future(item.future, False)
                else:
                    kept.append(item)
            output.queue = kept
            self._assert_retained_accounting(output)

    def _member_scope(
        self,
        connection: Any,
        session_id: str,
        fields: dict[str, object],
        facts: rows.RowFacts | None,
    ) -> ReplayScopeId | None:
        scope = self.replay.scope_for(connection)
        if scope is None:
            return None
        if scope.kind == "top":
            return scope if scope.value == session_id else None
        data = fields.get("data")
        agent = data.get("agent_instance_id") if isinstance(data, dict) else None
        agent = agent or fields.get("agent_instance_id") or (facts.agent if facts else None)
        if type(agent) is str and (agent == scope.value or agent.startswith(scope.value + ":")):
            return scope
        return None

    def _publish_replay(
        self,
        state: Any,
        event: EventDescriptor,
        session_id: str | None,
        fields: dict[str, object],
        covers: rows.Covers,
        *,
        scope: ReplayScopeId | None = None,
        replay_row: rows.RowFacts | None = None,
        receipt: tuple[str, str] | None = None,
        released: bool = False,
        wait_for_write: bool = False,
    ) -> bool | _OutputFrame:
        """Admit one frame to a replay stream; False when the caller sends it plainly.

        Returns the queued frame when one was queued; with wait_for_write it carries
        the write future the publisher awaits, like a plain frame.
        """
        if "session_replay_seq" not in state.features or session_id is None:
            return False
        connection = state.connection
        if scope is None:
            scope = self._member_scope(connection, session_id, fields, replay_row)
            if scope is None:
                return False
        if self.replay.scope_for(connection) != scope:
            return False
        if event is EventDescriptor.CHILD_PROGRESS and self.replay.is_pending(connection):
            return True
        if covers is not None and not self._frontier_holds(connection, scope):
            if self.replay.is_pending(connection):
                self.replay.mark_pending_stale(connection)
            else:
                self.invalidate_replay_scope(scope, "session_replaced")
            return False
        prepared = self.replay.prepare(connection, scope, covers)
        if prepared is DROP:
            return True
        if prepared is EVICT:
            self.invalidate_replay_connection(connection, reason="evicted")
            return False
        if prepared is None or state.output is None:
            return False
        if (
            prepared.seq is None
            and scope.kind == "top"
            and "in_flight_replay" in state.features
            and self.replay.controller_for(connection).control.in_flight.owns(event, fields)
        ):
            # the join's in-flight frames carry it, so holding it only costs room
            return True
        # a pending join's frames get their seq when the join ends
        position = {"stream_id": prepared.stream_id}
        if prepared.seq is not None:
            position["seq"] = prepared.seq
        frame = connection.codec.notification(event, session_id, **position, **fields)
        if frame is None:
            return False
        if not released and self.replay.first_deferred(scope) is not None:
            if self._reserve_replay(prepared.stream_id, len(frame)):
                self.replay.defer(scope, DeferredOutput(
                    connection, event, session_id, fields, covers, len(frame), receipt,
                    prepared.stream_id,
                ))
            return True
        if not self._reserve_replay(prepared.stream_id, len(frame)):
            return True
        published = self.replay.commit(
            connection,
            event,
            session_id,
            dict(fields),
            prepared,
            len(frame),
            covers,
            receipt=receipt,
        )
        if published is None:
            self.replay.release(prepared.stream_id, len(frame))
            return True
        if self.replay.is_pending(connection):
            return True
        if not self._admit(state, frame):
            self.replay.release(published.stream_id, published.size)
            self.invalidate_replay_connection(connection)
            return True
        item = _OutputFrame(
            frame,
            self.loop.create_future() if wait_for_write and state.output.phase == "ready" else None,
            replay_stream_id=published.stream_id,
            replay_scope=published.scope,
            replay_size=published.size,
            receipt=receipt,
        )
        self._enqueue(state.output, item)
        return item

    async def admit_join_response(
        self,
        connection: Any,
        request_id: str | int | None,
        result: object,
        baseline_builder: Any = None,
    ) -> bool:
        state = self._connections.get(connection)
        if state is None or state.output is None:
            self.invalidate_replay_connection(connection)
            return False
        output = state.output
        if output.phase not in {"claimed_buffering", "flushing", "ready"}:
            self.invalidate_replay_connection(connection)
            return False
        scope = self.replay.scope_for(connection)
        if scope is None or not self._frontier_holds(connection, scope):
            self.invalidate_replay_connection(connection)
            return False
        if baseline_builder is not None:
            result = baseline_builder(result)
        frame = connection.codec._result_response(request_id, result)
        if frame is None:
            # fail closed: the client never gets this stream id, so no frame may carry it
            self.invalidate_replay_connection(connection)
            return await self.send(connection, connection.codec.response(request_id, result))
        held = self.replay.pending_tail(connection)
        stream_id = self.replay.pending_stream_id(connection)
        items: list[_OutputFrame] = [_OutputFrame(frame)]
        for frame_state in held:
            payload = connection.codec.notification(
                frame_state.event,
                frame_state.session_id,
                stream_id=stream_id,
                seq=frame_state.seq,
                **frame_state.fields,
            )
            if payload is None:
                self.invalidate_replay_connection(connection)
                return False
            items.append(
                _OutputFrame(
                    payload,
                    replay_stream_id=stream_id,
                    replay_scope=self.replay.scope_for(connection),
                    replay_size=frame_state.size,
                    receipt=frame_state.receipt,
                )
            )
        if not self._fits(
            output, sum(len(item.payload) for item in items), len(items)
        ):
            self.invalidate_replay_connection(connection)
            self._begin_overflow(state, enqueue_control=True)
            return False
        for item in items:
            self._enqueue(output, item, wake=False)
        self.replay.activate_join(connection)
        # the response is not a stream frame: invalidation keeps it, its failure ends the stream
        items[0].replay_stream_id = self.replay.stream_id(connection)
        output.wake.set()
        future = self.loop.create_future()
        items[0].future = future
        self._begin_caller(output)
        try:
            return await asyncio.shield(future)
        finally:
            self._finish_caller(output)

    def _fail_replay_frame(self, state: Any, item: _OutputFrame) -> None:
        stream_id = item.replay_stream_id
        if stream_id is None or self.replay.stream_id(state.connection) != stream_id:
            return
        # fail closed: a failed connection cannot reliably get an end event; it rejoins
        self.invalidate_replay_connection(state.connection)
        state.connection.writer.close()

    async def read_replay_history(
        self,
        connection: Any,
        controller: SessionUse,
        session_id: str,
        history_validator: object | None = None,
    ) -> tuple[dict[str, object], int, str | None]:
        """Read the newest history page and its stable frontier row off-loop."""
        store = validation.active(controller.runtime, {"session_id": session_id})
        pinned = SimpleNamespace(opened=SimpleNamespace(store=store))
        state = self._connections[connection]
        caller = LegacyJoinCaller(state.protocol_version, state.role, session_id, state.features)
        features = history_features(state.features)

        def read() -> tuple[dict[str, object], int, str | None]:
            history, frontier_seq, frontier_row_id = replay_history(
                pinned,
                legacy_caller=caller,
                include_delivery_id={
                    "delivery_id", "user_message_event", "user_message_delivery_id"
                } <= features,
                fidelity="session_history_fidelity" in features,
                content_read="content_read" in features,
                served_turn_end="served_turn_end" in features,
                child_runs="child_run_events" in features,
                approval_origin="tool_approval_origin" in features,
                delivery_policy="delivery_tool_policy_v1" in features,
                window_budget="session_tree_budget_windows_v1" in features,
                notification_context="notification_context_v1" in features,
                terminal_association="notification_context_terminal_association_v1" in features,
                **(
                    {"supplied_validator": history_validator}
                    if history_validator is not None
                    else {}
                ),
            )
            return history, frontier_seq, frontier_row_id

        result = await self.run_read(connection, read, controller, fence=False)
        assert isinstance(result, tuple)
        history, *rest = result
        shaped = self._shape_history_for_features(connection, history)
        if shaped is history:
            return result
        return (shaped, *rest)

    def _shape_history_for_features(self, connection: Any, history: object) -> object:
        """Apply negotiated projections to each history page and join baseline."""
        from ...core.child_runs import child_run_for_features

        features = self._connections[connection].features
        if not isinstance(history, dict):
            return history
        rows = history.get("messages")
        if not isinstance(rows, list):
            return history
        shaped = event_contract.shape_history_rows(
            rows, include_restart_reason="approval_restart_reason" in features,
            tool_timing="tool_timing_v1" in features,
            budget_set="session_tree_budget_set_v1" in features,
        )
        def project_child(envelope: Any) -> Any:
            if not isinstance(envelope, dict) or not isinstance(child := envelope.get("child"), dict):
                return envelope
            row = child_run_for_features(child, child_recovery="child_recovery" in features)
            return envelope if row is child else {**envelope, "child": row}

        projected = [project_child(row) for row in shaped]
        if any(a is not b for a, b in zip(shaped, projected, strict=True)):
            shaped = projected
        projected_history = project_child(history)
        if shaped is rows:
            return projected_history
        return {**projected_history, "messages": shaped}
