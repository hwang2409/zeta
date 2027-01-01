"""Connection-scoped atomic history and live event joins."""
from __future__ import annotations

import secrets
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from ...core.store import RECENT_ROW_WINDOW
from ..protocol import ErrorDescriptor, FeatureDescriptor, ProtocolError
from .rows import Covers, OldRow, RecentRowKey

REPLAY_MAX_RECORDS = 256
REPLAY_MAX_BYTES = 4 * 1024 * 1024
# one charge key's cap: a stream's queued frames, or a scope's publish-first records
REPLAY_STREAM_MAX_RECORDS = 64
REPLAY_STREAM_MAX_BYTES = 1 * 1024 * 1024
# Record caps for streams whose writer keeps up: a burst queued within one loop turn
# (a parallel agent fan-out) is not a slow peer. Byte caps still apply to every key.
REPLAY_BURST_STREAM_RECORDS = 256
REPLAY_BURST_RECORDS = 1024
_IMPLYING = tuple(item for item in FeatureDescriptor if item.implies)


def history_features(features: frozenset[str] | set[str]) -> frozenset[str]:
    """Return the features a connection's history reads and live filters honor."""
    return frozenset(features).union(*(item.implies for item in _IMPLYING if item in features))


def image_echo_handles(features: frozenset[str]) -> bool:
    return {"user_message_event", "session_history_fidelity", "content_read"} <= history_features(features)


async def join_history_and_subscribe(client: Any, params: dict[str, Any]) -> dict[str, object]:
    connections = client.connections
    # An ordinary rejoin ends the previous selection even if the request is rejected.
    connections.invalidate_replay_connection(client, reason="rejoined")
    session_id = params.get("session_id")
    if (
        not isinstance(session_id, str) or not session_id
        or set(params) - {"session_id", "before", "history_validator"}
        or ("before" in params and (type(params["before"]) is not int or params["before"] < 0))
        or ("before" in params) != ("history_validator" in params)
    ):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "session_history_and_subscribe requires session_id and a complete cursor",
        )
    with client.server.controllers.selected(
        client, session_id,
        unattached_error=ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "server has no active session"),
    ) as selected:
        if selected.runtime.session_id != session_id:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
        pending = connections.begin_replay_join(client, ReplayScopeId.top(session_id), selected)
        return await _finish_history_join(client, selected, pending, params.get("history_validator"))


async def join_interaction(client: Any, session_id: object) -> dict[str, object]:
    if not isinstance(session_id, str) or not session_id:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "session_interaction_join requires an exact session_id")
    selected, pending = client.server.controllers.begin_interaction_join(client, session_id)
    with selected:
        result = await _finish_history_join(client, selected, pending, None)
    result["interaction"] = {"session_id": session_id, "role": "participant"}
    return result


async def _finish_history_join(client, selected, pending, validator) -> dict[str, object]:
    from ..handlers.lifecycle import live_status_baseline

    connections = client.connections
    with connections.guard_replay_join(pending):
        pending.status = await live_status_baseline(client, selected)
        read = await connections.read_replay_history(client, selected, pending.scope.value, validator)
        return connections.finish_replay_join(pending, *read)


@dataclass(frozen=True, slots=True)
class ReplayScopeId:
    kind: str
    value: str

    @classmethod
    def top(cls, session_id: str) -> ReplayScopeId:
        return cls("top", session_id)

    @classmethod
    def child(cls, run_id: str) -> ReplayScopeId:
        return cls("child", run_id)


@dataclass(frozen=True, slots=True)
class PublishedSessionEvent:
    stream_id: str
    seq: int | None
    scope: ReplayScopeId
    size: int = 0


@dataclass(frozen=True, slots=True)
class Frontier:
    """The newest row seq and stable id included by the join's history read."""

    seq: int
    reset_generation: int
    row_id: str | None = None


@dataclass(slots=True)
class HeldFrame:
    """A frame buffered for a pending join; seq is assigned at the join's end."""

    event: Any
    session_id: str
    fields: dict[str, object]
    covers: Covers
    size: int
    seq: int | None = None
    receipt: tuple[str, str] | None = None


@dataclass(eq=False, slots=True)
class DeferredFrame:
    """A publish-first replay copy waiting for its history row to install."""

    event: Any
    session_id: str
    fields: dict[str, object]
    required_feature: str | None
    key: RecentRowKey | None
    size: int
    # False once a pressure eviction took the scope's charges; the record stays held
    charged: bool = True


@dataclass(eq=False, slots=True)
class DeferredOutput:
    """A replay copy for an existing selection behind a publish-first frame."""

    connection: Any
    event: Any
    session_id: str
    fields: dict[str, object]
    covers: Covers
    size: int
    receipt: tuple[str, str] | None
    # the stream this copy is charged to
    stream_id: str


@dataclass(slots=True)
class PendingReplayJoin:
    connection: Any
    scope: ReplayScopeId
    stream_id: str
    reset_generation: int
    status: dict[str, object]
    # the session record the join selected; its stream reads that record's store
    controller: Any
    interaction_generation: int | None = None
    frames: list[HeldFrame] = field(default_factory=list)
    frontier: Frontier | None = None
    stale: bool = False


@dataclass(slots=True)
class _Subscription:
    scope: ReplayScopeId
    stream_id: str
    frontier: Frontier
    controller: Any
    interaction_generation: int | None


@dataclass(frozen=True, slots=True)
class ReplayEnd:
    connection: Any
    interaction_generation: int | None
    subscription: _Subscription | None = None


class _Decision:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name


# a replay frame whose row is in the stream's history, or that cannot be placed
DROP = _Decision("DROP")
EVICT = _Decision("EVICT")


def decide(covers: Covers, frontier: Frontier) -> _Decision | None:
    """Return DROP, EVICT, or None (send) for one frame on one stream."""
    if covers is None:
        return None
    if isinstance(covers, OldRow):
        return DROP if frontier.seq >= covers.bound else EVICT
    return DROP if covers <= frontier.seq else None


# a stream id charges one connection's frames; a scope charges its publish-first records
ChargeKey = str | ReplayScopeId


@dataclass(slots=True)
class _Charges:
    ordinal: int
    records: int = 0
    bytes: int = 0
    charges: list[int] = field(default_factory=list)


class _ReceiptLedger:
    """Deduplicate admitted notifications on the serve loop until settled."""

    def __init__(self) -> None:
        self._pending: set[tuple[str, str]] = set()
        self._written: OrderedDict[tuple[str, str], None] = OrderedDict()

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self._pending or key in self._written

    def __len__(self) -> int:
        return len(self._pending) + len(self._written)

    def hold(self, key: tuple[str, str] | None) -> None:
        if key is not None:
            self._pending.add(key)

    def settle(self, key: tuple[str, str] | None, *, written: bool = False) -> None:
        if key is None:
            return
        self._pending.discard(key)
        if written:
            self._written[key] = None
            # Match replay's recent-row budget; pending keys are bounded by the queues.
            if len(self._written) > RECENT_ROW_WINDOW:
                self._written.popitem(last=False)


class SessionReplay:
    """Own replay stream state and its bounded charge ledger."""

    def __init__(self, receipts: _ReceiptLedger) -> None:
        self._receipts = receipts
        self._subscriptions: dict[Any, _Subscription] = {}
        self._pending: dict[Any, PendingReplayJoin] = {}
        self._next_sequences: dict[Any, int] = {}
        self._charges: dict[ChargeKey, _Charges] = {}
        # Unresolved row matches are bounded by event kind; followers are charged.
        self._deferred: dict[ReplayScopeId, dict[DeferredFrame | DeferredOutput, None]] = {}
        self._next_ordinal = 0
        self._records = 0
        self._bytes = 0

    def _ledger(self, key: ChargeKey) -> _Charges:
        current = self._charges.get(key)
        if current is None:
            current = _Charges(self._next_ordinal)
            self._next_ordinal += 1
            self._charges[key] = current
        return current

    def drop_charges(self, key: ChargeKey) -> None:
        """Forget every charge of key, for example a stream that already ended."""
        current = self._charges.pop(key, None)
        if current is not None:
            self._records -= current.records
            self._bytes -= current.bytes

    def connection_for(self, stream_id: str) -> Any:
        """The connection whose active or pending stream has this id."""
        for streams in (self._subscriptions, self._pending):
            for connection, stream in streams.items():
                if stream.stream_id == stream_id:
                    return connection
        return None

    def scopes(self) -> tuple[ReplayScopeId, ...]:
        return tuple(
            dict.fromkeys(
                (
                    *(key for key in self._charges if isinstance(key, ReplayScopeId)),
                    *(pending.scope for pending in self._pending.values()),
                    *(subscription.scope for subscription in self._subscriptions.values()),
                )
            )
        )

    def scope_for(self, connection: Any) -> ReplayScopeId | None:
        state = self._subscriptions.get(connection) or self._pending.get(connection)
        return None if state is None else state.scope

    def controller_for(self, connection: Any) -> Any:
        """The session record the connection's stream or join selected."""
        state = self._subscriptions.get(connection) or self._pending.get(connection)
        return None if state is None else state.controller

    def is_pending(self, connection: Any) -> bool:
        return connection in self._pending

    def stream_id(self, connection: Any) -> str | None:
        subscription = self._subscriptions.get(connection)
        return None if subscription is None else subscription.stream_id

    def invalidate_scope(
        self, scope: ReplayScopeId, *, keep_deferred: bool
    ) -> list[ReplayEnd]:
        """End pending and active selections, optionally keeping publish-first rows."""
        # Only unresolved row matches outlive eviction, for a potential rejoin.
        for record in self.deferred(scope):
            if keep_deferred and isinstance(record, DeferredFrame) and record.key is not None:
                record.charged = False
            else:
                self.take_deferred(scope, record)
        self.drop_charges(scope)
        ended: list[ReplayEnd] = []
        for connection, pending in tuple(self._pending.items()):
            if pending.scope == scope:
                self._pending.pop(connection)
                self.drop_charges(pending.stream_id)
                for held in pending.frames:
                    self._receipts.settle(held.receipt)
                self._next_sequences.pop(connection)
                ended.append(ReplayEnd(connection, pending.interaction_generation))
        for connection, subscription in tuple(self._subscriptions.items()):
            if subscription.scope == scope:
                self._subscriptions.pop(connection)
                self.drop_charges(subscription.stream_id)
                self._next_sequences.pop(connection)
                ended.append(ReplayEnd(connection, subscription.interaction_generation, subscription))
        return ended

    def _largest(self, keys: Iterable[ChargeKey] | None = None) -> ChargeKey | None:
        candidates = list(self._charges if keys is None else keys)
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda key: (
                self._charges[key].bytes,
                self._charges[key].records,
                -self._charges[key].ordinal,
            ),
        )

    def _largest_stalled(self, keeps_up: Callable[[ChargeKey], bool]) -> ChargeKey | None:
        """The largest stream that does not keep up (or has ended); never a scope or a pending join."""
        pending = {join.stream_id for join in self._pending.values()}
        return self._largest(
            key for key in self._charges
            if isinstance(key, str) and key not in pending and not keeps_up(key)
        )

    def reserve(
        self, key: ChargeKey, size: int, keeps_up: Callable[[ChargeKey], bool] = lambda key: False,
    ) -> ChargeKey | None:
        """Charge one record to key, or return the key to evict first.

        A key over its own cap, or a stream that already ended, is its own victim;
        global pressure picks the largest key, so one slow stream evicts only itself.
        A stream whose writer keeps up (``keeps_up``) holds only frames queued since its
        writer's last turn, so the record caps end it only past the burst caps: when
        such a stream is the largest key between the normal and burst global record
        caps, the largest stalled or ended stream is the victim instead, and with none
        a stream that does not keep up ends itself while anything else is charged.
        """
        if key not in self._charges and isinstance(key, str) and self.connection_for(key) is None:
            return key
        owner = self._ledger(key)
        stream_cap = REPLAY_BURST_STREAM_RECORDS if keeps_up(key) else REPLAY_STREAM_MAX_RECORDS
        if owner.records + 1 > stream_cap or owner.bytes + size > REPLAY_STREAM_MAX_BYTES:
            return key
        if self._bytes + size > REPLAY_MAX_BYTES or self._records + 1 > REPLAY_BURST_RECORDS:
            return self._largest() or key
        if self._records + 1 > REPLAY_MAX_RECORDS:
            if not keeps_up(largest := self._largest() or key):
                return largest  # the base order; burst room spares only a fast stream
            if stalled := self._largest_stalled(keeps_up):
                return stalled
            if isinstance(key, str) and not keeps_up(key):
                return key
        owner.records += 1
        owner.bytes += size
        owner.charges.append(size)
        self._records += 1
        self._bytes += size
        return None

    def defer(self, scope: ReplayScopeId, frame: DeferredFrame | DeferredOutput) -> None:
        self._deferred.setdefault(scope, {})[frame] = None
        if isinstance(frame, DeferredOutput):
            self._receipts.hold(frame.receipt)

    def deferred(self, scope: ReplayScopeId) -> tuple[DeferredFrame | DeferredOutput, ...]:
        return tuple(self._deferred.get(scope, ()))

    def first_deferred(self, scope: ReplayScopeId) -> DeferredFrame | DeferredOutput | None:
        return next(iter(self._deferred.get(scope, ())), None)

    def take_deferred(self, scope: ReplayScopeId, frame: DeferredFrame | DeferredOutput) -> None:
        records = self._deferred[scope]
        del records[frame]
        if not records:
            del self._deferred[scope]
        if isinstance(frame, DeferredOutput):
            self._receipts.settle(frame.receipt)
        if isinstance(frame, DeferredOutput):
            self.release(frame.stream_id, frame.size)
        elif frame.charged:
            self.release(scope, frame.size)

    def begin_join(
        self,
        connection: Any,
        scope: ReplayScopeId,
        reset_generation: int,
        status: dict[str, object],
        controller: Any,
        interaction_generation: int | None = None,
    ) -> PendingReplayJoin:
        assert self.scope_for(connection) is None, "invalidate replay before replacing a join"
        pending = PendingReplayJoin(
            connection,
            scope,
            secrets.token_urlsafe(9),
            reset_generation,
            status,
            controller,
            interaction_generation,
        )
        self._next_sequences[connection] = 1
        self._pending[connection] = pending
        return pending

    def is_current_join(self, pending: PendingReplayJoin) -> bool:
        return self._pending.get(pending.connection) is pending

    def finish_join(
        self,
        connection: Any,
        history_snapshot: dict[str, object],
        frontier_seq: int,
        frontier_row_id: str | None = None,
    ) -> dict[str, object]:
        """Fix the join's frontier; drop held frames its history already shows."""
        pending = self._pending.get(connection)
        if pending is None or pending.stale:
            raise ProtocolError(
                ErrorDescriptor.STALE_EVENT_SEQUENCE,
                "replay continuity was invalidated",
            )
        frontier = Frontier(frontier_seq, pending.reset_generation, frontier_row_id)
        kept: list[HeldFrame] = []
        decisions = [decide(held.covers, frontier) for held in pending.frames]
        if EVICT in decisions:
            raise ProtocolError(
                ErrorDescriptor.STALE_EVENT_SEQUENCE,
                "replay continuity was invalidated",
            )
        for held, decision in zip(pending.frames, decisions, strict=True):
            if decision is DROP:
                self._receipts.settle(held.receipt)
                self.release(pending.stream_id, held.size)
                continue
            held.seq = self._next_sequences[connection]
            self._next_sequences[connection] = held.seq + 1
            kept.append(held)
        pending.frames = kept
        pending.frontier = frontier
        return {
            **history_snapshot,
            "status": pending.status,
            "replay": {"stream_id": pending.stream_id, "history_seq": 0},
        }

    def hold(
        self, connection: Any, event: Any, session_id: str, fields: dict[str, object], size: int
    ) -> None:
        """Append one charged live frame to a pending join that has no frontier yet."""
        self._pending[connection].frames.append(HeldFrame(event, session_id, fields, None, size))

    def pending_tail(self, connection: Any) -> list[HeldFrame]:
        pending = self._pending.get(connection)
        return [] if pending is None else list(pending.frames)

    def activate_join(self, connection: Any) -> None:
        pending = self._pending.pop(connection, None)
        if pending is None or pending.stale or pending.frontier is None:
            raise ProtocolError(
                ErrorDescriptor.STALE_EVENT_SEQUENCE,
                "replay continuity was invalidated",
            )
        self._subscriptions[connection] = _Subscription(
            pending.scope, pending.stream_id, pending.frontier, pending.controller,
            pending.interaction_generation
        )

    def mark_pending_stale(self, connection: Any) -> None:
        pending = self._pending.get(connection)
        if pending is not None:
            pending.stale = True

    def frontier(self, connection: Any) -> Frontier | None:
        subscription = self._subscriptions.get(connection)
        if subscription is not None:
            return subscription.frontier
        pending = self._pending.get(connection)
        return None if pending is None else pending.frontier

    def refresh_reset_generation(self, connection: Any, reset_generation: int) -> None:
        subscription = self._subscriptions.get(connection)
        if subscription is not None:
            subscription.frontier = replace(
                subscription.frontier, reset_generation=reset_generation
            )
            return
        pending = self._pending.get(connection)
        if pending is not None:
            pending.reset_generation = reset_generation

    def reset_generation(self, connection: Any) -> int | None:
        """The store reset generation a connection's stream or join began at."""
        subscription = self._subscriptions.get(connection)
        if subscription is not None:
            return subscription.frontier.reset_generation
        pending = self._pending.get(connection)
        return None if pending is None else pending.reset_generation

    def pending_stream_id(self, connection: Any) -> str | None:
        pending = self._pending.get(connection)
        return None if pending is None else pending.stream_id

    def prepare(
        self, connection: Any, scope: ReplayScopeId, covers: Covers = None
    ) -> PublishedSessionEvent | _Decision | None:
        """Return the frame's stream position, DROP, EVICT, or None (no stream).

        A frame for a join still reading its history gets no seq yet.
        """
        target = self._subscriptions.get(connection) or self._pending.get(connection)
        if target is None or target.scope != scope:
            return None
        if target.frontier is None:
            return PublishedSessionEvent(target.stream_id, None, scope)
        decision = decide(covers, target.frontier)
        if decision is not None:
            return decision
        return PublishedSessionEvent(
            target.stream_id, self._next_sequences.get(connection, 1), scope
        )

    def commit(
        self,
        connection: Any,
        event: Any,
        session_id: str,
        fields: dict[str, object],
        published: PublishedSessionEvent,
        frame_size: int,
        covers: Covers = None,
        *, receipt: tuple[str, str] | None = None,
    ) -> PublishedSessionEvent | None:
        current = self.prepare(connection, published.scope, covers)
        if current != published:
            return None
        if published.seq is not None:
            self._next_sequences[connection] = published.seq + 1
        pending = self._pending.get(connection)
        if pending is not None:
            pending.frames.append(
                HeldFrame(event, session_id, fields, covers, frame_size, published.seq, receipt)
            )
            self._receipts.hold(receipt)
        return PublishedSessionEvent(
            published.stream_id, published.seq, published.scope, frame_size
        )

    def release(self, key: ChargeKey, size: int) -> None:
        owner = self._charges.get(key)
        if owner is None:
            return
        try:
            owner.charges.remove(size)
        except ValueError:
            return
        owner.records -= 1
        owner.bytes -= size
        self._records -= 1
        self._bytes -= size
        if owner.records <= 0:
            self._charges.pop(key, None)

    def connection_closed(self, connection: Any) -> ReplayEnd | None:
        """End a connection's one pending or active selection."""
        pending = self._pending.pop(connection, None)
        ended = self._subscriptions.pop(connection, None)
        self._next_sequences.pop(connection, None)
        if pending is not None:
            for held in pending.frames:
                self._receipts.settle(held.receipt)
        selection = pending or ended
        if selection is None:
            return None
        self.drop_charges(selection.stream_id)
        for frame in self.deferred(selection.scope):
            if isinstance(frame, DeferredOutput) and frame.connection is connection:
                self.take_deferred(selection.scope, frame)
        return ReplayEnd(connection, selection.interaction_generation, ended)
