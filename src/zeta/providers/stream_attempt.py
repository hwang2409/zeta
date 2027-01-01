"""Own decoder output, wire activity, and usage for one provider attempt."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Protocol, runtime_checkable

from ..core.session_tree_budget import BudgetUsageError, observed_tokens
from ..protocol.types import StreamEvent
from .must_complete_close import MustCompleteClose, task_is_cancelling


class TransportActivity(Enum):
    TRANSPORT_ONLY = auto()
    MODEL_PROGRESS = auto()


@dataclass(frozen=True, slots=True)
class AttemptSignal:
    activity: TransportActivity
    event: StreamEvent | None = None


class ProviderAttempt(Protocol):
    def __aiter__(self) -> ProviderAttempt: ...

    async def __anext__(self) -> AttemptSignal: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class AuthCapableProviderAttempt(ProviderAttempt, Protocol):
    async def refresh_auth(self) -> str: ...


_ACTIVITY_REPORTER: ContextVar[Callable[[TransportActivity], None] | None] = (
    ContextVar("provider_activity_reporter", default=None)
)


def report_transport_activity(
    activity: TransportActivity = TransportActivity.TRANSPORT_ONLY,
) -> None:
    reporter = _ACTIVITY_REPORTER.get()
    if reporter is not None:
        reporter(activity)


def report_provider_record(event_type: str) -> None:
    activity = (
        TransportActivity.TRANSPORT_ONLY
        if event_type
        in {"keepalive", "ping", "response.in_progress", "response.metadata"}
        else TransportActivity.MODEL_PROGRESS
    )
    report_transport_activity(activity)


@dataclass(slots=True)
class _AttemptUsage:
    latest: Mapping[str, Any] | None = None
    # Preserve the ledger's missing/invalid usage outcome on successful turns
    # without letting a bad report erase chargeable usage on failure.
    success_usage_error: Mapping[str, Any] | None = None
    # Read-side fallback; the safety-bound reader can observe a losing record.
    read_observed: Mapping[str, Any] | None = None


_ATTEMPT_USAGE: ContextVar[_AttemptUsage | None] = ContextVar("provider_attempt_usage", default=None)


def report_attempt_usage(usage: Mapping[str, Any], *, terminal: bool = False) -> None:
    """Capture the latest complete normalized counts before the decoder suspends."""
    snapshot = _ATTEMPT_USAGE.get()
    if snapshot is None:
        return
    if "input_tokens" in usage and "output_tokens" in usage:
        try:
            observed_tokens(usage)
        except BudgetUsageError:
            snapshot.success_usage_error = dict(usage)
        else:
            snapshot.latest = dict(usage)
            snapshot.success_usage_error = None
    elif terminal and snapshot.latest is None and snapshot.success_usage_error is None:
        # A successful completion must have a complete observation.
        snapshot.success_usage_error = {}


_ATTEMPT_END = object()
_TRANSPORT_SIGNAL = AttemptSignal(TransportActivity.TRANSPORT_ONLY)
# Bound the model-expiry fallback even for a huge prequeued wire run.
_MAX_EXPIRED_WIRE_REPLAYS = 16


@dataclass(slots=True)
class _WireMarker:
    replays: int = 0


# how long an attempt close may run before its owner stops it; below the
# lease drain bound, so a stuck close releases its borrow before the lease
# close names it.
ATTEMPT_CLOSE_BOUND = 20.0


class IteratorProviderAttempt:
    """Expose decoder activity and output through one owned attempt handle."""

    def __init__(self, source: AsyncIterator[StreamEvent]) -> None:
        self._source = source
        self._usage: _AttemptUsage | None = None
        self._close = MustCompleteClose("provider attempt", ATTEMPT_CLOSE_BOUND)
        self._producer: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[AttemptSignal | BaseException | object] = (
            asyncio.Queue()
        )
        self._resume = asyncio.Event()
        self._resume.set()
        self._resume_after_event = False
        self._transport_pending: _WireMarker | None = None
        self._coalesce_wire = True
        self._wire_replays = 0
        self._accept_activity = True
        self._producer_error: BaseException | None = None
        self._error_delivered = False

    def __aiter__(self) -> IteratorProviderAttempt:
        return self

    def _report(self, activity: TransportActivity) -> None:
        if not self._accept_activity:
            return
        if not self._coalesce_wire:
            self._queue.put_nowait(AttemptSignal(activity))
        elif activity is TransportActivity.TRANSPORT_ONLY:
            # One marker for adjacent wire activity. Keep its order relative to
            # model progress and output, and allow another once it is consumed.
            if (pending := self._transport_pending) is None:
                self._transport_pending = pending = _WireMarker()
                self._queue.put_nowait(pending)
            elif pending.replays < _MAX_EXPIRED_WIRE_REPLAYS:
                pending.replays += 1
        else:
            self._transport_pending = None
            self._queue.put_nowait(AttemptSignal(activity))

    async def _produce(self) -> None:
        try:
            while True:
                # test-contract: seam the owner cancels the attempt producer
                await self._resume.wait()
                self._resume.clear()
                event = await self._source.__anext__()
                self._transport_pending = None
                await self._queue.put(
                    AttemptSignal(TransportActivity.MODEL_PROGRESS, event)
                )
        except BaseException as error:  # forward control exceptions too
            if isinstance(error, GeneratorExit) and not self._in_producer_task():
                # the task was destroyed pending because its owner dropped the
                # attempt unclosed: nobody reads the queue, and a close never waits.
                raise
            self._producer_error = error
            self._accept_activity = False
            await self._queue.put(error)
        await self._queue.put(_ATTEMPT_END)
        # the done task keeps its context, and the reporter in it holds this
        # attempt: drop it so a closed attempt is freed without a cycle pass.
        _ACTIVITY_REPORTER.set(None)

    def _in_producer_task(self) -> bool:
        try:
            return asyncio.current_task() is self._producer
        except RuntimeError:  # a garbage-collected close runs with no loop
            return False

    async def __anext__(self) -> AttemptSignal:
        if self._producer is None:
            # the reporter lives only in the producer's own context, so only
            # the producer resets it (a garbage-collected close does not).
            context = copy_context()
            context.run(_ACTIVITY_REPORTER.set, self._report)
            context.run(_ATTEMPT_USAGE.set, self._usage)
            self._producer = asyncio.create_task(self._produce(), context=context)
        if self._resume_after_event:
            self._resume_after_event = False
            self._resume.set()
        return self._deliver(await self._queue.get())

    async def read_during_model_expiry(self, replays: int) -> AttemptSignal:
        if replays:
            return _TRANSPORT_SIGNAL
        # Wire arriving after this grace starts is not allowed to extend it.
        # test-contract: seam the expired model timer bounds the grace read
        item = await self._queue.get()
        return self._deliver(item)

    def _deliver(self, item: AttemptSignal | BaseException | object) -> AttemptSignal:
        if item is _ATTEMPT_END:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            self._error_delivered = True
            try:
                raise item
            finally:
                # the raised error's traceback holds this frame: no cycle.
                del item
        if isinstance(item, _WireMarker):
            if item is self._transport_pending:
                self._transport_pending = None
            self._wire_replays = item.replays
            return _TRANSPORT_SIGNAL
        assert isinstance(item, AttemptSignal)
        if item.event is not None:
            self._resume_after_event = True
        return item

    async def aclose(self) -> None:
        # the close runs as one owned task: a cancelled caller (task deadline,
        # client disconnect, server close) cannot stop it before the source
        # closes and releases what it holds (an HTTP lease borrow); it only
        # tells the close not to wait on slow transport closes.
        self._accept_activity = False
        self._close.start(self._close_source)
        if task_is_cancelling():
            self._close.abort()
        try:
            await self._close.wait()
        except asyncio.CancelledError:
            self._close.abort()
            raise

    async def _close_source(self) -> None:
        try:
            await self._close_producer_and_source()
        finally:
            # a kept error's traceback holds a frame that holds this attempt;
            # the close has settled the outcome, so drop the reference.
            self._producer_error = None

    async def _close_producer_and_source(self) -> None:
        producer = self._producer
        if producer is not None:
            if producer.cancel():
                await _drain_cancelled(producer)
                # this close cancelled the producer; a bare cancellation is not
                # a source outcome (a chained one still carries the source error).
                error = self._producer_error
                if isinstance(error, asyncio.CancelledError) and error.__cause__ is None:
                    # its traceback holds the producer frame, which holds this
                    # attempt (the error stays queued): one cycle per request.
                    error.with_traceback(None)
                    self._producer_error = None
            else:
                # test-contract: seam producer completion must drain fully
                await asyncio.gather(producer, return_exceptions=True)
        close = getattr(self._source, "aclose", None)
        if close is not None:
            try:
                # test-contract: seam the owner abort or bound ends this source close
                await close()
            except asyncio.CancelledError as error:
                if self._producer_error is not None:
                    raise error from self._producer_error
                raise
        if self._undelivered_error is not None:
            raise self._undelivered_error

    @property
    def _undelivered_error(self) -> BaseException | None:
        error = self._producer_error
        if error is None or self._error_delivered:
            return None
        if isinstance(error, asyncio.CancelledError) and error.__cause__ is None:
            return None
        return error


async def _drain_cancelled(producer: asyncio.Task[None]) -> None:
    """Wait for a cancelled producer to unwind; an owner abort does not skip it."""
    try:
        # test-contract: seam producer cancellation must drain fully
        await asyncio.gather(producer, return_exceptions=True)
    except asyncio.CancelledError:
        # abort: the gather passed the cancellation on to the producer, and the
        # close keeps waiting for it to release what it holds. this wait is not
        # bounded here: the owner's terminal bound cancels it and stops waiting.
        # test-contract: seam the owner bound ends this drain
        await asyncio.gather(producer, return_exceptions=True)


class AuthIteratorProviderAttempt(IteratorProviderAttempt):
    def __init__(
        self,
        source: AsyncIterator[StreamEvent],
        refresh: Callable[[], Awaitable[str]],
        map_error: Callable[[BaseException], BaseException] | None = None,
    ) -> None:
        super().__init__(source)
        self._refresh = refresh
        self._map_error = map_error

    async def __anext__(self) -> AttemptSignal:
        try:
            return await super().__anext__()
        except BaseException as error:
            if self._map_error is None:
                raise
            mapped = self._map_error(error)
            if mapped is error:
                raise
            raise mapped from error

    async def refresh_auth(self) -> str:
        return await self._refresh()
