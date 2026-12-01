"""Durable approval settlement and cancellation recovery."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import TracebackType

from ...core.store import ConversationStore


@dataclass(frozen=True, slots=True)
class SettlementResult:
    resolution: dict[str, str] | None


async def finish_despite_cancellation[T](
    operation: Callable[[], Awaitable[T]],
) -> T:
    """Keep one settlement owner alive through cancellation."""
    while True:
        try:
            return await operation()
        except asyncio.CancelledError:
            continue


@dataclass(frozen=True, slots=True)
class SettlementAdmitted[T]:
    value: T


@dataclass(frozen=True, slots=True)
class SettlementFailure:
    error: Exception
    traceback: TracebackType | None
    request_disposition: asyncio.Future[bool] | None


@dataclass(slots=True)
class RequestSettlement:
    """One request's claim, released if the response cannot be written."""

    task: asyncio.Task[object] | None
    failure: SettlementFailure | None = None
    disposition: asyncio.Future[bool] | None = None

    def begin(self) -> asyncio.Future[bool]:
        assert self.disposition is None
        self.disposition = asyncio.get_running_loop().create_future()
        return self.disposition


_request_settlement: ContextVar[RequestSettlement | None] = ContextVar(
    "request_settlement", default=None,
)


@contextmanager
def request_settlement() -> Iterator[RequestSettlement]:
    request = RequestSettlement(asyncio.current_task())
    token = _request_settlement.set(request)
    try:
        yield request
    finally:
        _request_settlement.reset(token)
        if request.disposition is not None and not request.disposition.done():
            request.disposition.set_result(False)
        request.failure = None
        request.disposition = None
        request.task = None


def settlement_request() -> RequestSettlement | None:
    request = _request_settlement.get()
    # Tasks inherit contexts, not the originating request's claim.
    return request if request is not None and request.task is asyncio.current_task() else None


async def settlement_outcome[T](
    admitted: asyncio.Future[T], settlement: asyncio.Task[T],
    request: RequestSettlement | None,
) -> SettlementAdmitted[T] | SettlementFailure:
    """Return admission or a failure reserved for this request's error reply."""
    disposition = request.disposition if request is not None else None
    try:
        done, _ = await asyncio.wait(
            (admitted, settlement), return_when=asyncio.FIRST_COMPLETED
        )
        source = admitted if admitted in done else settlement
        error = source.exception()
        if isinstance(error, Exception):
            outcome = SettlementFailure(error, error.__traceback__, disposition)
            if request is not None:
                request.failure = outcome
            return outcome
        return SettlementAdmitted(source.result())
    finally:
        if disposition is not None and request is not None and request.failure is None:
            disposition.set_result(False)


async def persist_durably(
    store: ConversationStore,
    request_id: str,
    decision: str,
    reason: str | None = None,
) -> SettlementResult:
    """Commit a decision and reconcile deferred cancellation with durable state."""
    try:
        await store.resolve_approval_async(
            request_id,
            decision,
            reason=reason if decision == "abort" else None,
        )
    except asyncio.CancelledError:
        resolution = store.approval_resolution_now(request_id)
        if resolution is None:
            raise
        return SettlementResult(resolution)
    except ValueError as exc:
        # A child store torn down during cleanup rejects writes with this exact
        # message; treat it as an unavailable durable write, not a crash.
        if str(exc) != "session store is closed":
            raise
        return SettlementResult(store.approval_resolution_now(request_id))
    except OSError:
        resolution = store.approval_resolution_now(request_id)
        if resolution is not None:
            return SettlementResult(resolution)
        try:
            await store.resolve_approval_async(
                request_id,
                "abort",
                reason=reason or "turn_canceled",
            )
        except OSError:
            return SettlementResult(None)
    return SettlementResult(store.approval_resolution_now(request_id))
