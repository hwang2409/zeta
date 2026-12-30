
"""Explicit deadline and completion controls for tests."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from tests.support.owned import await_or_fail
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    DeadlineClock,
    ResetPolicy,
)


def control_completion_deadline(
    monkeypatch: pytest.MonkeyPatch, seconds: float,
) -> Callable[[asyncio.Event], Awaitable[None]]:
    """Return a trigger for the one deadline armed before provider readiness."""
    real_timeout = asyncio.timeout
    completion = None

    def capture(delay: float | None) -> asyncio.Timeout:
        nonlocal completion
        timeout = real_timeout(delay)
        if delay == seconds:
            assert completion is None, "completion deadline armed twice"
            completion = timeout
        return timeout

    async def expire_after(provider_ready: asyncio.Event) -> None:
        await asyncio.wait_for(provider_ready.wait(), 10)
        assert completion is not None, "completion deadline not armed at provider start"
        completion.reschedule(asyncio.get_running_loop().time())

    monkeypatch.setattr(asyncio, "timeout", capture)
    return expire_after


class ManualDeadlineClock(DeadlineClock):
    def __init__(self) -> None:
        self.current = 0.0
        self.waiters: list[tuple[float, asyncio.Future[None]]] = []
        self.waiter_added = asyncio.Event()

    def now(self) -> float:
        return self.current

    def add_waiter(self, deadline: float) -> asyncio.Future[None]:
        future = asyncio.get_running_loop().create_future()
        self.waiters.append((deadline, future))
        self.waiter_added.set()
        return future

    def call_at(self, deadline: float, callback: Callable[[], None]) -> Callable[[], None]:
        future = self.add_waiter(deadline)
        if deadline <= self.current:
            future.set_result(None)

        def disarm() -> None:
            self.waiters.remove((deadline, future))
            future.remove_done_callback(on_ready)
            future.cancel()

        def on_ready(_ready: asyncio.Future[None]) -> None:
            if (deadline, future) in self.waiters:
                callback()

        future.add_done_callback(on_ready)
        return disarm

    async def wait_until(self, deadline: float) -> None:
        if deadline <= self.current:
            return
        future = self.add_waiter(deadline)
        try:
            await await_or_fail(future, what="future")
        finally:
            self.waiters = [item for item in self.waiters if item[1] is not future]

    def advance(self, value: float) -> None:
        self.current = value
        for deadline, future in tuple(self.waiters):
            if deadline <= value and not future.done():
                future.set_result(None)

    async def expire_next(self) -> None:
        while not self.waiters:
            self.waiter_added.clear()
            await await_or_fail(self.waiter_added.wait(), what="self.waiter_added.wait()")
        for _ in range(10):
            await asyncio.sleep(0)
        while not self.waiters:
            self.waiter_added.clear()
            await await_or_fail(self.waiter_added.wait(), what="self.waiter_added.wait()")
        deadline, future = min(self.waiters, key=lambda item: item[0])
        self.advance(deadline)
        while any(waiter is future for _, waiter in self.waiters):
            await asyncio.sleep(0)


def completion_control(
    *, reset: ResetPolicy = ResetPolicy.NO_RESET
) -> CompletionControl:
    return CompletionControl(
        abort=None,
        reset=reset,
        budget=CompletionRetryBudget(),
        task_deadline=None,
    )
