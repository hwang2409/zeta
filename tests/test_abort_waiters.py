"""AbortGenerationRegistry keeps a waiter only while someone awaits it."""

from __future__ import annotations

import asyncio

from tests.support.owned import await_or_fail, hang_guard
from zeta.core.abort import AbortGenerationRegistry


async def _start_wait(registry: AbortGenerationRegistry, generation: int) -> asyncio.Task[None]:
    task = asyncio.create_task(registry.wait(generation))
    await asyncio.sleep(0)
    return task


async def _cancel(*tasks: asyncio.Task[None]) -> None:
    for task in tasks:
        task.cancel()
    async with asyncio.timeout(hang_guard()):
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_finished_batches_leave_no_waiters() -> None:
    registry = AbortGenerationRegistry()
    for _ in range(200):
        # the tool-batch race: the step wins, so the abort wait is cancelled.
        signal = registry.new_generation()
        await _cancel(await _start_wait(registry, signal.generation))
    assert len(registry._waiters) == 0, f"{len(registry._waiters)} waiters kept"


async def test_abort_wakes_every_current_awaiter_and_a_later_one() -> None:
    registry = AbortGenerationRegistry()
    signal = registry.new_generation()
    first = await _start_wait(registry, signal.generation)
    second = await _start_wait(registry, signal.generation)
    leaver = await _start_wait(registry, signal.generation)
    try:
        await _cancel(leaver)
        assert not first.done() and not second.done()
        signal.abort()
        await await_or_fail(asyncio.gather(first, second), what="abort wakes awaiters")
        assert len(registry._waiters) == 0
        await await_or_fail(registry.wait(signal.generation), what="wait after abort")
    finally:
        await _cancel(first, second, leaver)


async def test_new_awaiter_after_all_left_still_wakes_on_abort() -> None:
    registry = AbortGenerationRegistry()
    signal = registry.new_generation()
    await _cancel(await _start_wait(registry, signal.generation))
    assert len(registry._waiters) == 0
    later = await _start_wait(registry, signal.generation)
    try:
        assert not later.done()
        signal.abort()
        await await_or_fail(later, what="abort wakes later awaiter")
        assert len(registry._waiters) == 0
    finally:
        await _cancel(later)
