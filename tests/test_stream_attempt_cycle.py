"""A closed provider attempt is freed by refcount, not by a cycle collection."""

from __future__ import annotations

import asyncio
import gc
import weakref
from collections.abc import AsyncIterator

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.providers.stream_attempt import IteratorProviderAttempt


class _SourceFailure(Exception):
    pass


async def _run_attempt(end: str, release: asyncio.Event) -> weakref.ref[IteratorProviderAttempt]:
    async def source() -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=".")
        if end == "failed":
            raise _SourceFailure("source failed")
        if end == "cancelled":
            async with asyncio.timeout(hang_guard()):
                await release.wait()

    attempt = IteratorProviderAttempt(source())
    signal = await await_or_fail(attempt.__anext__(), what="first event")
    assert signal.event is not None
    if end == "cancelled":
        # the producer parks for the next read; the close cancels it there.
        await asyncio.sleep(0)
    else:
        # not pytest.raises or await_or_fail: each keeps the raised error in a
        # cycle with this frame, which would hide the attempt's own cycles.
        expected = _SourceFailure if end == "failed" else StopAsyncIteration
        raised: type[BaseException] | None = None
        try:
            await asyncio.wait_for(attempt.__anext__(), hang_guard())
        except (_SourceFailure, StopAsyncIteration) as error:
            raised = type(error)
        assert raised is expected
    await await_or_fail(attempt.aclose(), what="attempt close")
    return weakref.ref(attempt)


@pytest.mark.parametrize("end", ["cancelled", "ended", "failed"])
async def test_closed_attempt_is_freed_without_cycle_collection(end: str) -> None:
    release = asyncio.Event()
    gc.disable()
    try:
        ref = await _run_attempt(end, release)
        await asyncio.sleep(0)
        assert ref() is None, f"{end} attempt kept alive by a reference cycle"
    finally:
        gc.enable()
        release.set()
