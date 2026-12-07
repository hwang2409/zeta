import asyncio

import pytest

from tests.support.completion import control_completion_deadline


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["success", "expiry", "cancel", "missing", "duplicate"])
async def test_control_completion_deadline(monkeypatch, case):
    seconds = 30 * 60
    expire_after = control_completion_deadline(monkeypatch, seconds)
    started = asyncio.Event()

    if case == "missing":
        async with asyncio.timeout(None):
            started.set()
            with pytest.raises(AssertionError, match="completion deadline not armed"):
                await expire_after(started)
        return

    if case == "expiry":
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(seconds) as deadline:
                started.set()
                await expire_after(started)
                await asyncio.wait_for(asyncio.Event().wait(), 10)
        assert deadline.expired()
        return

    async with asyncio.timeout(seconds) as deadline:
        when = deadline.when()
        if case == "cancel":
            task = asyncio.current_task()
            assert task is not None
            asyncio.get_running_loop().call_soon(task.cancel)
            with pytest.raises(asyncio.CancelledError):
                await expire_after(started)
        elif case == "duplicate":
            with pytest.raises(AssertionError, match="completion deadline armed twice"):
                asyncio.timeout(seconds)
        assert deadline.when() == when
    assert not deadline.expired()
