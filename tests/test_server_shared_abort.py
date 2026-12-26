"""The resident turn has one abort operation, even with concurrent callers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.support.owned import await_or_fail
from zeta.server.control import ServeControl


async def bounded(awaitable):
    return await await_or_fail(awaitable, what="shared abort settlement")



@pytest.mark.asyncio
async def test_concurrent_abort_settles_one_turn_once(monkeypatch):
    loop = SimpleNamespace(abort=Mock())
    control = ServeControl(Mock(), SimpleNamespace(session_id="session", loop=loop), Mock())
    terminate_entered = asyncio.Event()
    release = asyncio.Event()
    follower_entered = asyncio.Event()

    async def terminate(**kwargs):
        terminate_entered.set()
        await bounded(release.wait())

    async def follow():
        follower_entered.set()
        return await control.abort("session")

    termination = AsyncMock(side_effect=terminate)
    notify = AsyncMock()
    # test-contract: seam block real abort settlement to admit a second caller.
    monkeypatch.setattr(control, "_terminate_pending_approvals", termination)
    # test-contract: seam count externally visible turn-aborted publications.
    monkeypatch.setattr(control, "_notify", notify)
    turn = control._turn_task = asyncio.create_task(asyncio.wait_for(asyncio.Event().wait(), timeout=10))
    owner = asyncio.create_task(control.abort("foreground"))
    follower = None
    try:
        await bounded(terminate_entered.wait())
        follower = asyncio.create_task(follow())
        await bounded(follower_entered.wait())
        release.set()
        assert await bounded(asyncio.gather(owner, follower)) == [
            {"aborted": True}, {"aborted": True}
        ]
        # test-contract: seam count abort signals issued to the resident loop.
        assert loop.abort.call_count == 1
        # test-contract: seam verify one settlement with the first caller's scope.
        termination.assert_awaited_once_with(foreground_only=True, reason="turn_canceled")
        # test-contract: seam verify one semantic publication.
        notify.assert_awaited_once_with("turn_aborted", "session")
    finally:
        release.set()
        tasks = [task for task in (turn, owner, follower) if task is not None]
        for task in tasks:
            task.cancel()
        await bounded(asyncio.gather(*tasks, return_exceptions=True))
