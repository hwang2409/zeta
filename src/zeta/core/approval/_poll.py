"""Wait for the resident approval result or settle the abort race."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import ApprovalDecision, _AbortSignal


async def _poll_approval_resolution(
    abort_signal: _AbortSignal,
    *,
    current: Callable[[], Awaitable[tuple[bool, ApprovalDecision | None]]],
    abort_or_winner: Callable[[], Awaitable[ApprovalDecision | None]],
) -> ApprovalDecision | None:
    while True:
        resolved, decision = await current()
        if resolved:
            return decision
        if abort_signal.is_set():
            return await abort_or_winner()
        abort_task = asyncio.create_task(abort_signal.wait())
        poll_task = asyncio.create_task(asyncio.sleep(0.05))
        try:
            done, pending = await asyncio.wait(
                {abort_task, poll_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            abort_task.cancel()
            poll_task.cancel()
            await asyncio.gather(abort_task, poll_task, return_exceptions=True)
            raise
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if abort_task in done:
            return await abort_or_winner()
