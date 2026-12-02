"""Private thread pool for MCP blocking I/O that must not wait on the default executor."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..core.thread_call import run_must_complete_thread_call

# Response parsing can saturate the default executor while retirement needs I/O.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp-blocking-io")


async def mcp_blocking_io[T](call: Callable[[], T]) -> T:
    """Run call on the MCP pool; a cancelled waiter still waits for the call to finish."""
    return await run_must_complete_thread_call(call, executor=_POOL)
