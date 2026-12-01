"""Filesystem operations for MCP-owned directories."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core.thread_call import run_must_complete_thread_call

# Response parsing can saturate the default executor while retirement needs I/O.
_RETIREMENT_IO = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp-retirement")


async def _retirement_io[T](call: Callable[[], T]) -> T:
    return await run_must_complete_thread_call(call, executor=_RETIREMENT_IO)



def ensure_directory_below_existing_root(root: Path, directory: Path) -> None:
    """Create directory below root without creating root or its ancestors."""

    root = root.expanduser()
    directory = directory.expanduser()
    relative = directory.relative_to(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    current = root
    for component in relative.parts:
        current /= component
        current.mkdir(mode=0o700, parents=False, exist_ok=True)
