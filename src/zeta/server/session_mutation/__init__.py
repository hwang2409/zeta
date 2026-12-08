"""Serve-side session mutations that preserve the resident execution owner."""

from __future__ import annotations

import asyncio

from ...core.session import SessionMetadata
from ..runtime import ServerRuntime


async def rename_session(
    runtime: ServerRuntime, session_id: str, name: str
) -> SessionMetadata:
    """Rename a session; the runtime that has it open sees the new name.

    The write retains its own reference to the resident lease, so an owner
    closing during the write cannot release the lock under it.
    """
    metadata = await asyncio.to_thread(runtime.manager.rename, session_id, name)
    if runtime.opened is not None and session_id == runtime.session_id:
        runtime.manager._copy_metadata(runtime.metadata, metadata)
    return metadata
