"""Loop-scoped coalescing for transcript index refreshes.

Retry is durable: the project index marks each source dirty before a refresh
and clears the mark only after commit. This module only batches requests and
remembers each session's last failure for status.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from zeta.core.store._log import MAX_PENDING_APPEND_RECEIPTS, PersistedAppend
from zeta.transcript_search.index import (
    TranscriptIndex,
    TranscriptIndexError,
    TranscriptSource,
    open_project_index,
)

if TYPE_CHECKING:
    from zeta.project_registry import ProjectRegistry

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _RefreshState:
    pending: dict[str, TranscriptSource] = field(default_factory=dict)
    waiters: list[asyncio.Future[None]] = field(default_factory=list)
    task: asyncio.Task[None] | None = None
    failures: dict[str, str] = field(default_factory=dict)
    registry: ProjectRegistry | None = None


_REFRESH_STATES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[Path, str], _RefreshState]
] = weakref.WeakKeyDictionary()


def transcript_index_refresh_failure(
    registry: ProjectRegistry, project_id: str, session_id: str
) -> str | None:
    """Return this loop's refresh failure for one indexed session."""
    try:
        states = _REFRESH_STATES.get(asyncio.get_running_loop(), {})
    except RuntimeError:
        return None
    state = states.get((registry.writer_root, project_id))
    return None if state is None else state.failures.get(session_id)


async def refresh_transcript_index(
    registry: ProjectRegistry,
    project_id: str,
    session_id: str,
    session_dir: Path,
    append_receipts: tuple[PersistedAppend, ...] | None = None,
) -> None:
    """Coalesce project refreshes and perform every filesystem operation off-loop."""

    loop = asyncio.get_running_loop()
    key = (registry.writer_root, project_id)
    states = _REFRESH_STATES.setdefault(loop, {})
    state = states.setdefault(key, _RefreshState())
    state.registry = registry
    incoming = TranscriptSource(session_id, session_dir, project_id, append_receipts)
    existing = state.pending.get(session_id)
    state.pending[session_id] = (
        _merge_refresh_sources(existing, incoming) if existing is not None else incoming
    )
    waiter = loop.create_future()
    state.waiters.append(waiter)
    if state.task is None:
        state.task = loop.create_task(_drain_refreshes(key, state, states))
    await waiter


async def _refresh_pending(
    key: tuple[Path, str], state: _RefreshState
) -> TranscriptIndexError | None:
    pending = tuple(state.pending.values())
    state.pending.clear()
    try:
        await asyncio.to_thread(_refresh_sources, state.registry, key[1], pending)
    except (
        OSError,
        sqlite3.Error,
        TranscriptIndexError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning("could not refresh transcript index: %s", exc)
        message = f"{exc}; pending changes will retry on the next transcript refresh or search"
        state.failures.update((source.session_id, message) for source in pending)
        return TranscriptIndexError(f"could not refresh transcript index: {exc}")
    for source in pending:
        state.failures.pop(source.session_id, None)
    return None


async def _drain_refreshes(
    key: tuple[Path, str],
    state: _RefreshState,
    states: dict[tuple[Path, str], _RefreshState],
) -> None:
    failure: TranscriptIndexError | None = None
    try:
        # A failed batch does not stop the drain: sources queued behind it still get marked dirty.
        while state.pending:
            batch_failure = await _refresh_pending(key, state)
            failure = failure or batch_failure
    finally:
        waiters, state.waiters = state.waiters, []
        state.task = None
        if not state.pending and not state.failures:
            states.pop(key, None)
        for waiter in waiters:
            if waiter.done():
                continue
            if failure is None:
                waiter.set_result(None)
            else:
                waiter.set_exception(failure)


def _merge_refresh_sources(
    earlier: TranscriptSource, later: TranscriptSource
) -> TranscriptSource:
    receipts = (
        earlier.append_receipts + later.append_receipts
        if earlier.append_receipts is not None and later.append_receipts is not None
        else None
    )
    receipts = (
        None
        if receipts is not None and len(receipts) >= MAX_PENDING_APPEND_RECEIPTS
        else receipts
    )
    return replace(later, append_receipts=receipts)


def _refresh_sources(
    registry: ProjectRegistry,
    project_id: str,
    sources: Sequence[TranscriptSource],
) -> None:
    TranscriptIndex._reference(registry.root / project_id, project_id).mark_dirty(
        sources
    )
    open_project_index(registry, project_id).index_dirty(sources)
