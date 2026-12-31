"""Root sessions newest first, reading only the metadata a caller consumes.

Order: ``updated_at`` descending (string order, as every list sorted it before), then
``session_id`` ascending for equal ``updated_at``.

Each ``meta.json`` is published by an atomic replace after its ``updated_at`` was
stamped from the same clock, so its mtime bounds ``updated_at`` from above (a remote
copy keeps both). The scan stats every root, reads metadata in mtime order, and yields
a session only when no unread root can rank above it: its time is later than the next
unread mtime plus ``MTIME_MARGIN_NS`` (coarse filesystem timestamps, small clock steps).
A read session that breaks the bound, or whose ``updated_at`` is not the canonical UTC
form whose string order is time order, stops the shortcut: the rest of the scan reads
every remaining root before it yields again, as the full sort did.
"""

from __future__ import annotations

import heapq
import os
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..session_files import session_root
from . import SessionMetadata

MTIME_MARGIN_NS = 5_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_UNBOUNDED = float("inf")

# ``read(root_fd, name)``: the root's metadata, or None to skip it. Its exceptions propagate.
ReadRoot = Callable[[int, str], SessionMetadata | None]


class _Newest:
    """Heap entry: the newest ``updated_at`` first, then the smaller ``session_id``."""

    __slots__ = ("metadata", "updated_ns")

    def __init__(self, metadata: SessionMetadata, updated_ns: int | None) -> None:
        self.metadata = metadata
        self.updated_ns = updated_ns

    def __lt__(self, other: _Newest) -> bool:
        mine, theirs = self.metadata, other.metadata
        if mine.updated_at != theirs.updated_at:
            return mine.updated_at > theirs.updated_at
        return mine.session_id < theirs.session_id


def sorted_newest_first(metas: Iterable[SessionMetadata]) -> list[SessionMetadata]:
    """Sort metadata in the same order ``newest_roots`` yields."""
    return sorted(metas, key=lambda metadata: _Newest(metadata, None))


def updated_ns(text: str) -> int | None:
    """Nanoseconds of a canonical ``datetime.now(UTC).isoformat()`` stamp, else None."""
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        return None
    if value.utcoffset() != timedelta(0) or value.isoformat() != text:
        return None
    return (value - _EPOCH) // timedelta(microseconds=1) * 1000


def newest_roots(sessions_dir: Path, read: ReadRoot) -> Iterator[SessionMetadata]:
    """Yield readable root sessions newest first; stop iterating to stop reading."""
    with ExitStack() as scope:
        try:
            root_fd = scope.enter_context(session_root(sessions_dir))
        except FileNotFoundError:
            return
        unread: list[tuple[float, str]] = []
        for name in os.listdir(root_fd):
            if name.startswith("."):
                continue  # private staging and coordination are not session entries
            try:
                stat = os.stat(f"{name}/meta.json", dir_fd=root_fd, follow_symlinks=False)
            except OSError:
                unread.append((_UNBOUNDED, name))  # no bound: read it first, the read decides
            else:
                unread.append((stat.st_mtime_ns + MTIME_MARGIN_NS, name))
        unread.sort()  # pop() takes the largest bound
        ready: list[_Newest] = []
        bounded = True
        while unread or ready:
            if ready and (not unread or (bounded and _above(ready[0], unread[-1][0]))):
                yield heapq.heappop(ready).metadata
                continue
            bound, name = unread.pop()
            metadata = read(root_fd, name)
            if metadata is None:
                continue
            stamp = updated_ns(metadata.updated_at)
            if stamp is None or stamp > bound:
                bounded = False
            heapq.heappush(ready, _Newest(metadata, stamp))


def _above(entry: _Newest, bound: float) -> bool:
    return entry.updated_ns is not None and entry.updated_ns > bound
