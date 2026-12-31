"""Coalesced board work for a published writable root and its live leads."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from pathlib import Path

from ..core.store._child_runs import child_run_segments
from ._projection import RETRY, ROOT_TRANSCRIPT, advance_board, has_children

_LOGGER = logging.getLogger(__name__)
# Bounded exponential backoff for temporary closed-index lock contention only.
_RETRY_INITIAL_DELAY = 0.05
_RETRY_MAX_DELAY = 2.0
# Close waits this long for the running batch, so no board write follows it.
_CLOSE_JOIN_TIMEOUT = 10.0
# Process-local: the root's board and every open descendant store meet here,
# whatever order a resume opens them in.
_REGISTRY_LOCK = threading.Lock()
_BOARDS: dict[Path, BoardMaintenance] = {}
_SOURCES: dict[Path, dict[str, BoardSource]] = {}


class BoardMaintenance:
    """One off-loop worker with one pending signal and one coalesced contention retry."""

    def __init__(
        self, path: Path, identity: tuple[int, int], history_ready: Callable[[], bool],
    ) -> None:
        self._path = path
        self._identity = identity
        self._history_ready = history_ready
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None
        self._running = self._pending = self._closed = False
        self._catch_up: set[str] = set()
        self._retry_timer: threading.Timer | None = None
        self._retry_delay = _RETRY_INITIAL_DELAY
        with _REGISTRY_LOCK:
            _BOARDS[path] = self

    def mark_source(self) -> None:
        """The root transcript is always indexed."""

    def _cancel_retry_locked(self) -> None:
        timer = self._retry_timer
        if timer is not None:
            self._retry_timer = None
            timer.cancel()

    def _start_locked(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._run, name='zeta-fleet-board', daemon=True)
        try:
            self._worker.start()
        except RuntimeError:
            self._stopped_locked()
            _LOGGER.warning('could not start fleet board maintenance', exc_info=True)

    def _stopped_locked(self) -> None:
        self._running = False
        self._worker = None
        self._idle.notify_all()

    def _schedule_retry_locked(self) -> None:
        if self._closed or self._retry_timer is not None:
            return
        delay = self._retry_delay
        self._retry_delay = min(self._retry_delay * 2, _RETRY_MAX_DELAY)
        timer: threading.Timer | None = None

        def fire() -> None:
            assert timer is not None
            self._fire_retry(timer)

        timer = threading.Timer(delay, fire)
        timer.name = 'zeta-fleet-board-retry'
        timer.daemon = True
        self._retry_timer = timer
        try:
            timer.start()
        except RuntimeError:
            self._retry_timer = None
            _LOGGER.warning('could not schedule fleet board retry', exc_info=True)

    def _fire_retry(self, timer: threading.Timer) -> None:
        with self._lock:
            if self._closed or self._retry_timer is not timer:
                return
            self._retry_timer = None
            self._pending = True
            self._start_locked()

    def request(self, *, catch_up: bool = False, transcript: str = ROOT_TRANSCRIPT) -> None:
        with self._lock:
            if self._closed:
                return
            self._cancel_retry_locked()
            self._retry_delay = _RETRY_INITIAL_DELAY
            self._pending = True
            if catch_up:
                self._catch_up.add(transcript)
            self._start_locked()

    def _ready(self, transcripts: set[str]) -> None:
        if ROOT_TRANSCRIPT in transcripts:
            self._history_ready()
            # A resume can open leads before the root board starts.
            with _REGISTRY_LOCK:
                transcripts = transcripts | set(_SOURCES.get(self._path, {}))
        with _REGISTRY_LOCK:
            sources = [_SOURCES.get(self._path, {}).get(t) for t in transcripts - {ROOT_TRANSCRIPT}]
        for source in sources:
            if source is not None and source.lead:
                source.history_ready()

    def _run(self) -> None:
        more = False
        retry = False
        while True:
            with self._lock:
                if self._closed:
                    self._stopped_locked()
                    return
                if not (self._pending or more):
                    if retry:
                        self._schedule_retry_locked()
                    self._stopped_locked()
                    return
                catch_up, self._catch_up = self._catch_up, set()
                self._pending = False
                self._cancel_retry_locked()
            retry = False
            try:
                # Continue only after actual progress. Temporary lock contention
                # schedules one coalesced retry; missing or corrupt input stops.
                self._ready(catch_up)
                outcome = advance_board(self._path, self._identity)
                more = outcome is False
                retry = outcome == RETRY
                if not retry:
                    with self._lock:
                        self._retry_delay = _RETRY_INITIAL_DELAY
            except Exception:  # Disposable maintenance never fails a commit.
                _LOGGER.warning('fleet board maintenance failed', exc_info=True)
                more = False

    def close(self) -> None:
        # Stop between batches. Off the loop, wait for the running batch too, so
        # no board write follows the store's close. The loop never joins SQLite
        # work; there the running batch pins its own directory and cannot use a
        # closed fd.
        with self._lock:
            self._closed = True
            self._cancel_retry_locked()
            joinable = self._worker is not threading.current_thread() and not _on_loop()
            if joinable and not self._idle.wait_for(lambda: not self._running, _CLOSE_JOIN_TIMEOUT):
                _LOGGER.warning('fleet board maintenance still running after close')
        with _REGISTRY_LOCK:
            if _BOARDS.get(self._path) is self:
                del _BOARDS[self._path]


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class BoardSource:
    """A descendant store's commit signal; only a lead's transcript holds board facts."""

    def __init__(self, root: Path, transcript: str, history_ready: Callable[[], bool], *, lead: bool) -> None:
        self._root = root
        self.transcript = transcript
        self.history_ready = history_ready
        self.lead = lead
        with _REGISTRY_LOCK:
            _SOURCES.setdefault(root, {})[transcript] = self

    def mark_source(self) -> None:
        self.lead = True
        self.request(catch_up=True)

    def request(self, *, catch_up: bool = False) -> None:
        if not self.lead:
            return
        with _REGISTRY_LOCK:
            board = _BOARDS.get(self._root)
        if board is not None:
            board.request(catch_up=catch_up, transcript=self.transcript)

    def close(self) -> None:
        with _REGISTRY_LOCK:
            sources = _SOURCES.get(self._root, {})
            if sources.get(self.transcript) is self:
                del sources[self.transcript]
                if not sources:
                    del _SOURCES[self._root]
        if self.lead:
            self.request()


def board_source(
    session_dir: Path, directory_fd: int, history_ready: Callable[[], bool],
) -> BoardSource | None:
    """A source for a descendant session directory ``<root>/agents/N[/agents/M...]``."""
    path, segments = session_dir, []
    while path.parent.name == 'agents' and path.name.isdigit():
        segments.append(path.name)
        path = path.parent.parent
    if not segments:
        return None
    transcript = ':'.join((path.name, *reversed(segments)))
    try:
        child_run_segments(path.name, transcript)
        lead = has_children(directory_fd)
    except (OSError, ValueError):
        return None
    return BoardSource(path, transcript, history_ready, lead=lead)
