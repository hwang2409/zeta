"""Coalesced board work for a published writable root."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from ._projection import advance_board

_LOGGER = logging.getLogger(__name__)


class BoardMaintenance:
    """One off-loop worker with one pending signal, never a periodic poll."""

    def __init__(
        self, path: Path, identity: tuple[int, int], history_ready: Callable[[], bool],
    ) -> None:
        self._path = path
        self._identity = identity
        self._history_ready = history_ready
        self._lock = threading.Lock()
        self._running = self._pending = self._catch_up = self._closed = False

    def request(self, *, catch_up: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._pending = True
            self._catch_up |= catch_up
            if self._running:
                return
            self._running = True
            try:
                threading.Thread(target=self._run, name='zeta-fleet-board', daemon=True).start()
            except RuntimeError:
                self._running = False
                _LOGGER.warning('could not start fleet board maintenance', exc_info=True)

    def _run(self) -> None:
        more = False
        while True:
            with self._lock:
                if self._closed or not (self._pending or more):
                    self._running = False
                    return
                catch_up = self._catch_up
                self._pending = self._catch_up = False
            try:
                # Continue only after actual progress. Missing, corrupt or
                # raced sources wait for publication instead of spinning.
                if catch_up:
                    self._history_ready()
                more = advance_board(self._path, self._identity) is False
            except Exception:  # Disposable maintenance never fails a commit.
                _LOGGER.warning('fleet board maintenance failed', exc_info=True)
                more = False

    def close(self) -> None:
        # Stop between batches without joining SQLite work on the loop. The
        # running batch pins its own directory and cannot use a closed fd.
        with self._lock:
            self._closed = True
