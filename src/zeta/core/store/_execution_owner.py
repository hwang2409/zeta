"""Session-owner checks for append-lock acquisition."""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext

from ...locking import execution_lock, shape_lock
from ..session_files import open_session_file
from ._pending_prompts import PendingPromptCommitTimeoutError


class ExecutionOwnerStoreMixin:
    """Keep execution ownership and append locking in one store seam."""

    @contextmanager
    def _append_excluded(self) -> Iterator[None]:
        """Hold ``.lock`` without loading the log, so no append runs while
        another thread reads this store's resident facts."""
        with shape_lock():
            fd = open_session_file(self.directory_fd, ".lock", os.O_RDWR | os.O_CREAT)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @contextmanager
    def _append_lock(
        self,
        *,
        deadline: float | None = None,
        wait: bool = True,
        observer: bool = False,
        rank_execution: bool = True,
        nested_authority: AbstractContextManager[object] | None = None,
        after_shape: Callable[[], None] | None = None,
    ) -> Iterator[bool]:
        """Lock and synchronize the log before exposing resident state."""
        if self._closed:
            raise ValueError("session store is closed")
        if not observer:
            self.assert_execution_owner()
        authority = (
            nullcontext()
            if observer or not rank_execution or not self._rank_execution
            else execution_lock()
        )
        started = False
        try:
            with authority, nested_authority or nullcontext():
                with shape_lock(), os.fdopen(
                    open_session_file(
                        self.directory_fd, ".lock", os.O_RDWR | os.O_CREAT
                    ),
                    "r+",
                ) as handle:
                    if deadline is None:
                        try:
                            fcntl.flock(
                                handle.fileno(),
                                fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB,
                            )
                        except BlockingIOError:
                            yield False
                            return
                    else:
                        while True:
                            if time.monotonic() >= deadline:
                                raise PendingPromptCommitTimeoutError(
                                    "pending prompt commit deadline exceeded"
                                )
                            try:
                                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                time.sleep(max(0, min(0.01, deadline - time.monotonic())))
                            else:
                                break
                    self._start_append_unlock_work()
                    started = True
                    try:
                        self._load()
                        synced = self._log_sync_point()
                        try:
                            yield True
                        except BaseException:
                            self._resync_after_failed_append(synced)
                            raise
                    finally:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                if after_shape is not None:
                    after_shape()
        finally:
            # Unlock work may append again, so it runs after every ranked lock is released.
            if started:
                self._finish_append_unlock_work()
