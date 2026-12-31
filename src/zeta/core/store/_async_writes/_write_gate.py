"""Admission and write-start coordination for durable store mutations."""

import asyncio
import threading


class ConversationStoreClosedError(ValueError):
    """The store closed admission before the mutation could be submitted."""


class _MutationCancellation:
    def __init__(self, context: object | None = None) -> None:
        self.context = context
        self.cancelled = threading.Event()
        self.write_started = threading.Event()
        self._lock = threading.Lock()

    def abort_before_write(self) -> bool:
        with self._lock:
            if self.write_started.is_set():
                return False
            self.cancelled.set()
            return True

    def begin_write(self) -> None:
        with self._lock:
            if self.cancelled.is_set():
                raise asyncio.CancelledError
            self.write_started.set()

    def is_set(self) -> bool:
        return self.cancelled.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self.cancelled.wait(timeout)
