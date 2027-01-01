"""Defer lease releases from GC finalizers to registry-safe points."""

from __future__ import annotations

import atexit
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable
from typing import Any

# Lease release that is safe to start from a garbage-collector finalizer.
# The collector can run a finalizer at any allocation on any thread, including
# while some thread holds a lease registry lock, so a finalizer that took that
# lock could deadlock. A finalizer only queues the release with release_later
# and never runs it. Normal code runs the queue at safe points with
# drain_releases: after the last registry lock in the process is released,
# before a lease is acquired, after an explicit close, and at exit. An explicit
# close releases its own leases with release_now, never through the queue, so
# its locks are free when it returns even if another thread is draining.
# Release callbacks may take only RegistryLock locks.


class _ThreadState(threading.local):
    held = 0
    draining = False


_STATE = _ThreadState()
_PENDING: deque[tuple[Callable[..., None], tuple[Any, ...]]] = deque()
# Only normal code touches the process-wide count; finalizers never read it.
_HELD_LOCK = threading.Lock()
_held = 0


def release_later(close: Callable[..., None], *args: Any) -> None:
    """Finalizer callback: queue ``close(*args)`` for the next safe point. Takes no lock."""

    _PENDING.append((close, args))


def pending_releases() -> bool:
    """Whether a release is queued. Takes no lock; a later append is seen next call."""

    return bool(_PENDING)


def drain_releases() -> None:
    """Run queued releases; a no-op on a thread that holds a registry lock or is draining."""

    if _STATE.held or _STATE.draining:
        return
    _STATE.draining = True
    try:
        # A collection inside a close only appends; this loop picks it up.
        while True:
            try:
                close, args = _PENDING.popleft()
            except IndexError:
                return
            try:
                close(*args)
            except Exception:  # noqa: BLE001 - a failed release must not fail the unrelated caller
                sys.excepthook(*sys.exc_info())
    finally:
        _STATE.draining = False


def release_now(finalizer: weakref.finalize) -> None:
    """Explicit close: run the owner's own release here, at most once, then drain the queue."""

    detached = finalizer.detach()  # the finalizer can no longer queue it too
    if detached is not None:
        _owner, _release_later, (close, *args), _kwargs = detached
        close(*args)
    drain_releases()


atexit.register(drain_releases)


class RegistryLock:
    """A non-reentrant lock; the last holder in the process drains releases after it lets go."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        global _held
        self._lock.acquire()
        with _HELD_LOCK:
            _held += 1
        _STATE.held += 1

    def __exit__(self, *_exc: object) -> None:
        global _held
        _STATE.held -= 1
        with _HELD_LOCK:
            _held -= 1
            last = not _held
        self._lock.release()
        if last and _PENDING:
            drain_releases()
