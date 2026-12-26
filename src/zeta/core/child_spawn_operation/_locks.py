"""Lock ordering and assertions for the child-spawn transaction."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from enum import StrEnum
from typing import Final

from ...locking import _Rank, shape_lock
from ...locking import _stack as _locking_stack
from ..session_files import require_off_loop_lock
from ._errors import ChildSpawnOperationError


class ChildSpawnLockKind(StrEnum):
    OPERATION = "operation"
    EXECUTION_MUTATION = "execution_mutation"
    PARENT_APPEND = "parent_append"
    AGGREGATE = "aggregate"
    WORKTREE_NAME = "worktree_name"
    METADATA = "metadata"
    PUBLICATION = "publication"
    CHILD_STORE = "child_store"


class ChildSpawnLockOrderError(RuntimeError):
    """Raised when child-spawn locks are acquired out of the required order."""


_LOCK_STATE = threading.local()
_OBSERVERS_LOCK = threading.Lock()
_LOCK_OBSERVERS: list[Callable[[str, ChildSpawnLockKind], None]] = []

_OFF_LOOP_LOCK_KINDS: Final[frozenset[ChildSpawnLockKind]] = frozenset(
    {
        ChildSpawnLockKind.OPERATION,
        ChildSpawnLockKind.PARENT_APPEND,
        ChildSpawnLockKind.AGGREGATE,
        ChildSpawnLockKind.WORKTREE_NAME,
        ChildSpawnLockKind.METADATA,
        ChildSpawnLockKind.PUBLICATION,
    }
)


def _thread_lock_stack() -> list[ChildSpawnLockKind]:
    stack = getattr(_LOCK_STATE, "stack", None)
    if stack is None:
        stack = []
        _LOCK_STATE.stack = stack
    return stack


def _notify_lock_observers(event: str, kind: ChildSpawnLockKind) -> None:
    with _OBSERVERS_LOCK:
        observers = tuple(_LOCK_OBSERVERS)
    for observer in observers:
        observer(event, kind)


@contextmanager
def observe_child_spawn_locks(
    observer: Callable[[str, ChildSpawnLockKind], None],
) -> Iterator[None]:
    """Subscribe to child-spawn lock enter/exit events for lock-order verification."""
    with _OBSERVERS_LOCK:
        _LOCK_OBSERVERS.append(observer)
    try:
        yield
    finally:
        with _OBSERVERS_LOCK:
            _LOCK_OBSERVERS.remove(observer)


def _assert_lock_order(
    kind: ChildSpawnLockKind, *, allow_under_parent_append: bool = False
) -> None:
    if kind in _OFF_LOOP_LOCK_KINDS:
        require_off_loop_lock(f"child spawn {kind.value}", ChildSpawnOperationError)
    stack = _thread_lock_stack()
    fs_stack = _locking_stack()
    fs_ranks = {rank for rank, _ in fs_stack}

    if kind is ChildSpawnLockKind.OPERATION:
        if stack or fs_ranks:
            raise ChildSpawnLockOrderError(
                "operation lock cannot be acquired while holding other locks"
            )
        return

    if kind is ChildSpawnLockKind.WORKTREE_NAME:
        if stack or fs_ranks:
            raise ChildSpawnLockOrderError(
                "worktree-name lock must be acquired alone among nested locks"
            )
        return

    if kind is ChildSpawnLockKind.EXECUTION_MUTATION:
        if stack or (fs_ranks - {_Rank.FORMAT}):
            raise ChildSpawnLockOrderError(
                "execution mutation lock cannot be acquired under nested locks"
            )
        return

    if kind is ChildSpawnLockKind.PARENT_APPEND:
        invalid = [item for item in stack if item is not ChildSpawnLockKind.EXECUTION_MUTATION]
        if invalid or (_Rank.SHAPE in fs_ranks) or (_Rank.DOMAIN in fs_ranks):
            raise ChildSpawnLockOrderError(
                "parent append lock cannot be acquired under aggregate, worktree-name, or publication locks"
            )
        return

    if kind is ChildSpawnLockKind.AGGREGATE:
        if not allow_under_parent_append:
            if stack or fs_ranks:
                raise ChildSpawnLockOrderError(
                    "standalone aggregate lock cannot be acquired while holding nested locks"
                )
            return
        allowed_ancestors = {
            ChildSpawnLockKind.EXECUTION_MUTATION,
            ChildSpawnLockKind.PARENT_APPEND,
        }
        if any(item not in allowed_ancestors for item in stack):
            raise ChildSpawnLockOrderError(
                "nested aggregate lock is allowed only under parent append during reservation"
            )
        if _Rank.DOMAIN in fs_ranks:
            raise ChildSpawnLockOrderError(
                "aggregate lock cannot be acquired under session publication"
            )
        return

    if kind is ChildSpawnLockKind.CHILD_STORE:
        if stack or fs_ranks:
            raise ChildSpawnLockOrderError(
                "child store lock may be acquired only after parent append and nested locks return"
            )
        return

    if kind in {ChildSpawnLockKind.METADATA, ChildSpawnLockKind.PUBLICATION} and stack:
        raise ChildSpawnLockOrderError(
            f"{kind.value} lock cannot nest with child-spawn locks"
        )


@contextmanager
def track_child_spawn_lock(
    kind: ChildSpawnLockKind,
    *,
    allow_under_parent_append: bool = False,
    enter_shape_rank: bool = False,
) -> Iterator[None]:
    """Assert the fixed child-spawn lock hierarchy before acquiring a physical lock."""
    _assert_lock_order(kind, allow_under_parent_append=allow_under_parent_append)
    stack = _thread_lock_stack()
    with shape_lock() if enter_shape_rank else nullcontext():
        stack.append(kind)
        _notify_lock_observers("enter", kind)
        try:
            yield
        finally:
            _notify_lock_observers("exit", kind)
            if not stack or stack[-1] is not kind:
                raise ChildSpawnLockOrderError(
                    f"child spawn lock {kind.value} released out of order"
                )
            stack.pop()


def assert_off_loop_child_spawn(operation: str) -> None:
    """Reject synchronous child-spawn filesystem/git work on an asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise ChildSpawnOperationError(
        f"{operation} must run off the asyncio event-loop thread"
    )
