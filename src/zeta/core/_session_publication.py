"""Owned reference -> stripe authority for whole-session transactions."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Self

from ..locking import shape_lock
from ..storage_format import WriterLease
from ._publication_stripes import lock_stripes, stripe_index
from .session_files import (
    SessionError,
    SessionInUseError,
    SessionReferenceAuthority,
    SessionReferenceGate,
    require_off_loop_lock,
)
from .thread_call import run_must_complete_thread_call, run_owned_thread_call


class SessionPublicationInProgressError(SessionInUseError):
    """Another whole-session transaction owns this publication stripe."""


_ATTEMPTS = threading.BoundedSemaphore(16)
_RETRY_SECONDS = 0.01


class OwnedPublicationAttempt:
    """One transferable owner, released stripe-first on every exit."""

    def __init__(self, stack: ExitStack, reference: SessionReferenceAuthority,
                 stripe_ids: frozenset[str]) -> None:
        self._stack = stack
        self._lock = threading.Lock()
        self._reference = reference
        self._stripe_ids = stripe_ids

    def reference(self, home: Path, session_id: str) -> SessionReferenceAuthority:
        if (
            self._reference.gate.home != home
            or session_id not in self._stripe_ids
        ):
            raise SessionError("session is outside the owned publication attempt")
        return self._reference

    def close(self) -> None:
        with self._lock:
            self._stack.close()
            self._stripe_ids = frozenset()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def try_owned_publication_attempt(
    home: Path, lease: WriterLease, session_id: str, *,
    referenced_ids: tuple[str, ...] = (), stripe_ids: tuple[str, ...] = (),
    reserved_session: bool = False,
) -> OwnedPublicationAttempt | None:
    """Try once; None means every lease has already closed on stripe contention.

    Retention alone may omit admission for the ID it has durably reserved;
    it must prove that reservation before mutating the reserved generation.
    """
    require_off_loop_lock("session publication")
    ids = frozenset((session_id, *stripe_ids))
    try:
        indices = tuple(map(stripe_index, ids))
    except ValueError as exc:
        raise SessionError(str(exc)) from exc
    admission_ids = (*sorted(ids - ({session_id} if reserved_session else set())), *referenced_ids)
    with ExitStack() as stack:
        authority = stack.enter_context(
            SessionReferenceGate(home, lease)._admit(admission_ids, transferable=True)
        )
        try:
            with shape_lock():
                lock_stripes(home, indices, stack)
        except BlockingIOError:
            return None
        except OSError as exc:
            raise SessionError("session publication authority is unsafe or unavailable") from exc
        return OwnedPublicationAttempt(stack.pop_all(), authority, ids)


def owned_publication_attempt(
    home: Path, lease: WriterLease, session_id: str, **kwargs,
) -> OwnedPublicationAttempt:
    attempt = try_owned_publication_attempt(home, lease, session_id, **kwargs)
    if attempt is None:
        raise SessionPublicationInProgressError("session is changing; retry")
    return attempt


async def _one_async_attempt(function: Callable[[], OwnedPublicationAttempt | None]):
    try:
        return await run_owned_thread_call(
            function, lambda owner: owner.close() if owner is not None else None,
            close_is_thread_safe=True,
        )
    finally:
        _ATTEMPTS.release()


async def acquire_owned_publication_attempt(
    home: Path, lease: WriterLease, session_id: str, *, deadline: float = 30.0, **kwargs,
) -> OwnedPublicationAttempt:
    expires = time.monotonic() + deadline
    while time.monotonic() < expires:
        if _ATTEMPTS.acquire(blocking=False):
            call = _one_async_attempt(
                lambda: try_owned_publication_attempt(home, lease, session_id, **kwargs)
            )
            try:
                worker = asyncio.create_task(call)
            except BaseException:
                call.close()
                _ATTEMPTS.release()
                raise
            try:
                async with asyncio.timeout(max(0, expires - time.monotonic())):
                    owner = await asyncio.shield(worker)
            except (TimeoutError, asyncio.CancelledError) as exc:
                def discard(task):
                    if not task.cancelled() and task.exception() is None:
                        result = task.result()
                        if result is not None:
                            result.close()

                worker.add_done_callback(discard)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                break
            if owner is not None:
                return owner
        await asyncio.sleep(min(_RETRY_SECONDS, max(0, expires - time.monotonic())))
    raise SessionPublicationInProgressError("session is changing; retry")


async def run_owned_publication_transaction[T](
    home: Path, lease: WriterLease, session_id: str, *,
    body: Callable[[OwnedPublicationAttempt], T], **kwargs,
) -> T:
    owner = await acquire_owned_publication_attempt(home, lease, session_id, **kwargs)

    def transaction() -> T:
        with owner:
            return body(owner)

    # run_must_complete submits synchronously before its first suspension, then
    # reaps the worker even on repeated cancellation. If submission fails the
    # local finally still owns the close.
    try:
        return await run_must_complete_thread_call(transaction)
    finally:
        owner.close()
