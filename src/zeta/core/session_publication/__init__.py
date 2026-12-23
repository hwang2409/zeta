"""Owned reference -> stripe authority for whole-session transactions."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import os
import stat
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Self

from ...locking import open_created, shape_lock
from ...storage_format import WriterLease
from ..session_files import (
    SessionError,
    SessionInUseError,
    SessionReferenceAuthority,
    SessionReferenceGate,
    require_off_loop_lock,
)
from ..thread_call import run_must_complete_thread_call, run_owned_thread_call

SESSION_PUBLICATION_ROOT = ".session-publication"
SESSION_PUBLICATION_STRIPES = 256


def stripe_index(session_id):
    if not session_id or session_id in {".", ".."} or "/" in session_id or "\x00" in session_id:
        raise ValueError("publication requires a safe session id")
    digest = hashlib.sha256(
        b"zeta.session.publication-stripe.v1\0" + os.fsencode(session_id)
    ).digest()
    return int.from_bytes(digest[:8], "big") % SESSION_PUBLICATION_STRIPES


def _check_entry(fd, parent_fd, name, *, directory):
    opened = os.fstat(fd)
    entry = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    mode = 0o700 if directory else 0o600
    valid_shape = stat.S_ISDIR(entry.st_mode) if directory else (
        stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1 and entry.st_size == 0
    )
    if (
        not valid_shape or entry.st_uid != os.geteuid()
        or stat.S_IMODE(entry.st_mode) != mode or not os.path.samestat(opened, entry)
    ):
        raise OSError("unsafe session publication inode: " + name)


def lock_stripes(home, indices, owner, *, create=True):
    """Add the sorted, nonblocking stripe set to the caller's owned stack."""
    with ExitStack() as setup:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        home_fd = os.open(home, flags)
        setup.callback(os.close, home_fd)
        if create:
            try:
                os.mkdir(SESSION_PUBLICATION_ROOT, 0o700, dir_fd=home_fd)
            except FileExistsError:
                pass
        try:
            root_fd = os.open(SESSION_PUBLICATION_ROOT, flags, dir_fd=home_fd)
        except FileNotFoundError:
            if create:
                raise
            return
        setup.callback(os.close, root_fd)
        _check_entry(root_fd, home_fd, SESSION_PUBLICATION_ROOT, directory=True)
        # Sync even on a racing open: the creator may not have synced yet.
        if create:
            os.fsync(home_fd)
        locked = []
        for index in sorted(set(indices)):
            name = f"stripe-{index:03d}.lock"
            flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            if create:
                fd = open_created(name, flags | os.O_CREAT, 0o600, dir_fd=root_fd)
            else:
                try:
                    fd = os.open(name, flags, dir_fd=root_fd)
                except FileNotFoundError:
                    continue
            owner.callback(os.close, fd)
            _check_entry(fd, root_fd, name, directory=False)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked.append((name, fd))
            if create:
                os.fsync(fd)
        if create:
            os.fsync(root_fd)
        for name, fd in locked:
            _check_entry(fd, root_fd, name, directory=False)
        _check_entry(root_fd, home_fd, SESSION_PUBLICATION_ROOT, directory=True)


class SessionPublicationInProgressError(SessionInUseError):
    """Another whole-session transaction owns this publication stripe."""


# One permit pool across event loops (including embedded serve). Admission is
# async: the loop only attempts a nonblocking acquire, then yields for a retry.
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


def _discard_attempt(task: asyncio.Task[OwnedPublicationAttempt | None]) -> None:
    if not task.cancelled() and task.exception() is None:
        owner = task.result()
        if owner is not None:
            owner.close()


async def _handoff_attempt(
    function: Callable[[], OwnedPublicationAttempt | None], expires: float,
) -> OwnedPublicationAttempt | None:
    if not _ATTEMPTS.acquire(blocking=False):
        return None
    abandoned = threading.Event()

    def try_if_interested() -> OwnedPublicationAttempt | None:
        if abandoned.is_set():
            return None  # the executor had not started the acquisition
        return function()

    call = _one_async_attempt(try_if_interested)
    try:
        worker = asyncio.create_task(call)
    except BaseException:
        call.close()
        _ATTEMPTS.release()
        raise
    timeout = asyncio.timeout(max(0, expires - time.monotonic()))
    try:
        async with timeout:
            return await asyncio.shield(worker)
    except asyncio.CancelledError:
        abandoned.set()
        worker.add_done_callback(_discard_attempt)
        raise
    except TimeoutError:
        if not timeout.expired():
            raise
        abandoned.set()
        worker.add_done_callback(_discard_attempt)
        return None


async def acquire_owned_publication_attempt(
    home: Path, lease: WriterLease, session_id: str, *, deadline: float = 30.0, **kwargs,
) -> OwnedPublicationAttempt:
    expires = time.monotonic() + deadline
    while time.monotonic() < expires:
        owner = await _handoff_attempt(
            lambda: try_owned_publication_attempt(home, lease, session_id, **kwargs), expires,
        )
        if owner is not None:
            return owner
        await asyncio.sleep(min(_RETRY_SECONDS, max(0, expires - time.monotonic())))
    raise SessionPublicationInProgressError("session is changing; retry")


async def run_owned_publication_transaction[T](
    home: Path, lease: WriterLease, session_id: str, *,
    body: Callable[[OwnedPublicationAttempt], T],
    close_on_cancel: Callable[[T], None] | None = None, **kwargs,
) -> T:
    owner = await acquire_owned_publication_attempt(home, lease, session_id, **kwargs)

    results: list[T] = []
    started = False

    def transaction() -> T:
        nonlocal started
        started = True
        with owner:
            result = body(owner)
            results.append(result)
            return result

    # run_must_complete submits synchronously before its first suspension, then
    # reaps the worker even on repeated cancellation. If submission fails the
    # local finally still owns the close.
    try:
        return await run_must_complete_thread_call(transaction)
    except asyncio.CancelledError:
        if results and close_on_cancel is not None:
            await run_must_complete_thread_call(lambda: close_on_cancel(results[0]))
        raise
    finally:
        if not started:
            owner.close()


async def run_owned_operation_transaction[T](home, lease, session_id, *, guard, body, close_on_cancel) -> T:
    """Acquire authority before publication in the worker that owns the result."""
    expires = time.monotonic() + 30.0
    busy = object()
    while time.monotonic() < expires:
        abandoned = threading.Event()

        def transaction(abandoned=abandoned):
            if abandoned.is_set():
                return busy
            entered = False
            try:
                with guard() as state:
                    entered = True
                    owner = try_owned_publication_attempt(home, lease, session_id)
                    if owner is None:
                        return busy
                    with owner:
                        return body(owner, state)
            except BlockingIOError:
                if entered:
                    raise
                return busy

        worker = asyncio.get_running_loop().run_in_executor(None, transaction)
        try:
            result = await asyncio.shield(worker)
        except asyncio.CancelledError:
            abandoned.set()

            def settle(worker=worker):
                result = worker.result()
                if result is not busy:
                    close_on_cancel(result)

            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:  # noqa: BLE001 - transaction errors cannot mask cancellation
                    break
            if worker.exception() is None:
                await run_must_complete_thread_call(settle)
            raise
        if result is not busy:
            return result
        await asyncio.sleep(_RETRY_SECONDS)
    raise SessionPublicationInProgressError("session is changing; retry")
