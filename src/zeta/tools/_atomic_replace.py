"""Verified atomic publication for user-managed files."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import secrets
import stat
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import Any

from ..core.abort import AbortSignal


class ConcurrentFileChangeError(ValueError):
    """The opened file no longer matches the file at its path."""


class FilePublishedWithoutDurabilityError(RuntimeError):
    """Publication completed before cancellation, but its fsync did not."""


class FilePublicationOutcomeUnknownError(RuntimeError):
    """Cancellation overlapped the publication syscall."""


class PublicationState(Enum):
    CANCELED = auto()
    PUBLISHING = auto()
    PUBLISHED = auto()


class PublicationGuard:
    """Let cancellation and one publication syscall choose one winner."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._canceled = False
        self._published = False

    def publish(self, function: Callable[[], None]) -> None:
        with self._lock:
            if self._canceled:
                raise asyncio.CancelledError
            function()
            self._published = True

    def cancel(self) -> PublicationState:
        """Inspect or cancel publication without waiting for its syscall."""

        if not self._lock.acquire(blocking=False):
            return PublicationState.PUBLISHING
        try:
            if self._published:
                return PublicationState.PUBLISHED
            self._canceled = True
            return PublicationState.CANCELED
        finally:
            self._lock.release()


def _retrieve_worker_result(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


async def run_file_worker[Result](
    function: Callable[..., Result],
    /,
    *args: Any,
    signal: AbortSignal,
    **kwargs: Any,
) -> Result:
    """Keep ownership of file work until its disk outcome is known."""

    publication = PublicationGuard()
    task = asyncio.create_task(
        asyncio.to_thread(function, *args, publication=publication, **kwargs)
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        publication_state = publication.cancel()
        if task.done():
            return task.result()
        task.add_done_callback(_retrieve_worker_result)
        if publication_state is PublicationState.PUBLISHING and signal.is_set():
            raise FilePublicationOutcomeUnknownError(
                "publication was in progress; file write outcome is unknown"
            ) from None
        if publication_state is PublicationState.PUBLISHED and signal.is_set():
            raise FilePublishedWithoutDurabilityError(
                "file was written; durability was not confirmed before cancellation"
            ) from None
        raise


def _temporary_name(name: str) -> str:
    return f".{name}.{secrets.token_hex(16)}.tmp"


def _write_temporary(
    parent_fd: int,
    temporary_name: str,
    content: bytes,
    mode: int,
) -> int:
    temporary_fd = os.open(
        temporary_name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        mode,
        dir_fd=parent_fd,
    )
    try:
        with os.fdopen(temporary_fd, "wb", closefd=False) as handle:
            handle.write(content)
            handle.flush()
        os.fsync(temporary_fd)
    except BaseException:
        os.close(temporary_fd)
        raise
    return temporary_fd


def atomic_create(
    parent_fd: int,
    name: str,
    path: str,
    content: bytes,
    abort_signal: AbortSignal,
    publication: PublicationGuard,
) -> None:
    """Publish a complete new file without replacing an existing target."""

    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path)

    temporary_name = _temporary_name(name)
    temporary_fd = -1
    try:
        try:
            temporary_fd = _write_temporary(
                parent_fd,
                temporary_name,
                content,
                0o666,
            )
        except OSError as exc:
            raise ValueError(f"could not write file: {path}: {exc}") from exc
        if abort_signal.is_set():
            raise asyncio.CancelledError
        publication.publish(
            lambda: os.link(
                temporary_name,
                name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
        )
        os.unlink(temporary_name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        if temporary_fd >= 0:
            os.close(temporary_fd)
        try:
            os.unlink(temporary_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass


def _open_current(parent_fd: int, name: str) -> int:
    try:
        return os.open(
            name,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise ConcurrentFileChangeError(
            "target changed while operation was in progress"
        ) from exc


def _verify_current(
    file_descriptor: int,
    expected_identity: tuple[int, int],
    expected_digest: bytes | None,
) -> None:
    current_stat = os.fstat(file_descriptor)
    if not stat.S_ISREG(current_stat.st_mode):
        raise ValueError("target is no longer a regular file")
    if current_stat.st_nlink > 1:
        raise ValueError("target has multiple hard links; refusing atomic replace")
    if (current_stat.st_dev, current_stat.st_ino) != expected_identity:
        raise ConcurrentFileChangeError(
            "target changed while operation was in progress"
        )
    if expected_digest is not None:
        duplicate = os.dup(file_descriptor)
        try:
            with os.fdopen(duplicate, "rb", closefd=False) as handle:
                digest = hashlib.file_digest(handle, "sha256").digest()
        finally:
            os.close(duplicate)
        if digest != expected_digest:
            raise ConcurrentFileChangeError(
                "target changed while operation was in progress"
            )


def atomic_replace(
    file_descriptor: int,
    path: str,
    content: bytes,
    abort_signal: AbortSignal,
    publication: PublicationGuard,
    *,
    expected_digest: bytes | None = None,
    expected_state: os.stat_result | None = None,
) -> None:
    """Replace an opened regular file after rechecking its path identity."""

    target_stat = os.fstat(file_descriptor)
    if expected_state is not None and file_version(target_stat) != file_version(expected_state):
        raise ConcurrentFileChangeError("target changed while operation was in progress")
    if not stat.S_ISREG(target_stat.st_mode):
        raise ValueError(f"not a file: {path}")
    if target_stat.st_nlink > 1:
        raise ValueError("target has multiple hard links; refusing atomic replace")

    target = Path(path)
    try:
        parent_fd = os.open(
            target.parent,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
    except OSError as exc:
        raise ValueError(
            f"could not open parent directory: {target.parent}: {exc}"
        ) from exc

    temporary_name = _temporary_name(target.name)
    temporary_fd = -1
    published = False
    try:
        try:
            temporary_fd = _write_temporary(
                parent_fd,
                temporary_name,
                content,
                stat.S_IMODE(target_stat.st_mode),
            )
            os.fchmod(temporary_fd, stat.S_IMODE(target_stat.st_mode))
        except OSError as exc:
            raise ValueError(f"could not write file: {path}: {exc}") from exc

        current_fd = _open_current(parent_fd, target.name)
        try:
            expected_identity = target_stat.st_dev, target_stat.st_ino
            _verify_current(current_fd, expected_identity, expected_digest)
        finally:
            os.close(current_fd)

        final_fd = _open_current(parent_fd, target.name)
        try:
            _verify_current(final_fd, expected_identity, None)
            if file_version(os.fstat(final_fd)) != file_version(target_stat):
                raise ConcurrentFileChangeError("target changed while operation was in progress")
        finally:
            os.close(final_fd)
        if abort_signal.is_set():
            raise asyncio.CancelledError
        publication.publish(
            lambda: os.replace(
                temporary_name,
                target.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
        )
        published = True
        os.fsync(parent_fd)
    finally:
        if temporary_fd >= 0:
            os.close(temporary_fd)
        if not published:
            try:
                os.unlink(temporary_name, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
        os.close(parent_fd)


class BatchRollbackError(RuntimeError):
    def __init__(self, failure: BaseException, unrestored: list[str], backups: list[str]) -> None:
        self.unrestored = unrestored
        self.backups = backups
        super().__init__(f"edit had a partial outcome; rollback incomplete ({failure}); check: {', '.join(unrestored)}")


def file_version(state: os.stat_result) -> tuple[int, ...]:
    """Compare observable file state except access time (our reads can change it)."""
    return (
        state.st_dev, state.st_ino, state.st_mode, state.st_nlink,
        state.st_uid, state.st_gid, state.st_size, state.st_mtime_ns,
        getattr(state, "st_flags", 0), state.st_ctime_ns,
    )


def release_file_resource(action: Callable[[], None], warnings: list[str], label: str) -> None:
    try:
        action()
    except OSError as exc:
        warnings.append(f"{label}: {exc}")


@contextmanager
def stage_replacement(
    path: str, state: os.stat_result, original: bytes, updated: bytes, warnings: list[str],
):
    """Stage both versions on the target filesystem without replacing the target."""
    target = Path(path)
    if state.st_nlink != 1 or not stat.S_ISREG(state.st_mode):
        raise ValueError(f"not a singly linked regular file: {path}")
    parent = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    names = []
    entry = None
    try:
        versions = []
        for content in (original, updated):
            name = _temporary_name("zeta-edit")
            names.append(name)
            fd = _write_temporary(parent, name, content, 0o600)
            try:
                os.fchmod(fd, stat.S_IMODE(state.st_mode))
                os.fsync(fd)
                versions.append(file_version(os.fstat(fd)))
            finally:
                release_file_resource(partial(os.close, fd), warnings, path)
        entry = _StagedReplacement(
            path, parent, target.name, names[0], names[1],
            file_version(state), versions[1],
            hashlib.sha256(original).digest(), hashlib.sha256(updated).digest(),
        )
        yield entry
    finally:
        def unlink(name: str) -> None:
            try:
                os.unlink(name, dir_fd=parent)
            except FileNotFoundError:
                pass

        for name in names:
            if entry is None or not (entry.keep_backup and name == entry.backup):
                release_file_resource(partial(unlink, name), warnings, str(target.parent / name))
        release_file_resource(lambda: os.close(parent), warnings, str(target.parent))


@dataclass(slots=True)
class _StagedReplacement:
    path: str
    parent: int
    name: str
    backup: str
    replacement: str
    original_version: tuple[int, ...]
    replacement_version: tuple[int, ...]
    original_digest: bytes
    replacement_digest: bytes
    published_version: tuple[int, ...] | None = None
    keep_backup: bool = False

    def verify(self, *, rollback: bool = False) -> None:
        expected = self.published_version if rollback else self.original_version
        if expected is None:
            raise ConcurrentFileChangeError(f"publication state is unknown: {self.path}")
        digest = self.replacement_digest if rollback else self.original_digest
        fd = _open_current(self.parent, self.name)
        try:
            if file_version(os.fstat(fd)) != expected:
                raise ConcurrentFileChangeError(f"target changed: {self.path}")
            _verify_current(fd, expected[:2], digest)
            # Recheck the name (not only the still-open inode) after hashing.
            state = os.stat(self.name, dir_fd=self.parent, follow_symlinks=False)
            if file_version(state) != expected:
                raise ConcurrentFileChangeError(f"target changed: {self.path}")
        finally:
            os.close(fd)

    def replace(self, name: str) -> None:
        os.replace(name, self.name, src_dir_fd=self.parent, dst_dir_fd=self.parent)

    def record_publication(self) -> None:
        state = os.stat(self.name, dir_fd=self.parent, follow_symlinks=False)
        version = file_version(state)
        # Renaming changes ctime. All other fields must still match the stage.
        if version[:-1] != self.replacement_version[:-1]:
            raise ConcurrentFileChangeError(f"published target changed: {self.path}")
        self.published_version = version


def publish_replacements(staged: list[_StagedReplacement], check_cancel: Callable[[], None]) -> None:
    """Publish in order; on failure restore unchanged publications in reverse."""
    published = []
    try:
        for entry in staged:
            check_cancel()
            entry.verify()
        for entry in staged:
            check_cancel()
            entry.verify()
            entry.replace(entry.replacement)
            published.append(entry)
            entry.record_publication()
            os.fsync(entry.parent)
        check_cancel()
    except BaseException as exc:
        failed = []
        backups = []
        for entry in reversed(published):
            restored = False
            try:
                entry.verify(rollback=True)
                entry.replace(entry.backup)
                restored = True
                os.fsync(entry.parent)
            except (OSError, ValueError):
                failed.append(entry.path)
                if not restored:
                    entry.keep_backup = True
                    backups.append(str(Path(entry.path).with_name(entry.backup)))
        if failed:
            raise BatchRollbackError(exc, failed, backups) from exc
        raise
