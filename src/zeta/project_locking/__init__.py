"""Epoch-selected project identity and domain lock protocol."""

from __future__ import annotations

import fcntl
import os
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar, Token
from types import TracebackType
from typing import TypeVar

from ..core.session_files import require_off_loop_lock
from ..locking import domain_lock, identity_lock, open_created
from ..project_errors import (
    ProjectNotFoundError,
    ProjectRegistryBusyError,
    ProjectRegistryError,
)
from ..storage_format import StorageFeature, WriterLease, feature_enabled

_READ_RETRIES = 10
_PROJECT_REGISTRY_LOCK_TIMEOUT_SECONDS = 1.0
_IDENTITY_WRITE_LOCK_TIMEOUT_SECONDS = 10.0
_PROJECT_REGISTRY_LOCK_POLL_SECONDS = 0.05
_T = TypeVar("_T")
_ACTIVE_WRITER_LEASE: ContextVar[WriterLease | None] = ContextVar(
    "project_writer_lease", default=None
)


class _LeaseContext(AbstractContextManager[None]):
    __slots__ = ("_lease", "_token")

    def __init__(self, lease: WriterLease) -> None:
        self._lease = lease
        self._token: Token[WriterLease | None] | None = None

    def __enter__(self) -> None:
        self._token = _ACTIVE_WRITER_LEASE.set(self._lease)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        assert self._token is not None
        _ACTIVE_WRITER_LEASE.reset(self._token)


class ProjectLockingMixin:
    """Own project lock selection, validation, and rank enforcement."""

    def _open_root(self) -> tuple[int, os.stat_result]:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            root_fd = os.open(self.root, flags)
        except FileNotFoundError as exc:
            raise ProjectNotFoundError("projects registry does not exist") from exc
        except OSError as exc:
            raise ProjectRegistryError(
                "projects registry root is not a safe directory"
            ) from exc
        info = os.fstat(root_fd)
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_nlink < 1
            or stat.S_IMODE(info.st_mode) & 0o077
        ):
            os.close(root_fd)
            raise ProjectRegistryError(
                "projects registry root has unsafe permissions or type"
            )
        return root_fd, info

    @staticmethod
    def _open_lock(root_fd: int, *, create: bool) -> int | None:
        flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
        try:
            lock_fd = open_created(".lock", flags | os.O_NOFOLLOW, 0o600, dir_fd=root_fd)
        except FileNotFoundError:
            if not create:
                return None
            raise
        except OSError as exc:
            raise ProjectRegistryError("cannot open registry lock") from exc
        lock_info = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(lock_info.st_mode)
            or lock_info.st_nlink != 1
            or stat.S_IMODE(lock_info.st_mode) & 0o077
        ):
            os.close(lock_fd)
            raise ProjectRegistryError(
                "registry lock is not a private regular unshared file"
            )
        return lock_fd

    @staticmethod
    def _acquire_lock(lock_fd: int, mode: int) -> None:
        ProjectLockingMixin._acquire_lock_with_timeout(
            lock_fd, mode, timeout_seconds=_PROJECT_REGISTRY_LOCK_TIMEOUT_SECONDS
        )

    @staticmethod
    def _acquire_lock_with_timeout(
        lock_fd: int, mode: int, *, timeout_seconds: float
    ) -> None:
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                fcntl.flock(lock_fd, mode | fcntl.LOCK_NB)
                return
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise ProjectRegistryBusyError() from exc
                time.sleep(_PROJECT_REGISTRY_LOCK_POLL_SECONDS)

    @staticmethod
    def _acquire_identity_lock(lock_fd: int) -> None:
        ProjectLockingMixin._acquire_lock_with_timeout(
            lock_fd, fcntl.LOCK_EX, timeout_seconds=_IDENTITY_WRITE_LOCK_TIMEOUT_SECONDS
        )

    @staticmethod
    def _write_lock_metadata(lock_fd: int, operation: str) -> None:
        payload = f"pid={os.getpid()}\noperation={operation}\n".encode()
        os.ftruncate(lock_fd, 0)
        os.pwrite(lock_fd, payload, 0)

    @staticmethod
    def _read_lock_metadata(lock_fd: int) -> tuple[int | None, str | None]:
        try:
            values = os.pread(lock_fd, 256, 0).decode().splitlines()
            metadata = dict(line.split("=", 1) for line in values if "=" in line)
            pid = int(metadata["pid"]) if "pid" in metadata else None
            return pid, metadata.get("operation")
        except (OSError, UnicodeDecodeError, ValueError):
            return None, None

    @staticmethod
    def _open_named_lock(directory_fd: int, name: str) -> int:
        try:
            lock_fd = open_created(
                name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_fd,
            )
        except OSError as exc:
            raise ProjectRegistryError(f"cannot open project {name} lock") from exc
        info = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) & 0o077
        ):
            os.close(lock_fd)
            raise ProjectRegistryError("project lock is not a private regular unshared file")
        return lock_fd

    def _validated_project_fd(self, root_fd: int, project_id: str) -> int:
        project_fd = self._project_dir(root_fd, project_id)
        try:
            project = self._decode(
                self._read_fd(project_fd, "project.json"), project_id
            )
            if project.project_id != project_id:
                raise ProjectRegistryError("project identity changed")
            return project_fd
        except BaseException:
            os.close(project_fd)
            raise

    @staticmethod
    def _writer_lease() -> WriterLease:
        lease = _ACTIVE_WRITER_LEASE.get()
        if lease is None:
            raise RuntimeError("project operation is outside its storage lease")
        return lease

    @staticmethod
    def _lease_context(lease: WriterLease) -> AbstractContextManager[None]:
        return _LeaseContext(lease)

    @staticmethod
    def _release_lock(lock_fd: int) -> None:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    def _named_lock_fd(self, project_fd: int, domain: str) -> int:
        if domain != "inbox":
            return self._open_named_lock(project_fd, f".{domain}.lock")
        try:
            os.mkdir("inbox", mode=0o700, dir_fd=project_fd)
        except FileExistsError:
            pass
        try:
            inbox_fd = os.open(
                "inbox",
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=project_fd,
            )
        except OSError as exc:
            raise ProjectRegistryError("project inbox is unavailable") from exc
        try:
            if stat.S_IMODE(os.fstat(inbox_fd).st_mode) & 0o077:
                raise ProjectRegistryError("project inbox is not private")
            return self._open_named_lock(inbox_fd, ".lock")
        finally:
            os.close(inbox_fd)

    @contextmanager
    def _legacy_project_locks(
        self,
        domains: tuple[tuple[str, str], ...],
        *,
        exclusive: bool,
    ) -> Iterator[tuple[int, ...]]:
        with ExitStack() as stack:
            stack.enter_context(identity_lock())
            root_fd, _ = self._open_root()
            stack.callback(os.close, root_fd)
            lock_fd = self._open_lock(root_fd, create=True)
            assert lock_fd is not None
            # Close even when the wait times out; unlock only once acquired.
            stack.callback(os.close, lock_fd)
            self._acquire_lock(
                lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            )
            stack.callback(fcntl.flock, lock_fd, fcntl.LOCK_UN)
            project_fds = tuple(
                self._validated_project_fd(root_fd, project_id)
                for project_id, _domain in domains
            )
            for project_fd in project_fds:
                stack.callback(os.close, project_fd)
            yield project_fds

    @contextmanager
    def _named_project_locks(
        self,
        domains: tuple[tuple[str, str], ...],
        *,
        exclusive: bool,
    ) -> Iterator[tuple[int, ...]]:
        with ExitStack() as stack:
            root_fd, _ = self._open_root()
            stack.callback(os.close, root_fd)
            project_fds: list[int] = []
            for project_id, domain in domains:
                stack.enter_context(domain_lock(project_id, domain))
                project_fd = self._validated_project_fd(root_fd, project_id)
                project_fds.append(project_fd)
                stack.callback(os.close, project_fd)
                lock_fd = self._named_lock_fd(project_fd, domain)
                stack.callback(os.close, lock_fd)
                self._acquire_lock(
                    lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                )
                stack.callback(fcntl.flock, lock_fd, fcntl.LOCK_UN)
            yield tuple(project_fds)

    @contextmanager
    def _project_locks(
        self,
        domains: tuple[tuple[str, str], ...],
        *,
        exclusive: bool,
    ) -> Iterator[tuple[int, ...]]:
        require_off_loop_lock("project domain authority", ProjectRegistryError)
        if len(domains) > 1 and not all(
            domains[i] < domains[i + 1] for i in range(len(domains) - 1)
        ):
            raise AssertionError("project domains must be unique and sorted")
        lease = self._storage_lease
        with self._lease_context(lease):
            if exclusive:
                self._ensure_root()
            locks = (
                self._legacy_project_locks
                if not feature_enabled(lease.observed_epoch, StorageFeature.PROJECT_LOCKS)
                else self._named_project_locks
            )
            with locks(domains, exclusive=exclusive) as project_fds:
                yield project_fds

    def _identity_read(self, operation: Callable[[int], _T]) -> _T:
        """Read one identity snapshot without creating the root or its lock."""
        require_off_loop_lock("project identity authority", ProjectRegistryError)
        with self._lease_context(self._storage_lease), identity_lock():
            for attempt in range(_READ_RETRIES):
                root_fd, root_info = self._open_root()
                try:
                    lock_fd = self._open_lock(root_fd, create=False)
                    if lock_fd is not None:
                        try:
                            self._acquire_lock(lock_fd, fcntl.LOCK_SH)
                            return operation(root_fd)
                        finally:
                            self._release_lock(lock_fd)
                    try:
                        result = operation(root_fd)
                    except Exception:
                        if self._root_unchanged_without_lock(root_fd, root_info):
                            raise
                    else:
                        if self._root_unchanged_without_lock(root_fd, root_info):
                            return result
                finally:
                    os.close(root_fd)
                time.sleep(0.001)
        raise ProjectRegistryError("projects registry changed during read")

    def _root_unchanged_without_lock(
        self, root_fd: int, original: os.stat_result
    ) -> bool:
        try:
            current = os.stat(self.root, follow_symlinks=False)
            lock_fd = self._open_lock(root_fd, create=False)
        except (FileNotFoundError, ProjectNotFoundError):
            return False
        if lock_fd is not None:
            os.close(lock_fd)
            return False
        return (
            stat.S_ISDIR(current.st_mode)
            and not stat.S_ISLNK(current.st_mode)
            and current.st_dev == original.st_dev
            and current.st_ino == original.st_ino
        )

    @contextmanager
    def _identity_write(self, *, operation: str = "identity_write") -> Iterator[int]:
        require_off_loop_lock("project identity authority", ProjectRegistryError)
        with self._lease_context(self._storage_lease):
            self._ensure_root()
            with identity_lock(), self._locked_home(operation) as root_fd:
                yield root_fd

    @contextmanager
    def _project_lock(
        self, project_id: str, domain: str, *, exclusive: bool
    ) -> Iterator[int]:
        with self._project_locks(
            ((project_id, domain),), exclusive=exclusive
        ) as project_fds:
            yield project_fds[0]

    @contextmanager
    def _locked_home(self, operation: str) -> Iterator[int]:
        for attempt in range(_READ_RETRIES):
            root_fd, _ = self._open_root()
            try:
                os.fchmod(root_fd, 0o700)
                try:
                    lock_fd = self._open_lock(root_fd, create=True)
                except FileNotFoundError as exc:
                    if attempt + 1 == _READ_RETRIES:
                        raise ProjectRegistryError("cannot open registry lock") from exc
                else:
                    assert lock_fd is not None
                    try:
                        os.fchmod(lock_fd, 0o600)
                        try:
                            self._acquire_identity_lock(lock_fd)
                        except ProjectRegistryBusyError as exc:
                            holder_pid, holder_operation = self._read_lock_metadata(lock_fd)
                            raise ProjectRegistryBusyError(
                                holder_pid=holder_pid, holder_operation=holder_operation
                            ) from exc
                        self._write_lock_metadata(lock_fd, operation)
                        try:
                            yield root_fd
                        finally:
                            os.ftruncate(lock_fd, 0)
                        return
                    finally:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        os.close(lock_fd)
            finally:
                os.close(root_fd)
            time.sleep(0.001)
        raise ProjectRegistryError("cannot open registry lock")
