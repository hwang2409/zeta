"""Receiver-owned safe 0600 spool files, unsafe-entry refusal, and capacity ledger."""

from __future__ import annotations

import errno
import os
import resource
import secrets
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .receiver.paths import MAX_BYTES, database_size

SPOOL_PREFIX = "capture-"
SPOOL_KINDS = frozenset({
    "meta",
    "stage",
    "tx",
    "redacted",
    "compressed",
    "stack",
    "keys",
    "parser",

})
CAPTURE_SOCKET_NAME = "capture-v2.sock"


class UnsafeSpoolError(RuntimeError):
    """Telemetry directory or an existing spool entry violates ownership/mode/link safety."""


class CapacityRefused(RuntimeError):
    """Physical 1 GiB telemetry capacity or reservation accounting refused the write."""


def disable_core_dumps() -> None:
    """Set RLIMIT_CORE to (0, 0) before capture readiness; fail if it cannot be cleared."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
        if soft != 0 or hard != 0:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        after_soft, _ = resource.getrlimit(resource.RLIMIT_CORE)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"failed to disable core dumps: {exc}") from exc
    if after_soft != 0:
        raise RuntimeError("core dumps remain enabled after RLIMIT_CORE update")


def write_all(fd: int, data: bytes | bytearray | memoryview) -> None:
    """Write every byte in ``data`` to ``fd``, looping on short writes and EINTR."""
    view = memoryview(data)
    total = len(view)
    written = 0
    while written < total:
        try:
            n = os.write(fd, view[written:])
        except InterruptedError:
            continue
        if n <= 0:
            raise OSError(errno.EIO, "short write returned zero bytes")
        written += n


def read_exact(fd: int, size: int) -> bytes:
    """Read up to ``size`` bytes from ``fd``, looping on short reads until ``size`` or EOF."""
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        try:
            chunk = os.read(fd, remaining)
        except InterruptedError:
            continue
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read up to ``size`` bytes from ``fd`` at ``offset`` without changing file offset."""
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    pos = offset
    while remaining > 0:
        try:
            chunk = os.pread(fd, remaining, pos)
        except InterruptedError:
            continue
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
        pos += len(chunk)
    return b"".join(chunks)


def _open_flags_nofollow() -> int:
    flags = os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return flags


def open_safe_telemetry_dir(directory: Path) -> int:
    """Open and verify the receiver-owned 0700 telemetry directory without following symlinks."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise UnsafeSpoolError("platform lacks O_NOFOLLOW/O_DIRECTORY support")
    try:
        before = os.lstat(directory)
    except OSError as exc:
        raise UnsafeSpoolError(f"telemetry directory unavailable: {exc}") from exc
    if not stat.S_ISDIR(before.st_mode):
        raise UnsafeSpoolError("telemetry directory is not a real directory")
    flags = os.O_RDONLY | os.O_DIRECTORY | _open_flags_nofollow()
    try:
        dir_fd = os.open(directory, flags)
    except OSError as exc:
        raise UnsafeSpoolError(f"cannot open telemetry directory safely: {exc}") from exc
    try:
        info = os.fstat(dir_fd)
        after = os.lstat(directory)
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or (stat.S_IMODE(info.st_mode) & 0o077) != 0
            or (info.st_dev, info.st_ino) != (after.st_dev, after.st_ino)
        ):
            raise UnsafeSpoolError("telemetry directory failed ownership, mode, or identity check")
    except BaseException:
        os.close(dir_fd)
        raise
    return dir_fd


def _is_spool_name(name: str) -> bool:
    if not name.startswith(SPOOL_PREFIX) or name == CAPTURE_SOCKET_NAME:
        return False
    parts = name.split("-", 2)
    return len(parts) >= 2 and parts[1] in SPOOL_KINDS


def _verify_spool_entry(dir_fd: int, name: str) -> os.stat_result:
    try:
        info = os.lstat(name, dir_fd=dir_fd)
    except OSError as exc:
        raise UnsafeSpoolError(f"cannot stat spool entry {name}: {exc}") from exc
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
        or (stat.S_IMODE(info.st_mode) & 0o077) != 0
    ):
        raise UnsafeSpoolError(f"unsafe spool entry {name}")
    return info


@dataclass(slots=True)
class SpoolFile:
    """One receiver-owned random 0600 file tracked by ``SpoolLedger``."""

    file_id: str
    kind: str
    name: str
    owner_tag: tuple[str, str]
    attempt_id: str
    fd: int
    reserved: int = 0
    written: int = 0
    closed: bool = False
    unlinked: bool = False
    writer_pinned: bool = False


class SpoolLedger:
    """Authoritative reservation and enumeration ledger for one telemetry directory."""

    def __init__(
        self,
        directory: Path,
        *,
        db_path: Path | None = None,
        max_bytes: int = MAX_BYTES,
    ) -> None:
        self._directory = directory
        self._db_path = db_path or (directory / "telemetry.sqlite3")
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._dir_fd: int | None = None
        self._files: dict[str, SpoolFile] = {}
        self._extra_reservations: dict[str, int] = {}

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def open_and_cleanup(self) -> int:
        """Verify directory, refuse unsafe spool entries, and unlink leftovers without decrypting."""
        with self._lock:
            opened_here = self._dir_fd is None
            if opened_here:
                self._dir_fd = open_safe_telemetry_dir(self._directory)
            dir_fd = self._dir_fd
            assert dir_fd is not None
            try:
                removed = 0
                for name in os.listdir(self._directory):
                    if name == CAPTURE_SOCKET_NAME:
                        info = os.lstat(name, dir_fd=dir_fd)
                        if stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
                            raise UnsafeSpoolError(f"unsafe socket entry {name}")
                        if not stat.S_ISSOCK(info.st_mode):
                            raise UnsafeSpoolError(f"non-socket entry at {name}")
                        continue
                    if not name.startswith(SPOOL_PREFIX):
                        continue
                    _verify_spool_entry(dir_fd, name)
                    os.unlink(name, dir_fd=dir_fd)
                    removed += 1
                return removed
            except BaseException:
                if opened_here and self._dir_fd is not None:
                    fd = self._dir_fd
                    self._dir_fd = None
                    os.close(fd)
                raise

    def close(self) -> None:
        with self._lock:
            for item in list(self._files.values()):
                self._purge_locked(item)
            self._files = {key: item for key, item in self._files.items() if item.writer_pinned}
            self._extra_reservations.clear()
            if self._dir_fd is not None:
                try:
                    os.close(self._dir_fd)
                finally:
                    self._dir_fd = None

    def _ensure_dir_fd_locked(self) -> int:
        if self._dir_fd is None:
            self._dir_fd = open_safe_telemetry_dir(self._directory)
        return self._dir_fd

    def _actual_spool_bytes_locked(self) -> tuple[int, dict[str, int]]:
        dir_fd = self._ensure_dir_fd_locked()
        sizes: dict[str, int] = {}
        total = 0
        for name in os.listdir(self._directory):
            if not _is_spool_name(name):
                continue
            info = _verify_spool_entry(dir_fd, name)
            sizes[name] = info.st_size
            total += info.st_size
        return total, sizes

    def _total_accounted_locked(self) -> int:
        db_total = database_size(self._db_path).total
        actual_spool, seen_sizes = self._actual_spool_bytes_locked()
        tracked_names = {f.name for f in self._files.values() if not f.unlinked}
        # Any untracked spool file on disk indicates reservation-ledger inconsistency.
        if any(name not in tracked_names for name in seen_sizes):
            raise CapacityRefused("spool reservation ledger inconsistent")
        unconsumed = 0
        for item in self._files.values():
            if item.unlinked:
                if item.writer_pinned:
                    unconsumed += item.reserved
                continue
            actual = seen_sizes.get(item.name, item.written)
            if actual > item.reserved:
                raise CapacityRefused("spool file exceeded reservation")
            unconsumed += max(0, item.reserved - actual)
        extra = sum(self._extra_reservations.values())
        return db_total + actual_spool + unconsumed + extra

    def snapshot(self) -> dict[str, int]:
        """Return current physical accounting metrics for tests and verification."""
        with self._lock:
            db_total = database_size(self._db_path).total
            actual_spool, _ = self._actual_spool_bytes_locked() if self._dir_fd is not None else (0, {})
            reserved = sum(f.reserved for f in self._files.values() if not f.unlinked or f.writer_pinned) + sum(
                self._extra_reservations.values()
            )
            return {
                "db_bytes": db_total,
                "spool_bytes": actual_spool,
                "reserved_bytes": reserved,
                "file_count": sum(1 for f in self._files.values() if not f.unlinked),
            }

    def active_fds(self) -> list[int]:
        """Return currently open spool file descriptors (for inspection tests)."""
        with self._lock:
            return [f.fd for f in self._files.values() if not f.closed and f.fd >= 0]

    def create_file(
        self,
        kind: str,
        owner_tag: tuple[str, str],
        attempt_id: str,
        *,
        initial_reserve: int = 0,
    ) -> SpoolFile:
        """Create one random 0600 regular file under the 0700 telemetry directory."""
        if kind not in SPOOL_KINDS:
            raise ValueError(f"unsupported spool kind: {kind}")
        if initial_reserve < 0:
            raise ValueError("negative reservation")
        with self._lock:
            dir_fd = self._ensure_dir_fd_locked()
            if initial_reserve and self._total_accounted_locked() + initial_reserve > self._max_bytes:
                raise CapacityRefused("capacity_refused")
            file_id = secrets.token_hex(12)
            ext = "enc" if kind in ("stage", "tx", "keys", "parser") else "bin"
            name = f"{SPOOL_PREFIX}{kind}-{file_id}.{ext}"
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | _open_flags_nofollow()
            fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                    raise UnsafeSpoolError(f"created spool file {name} failed verification")
                if stat.S_IMODE(info.st_mode) != 0o600:
                    os.fchmod(fd, 0o600)
                    info = os.fstat(fd)
                    if stat.S_IMODE(info.st_mode) != 0o600:
                        raise UnsafeSpoolError(f"created spool file {name} mode is not 0600")
            except BaseException:
                os.close(fd)
                try:
                    os.unlink(name, dir_fd=dir_fd)
                except OSError:
                    pass
                raise
            entry = SpoolFile(
                file_id=file_id,
                kind=kind,
                name=name,
                owner_tag=owner_tag,
                attempt_id=attempt_id,
                fd=fd,
                reserved=initial_reserve,
            )
            self._files[file_id] = entry
            return entry

    def reserve(self, spool_file: SpoolFile, additional_bytes: int) -> None:
        """Reserve ``additional_bytes`` before writing to ``spool_file``."""
        if additional_bytes <= 0:
            return
        with self._lock:
            if spool_file.file_id not in self._files or spool_file.unlinked:
                raise CapacityRefused("spool file no longer active")
            if self._total_accounted_locked() + additional_bytes > self._max_bytes:
                raise CapacityRefused("capacity_refused")
            spool_file.reserved += additional_bytes

    def reserve_extra(self, token: str, amount: int) -> None:
        """Reserve non-file headroom (e.g. simultaneous finalize/compression worst-case bytes)."""
        if amount <= 0:
            return
        with self._lock:
            if self._total_accounted_locked() + amount > self._max_bytes:
                raise CapacityRefused("capacity_refused")
            self._extra_reservations[token] = self._extra_reservations.get(token, 0) + amount

    def release_extra(self, token: str) -> None:
        with self._lock:
            self._extra_reservations.pop(token, None)

    def read_only_fd(self, spool_file: SpoolFile) -> int:
        """Grant a read capability to the same validated inode, not its pathname."""
        with self._lock:
            dir_fd = self._ensure_dir_fd_locked()
            fd = os.open(spool_file.name, os.O_RDONLY | _open_flags_nofollow(), dir_fd=dir_fd)
            try:
                source, target = os.fstat(spool_file.fd), os.fstat(fd)
                if (source.st_dev, source.st_ino) != (target.st_dev, target.st_ino):
                    raise UnsafeSpoolError("capture spool inode changed")
            except BaseException:
                os.close(fd)
                raise
            return fd

    def reserve_outputs(self, redacted: SpoolFile, plain: int, compressed: SpoolFile, packed: int) -> None:
        """Reserve both simultaneously live final outputs atomically."""
        with self._lock:
            if self._total_accounted_locked() + plain + packed > self._max_bytes:
                raise CapacityRefused("capacity_refused")
            redacted.reserved += plain
            compressed.reserved += packed

    def truncate(self, spool_file: SpoolFile, length: int) -> None:
        with self._lock:
            os.ftruncate(spool_file.fd, length)
            os.lseek(spool_file.fd, length, os.SEEK_SET)
            spool_file.written = spool_file.reserved = length

    def write_reserved(self, spool_file: SpoolFile, data: bytes | bytearray | memoryview) -> None:
        """Reserve if needed, write all bytes, and advance tracked written size."""
        size = len(data)
        if size == 0:
            return
        with self._lock:
            if spool_file.file_id not in self._files or spool_file.closed or spool_file.unlinked:
                raise CapacityRefused("spool file closed")
            needed = (spool_file.written + size) - spool_file.reserved
            if needed > 0:
                if self._total_accounted_locked() + needed > self._max_bytes:
                    raise CapacityRefused("capacity_refused")
                spool_file.reserved += needed
        write_all(spool_file.fd, data)
        with self._lock:
            spool_file.written += size

    def close_fd(self, spool_file: SpoolFile) -> None:
        with self._lock:
            if not spool_file.closed and spool_file.fd >= 0:
                fd = spool_file.fd
                spool_file.fd = -1
                spool_file.closed = True
                os.close(fd)

    def pin_for_writer(self, spool_file: SpoolFile) -> tuple[int, Callable[[], None]]:
        """Keep the compressed inode accounted for until the writer drops its duplicate."""
        with self._lock:
            if (self._files.get(spool_file.file_id) is not spool_file or spool_file.closed
                    or spool_file.unlinked or spool_file.writer_pinned or spool_file.kind != "compressed"):
                raise CapacityRefused("spool file unavailable for commit")
            fd = os.dup(spool_file.fd)
            spool_file.writer_pinned = True

        def release() -> None:
            with self._lock:
                os.close(fd)
                spool_file.writer_pinned = False
                if spool_file.unlinked:
                    self._files.pop(spool_file.file_id, None)

        return fd, release

    def purge_file(self, spool_file: SpoolFile) -> None:
        with self._lock:
            self._purge_locked(spool_file)
            if not spool_file.writer_pinned:
                self._files.pop(spool_file.file_id, None)

    def _purge_locked(self, spool_file: SpoolFile) -> None:
        if not spool_file.closed and spool_file.fd >= 0:
            fd = spool_file.fd
            spool_file.fd = -1
            spool_file.closed = True
            try:
                os.close(fd)
            except OSError:
                pass
        if not spool_file.unlinked and self._dir_fd is not None:
            spool_file.unlinked = True
            try:
                os.unlink(spool_file.name, dir_fd=self._dir_fd)
            except FileNotFoundError:
                pass
        if not spool_file.writer_pinned:
            spool_file.reserved = 0
            spool_file.written = 0

    def purge_attempt(self, owner_tag: tuple[str, str], attempt_id: str) -> int:
        """Close and unlink every spool file belonging to ``(owner_tag, attempt_id)``."""
        with self._lock:
            targets = [
                f for f in self._files.values()
                if f.owner_tag == owner_tag and f.attempt_id == attempt_id and not f.unlinked
            ]
            for item in targets:
                self._purge_locked(item)
                if not item.writer_pinned:
                    self._files.pop(item.file_id, None)
            return len(targets)
