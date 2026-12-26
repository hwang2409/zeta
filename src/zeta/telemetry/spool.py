"""Receiver-owned safe 0600 spool files, unsafe-entry refusal, and descriptor inventory."""

from __future__ import annotations

import errno
import os
import resource
import secrets
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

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
    "raw",
})
# The capture frame contract version. Producer and receiver must be equal: the
# socket name carries it, so a producer never reaches a receiver of another
# protocol, and the receiver's /health advertises it. Change any frame shape,
# limit, or closed value set and this number moves (the contract pin test fails).
CAPTURE_PROTOCOL = 1


def capture_socket_name(protocol: int) -> str:
    """No ``capture-`` prefix: every build's spool scan skips another protocol's socket."""
    return f"capture.p{protocol}.sock"


CAPTURE_SOCKET_NAME = capture_socket_name(CAPTURE_PROTOCOL)
# The socket of receivers that advertise no protocol (protocol 0); a crashed one leaves it behind.
LEGACY_CAPTURE_SOCKET_NAME = "capture-v2.sock"


class UnsafeSpoolError(RuntimeError):
    """Telemetry directory or an existing spool entry violates ownership/mode/link safety."""


class CapacityRefused(RuntimeError):
    """Sampled telemetry soft-cap controller refused raw or content capture."""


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
    if not name.startswith(SPOOL_PREFIX):
        return False
    parts = name.split("-", 2)
    return len(parts) >= 2 and parts[1] in SPOOL_KINDS


def _verify_spool_entry(dir_fd: int, name: str) -> os.stat_result:
    try:
        info = os.lstat(name, dir_fd=dir_fd)
    except OSError as exc:
        raise UnsafeSpoolError(f"cannot stat spool entry {name}: {exc}") from exc
    return _checked_spool_entry(name, info)


def stat_named_spools(dir_fd: int) -> dict[tuple[int, int], int]:
    """Return inode-deduplicated ``(st_dev, st_ino) -> max st_size`` for the named spools in ``dir_fd``.

    A name the ledger does not own, or a name measured without the ledger lock, can vanish
    between the listing and its stat: it retains no bytes. Listing and stat both read the
    verified directory fd, so a swapped directory path cannot hide names.
    """
    inodes: dict[tuple[int, int], int] = {}
    for name in os.listdir(dir_fd):
        if not _is_spool_name(name):
            continue
        try:
            info = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise UnsafeSpoolError(f"cannot stat spool entry {name}: {exc}") from exc
        info = _checked_spool_entry(name, info)
        key = (info.st_dev, info.st_ino)
        inodes[key] = max(inodes.get(key, 0), info.st_size)
    return inodes


def _checked_spool_entry(name: str, info: os.stat_result) -> os.stat_result:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
        or (stat.S_IMODE(info.st_mode) & 0o077) != 0
    ):
        raise UnsafeSpoolError(f"unsafe spool entry {name}")
    return info


def _verify_spool_fd(fd: int) -> os.stat_result:
    try:
        info = os.fstat(fd)
    except OSError as exc:
        raise UnsafeSpoolError(f"cannot fstat spool descriptor {fd}: {exc}") from exc
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or (stat.S_IMODE(info.st_mode) & 0o077) != 0
    ):
        raise UnsafeSpoolError(f"unsafe spool descriptor {fd}")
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
    written: int = 0
    closed: bool = False
    unlinked: bool = False
    writer_pinned: bool = False
    writer_fd: int = -1
    dup_fds: set[int] = field(default_factory=set)
    inode: tuple[int, int] = (0, 0)


class SpoolLedger:
    """Receiver-owned safe spool inventory and descriptor lifetime owner for one telemetry directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()
        self._dir_fd: int | None = None
        self._files: dict[str, SpoolFile] = {}

    @property
    def directory(self) -> Path:
        return self._directory

    def open_and_cleanup(self) -> dict[str, int]:
        """Verify directory, refuse unsafe spool entries, and unlink leftovers without decrypting.

        Returns the number of removed files by spool kind.
        """
        with self._lock:
            opened_here = self._dir_fd is None
            if opened_here:
                self._dir_fd = open_safe_telemetry_dir(self._directory)
            dir_fd = self._dir_fd
            assert dir_fd is not None
            try:
                removed: dict[str, int] = {}
                for name in os.listdir(self._directory):
                    if name == LEGACY_CAPTURE_SOCKET_NAME:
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
                    kind = name[len(SPOOL_PREFIX):].split("-", 1)[0]
                    removed[kind] = removed.get(kind, 0) + 1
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
            self._files = {
                key: item for key, item in self._files.items()
                if item.writer_pinned or item.dup_fds
            }
            if self._dir_fd is not None:
                try:
                    os.close(self._dir_fd)
                finally:
                    self._dir_fd = None

    def _ensure_dir_fd_locked(self) -> int:
        if self._dir_fd is None:
            self._dir_fd = open_safe_telemetry_dir(self._directory)
        return self._dir_fd

    def _tracked_fds_locked(self, item: SpoolFile) -> list[int]:
        fds: list[int] = []
        if not item.closed and item.fd >= 0:
            fds.append(item.fd)
        if item.writer_pinned and item.writer_fd >= 0:
            fds.append(item.writer_fd)
        if item.dup_fds:
            fds.extend(item.dup_fds)
        return fds

    def stat_inventory(self) -> dict[tuple[int, int], int]:
        """Return inode-deduplicated ``(st_dev, st_ino) -> max st_size`` across named and tracked spools.

        Lock order: callers must hold ``CapacityMonitor``'s mutex before calling this method,
        and no method on ``SpoolLedger`` ever invokes sampling while holding ``self._lock``.
        """
        with self._lock:
            inodes = stat_named_spools(self._ensure_dir_fd_locked())
            for item in self._files.values():
                for fd in self._tracked_fds_locked(item):
                    info = _verify_spool_fd(fd)
                    key = (info.st_dev, info.st_ino)
                    inodes[key] = max(inodes.get(key, 0), info.st_size)
            return inodes

    def snapshot(self) -> dict[str, int]:
        """Return current spool inventory metrics for tests and verification."""
        with self._lock:
            inodes = stat_named_spools(self._dir_fd) if self._dir_fd is not None else {}
            tracked_fds = 0
            for item in self._files.values():
                for fd in self._tracked_fds_locked(item):
                    tracked_fds += 1
                    info = _verify_spool_fd(fd)
                    key = (info.st_dev, info.st_ino)
                    inodes[key] = max(inodes.get(key, 0), info.st_size)
            return {
                "spool_bytes": sum(inodes.values()),
                "file_count": sum(1 for f in self._files.values() if not f.unlinked),
                "tracked_fd_count": tracked_fds,
            }

    def active_fds(self) -> list[int]:
        """Return currently open tracked spool descriptors (for inspection tests)."""
        with self._lock:
            fds: list[int] = []
            for item in self._files.values():
                fds.extend(self._tracked_fds_locked(item))
            return fds

    def create_file(
        self,
        kind: str,
        owner_tag: tuple[str, str],
        attempt_id: str,
    ) -> SpoolFile:
        """Create one random 0600 regular file under the 0700 telemetry directory."""
        if kind not in SPOOL_KINDS:
            raise ValueError(f"unsupported spool kind: {kind}")
        with self._lock:
            dir_fd = self._ensure_dir_fd_locked()
            file_id = secrets.token_hex(12)
            ext = "enc" if kind in ("stage", "tx", "keys", "parser", "raw") else "bin"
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
                inode=(info.st_dev, info.st_ino),
            )
            self._files[file_id] = entry
            return entry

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

    def reopen(self, spool_file: SpoolFile) -> int:
        """Open a closed tracked file read-only by name; the inode must be the one created."""
        with self._lock:
            if self._files.get(spool_file.file_id) is not spool_file or spool_file.unlinked:
                raise FileNotFoundError(spool_file.name)
            dir_fd = self._ensure_dir_fd_locked()
            fd = os.open(spool_file.name, os.O_RDONLY | _open_flags_nofollow(), dir_fd=dir_fd)
            try:
                info = _verify_spool_fd(fd)
                if (info.st_dev, info.st_ino) != spool_file.inode:
                    raise UnsafeSpoolError("capture spool inode changed")
            except BaseException:
                os.close(fd)
                raise
            return fd

    def duplicate_fd(self, spool_file: SpoolFile) -> tuple[int, Callable[[], None]]:
        """Create a tracked duplicate descriptor counted even if the pathname is unlinked."""
        with self._lock:
            if self._files.get(spool_file.file_id) is not spool_file or spool_file.closed or spool_file.fd < 0:
                raise CapacityRefused("spool file unavailable for duplicate")
            fd = os.dup(spool_file.fd)
            spool_file.dup_fds.add(fd)
        released = False

        def release() -> None:
            nonlocal released
            with self._lock:
                if released:
                    return
                released = True
                spool_file.dup_fds.discard(fd)
                try:
                    os.close(fd)
                finally:
                    if spool_file.unlinked and not spool_file.writer_pinned and not spool_file.dup_fds:
                        self._files.pop(spool_file.file_id, None)

        return fd, release

    def truncate(self, spool_file: SpoolFile, length: int) -> None:
        with self._lock:
            os.ftruncate(spool_file.fd, length)
            os.lseek(spool_file.fd, length, os.SEEK_SET)
            spool_file.written = length

    def write(self, spool_file: SpoolFile, data: bytes | bytearray | memoryview) -> None:
        """Write all bytes to an active spool file and advance tracked written size."""
        size = len(data)
        if size == 0:
            return
        with self._lock:
            if spool_file.file_id not in self._files or spool_file.closed or spool_file.unlinked:
                raise CapacityRefused("spool file closed")
            # Purge must not close or recycle the fd during this bounded broker write.
            write_all(spool_file.fd, data)
            spool_file.written += size

    def close_fd(self, spool_file: SpoolFile) -> None:
        with self._lock:
            if not spool_file.closed and spool_file.fd >= 0:
                fd = spool_file.fd
                spool_file.fd = -1
                spool_file.closed = True
                os.close(fd)

    def pin_for_writer(self, spool_file: SpoolFile) -> tuple[int, Callable[[], None]]:
        """Keep the compressed inode tracked until the writer drops its duplicate."""
        with self._lock:
            if (self._files.get(spool_file.file_id) is not spool_file or spool_file.closed
                    or spool_file.unlinked or spool_file.writer_pinned or spool_file.kind != "compressed"):
                raise CapacityRefused("spool file unavailable for commit")
            fd = os.dup(spool_file.fd)
            spool_file.writer_pinned = True
            spool_file.writer_fd = fd
        released = False

        def release() -> None:
            nonlocal released
            with self._lock:
                if released:
                    return
                released = True
                pinned_fd = spool_file.writer_fd
                spool_file.writer_fd = -1
                spool_file.writer_pinned = False
                try:
                    if pinned_fd >= 0:
                        os.close(pinned_fd)
                finally:
                    if spool_file.unlinked and not spool_file.dup_fds:
                        self._files.pop(spool_file.file_id, None)

        return fd, release

    def validate_pinned_descriptor(self, spool_file: SpoolFile, writer_fd: int) -> bool:
        """Verify that ``writer_fd`` is still the valid writer-pinned descriptor for ``spool_file``."""
        with self._lock:
            if (
                self._files.get(spool_file.file_id) is not spool_file
                or not spool_file.writer_pinned
                or spool_file.writer_fd != writer_fd
                or writer_fd < 0
                or spool_file.kind != "compressed"
            ):
                return False
            try:
                _verify_spool_fd(writer_fd)
            except UnsafeSpoolError:
                return False
            return True

    def purge_file(self, spool_file: SpoolFile) -> None:
        with self._lock:
            self._purge_locked(spool_file)
            if not spool_file.writer_pinned and not spool_file.dup_fds:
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
        if not spool_file.writer_pinned and not spool_file.dup_fds:
            spool_file.written = 0

    def purge_attempt(self, owner_tag: tuple[str, str], attempt_id: str) -> int:
        """Close and unlink every spool file belonging to ``(owner_tag, attempt_id)``."""
        with self._lock:
            targets = [
                f for f in self._files.values()
                if f.owner_tag == owner_tag and f.attempt_id == attempt_id and (not f.unlinked or not f.closed)
            ]
            for item in targets:
                self._purge_locked(item)
                if not item.writer_pinned and not item.dup_fds:
                    self._files.pop(item.file_id, None)
            return len(targets)
