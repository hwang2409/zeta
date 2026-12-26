"""Transient, process-scoped Codex save status; no credential or shutdown authority."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import re
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Lock, Thread
from typing import Literal
from uuid import uuid4

if sys.platform in {"darwin", "linux"}:
    import fcntl

SCOPE = "subscription_proxy_process"
LABEL = "subscription proxy"
KIND = "codex_token_save"
NS = 1_000_000_000
_ROOT = "subscription-proxy-status"
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
_NONCE = re.compile(r"[0-9a-f]{32}")
_OWNER = re.compile(r"([1-9][0-9]{0,9})-([0-9a-f]{32})")
_TEMP = re.compile(r"\.status\.[0-9a-f]{32}\.tmp")


@dataclass(frozen=True, slots=True)
class ProcessStatusSnapshot:
    owner_pid: int
    owner_start_nonce: str
    deadline_ns: int

    def remaining(self, now_ns: int) -> int:
        return max(0, (self.deadline_ns - now_ns + NS - 1) // NS)

    def text(self, now_ns: int) -> str:
        return f"saving Codex token, up to {self.remaining(now_ns)}s"

    def display(self, now_ns: int) -> str:
        return f"{LABEL} (PID {self.owner_pid}): {self.text(now_ns)}"


def project(snapshot: ProcessStatusSnapshot | None) -> dict:
    now = time.monotonic_ns()
    items = []
    if snapshot is not None and snapshot.deadline_ns > now:
        items.append({
            "kind": KIND, "text": snapshot.text(now), "remaining_seconds": snapshot.remaining(now),
            "owner_pid": snapshot.owner_pid, "owner_start_nonce": snapshot.owner_start_nonce,
        })
    return {"scope": SCOPE, "label": LABEL, "items": items}


def _start_identity(pid: int) -> bytes:
    if sys.platform == "linux":
        with open(f"/proc/{pid}/stat", "rb") as handle:
            # comm is parenthesized and may itself contain spaces and parentheses.
            _, separator, fields = handle.read(4096).rpartition(b") ")
        if not separator or len(parts := fields.split()) <= 19 or parts[0] in {b"Z", b"X"}:
            raise ProcessLookupError
        return parts[19]
    if sys.platform == "darwin":
        return _darwin_start_identity(pid)
    raise ProcessLookupError


def _darwin_start_identity(pid: int) -> bytes:
    class ProcBSDInfo(ctypes.Structure):
        # The public proc_bsdinfo ABI: 120 fixed bytes, then two uint64s.
        _fields_ = [
            ("flags", ctypes.c_uint32), ("status", ctypes.c_uint32), ("rest", ctypes.c_byte * 112),
            ("seconds", ctypes.c_uint64), ("microseconds", ctypes.c_uint64),
        ]

    info = ProcBSDInfo()
    call = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
    size = ctypes.sizeof(info)
    if call(pid, 3, ctypes.c_uint64(0), ctypes.byref(info), size) != size or info.status == 5:
        raise ProcessLookupError
    return f"{info.seconds}.{info.microseconds}".encode("ascii")


def _safe_file(fd: int) -> os.stat_result:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode != stat.S_IFREG | 0o600 or info.st_nlink != 1:
        raise ValueError("unsafe process status file")
    return info


@contextmanager
def _directory(parent: int, name: str, *, create: bool = False) -> Iterator[int]:
    if create:
        with suppress(FileExistsError):
            os.mkdir(name, 0o700, dir_fd=parent)
    fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode != stat.S_IFDIR | 0o700:
            raise ValueError("unsafe process status directory")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _root(home: Path, *, create: bool = False) -> Iterator[int]:
    fd = os.open(home, _DIR_FLAGS)
    try:
        with _directory(fd, "run", create=create) as run, _directory(run, _ROOT, create=create) as root:
            yield root
    finally:
        os.close(fd)


@contextmanager
def _file(directory: int, name: str) -> Iterator[int]:
    fd = os.open(name, os.O_RDONLY | _FILE_FLAGS, dir_fd=directory)
    try:
        _safe_file(fd)
        yield fd
    finally:
        os.close(fd)


def _identity(pid: int, nonce: str) -> bytes:
    return _start_identity(pid) + b" " + nonce.encode("ascii") + b"\n"


def _active(directory: int, pid: int, nonce: str) -> bool:
    try:
        with _file(directory, "active.lock") as fd:
            wanted = _identity(pid, nonce)
            if os.read(fd, 128) != wanted:
                return False
            try:
                # Shared probes cannot be mistaken for the exclusive owner lease.
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in {errno.EAGAIN, errno.EWOULDBLOCK}:
                    raise
                return _identity(pid, nonce) == wanted
            return False
    except (FileNotFoundError, ProcessLookupError):
        return False


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate process status key")
    return result


def _record(directory: int, pid: int, nonce: str, now: int) -> ProcessStatusSnapshot | None:
    with _file(directory, "status.json") as fd:
        data = os.read(fd, 513)
    if not data or len(data) > 512:
        return None
    item = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    expected = {
        "version": 1, "scope": SCOPE, "kind": KIND, "phase": "saving",
        "owner_pid": pid, "owner_start_nonce": nonce,
    }
    remaining = {"visible_after_monotonic_ns", "deadline_monotonic_ns", "operation_nonce"}
    if not isinstance(item, dict) or item.keys() != expected.keys() | remaining:
        return None
    if any(type(item[key]) is not type(value) or item[key] != value for key, value in expected.items()):
        return None
    start, deadline, operation = (item[k] for k in ("visible_after_monotonic_ns", "deadline_monotonic_ns", "operation_nonce"))
    if type(start) is not int or type(deadline) is not int or not 0 <= start <= now < deadline <= start + 80 * NS:
        return None
    if not isinstance(operation, str) or _NONCE.fullmatch(operation) is None:
        return None
    if _active(directory, pid, nonce):
        return ProcessStatusSnapshot(pid, nonce, deadline)
    return None


def _names(directory: int, limit: int) -> list[str]:
    with os.scandir(directory) as entries:
        return [entry.name for entry in islice(entries, limit)]


def read_process_status(home: Path) -> ProcessStatusSnapshot | None:
    """Read one current nearest deadline, off-loop. Untrusted records are absent."""
    if sys.platform not in {"darwin", "linux"}:
        return None
    candidates = []
    now = time.monotonic_ns()
    try:
        with _root(home) as root:
            names = _names(root, 33)
            if len(names) > 32:
                return None
            for name in names:
                match = _OWNER.fullmatch(name)
                if match is None:
                    continue
                with suppress(OSError, ValueError, RecursionError, OverflowError):
                    with _directory(root, name) as directory:
                        record = _record(directory, int(match[1]), match[2], now)
                    if record is not None:
                        candidates.append(record)
    except (OSError, ValueError):
        return None
    return min(candidates, default=None, key=lambda r: (r.deadline_ns, r.owner_pid, r.owner_start_nonce))


def _remove(root: int, name: str, pid: int, nonce: str, end: int) -> None:
    with _directory(root, name) as directory:
        # A live owner may have opened the lease but not acquired/written it yet.
        # Never sweep an incomplete lease for a live PID.
        with _file(directory, "active.lock") as fd:
            try:
                live = _identity(pid, nonce)
            except (FileNotFoundError, ProcessLookupError):
                live = None
            data = os.read(fd, 128)
            if live is not None and not data.endswith(b" " + nonce.encode("ascii") + b"\n"):
                return
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK}:
                    return
                raise
            for file in _names(directory, 34):
                if time.monotonic_ns() >= end:
                    return
                if file not in {"active.lock", "status.json"} and _TEMP.fullmatch(file) is None:
                    continue
                with suppress(OSError, ValueError), _file(directory, file):
                    os.unlink(file, dir_fd=directory)
        os.fsync(directory)
    os.rmdir(name, dir_fd=root)
    os.fsync(root)


def _write(directory: int, name: str, data: bytes) -> None:
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS, 0o600, dir_fd=directory)
    try:
        os.fchmod(fd, 0o600)
        if os.write(fd, data) != len(data) or _safe_file(fd).st_size != len(data):
            raise OSError("short process status write")
        os.fsync(fd)
    finally:
        os.close(fd)


_State = Literal["pending", "published", "failed"]


@dataclass(slots=True)
class StatusReceipt:
    _state: _State = "pending"


class CodexProcessStatusOwner:
    """Hold the main-process active lease, with independent daemon-only writes/removal."""

    def __init__(self, home: Path) -> None:
        self._pid = os.getpid()
        self._nonce = uuid4().hex
        self._name = f"{self._pid}-{self._nonce}"
        self._lock = Lock()
        self._receipt: StatusReceipt | None = None
        with _root(home, create=True) as root:
            end = time.monotonic_ns() + NS
            for name in _names(root, 32):
                if time.monotonic_ns() >= end:
                    break
                if (match := _OWNER.fullmatch(name)) is not None:
                    with suppress(OSError, ValueError, OverflowError):
                        _remove(root, name, int(match[1]), match[2], end)
            os.mkdir(self._name, 0o700, dir_fd=root)
            with _directory(root, self._name) as directory:
                self._active_fd = self._create_lease(directory)
                try:
                    self._root_fd = os.dup(root)
                except BaseException:
                    os.close(self._active_fd)
                    raise

    def _create_lease(self, directory: int) -> int:
        fd = os.open("active.lock", os.O_RDWR | os.O_CREAT | os.O_EXCL | _FILE_FLAGS, 0o600, dir_fd=directory)
        try:
            os.fchmod(fd, 0o600)
            _safe_file(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            data = _identity(self._pid, self._nonce)
            if os.write(fd, data) != len(data):
                raise OSError("short process status lease write")
            return fd
        except BaseException:
            os.close(fd)
            raise

    def prepare_saving(self, *, visible_after_ns: int, deadline_ns: int) -> StatusReceipt:
        with self._lock:
            if self._receipt is not None:
                return self._receipt
            receipt = self._receipt = StatusReceipt()
            if self._active_fd < 0:
                receipt._state = "failed"
                return receipt
            try:
                root = os.dup(self._root_fd)
            except OSError:
                receipt._state = "failed"
                return receipt
        end = min(visible_after_ns, time.monotonic_ns() + NS)
        try:
            Thread(target=self._publish, args=(root, receipt, end, visible_after_ns, deadline_ns), daemon=True).start()
        except (OSError, RuntimeError):
            os.close(root)
            with self._lock:
                receipt._state = "failed"
        return receipt

    def _publish(self, root: int, receipt: StatusReceipt, end: int, start: int, deadline: int) -> None:
        outcome: _State = "failed"
        operation = uuid4().hex
        temporary = f".status.{operation}.tmp"
        data = json.dumps({
            "version": 1, "scope": SCOPE, "kind": KIND, "phase": "saving",
            "visible_after_monotonic_ns": start, "deadline_monotonic_ns": deadline,
            "owner_pid": self._pid, "owner_start_nonce": self._nonce, "operation_nonce": operation,
        }, separators=(",", ":")).encode("ascii")
        try:
            if time.monotonic_ns() >= end or len(data) > 512 or not 0 <= start < deadline <= start + 80 * NS:
                return
            with _directory(root, self._name) as directory:
                _write(directory, temporary, data)
                if time.monotonic_ns() >= end:
                    return
                os.replace(temporary, "status.json", src_dir_fd=directory, dst_dir_fd=directory)
                os.fsync(directory)
                if time.monotonic_ns() <= end:
                    outcome = "published"
        except (OSError, ValueError):
            pass  # Status absence must not become credential or lifecycle authority.
        finally:
            os.close(root)
            with self._lock:
                receipt._state = outcome if self._active_fd >= 0 else "failed"

    def snapshot_receipt(self, receipt: StatusReceipt) -> _State:
        with self._lock:
            return receipt._state if receipt is self._receipt and self._active_fd >= 0 else "failed"

    def deactivate(self) -> None:
        with self._lock:
            if self._active_fd < 0:
                return
            fd, self._active_fd = self._active_fd, -1
            root, self._root_fd = self._root_fd, -1
        os.close(fd)  # Lease first: even a late rename is no longer displayable.

        def remove() -> None:
            try:
                with suppress(OSError, ValueError):
                    _remove(root, self._name, self._pid, self._nonce, time.monotonic_ns() + NS)
            finally:
                os.close(root)

        try:
            Thread(target=remove, daemon=True).start()
        except (OSError, RuntimeError):
            os.close(root)
