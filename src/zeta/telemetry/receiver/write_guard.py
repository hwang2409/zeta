"""Per-receiver native write budget, with one durable per-home auto-start gate."""

from __future__ import annotations

import ctypes
import json
import os
import stat
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

LIMIT = 4 * 2**30
WINDOW = 60
INTERVAL = 0.25
COUNTER_TIMEOUT = 2.0
HARD_TIMEOUT = 5.0
COOLDOWN = 15 * 60
EXIT_CODE = 75
MARKER = "receiver-write-stop.json"
_STAGE = f".{MARKER}.tmp"
_RECORD_BYTES = 512
_MAX_BYTES = (1 << 64) - 1
_MAX_TIME = 253402300799  # last representable UTC second in datetime
_BUDGET = "write_budget_exceeded"
_COUNTER = "write_counter_unavailable"
_UNCLEAN = "unclean_receiver_stop"
_MARKER_ERROR = f"cannot use telemetry/{MARKER}; inspect permissions and repair the record with the receiver stopped"


class _RusageV2(ctypes.Structure):
    # sys/resource.h: 16-byte UUID followed by 18 uint64_t fields in flavor 2.
    _fields_ = [("uuid", ctypes.c_ubyte * 16), ("prefix", ctypes.c_uint64 * 17), ("written", ctypes.c_uint64)]


def _native_counter() -> Callable[[], int]:
    if sys.platform == "darwin":
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        read = libproc.proc_pid_rusage
        read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RusageV2))
        read.restype = ctypes.c_int
        usage = _RusageV2()
        pid = os.getpid()

        def sample() -> int:
            if read(pid, 2, ctypes.byref(usage)) != 0:
                raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
            return usage.written

        return sample
    if sys.platform == "linux":
        def sample_linux() -> int:
            with open("/proc/self/io", "rb") as file:
                body = file.read(1025)
            fields = [line.partition(b":")[2].strip() for line in body.splitlines() if line.startswith(b"write_bytes:")]
            if len(body) > 1024 or len(fields) != 1 or not fields[0].isdigit():
                raise OSError("invalid /proc/self/io write_bytes")
            return int(fields[0])

        return sample_linux
    raise OSError("no native receiver write counter on this platform")


class _Bracket(NamedTuple):
    start: float
    end: float
    count: int


class _Rate:
    """Bound windows of kernel-accounted bytes, not physical writes or accounting lag."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.samples: deque[_Bracket] = deque()

    def sample(self, start: float, end: float, value: int | None) -> tuple[str, int] | None:
        last = self.samples[-1] if self.samples else None
        if value is None:
            return (_COUNTER, 0) if last is None or end - last.end >= COUNTER_TIMEOUT else None
        if type(value) is not int or not 0 <= value <= _MAX_BYTES or (last is not None and value < last.count):
            return _COUNTER, 0
        if last is not None:
            # A window ending between the last and current captures can start
            # as early as last.start - WINDOW. Keep the newest baseline whose
            # end guarantees capture by that cutoff, or keep the startup floor.
            cutoff = last.start - WINDOW
            while len(self.samples) > 1 and self.samples[1].end <= cutoff:
                self.samples.popleft()
        self.samples.append(_Bracket(start, end, value))
        delta = value - self.samples[0].count
        return (_BUDGET, delta) if delta >= self.limit else None


@contextmanager
def open_directory(directory: Path) -> Iterator[int]:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise OSError("unsafe telemetry directory")
        yield fd
    finally:
        os.close(fd)


def _check_file(info: os.stat_result) -> None:
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > _RECORD_BYTES):
        raise OSError("unsafe receiver write-stop record")


def _read(fd: int) -> dict | None:
    try:
        # Reject special files before open, and verify the opened inode as well.
        _check_file(os.stat(MARKER, dir_fd=fd, follow_symlinks=False))
        record_fd = os.open(MARKER, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except FileNotFoundError:
        return None
    with os.fdopen(record_fd, "rb") as file:
        _check_file(os.fstat(file.fileno()))
        data = file.read(_RECORD_BYTES + 1)
    try:
        record = json.loads(data)
        if len(data) <= _RECORD_BYTES and type(record) is dict and type(record.get("v")) is int and record["v"] == 1:
            if record == {"v": 1, "state": "armed"}:
                return record
            if (record.keys() == {"v", "state", "reason", "at", "bytes", "limit"} and record["state"] == "cooldown"
                    and record["reason"] in (_BUDGET, _COUNTER, _UNCLEAN)
                    and all(type(record[k]) is int for k in ("at", "bytes", "limit"))
                    and 0 < record["at"] <= _MAX_TIME - COOLDOWN
                    and 0 <= record["bytes"] <= _MAX_BYTES and 0 < record["limit"] <= _MAX_BYTES
                    and (record["bytes"] >= record["limit"] if record["reason"] == _BUDGET else record["bytes"] == 0)):
                return record
    except (ValueError, RecursionError):
        pass
    raise OSError("invalid receiver write-stop record")


def _write(fd: int, record: dict) -> None:
    """Only the lock owner mutates this record; leave the old arm until atomic replace."""
    try:
        _check_file(os.stat(_STAGE, dir_fd=fd, follow_symlinks=False))
    except FileNotFoundError:
        pass
    else:
        os.unlink(_STAGE, dir_fd=fd)
    stage_fd = os.open(_STAGE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    with os.fdopen(stage_fd, "wb") as file:
        os.fchmod(file.fileno(), 0o600)
        file.write(json.dumps(record, separators=(",", ":")).encode() + b"\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(_STAGE, MARKER, src_dir_fd=fd, dst_dir_fd=fd)
    os.fsync(fd)


def _stop_record(reason: str, observed: int, limit: int) -> dict:
    return {"v": 1, "state": "cooldown", "reason": reason, "at": int(time.time()), "bytes": observed, "limit": limit}


def _detail(record: dict | None) -> str | None:
    if record is None or record["state"] == "armed":
        return None
    retry = record["at"] + COOLDOWN
    if time.time() >= retry:
        return None
    reason = record["reason"]
    if reason == _BUDGET:
        reason += f": {record['bytes']} bytes written across up to {WINDOW}s plus sampling gaps (limit {record['limit']})"
    until = datetime.fromtimestamp(retry, UTC).isoformat(timespec="seconds")
    return f"{reason}; receiver auto-start paused until {until}; run `zeta otel receiver` to recover manually"


def blocked_detail(directory: Path) -> str | None:
    """Read-only supervisor hint. An arm is not proof of a dead owner."""
    try:
        with open_directory(directory) as fd:
            return _detail(_read(fd))
    except FileNotFoundError:
        return None
    except OSError:
        return _MARKER_ERROR


class WriteGuard:
    """The lock owner gates before bind, starts before the writer, finishes after all writers stop.

    The sampler owns all native reads. The deadline never runs a read or writes the
    record. A trip never returns through the ownership scope.
    """

    def __init__(self, fd: int, *, limit: int = LIMIT, counter: Callable[[], int] | None = None) -> None:
        self._fd = fd
        self._counter = counter
        self._rate = _Rate(limit)
        self._finish = threading.Event()
        self._baseline_ready = threading.Event()
        self._sampled_final = threading.Event()
        self._state = threading.Condition()
        self._sample_by: float | None = None
        self._trip: tuple[str, int, float] | None = None
        self._monitor = threading.Thread(target=self._watch, name="zeta-receiver-write-watch", daemon=True)
        self._backstop = threading.Thread(target=self._deadline, name="zeta-receiver-write-stop", daemon=True)

    def admission_error(self, *, auto: bool) -> str | None:
        record = _read(self._fd)
        if not auto:
            return None
        if record is not None and record["state"] == "armed":
            record = _stop_record(_UNCLEAN, 0, self._rate.limit)
            _write(self._fd, record)
        return _detail(record)

    def start(self) -> None:
        _write(self._fd, {"v": 1, "state": "armed"})
        self._sample_by = time.monotonic() + COUNTER_TIMEOUT  # includes native loader and baseline
        self._backstop.start()
        self._monitor.start()
        self._baseline_ready.wait()  # either the baseline completes or the backstop exits the process

    def _sample(self, *, baseline: bool = False, final: bool = False) -> bool:
        try:
            if baseline and self._counter is None:
                self._counter = _native_counter()
            assert self._counter is not None
            start = time.monotonic()
            value = self._counter()
        except (OSError, AttributeError):
            start = end = time.monotonic()  # only completion matters on failure
            value = None
        else:
            end = time.monotonic()
        with self._state:
            if self._trip is not None:
                return False
            if self._sample_by is not None and end >= self._sample_by:
                self._latch(_COUNTER, 0)
                return False
            # Without a valid final sample, shutdown writes were never checked.
            if final and value is None:
                self._latch(_COUNTER, 0)
                return False
            if (trip := self._rate.sample(start, end, value)) is not None:
                self._latch(*trip)
                return False
            if baseline:
                self._baseline_ready.set()
            if final:
                self._sample_by = None
                self._sampled_final.set()
            else:
                # The next scheduled interval is not part of the native-read timeout.
                self._sample_by = end + (0 if self._finish.is_set() else INTERVAL) + COUNTER_TIMEOUT
            self._state.notify_all()
            return True

    def _watch(self) -> None:
        if not self._sample(baseline=True):
            return
        deadline = time.monotonic() + INTERVAL
        while not self._finish.wait(max(0, deadline - time.monotonic())):
            if not self._sample():
                return
            deadline += INTERVAL
            now = time.monotonic()
            if deadline <= now:
                deadline = now + INTERVAL
        self._sample(final=True)  # serialized with every periodic sample

    def _latch(self, reason: str, observed: int) -> None:
        # Caller holds _state. First reason wins; no I/O while holding the condition.
        if self._trip is None:
            self._trip = reason, observed, time.monotonic() + HARD_TIMEOUT
            self._state.notify_all()

    def _deadline(self) -> None:
        with self._state:
            while self._trip is None:
                if self._sample_by is None:  # final sample completed without a trip
                    return
                remaining = self._sample_by - time.monotonic()
                if remaining <= 0:
                    self._latch(_COUNTER, 0)
                    break
                self._state.wait(remaining)
            assert self._trip is not None
            reason, observed, exit_by = self._trip
        try:
            threading.Thread(target=self._publish_stop, args=(reason, observed),
                             name="zeta-receiver-write-record", daemon=True).start()
        finally:
            time.sleep(max(0, exit_by - time.monotonic()))
            os._exit(EXIT_CODE)

    def _publish_stop(self, reason: str, observed: int) -> None:
        try:
            record = _stop_record(reason, observed, self._rate.limit)
            _write(self._fd, record)
            print(f"zeta otel receiver: {_detail(record)}", file=sys.stderr, flush=True)
        finally:
            os._exit(EXIT_CODE)

    def finish(self, *, clean: bool) -> None:
        with self._state:
            if not clean:
                self._latch(_UNCLEAN, 0)
            if self._sample_by is not None:
                self._sample_by = min(self._sample_by, time.monotonic() + COUNTER_TIMEOUT)
            self._finish.set()
            self._state.notify_all()
        self._sampled_final.wait()  # a hung final read is bounded by the same backstop
        os.unlink(MARKER, dir_fd=self._fd)
        os.fsync(self._fd)
