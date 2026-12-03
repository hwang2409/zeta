"""Process identity queries, also used by the isolated pre-exec launcher."""

import ctypes
import errno
import json
import os
import sys
from functools import cache
from typing import NamedTuple


class Identity(NamedTuple):
    pid: int
    pgid: int
    sid: int
    birth: tuple[int, ...]
    parent: int
    zombie: bool


class _BSDInfo(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint32), ("status", ctypes.c_uint32), ("xstatus", ctypes.c_uint32),
        ("pid", ctypes.c_uint32), ("ppid", ctypes.c_uint32), ("ids", ctypes.c_uint32 * 7),
        ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32),
        ("nfiles", ctypes.c_uint32), ("pgid", ctypes.c_uint32),
        ("rest", ctypes.c_uint32 * 4),
        ("seconds", ctypes.c_uint64), ("microseconds", ctypes.c_uint64),
    ]


@cache
def _libproc():
    return ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def supported() -> bool:
    return sys.platform in {"linux", "darwin"}


def identity(pid: int) -> Identity | None:
    try:
        if sys.platform == "linux":
            with open(f"/proc/{pid}/stat", "rb") as file:
                fields = file.read().rsplit(b") ", 1)[1].split()
            return Identity(pid, int(fields[2]), int(fields[3]), (int(fields[19]),),
                            int(fields[1]), fields[0] == b"Z")
        if sys.platform == "darwin":
            proc = _libproc()
            info = _BSDInfo()

            def query() -> None:
                size = ctypes.sizeof(info)
                ctypes.set_errno(0)
                if proc.proc_pidinfo(pid, 3, ctypes.c_uint64(0), ctypes.byref(info), size) != size:
                    if ctypes.get_errno() == errno.ESRCH:
                        raise ProcessLookupError(pid)
                    raise OSError("incomplete PROC_PIDTBSDINFO")
                if info.pid != pid or info.seconds == 0:
                    raise OSError("invalid PROC_PIDTBSDINFO")

            sid = os.getsid(pid)
            query()
            birth = (info.seconds, info.microseconds)
            sid = os.getsid(pid)
            query()
            if birth != (info.seconds, info.microseconds):
                raise OSError("process changed during identity query")
            return Identity(pid, info.pgid, sid, birth, info.ppid, info.status == 5)
    except (FileNotFoundError, ProcessLookupError):
        return None
    raise OSError("unsupported process identity platform")


def _list_pids(kind: int, value: int) -> set[int]:
    proc = _libproc()
    needed = proc.proc_listpids(kind, value, None, 0)
    if needed <= 0:
        raise OSError("process census unavailable")
    buf = (ctypes.c_int * (needed // ctypes.sizeof(ctypes.c_int) * 2 + 32))()
    size = proc.proc_listpids(kind, value, buf, ctypes.sizeof(buf))
    if not 0 <= size < ctypes.sizeof(buf) or size % ctypes.sizeof(ctypes.c_int):
        raise OSError("incomplete process census")
    return {pid for pid in buf[:size // ctypes.sizeof(ctypes.c_int)] if pid > 0}


def census(pgid: int) -> dict[int, Identity]:
    if sys.platform == "linux":
        pids = {int(name) for name in os.listdir("/proc") if name.isdecimal()}
    elif sys.platform == "darwin":
        # libproc denies BSDINFO for unrelated privileged processes. The kernel
        # includes every group member regardless of UID; same-user rows find escapes.
        pids = _list_pids(2, pgid) | _list_pids(4, os.geteuid())
    else:
        raise OSError("unsupported process census platform")
    return {pid: item for pid in pids if (item := identity(pid)) is not None}


def _launch() -> None:
    record, ready, release = map(int, sys.argv[1:4])
    run_id, harness, *argv = sys.argv[4:]
    os.setsid()
    leader = identity(os.getpid())
    if leader is None or not leader.pid == leader.pgid == leader.sid:
        raise OSError("launcher identity unavailable")
    data = json.dumps({"run_id": run_id, "harness": harness, "pid": leader.pid,
                       "pgid": leader.pgid, "sid": leader.sid, "birth": leader.birth}).encode()
    if os.write(record, data) != len(data):
        raise OSError("short process record write")
    os.fsync(record)
    os.write(ready, b"1")
    os.close(ready)
    if os.read(release, 1) != b"1":
        return
    os.close(release)
    os.execvpe(argv[0], argv, os.environ)


if __name__ == "__main__":
    _launch()
