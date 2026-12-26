"""Process identity for external child launch records."""

import ctypes
import errno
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
