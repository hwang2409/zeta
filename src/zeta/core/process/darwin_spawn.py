"""Start a Darwin tool process stopped, in its own session, with no interpreter in between.

One ``posix_spawn`` call does what the Python launcher does elsewhere: a new session
(``POSIX_SPAWN_SETSID``), the bound directory (fd-relative ``fchdir`` file action), only
the named descriptors (``POSIX_SPAWN_CLOEXEC_DEFAULT``), default SIGPIPE/SIGXFSZ, and a
stop before the first instruction (``POSIX_SPAWN_START_SUSPENDED``). The caller records
the pid, lowers its priority, and resumes it with SIGCONT.
"""

from __future__ import annotations

import ctypes
import errno
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

_SETSIGDEF = 0x0004
_START_SUSPENDED = 0x0080
_SETSID = 0x0400
_CLOEXEC_DEFAULT = 0x4000

_libc = ctypes.CDLL(None, use_errno=True)
_pointer = ctypes.POINTER(ctypes.c_void_p)
for _name, _args in {
    "posix_spawn_file_actions_init": (_pointer,),
    "posix_spawn_file_actions_destroy": (_pointer,),
    "posix_spawn_file_actions_adddup2": (_pointer, ctypes.c_int, ctypes.c_int),
    "posix_spawn_file_actions_addinherit_np": (_pointer, ctypes.c_int),
    "posix_spawnattr_init": (_pointer,),
    "posix_spawnattr_destroy": (_pointer,),
    "posix_spawnattr_setflags": (_pointer, ctypes.c_short),
    "posix_spawnattr_setsigdefault": (_pointer, ctypes.POINTER(ctypes.c_uint32)),
    "posix_spawn": (
        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, _pointer, _pointer,
        ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ),
}.items():
    getattr(_libc, _name).argtypes = _args
# macOS 26 renamed the fd-relative chdir action; 10.15-15 export only the _np name.
_addfchdir = getattr(_libc, "posix_spawn_file_actions_addfchdir", None) or _libc.posix_spawn_file_actions_addfchdir_np
_addfchdir.argtypes = (_pointer, ctypes.c_int)


def _check(result: int) -> None:
    if result != 0:
        raise OSError(result, os.strerror(result))


def _strings(values: Sequence[bytes]) -> ctypes.Array[ctypes.c_char_p]:
    _reject_nul(values)
    return (ctypes.c_char_p * (len(values) + 1))(*values, None)


def _reject_nul(values: Sequence[bytes]) -> None:
    # c_char_p stops at NUL, so `rm -rf /tmp/a\0/b` would run as `rm -rf /tmp/a`.
    if any(b"\0" in value for value in values):
        raise ValueError("embedded null byte")


@contextmanager
def _spawn_state(
    dup2: Sequence[tuple[int, int]], inherit: Sequence[int], cwd_fd: int, sigdefault: Sequence[int],
) -> Iterator[tuple[ctypes.c_void_p, ctypes.c_void_p]]:
    actions, attributes = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_libc.posix_spawn_file_actions_init(ctypes.byref(actions)))
    try:
        _check(_libc.posix_spawnattr_init(ctypes.byref(attributes)))
        try:
            for source, target in dup2:
                _check(_libc.posix_spawn_file_actions_adddup2(ctypes.byref(actions), source, target))
            for fd in inherit:
                _check(_libc.posix_spawn_file_actions_addinherit_np(ctypes.byref(actions), fd))
            _check(_addfchdir(ctypes.byref(actions), cwd_fd))
            mask = ctypes.c_uint32(sum(1 << (signum - 1) for signum in set(sigdefault)))
            _check(_libc.posix_spawnattr_setsigdefault(ctypes.byref(attributes), ctypes.byref(mask)))
            flags = _SETSIGDEF | _START_SUSPENDED | _SETSID | _CLOEXEC_DEFAULT
            _check(_libc.posix_spawnattr_setflags(ctypes.byref(attributes), flags))
            yield actions, attributes
        finally:
            _libc.posix_spawnattr_destroy(ctypes.byref(attributes))
    finally:
        _libc.posix_spawn_file_actions_destroy(ctypes.byref(actions))


def spawn_stopped(
    argv: Sequence[str],
    env: Mapping[str, str],
    *,
    dup2: Sequence[tuple[int, int]],
    inherit: Sequence[int],
    cwd_fd: int,
    sigdefault: Sequence[int],
) -> int:
    """Spawn ``(executable, argv0, *args)`` stopped; raise OSError as ``os.execvpe`` would.

    The executable is searched in ``env``'s PATH with ``execvpe`` rules: ENOENT and
    ENOTDIR move on, and the first other error wins once the search ends.
    """

    executable, *arguments = argv
    _reject_nul([os.fsencode(executable)])
    if os.path.dirname(executable):
        candidates = [executable]
    else:
        candidates = [os.path.join(directory, executable) for directory in os.get_exec_path(env)]
    arguments_c = _strings([os.fsencode(value) for value in arguments])
    environment_c = _strings([os.fsencode(f"{key}={value}") for key, value in env.items()])
    pid = ctypes.c_int()
    saved_error: int | None = None
    last_error = errno.ENOENT
    with _spawn_state(dup2, inherit, cwd_fd, sigdefault) as (actions, attributes):
        for candidate in candidates:
            last_error = _libc.posix_spawn(
                ctypes.byref(pid), os.fsencode(candidate), ctypes.byref(actions),
                ctypes.byref(attributes), arguments_c, environment_c,
            )
            if last_error == 0:
                return pid.value
            if saved_error is None and last_error not in (errno.ENOENT, errno.ENOTDIR):
                saved_error = last_error
    error = last_error if saved_error is None else saved_error
    raise OSError(error, os.strerror(error), executable)
