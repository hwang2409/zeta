"""Apply the descriptor-only policy before the capture worker announces readiness."""

import ctypes as c
import errno
import os
import sys

from ...core.process.os_sandbox import process_is_sandboxed


def restrict() -> None:
    if sys.platform == 'darwin':
        if process_is_sandboxed():
            # Seatbelt profiles do not nest: a zeta child agent's write sandbox blocks this one.
            raise RuntimeError('capture sandbox setup failed: nested Seatbelt (run outside a sandboxed child)')
        lib = c.CDLL('/usr/lib/libsandbox.1.dylib', use_errno=True)
        lib.sandbox_init.argtypes = [c.c_char_p, c.c_uint64, c.c_void_p]
        # The broker grants reads by transferring preopened descriptors. No
        # directory, pathname, process creation, or network access is granted.
        if lib.sandbox_init(b'(version 1) (deny default)', 0, None):
            raise RuntimeError('capture sandbox setup failed')
    elif sys.platform == 'linux':
        _linux()
    else:
        raise RuntimeError('capture descriptor sandbox unavailable')

    # Do not serve raw input on a platform where the policy did not take.
    try:
        fd = os.open('/dev/null', os.O_RDONLY)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM):
            raise
    else:
        os.close(fd)
        raise RuntimeError('capture sandbox granted pathname authority')


def _linux() -> None:
    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.argtypes = [c.c_uint32]
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    lib.seccomp_load.argtypes = [c.c_void_p]
    lib.seccomp_release.argtypes = [c.c_void_p]
    # No open, socket, connect, process creation, exec, or namespace operations.
    # The encrypted transform needs only memory, clocks, I/O on existing FDs,
    # and SCM_RIGHTS replies on its already-connected broker socket.
    allowed = ['read', 'write', 'readv', 'writev', 'pread64', 'lseek', 'close', 'fstat', 'newfstatat', 'recvfrom', 'sendto', 'recvmsg', 'sendmsg', 'poll', 'ppoll', 'select', 'pselect6', 'shutdown', 'fcntl', 'ioctl', 'getsockopt', 'setsockopt', 'mmap', 'mmap2', 'mprotect', 'munmap', 'mremap', 'madvise', 'brk', 'getrandom', 'clock_gettime', 'clock_nanosleep', 'nanosleep', 'sched_yield', 'futex', 'rt_sigaction', 'rt_sigprocmask', 'rt_sigreturn', 'sigaltstack', 'getpid', 'gettid', 'exit', 'exit_group']
    ctx = lib.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError('capture sandbox allocation failed')
    try:
        for name in allowed:
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
                raise RuntimeError('capture sandbox rule failed')
        if lib.seccomp_load(ctx):
            raise RuntimeError('capture sandbox setup failed')
    finally:
        lib.seccomp_release(ctx)
