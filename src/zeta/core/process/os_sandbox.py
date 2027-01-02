"""The OS write sandbox for child-agent tool processes.

The scope builder (``tools/_shared/write_scope.py``) decides which paths a child may write and
hands this module an ``OsSandbox``; ``launch`` turns a tool argv into what the launcher
(``core/process/shell.py``) runs, so pid, session, and process group stay the same.

- macOS (``SeatbeltSandbox``): ordered layers of write rules where the last match wins,
  run through ``sandbox-exec``. Path values go in ``-D`` parameters, so no path is ever
  quoted into the profile text.
- Linux (``LandlockSandbox``): write grants; the launcher applies them with landlock
  (ABI >= 2) right before it execs the argv. Landlock can only allow, so the builder
  expresses "most specific wins" by expanding a root around its protected entries.
"""

from __future__ import annotations

import ctypes
import errno
import itertools
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# read-only process viewers; setuid programs cannot exec inside the sandbox.
_NO_SANDBOX_EXEC = ("/bin/ps", "/usr/bin/top")
# One nonce per zeta process and a counter per spawn; the denial monitor filters on the nonce.
TOKEN_PREFIX = f"zeta-sbx-{uuid.uuid4().hex[:12]}"
_TOKENS = itertools.count(1)


def new_token() -> str:
    """A token unique to one sandboxed spawn; every kernel report of that spawn carries it."""

    return f"{TOKEN_PREFIX}-{next(_TOKENS)}"


@dataclass(frozen=True, slots=True)
class SandboxLayer:
    """One write rule: allow or deny the subpaths and exact paths it names."""

    allow: bool
    subpaths: tuple[str, ...] = ()
    literals: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SeatbeltSandbox:
    """Layered write rules for one spawn; a later layer wins over an earlier one."""

    layers: tuple[SandboxLayer, ...]
    fence_dir: str
    token: str = field(default_factory=new_token)

    @property
    def fence(self) -> str:
        """A path that never exists; the profile's last rule denies it with the token (M2)."""

        return f"{self.fence_dir}/zeta-sbx-fence-{self.token}"

    def fence_argv(self) -> tuple[str, ...]:
        """``sandbox-exec`` argv that writes the fence under this profile, run directly (no launcher)."""

        executable, _argv0, *args = self._wrap(("/bin/sh", "sh", "-c", ': > "$1"', "sh", self.fence))
        return (executable, *args)

    def launch(self, argv: Sequence[str]) -> tuple[tuple[str, ...], None]:
        """``(executable, argv0, *args)`` run under this profile; the launcher applies nothing."""

        return self._wrap(argv), None

    def _wrap(self, argv: Sequence[str]) -> tuple[str, ...]:
        params = ["-D", f"TOKEN={self.token}", "-D", f"FENCE={self.fence}"]
        rules = [
            "(version 1)",
            "(allow default)",
            *(f'(allow process-exec (literal "{path}") (with no-sandbox))' for path in _NO_SANDBOX_EXEC),
            '(deny file-write* (with message (param "TOKEN")))',
        ]
        for index, layer in enumerate(self.layers):
            filters = []
            for kind, values in (("subpath", layer.subpaths), ("literal", layer.literals)):
                for number, value in enumerate(values):
                    name = f"{kind[0].upper()}{index}_{number}"
                    params += ["-D", f"{name}={value}"]
                    filters.append(f'({kind} (param "{name}"))')
            if not filters:
                # An allow rule with no filter would allow every write.
                continue
            action = "(allow file-write*" if layer.allow else '(deny file-write* (with message (param "TOKEN"))'
            rules.append(f"{action} {' '.join(filters)})")
        rules.append('(deny file-write* (with message (param "TOKEN")) (literal (param "FENCE")))')
        return (SANDBOX_EXEC, "sandbox-exec", *params, "-p", "\n".join(rules), argv[0], *argv[2:])


# Landlock filesystem rights (include/uapi/linux/landlock.h). Only write rights are
# handled, so reads and exec stay unrestricted.
_WRITE_FILE = 1 << 1
_WRITE_RIGHTS = _WRITE_FILE | 0x1FF0  # REMOVE_DIR, REMOVE_FILE, MAKE_{CHAR,DIR,REG,SOCK,FIFO,BLOCK,SYM}
_REFER = 1 << 13  # ABI 2: cross-directory rename and link
_TRUNCATE = 1 << 14  # ABI 3
_IOCTL_DEV = 1 << 15  # ABI 5
# The rights a rule on a regular file (not a directory) may carry.
_FILE_RIGHTS = _WRITE_FILE | _TRUNCATE | _IOCTL_DEV
LANDLOCK_MIN_ABI = 2
_LANDLOCK_CREATE_RULESET = 444  # the same number on x86_64 and aarch64
_LANDLOCK_CREATE_RULESET_VERSION = 1


def landlock_rights(abi: int) -> int:
    """Every write right this landlock ABI can handle (REFER from 2, TRUNCATE 3, IOCTL_DEV 5)."""

    return (
        _WRITE_RIGHTS | _REFER
        | (_TRUNCATE if abi >= 3 else 0)
        | (_IOCTL_DEV if abi >= 5 else 0)
    )


def path_beneath(path: str, root: str) -> bool:
    """Whether ``path`` is strictly inside ``root`` (both normalized absolute paths)."""

    return path != root and (root == "/" or path.startswith(root + "/"))


@dataclass(frozen=True, slots=True)
class LandlockSandbox:
    """Write grants for one child (Linux): a path beneath a grant is writable, nothing else is."""

    grants: tuple[str, ...]
    rights: int

    def launch(self, argv: Sequence[str]) -> tuple[tuple[str, ...], list[object]]:
        """The argv unchanged and the rules the launcher applies before it execs it."""

        return tuple(argv), [self.rights, self.rights & _FILE_RIGHTS, list(self.grants)]

    def allows(self, real_path: str) -> bool:
        return any(real_path == grant or path_beneath(real_path, grant) for grant in self.grants)


OsSandbox = SeatbeltSandbox | LandlockSandbox


def _ruleset_version() -> tuple[int, int]:
    """``landlock_create_ruleset(NULL, 0, VERSION)``: (result, errno). It creates no ruleset."""

    if sys.platform != "linux":
        return -1, errno.ENOSYS  # syscall 444 means something else on other kernels
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(
        ctypes.c_long(_LANDLOCK_CREATE_RULESET), None, ctypes.c_long(0),
        ctypes.c_long(_LANDLOCK_CREATE_RULESET_VERSION),
    )
    return result, ctypes.get_errno()


@cache
def landlock_abi() -> int:
    """The kernel's landlock ABI version, or ``-errno`` when it has no landlock."""

    try:
        result, error = _ruleset_version()
    except (OSError, AttributeError):
        return -errno.ENOSYS
    return result if result >= 0 else -error


def landlock_unavailable(abi: int) -> str | None:
    """Why this landlock ABI cannot enforce a child's write scope, or ``None``."""

    if abi < 0:
        return f"no landlock ({errno.errorcode.get(-abi, -abi)})"
    if abi < LANDLOCK_MIN_ABI:
        # ABI 1 does not handle REFER, so every cross-directory rename in a root fails.
        return f"landlock abi {abi}"
    return None


def describe_sandbox(state: str, reason: str | None, denials: object = 0) -> str:
    """One label for a child's sandbox on every surface: ``on``, ``unavailable (why)``, ``on, 2 denials``."""

    label = f"{state} ({reason})" if reason else state
    if type(denials) is int and denials > 0:
        label += f", {denials} denial{'s' if denials != 1 else ''}"
    return label


def process_is_sandboxed() -> bool:
    """Whether this process already runs under a Seatbelt profile (which cannot nest)."""

    if sys.platform != "darwin":
        return False
    check = _sandbox_check()
    return check is not None and check(os.getpid(), None, 0) == 1


@cache
def _sandbox_check() -> ctypes._CFuncPtr | None:
    try:
        function = ctypes.CDLL(None).sandbox_check
    except (OSError, AttributeError):
        return None
    function.restype = ctypes.c_int
    function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    return function


def darwin_user_dir() -> str | None:
    """The real per-user folder under /private/var/folders (holds ``T/`` and ``C/``)."""

    if sys.platform != "darwin":
        return None
    buffer = ctypes.create_string_buffer(1024)
    # _CS_DARWIN_USER_TEMP_DIR: the user temp dir that mktemp uses when TMPDIR is unset.
    if not 0 < ctypes.CDLL(None).confstr(65537, buffer, len(buffer)) <= len(buffer):
        return None
    return os.path.dirname(os.path.realpath(buffer.value.decode()))
