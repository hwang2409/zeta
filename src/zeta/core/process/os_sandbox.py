"""The OS write sandbox for child-agent tool processes (macOS: Seatbelt through sandbox-exec).

The scope builder (``tools/_shared/sandbox.py``) decides which paths a child may write and
hands this module an ``OsSandbox``: ordered layers of write rules where the last match wins.
``wrap`` turns a tool argv into a ``sandbox-exec`` argv; the launcher execs it unchanged, so
pid, session, and process group stay the same. Path values go in ``-D`` parameters, so no
path is ever quoted into the profile text.
"""

from __future__ import annotations

import ctypes
import itertools
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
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
class OsSandbox:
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

        executable, _argv0, *args = self.wrap(("/bin/sh", "sh", "-c", ': > "$1"', "sh", self.fence))
        return (executable, *args)

    def wrap(self, argv: Sequence[str]) -> tuple[str, ...]:
        """Return ``(executable, argv0, *args)`` run under this profile."""

        params = ["-D", f"TOKEN={self.token}", "-D", f"FENCE={self.fence}"]
        rules = [
            "(version 1)",
            "(allow default)",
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
