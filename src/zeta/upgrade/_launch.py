"""Launch admission for the installed console entry, before any host import.

Every launch from an editable Git install holds a shared install lock for its
image's lifetime (the descriptor closes on exec, so a parked host's waiter holds
none). The upgrade coordinator takes it exclusively only after every host it
drained has parked, so the checkout never moves under a running image. A launch
that has to wait for an upgrade stops instead of mixing old and new modules.
While an upgrade needs recovery, ordinary launches stay fenced. A parked host
whose reopen failed starts as such an ordinary launch; if it had to wait, it
re-execs once instead of stopping.
"""

from __future__ import annotations

import fcntl
import os
import sys
from contextlib import suppress
from pathlib import Path

from ..locking import open_created
from .hooks import FALLBACK_ENV, HANDOFF_ENV

INSTALL_LOCK = "zeta-install.lock"
# This image's shared install lock; never closed before exit or exec.
_install_fd: int | None = None
# Set by `enter` when this image inherited an upgrade handoff it has not consumed yet.
_relaunch = False
# Set by `enter` when this image waited on the install lock: an upgrade ran while it loaded.
_waited = False


def install_lock(checkout: Path) -> Path | None:
    """The install fence of an editable checkout with its own Git directory."""
    git = checkout / ".git"
    return git / INSTALL_LOCK if git.is_dir() and not git.is_symlink() else None


def _checkout() -> Path:
    import zeta

    return Path(zeta.__file__).resolve().parents[2]


def _hold_install(*, notice: str) -> bool:
    """Take the shared install lock; True if an upgrade held it first."""
    global _install_fd
    path = install_lock(_checkout())
    if path is None:
        return False  # not an upgradable install: nothing moves its source
    try:
        fd = open_created(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError:
        return False  # a read-only install cannot be upgraded in place either
    waited = False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        waited = True
        print(notice, file=sys.stderr, flush=True)
        fcntl.flock(fd, fcntl.LOCK_SH)
    _install_fd = fd
    return waited


def _home() -> Path | None:
    value = os.environ.get("ZETA_HOME")
    if value is not None and not value.strip():
        return None
    home = Path(value).expanduser() if value is not None else Path.home() / ".zeta"
    try:
        return home.resolve(strict=True)
    except (OSError, RuntimeError):
        return None


def _refuse_recovery(home: Path | None) -> None:
    from .coordinator import recovery_required

    if home is not None and recovery_required(home):
        raise SystemExit("zeta: an upgrade needs recovery before zeta can start; run `zeta upgrade status`")


def enter(argv: list[str] | None = None) -> None:
    """Console entry admission, before host imports. `zeta upgrade` itself is never fenced.

    A relaunch only pins its build here; `take_relaunch` consumes its handoff
    in the final image.
    """
    global _relaunch, _waited
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["upgrade"]:
        return
    relaunch = HANDOFF_ENV in os.environ
    fallback = os.environ.pop(FALLBACK_ENV, None) is not None
    _waited = _hold_install(notice="zeta: waiting for an upgrade of this install to finish")
    if not relaunch:
        if _waited:
            if fallback:
                reexec()  # a parked host's ordinary start: load the installed build once more
            raise SystemExit("zeta: an upgrade finished while this command waited; run it again")
        _refuse_recovery(_home())
    from . import lifecycle

    # Every launch pins its build before host imports, so a later drain or a
    # relaunch's handoff can prove it.
    lifecycle._capture_launch()
    _relaunch = relaunch


def reexec() -> None:
    """Start this same console command again in this process, as an ordinary launch.

    Returns only if the exec failed. The new image has no fallback mark, so a
    second wait on the install lock stops with the usual message.
    """
    from ._waiter import _program

    if (program := _program(sys.argv[0])) is not None:
        with suppress(OSError):
            os.execve(program, [program, *sys.argv[1:]],
                      {key: value for key, value in os.environ.items() if key != HANDOFF_ENV})


def take_relaunch() -> None:
    """After process naming, in the final image: consume an inherited handoff once."""
    global _relaunch
    if not _relaunch:
        return
    _relaunch = False
    from .host import enter_handoff

    enter_handoff()
