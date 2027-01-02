"""Exec-only bridge from clean host close to a fresh, ordinary console entry.

The coordinator must keep the install fenced through outcome publication, and
console entry must acquire launch admission before trusting the selected build.
This bridge does not close the host or infer writer release from a PID or a lock.
On any failure it records why and runs the same command as an ordinary launch.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import sys
import time
from contextlib import contextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import NoReturn

from . import _fallback, _receipt, lifecycle
from .hooks import HANDOFF_ENV as _INHERITED
from .lifecycle import Handoff, RecoveryRequired

_MAX_HANDOFF = 512  # one atomic write on POSIX, including macOS
_POLL_SECONDS = 0.1
# No site packages, startup customization, or new host imports in the waiter.
_ENTRY = (
    "import sys; sys.path.insert(0, sys.argv.pop(1)); "
    "from zeta.upgrade._waiter import _main; _main()"
)


@contextmanager
def _handoff_pipe(handoff: Handoff):
    payload = json.dumps(asdict(handoff), separators=(",", ":")).encode()
    if len(payload) > _MAX_HANDOFF:
        raise ValueError("oversized upgrade handoff")
    source, sink = os.pipe()
    try:
        try:
            if os.write(sink, payload) != len(payload):
                raise OSError("incomplete upgrade handoff")
        finally:
            os.close(sink)
        os.set_inheritable(source, True)
        yield str(source)
    finally:
        os.close(source)


def take_handoff() -> Handoff | None:
    """Consume the private exec channel once, before any ordinary writer startup.

    Presence of an invalid channel is a recovery error, not ordinary startup.
    Always pair a returned handoff with fresh build capture and receipt checks.
    """
    inherited = os.environ.pop(_INHERITED, None)
    if inherited is None:
        return None
    try:
        fd = int(inherited)
        if fd < 3 or str(fd) != inherited or not stat.S_ISFIFO(os.fstat(fd).st_mode):
            raise ValueError("invalid handoff channel")
        with os.fdopen(fd, "rb", buffering=0) as stream:
            os.set_blocking(fd, False)
            payload = stream.read(_MAX_HANDOFF + 1)
            if not payload or len(payload) > _MAX_HANDOFF or stream.read(1) != b"":
                raise ValueError("invalid handoff payload")
        handoff = Handoff(**json.loads(payload, object_pairs_hook=_receipt._pairs))
        if not handoff.is_current():
            raise ValueError("handoff process identity changed")
        return handoff
    except (*lifecycle._INVALID, OverflowError):
        raise RecoveryRequired("invalid inherited upgrade handoff") from None


def exec_waiter(*, home: Path, handoff: Handoff, command: tuple[str, ...], deadline: float) -> NoReturn:
    """Replace a cleanly closed host; call only after releasing its last writer pin.

    `command` is the ordinary executable and argv at the stable launcher path
    (not its resolved target). `deadline` is the monotonic outcome-wait deadline,
    not the earlier drain deadline. Preserve cwd, tty, and the process identity.
    """
    if (not handoff.is_current() or not command or (program := _program(command[0])) is None
            or not math.isfinite(deadline) or time.monotonic() >= deadline):
        raise RecoveryRequired("cannot enter upgrade waiter")
    command = (program, *command[1:])
    package_root = str(Path(__file__).parents[2])
    with _handoff_pipe(handoff) as fd:
        os.execve(sys.executable, (
            sys.executable, "-I", "-S", "-B", "-c", _ENTRY,
            package_root, str(home), str(deadline), *command,
        ), {**os.environ, _INHERITED: fd})


def _program(argv0: str) -> str | None:
    # A console launch keeps argv[0] as the shell passed it. The cwd is preserved
    # through both execs, so a relative path resolves the same way now.
    if os.path.isabs(argv0):
        return argv0
    if os.sep in argv0:
        return os.path.abspath(argv0)
    found = shutil.which(argv0)
    return None if found is None else os.path.abspath(found)


def _finish(home: Path, handoff: Handoff) -> lifecycle.FinishProof:
    with _receipt.home_dir(home) as (fd, identity), _receipt.records(fd) as records:
        raw = _receipt.read(records, f"{handoff.key}.finish.json")
        attempt = lifecycle._decode_attempt(raw["attempt"])
        proof = lifecycle._decode_finish(raw, attempt)
        if proof.handoff != handoff or attempt.home != identity or _receipt.epoch(fd) != attempt.old_epoch:
            raise ValueError("finish proof does not match the parked host")
        return proof


def _wait(home: Path, handoff: Handoff, command: tuple[str, ...], deadline: float) -> NoReturn:
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise RecoveryRequired("upgrade outcome wait expired")
    finish = _finish(home, handoff)
    lifecycle.publish_parked(home=home, attempt=finish.attempt, handoff=handoff,
                             clean_teardown=True, writers_released=True)
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            _, _, host = lifecycle._terminal_outcome(home, handoff)
        except FileNotFoundError:
            time.sleep(min(remaining, _POLL_SECONDS))
            continue
        if host != finish:
            raise ValueError("terminal receipt changed the parked host proof")
        if time.monotonic() >= deadline:
            break
        with _handoff_pipe(handoff) as fd:
            os.execve(command[0], command, {**os.environ, _INHERITED: fd})
    raise RecoveryRequired("upgrade outcome wait expired")


def _main() -> NoReturn:
    home = handoff = None
    command: list[str] = []
    try:
        _, raw_home, deadline, *command = sys.argv
        home = Path(raw_home)
        handoff = take_handoff()
        if handoff is None or not command or not os.path.isabs(command[0]):
            raise ValueError("missing waiter entry evidence")
        _wait(home, handoff, tuple(command), float(deadline))
    except (*lifecycle._INVALID, RecoveryRequired) as exc:
        # Never end the host here: record why, then start its same command as an ordinary launch.
        _fallback.record(home, None if handoff is None else handoff.key, "waiter", exc)
        if command and os.path.isabs(command[0]):
            with suppress(OSError):
                _fallback.exec_ordinary(command)
        # Do not echo argv, the inherited environment, or malformed record content.
        raise SystemExit("zeta: upgrade recovery required; host not relaunched") from None
