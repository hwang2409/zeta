"""Host upgrade seams and the process-wide admission gate.

Keep module import a leaf: no host, runtime, lifecycle, or asyncio imports at import time.
The gate stays open unless an upgrade drain closes it on the owning loop; while
open, every hook is a no-op. New user work wins over a drain: input or a serve
request that arrives while a drain runs declines that drain at once, reopens
admission, and proceeds. A runtime turn never declines it: one admitted before the
fence runs on, and a root wake waits (`when_open`) until admission reopens. Only a
relaunch restoring its proven roots (or a host whose drain already finished)
refuses TUI input, keeping its draft, and holds other work until it reopens.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import asyncio

# The private exec channel a parked upgrade host passes to its relaunch.
HANDOFF_ENV = "_ZETA_UPGRADE_HANDOFF_FD"
# Marks a parked host's ordinary start after its reopen failed: one that waits on the install lock re-execs once.
FALLBACK_ENV = "_ZETA_UPGRADE_FALLBACK"
ReopenRoot = Callable[[str], Awaitable[None]]
logger = logging.getLogger(__name__)


class Startup(Protocol):
    """A verified upgrade handoff's ordered reopen of its exact proven roots."""

    def tui_opening(self, home: Path, session_id: str) -> AbstractContextManager[None]: ...

    async def reopen_tui(self) -> None: ...

    async def reopen_serve(self, home: Path, reopen_root: ReopenRoot) -> None: ...


class _Gate:
    __slots__ = ("closed", "declined", "draining", "held", "on_open", "opened")

    def __init__(self) -> None:
        self.closed = False
        self.draining = False
        self.declined: str | None = None
        self.held = 0
        self.opened: asyncio.Event | None = None
        self.on_open: list[Callable[[], None]] = []


_gate = _Gate()
# Set only after a trusted console entry verified an inherited upgrade handoff;
# admission then stays closed until the exact roots are restored.
_startup: Startup | None = None


def close_admission() -> None:
    """Close for a drain on the owning loop; already admitted work settles, new work declines it."""
    _gate.closed = True
    _gate.draining = True
    _gate.declined = None


def finish_drain() -> None:
    """The drain proved finish: stay closed through the ordinary close, refusing and holding."""
    _gate.draining = False


def drain_declined() -> str | None:
    """Why new work declined the last drain, or None."""
    return _gate.declined


def _close_for_reopen() -> None:
    # A relaunch holds everything until its proven roots are back: nothing to decline.
    _gate.closed = True
    _gate.draining = False


def _decline(reason: str) -> bool:
    if not _gate.draining:
        return False
    _gate.declined = reason
    reopen_admission()
    return True


def reopen_admission() -> None:
    _gate.closed = False
    _gate.draining = False
    if (opened := _gate.opened) is not None:
        _gate.opened = None
        opened.set()
    callbacks, _gate.on_open = _gate.on_open, []
    if not callbacks:
        return
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    for callback in callbacks:
        # Never inline on a running loop: the reopen runs inside a drain's cleanup and a relaunch's restore.
        if loop is None:
            _run_open(callback)
        else:
            loop.call_soon(_run_open, callback)


def _run_open(callback: Callable[[], None]) -> None:
    try:
        callback()
    except Exception:
        logger.exception("upgrade reopen callback failed")


def when_open(callback: Callable[[], None]) -> None:
    """Run `callback` once, soon after admission next reopens: a failed drain, or a relaunch's
    restored roots. Each hold owner registers at most one."""
    _gate.on_open.append(callback)


def admission_closed() -> bool:
    return _gate.closed


def admission_held() -> int:
    """Admission attempts waiting behind a closed gate; any is unsettled work."""
    return _gate.held


async def _hold() -> None:
    import asyncio  # the console entry imports this module before naming the process

    _gate.held += 1
    try:
        while _gate.closed:
            if _gate.opened is None:
                _gate.opened = asyncio.Event()
            await _gate.opened.wait()
    finally:
        _gate.held -= 1


def cli_startup() -> None:
    """Enter the installed launcher before host imports: install fence and build pin.

    An inherited handoff is left unconsumed: a Darwin alias exec keeps its
    environment and inheritable channel, and the next image enters again.
    """
    from . import _launch

    _launch.enter()


def cli_handoff() -> None:
    """Consume an inherited upgrade handoff once the route is known, on every route.

    Call after process naming, so only the final image (the one that runs the
    host, after any Darwin alias exec) consumes it.
    """
    from . import _launch

    _launch.take_relaunch()


def tui_root_opening(home: Path, session_id: str) -> AbstractContextManager[None]:
    """Around the TUI's open of its resumed root, before composition."""
    return nullcontext() if _startup is None else _startup.tui_opening(home, session_id)


async def tui_startup() -> None:
    """Reach prompt preparation after ordinary TUI activation."""
    if _startup is not None:
        await _startup.reopen_tui()


def tui_input_admission(app: object, *, settles: bool) -> bool:
    """Admit TUI input before any side effect; a refusal keeps the composer draft.

    ``settles``: an approval answer or a read-only command. Like a serve read it passes a
    drain without declining it; a relaunch or a finished drain still refuses it.
    """
    del app
    return not _gate.closed or (settles and _gate.draining) or _decline("new input arrived")


async def serve_startup(home: Path, reopen_root: ReopenRoot) -> None:
    """Reach listener startup after validating the server settings.

    `reopen_root` resumes one session the ordinary serve way, before listeners.
    """
    if _startup is not None:
        await _startup.reopen_serve(home, reopen_root)


async def serve_request_admission(client: object, *, settles: bool) -> None:
    """Hold a serve request that could start work; reads and settlements pass."""
    del client
    if _gate.closed and not settles and not _decline("a client request arrived"):
        await _hold()


async def runtime_admission(loop: object, *, notification_turn: bool) -> None:
    """Hold a new runtime turn (prompt, wake, retry, or child) while a relaunch restores its roots
    or a finished drain closes. A turn admitted during a drain runs: it never declines the drain."""
    del loop, notification_turn
    if _gate.closed and not _gate.draining:
        await _hold()
