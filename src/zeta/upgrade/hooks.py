"""Host upgrade seams and the process-wide admission gate.

Keep module import a leaf: no host, runtime, or lifecycle imports at import time.
The gate stays open unless an upgrade drain closes it on the owning loop; while
open, every hook is a no-op. Admission that arrives while closed is either
refused (TUI input keeps its draft) or held and counted, so a drain inventory
sees it as busy and never proves a host that still has queued work.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable

# The private exec channel a parked upgrade host passes to its relaunch.
HANDOFF_ENV = "_ZETA_UPGRADE_HANDOFF_FD"
Reopen = Callable[[str, object], Awaitable[None]]


class _Gate:
    __slots__ = ("closed", "held", "opened")

    def __init__(self) -> None:
        self.closed = False
        self.held = 0
        self.opened: asyncio.Event | None = None


_gate = _Gate()
# Set only after a trusted console entry verified an inherited upgrade handoff.
_startup_reopen: Reopen | None = None


def close_admission() -> None:
    """Close new work admission on the owning loop; already admitted work settles."""
    _gate.closed = True


def reopen_admission() -> None:
    _gate.closed = False
    if (opened := _gate.opened) is not None:
        _gate.opened = None
        opened.set()


def admission_held() -> int:
    """Admission attempts waiting behind a closed gate; any is unsettled work."""
    return _gate.held


async def _hold() -> None:
    _gate.held += 1
    try:
        while _gate.closed:
            if _gate.opened is None:
                _gate.opened = asyncio.Event()
            await _gate.opened.wait()
    finally:
        _gate.held -= 1


def cli_startup() -> None:
    """Enter the installed launcher before process naming or host imports."""
    if HANDOFF_ENV in os.environ:
        # Only an exec from a parked upgrade host reaches this import.
        from .host import enter_handoff

        enter_handoff()


async def tui_startup(app: object) -> None:
    """Reach prompt preparation after ordinary TUI activation."""
    if _startup_reopen is not None:
        await _startup_reopen("tui", app)


def tui_input_admission(app: object) -> bool:
    """Admit TUI input before any side effect; a refusal keeps the composer draft."""
    del app
    return not _gate.closed


def tui_admission(pipeline: object, message: object) -> None:
    """Reach the submission queue, including wakes and completion messages."""


async def serve_startup(server: object) -> None:
    """Reach listener startup after validating the server settings."""
    if _startup_reopen is not None:
        await _startup_reopen("serve", server)


async def serve_request_admission(client: object, *, settles: bool) -> None:
    """Hold a serve request that could start work; reads and settlements pass."""
    del client
    if _gate.closed and not settles:
        await _hold()


def serve_admission(controllers: object, session_id: str) -> None:
    """Reach the controller's exact-session reservation path."""


async def runtime_admission(loop: object, *, notification_turn: bool) -> None:
    """Hold a new runtime turn (prompt, wake, retry, or child) while the gate is closed."""
    del loop, notification_turn
    if _gate.closed:
        await _hold()
