"""Retention-aware TUI opening."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from ..storage_format import StorageFormatError


def create_tui_app(
    args: argparse.Namespace,
    tui_print: Callable[[str], None],
    has_console_message: Callable[[Exception], bool],
) -> object | None:
    from ..core.session import SessionError, SessionOwnedError
    from ..first_run import SetupRequired
    from ..tui.bootstrap import create_app
    from ..tui.first_run import SetupCancelled, guide
    from ..tui.stderr_capture import CaptureInstallError, start_capture, sys_isatty

    def require_prompt(_home) -> None:
        raise SessionError("without a terminal, use --print <prompt>")

    def prepare_interactive(home) -> None:
        from .process_name import ensure_darwin_process_name_after_admission

        ensure_darwin_process_name_after_admission(home)
        start_capture(home)

    interactive = sys_isatty()

    try:
        if interactive and (args.continue_session or args.resume is not None):
            tui_print("Loading session…")
        return create_app(args, guide=guide if interactive else None,
                          before_writers=prepare_interactive if interactive else require_prompt)
    except (SetupCancelled, SetupRequired):
        raise
    except CaptureInstallError as exc:
        tui_print(f"zeta: could not start TUI; stderr log unavailable: {exc.path}")
        return None
    except StorageFormatError:
        raise
    except SessionOwnedError as exc:
        if interactive and args.resume is not None and take_over_in_terminal(exc, tui_print):
            return create_tui_app(args, tui_print, has_console_message)
        tui_print(f"zeta: {exc}")
        return None
    except ValueError as exc:
        # SessionError lands here too; stderr goes to logs/tui-stderr while the TUI owns the terminal.
        tui_print(f"zeta: {exc}")
        return None
    except Exception as exc:
        if has_console_message(exc):
            raise
        from ..tui.loop_errors import log_tui_crash

        # The app and its session were not created.
        tui_print(f"zeta: crashed; details in {log_tui_crash(exc, None)}")
        return None


def take_over_in_terminal(exc: object, tui_print: Callable[[str], None]) -> bool:
    """`zeta --resume` of a session another host holds: offer the same take-over the web app uses.

    True once the holder let go and the lease is free; the caller opens the session again.
    """
    import asyncio
    import sys

    from ..core.session import env_home
    from ..upgrade import release

    session_id, pid = exc.session_id, exc.owner_pid
    if pid is None:
        return False
    home = env_home().resolve()
    presence = release.holder_presence(home, pid, session_id)
    if presence is None:
        return False  # headless, a child, recovery, or an older zeta: it cannot be asked
    surface = presence[0]
    where = "the browser" if surface == "serve" else "another terminal"
    tui_print(f"session {session_id[:8]} is open in {where} — take it over? [y/N]")
    if sys.stdin.readline().strip().lower() not in ("y", "yes"):
        return False
    try:
        outcome = asyncio.run(release.take_over(
            home, session_id, "now", lambda: release.lease_owner(home / "sessions", session_id),
            by="tui", window=10.0,
        ))
    except release.HolderUnreachable:
        return False
    if outcome.state == "released":
        return True
    release.clear(home, session_id)
    if outcome.let_go:
        tui_print("zeta: the other window let go; the session is not free yet, try again")
        return False
    reason = {"attached": "a client is using it", "busy": "it has work running"}.get(outcome.reason or "", "it did not answer")
    tui_print(f"zeta: {where} kept the session: {reason}; try again when it is idle")
    return False
