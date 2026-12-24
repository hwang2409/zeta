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
    from ..core.session import SessionError
    from ..first_run import SetupRequired
    from ..tui.bootstrap import create_app
    from ..tui.first_run import SetupCancelled, guide
    from ..tui.stderr_capture import CaptureInstallError, start_capture, sys_isatty

    def require_prompt(_home) -> None:
        raise SessionError("without a terminal, use --print <prompt>")

    def prepare_interactive(home) -> None:
        if not args.no_session:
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
