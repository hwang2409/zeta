"""CLI subcommand for foreground resident relay sessions."""

from __future__ import annotations

import argparse
import json
import sys

_EXIT_USAGE = 2
_DISALLOWED_ROOT_FLAGS = (
    ("provider", "--provider"),
    ("model", "--model"),
    ("continue_session", "--continue"),
    ("resume", "--resume"),
    ("no_session", "--no-session"),
    ("force_provider", "--force-provider"),
    ("verbose", "--verbose"),
    ("yolo", "--yolo/--no-yolo"),
    ("auto_memory", "--auto-memory/--no-auto-memory"),
    ("token_budget", "--token-budget"),
    ("tools", "--tools"),
    ("disallowed_tools", "--disallowed-tools"),
    ("require_tools", "--require-tools"),
    ("allow_hooks", "--allow-hooks"),
    ("max_turns", "--max-turns"),
    ("prompt", "--print"),
    ("system_prompt", "--system-prompt"),
    ("append_system_prompt", "--append-system-prompt"),
)


def add_resident_parser(commands: argparse._SubParsersAction) -> None:
    resident = commands.add_parser(
        "resident", help="run or inspect a foreground resident relay session"
    )
    subcommands = resident.add_subparsers(dest="resident_action", required=True)
    run_parser = subcommands.add_parser(
        "run",
        help="open an exact top-level project session and maintain relay presence in the foreground",
    )
    run_parser.add_argument(
        "--session",
        required=True,
        metavar="SESSION_ID",
        help="exact 32-hex existing top-level project session ID",
    )
    run_parser.add_argument(
        "--project",
        required=True,
        metavar="PROJECT_ID",
        help="exact registered project ID owning the session",
    )
    handoff = run_parser.add_mutually_exclusive_group()
    handoff.add_argument("--launcher-handoff", help=argparse.SUPPRESS)
    handoff.add_argument("--launcher-pane-handoff", help=argparse.SUPPRESS)
    run_parser.set_defaults(resident_handler=run_resident_cli)

    health_parser = subcommands.add_parser(
        "health",
        help="print the derived health snapshot JSON for an exact resident session",
    )
    health_parser.add_argument(
        "--session",
        required=True,
        metavar="SESSION_ID",
        help="exact 32-hex resident session ID",
    )
    health_parser.set_defaults(resident_handler=health_resident_cli)


def _rejected_root_flag(args: argparse.Namespace) -> str | None:
    for attr, flag in _DISALLOWED_ROOT_FLAGS:
        value = getattr(args, attr, None)
        if value not in (None, False):
            return flag
    if getattr(args, "format", "text") != "text":
        return "--format"
    return None


def run_resident_cli(args: argparse.Namespace) -> int:
    """Execute ``zeta resident run`` with exact exits, no stdin reads, and no stdout output."""
    if (rejected := _rejected_root_flag(args)) is not None:
        print(
            f"zeta resident run: root flag {rejected} is not allowed with resident run",
            file=sys.stderr,
        )
        return _EXIT_USAGE

    import asyncio
    from contextlib import ExitStack

    from ..core.session import env_home
    from ..orchestrator_launcher.bootstrap import inherited_handoff, pane_handoff
    from ..resident import (
        EXIT_SIGINT,
        EXIT_STORAGE_EPOCH,
        EXIT_STORAGE_OR_RUNTIME_ERROR,
        ResidentSession,
        ResidentStartupError,
    )
    from ..storage_format import StorageFormatError

    async def _run_resident_async() -> int:
        with ExitStack() as stack:
            handoff = (None if args.launcher_handoff is None else
                       stack.enter_context(inherited_handoff(args.launcher_handoff)))
            if args.launcher_pane_handoff is not None:
                handoff = stack.enter_context(pane_handoff(args.launcher_pane_handoff))
            session = await ResidentSession.open(
                env_home(),
                session_id=args.session,
                project_id=args.project,
                _launcher_handoff=handoff,
            )
        outcome = await session.run()
        if outcome.reason is not None:
            print(f"zeta resident run: {outcome.reason}", file=sys.stderr)
        return outcome.exit_code

    try:
        return asyncio.run(_run_resident_async())
    except ResidentStartupError as exc:
        print(f"zeta resident run: {exc}", file=sys.stderr)
        return exc.exit_code
    except StorageFormatError as exc:
        print(f"zeta resident run: {exc}", file=sys.stderr)
        return EXIT_STORAGE_EPOCH
    except KeyboardInterrupt:
        return EXIT_SIGINT
    except Exception as exc:  # noqa: BLE001 - map unexpected fatal runtime errors cleanly
        print(f"zeta resident run: fatal error ({type(exc).__name__})", file=sys.stderr)
        return EXIT_STORAGE_OR_RUNTIME_ERROR


def health_resident_cli(args: argparse.Namespace) -> int:
    """Execute ``zeta resident health`` and print one compact full JSON object."""
    if (rejected := _rejected_root_flag(args)) is not None:
        print(
            f"zeta resident health: root flag {rejected} is not allowed with resident health",
            file=sys.stderr,
        )
        return _EXIT_USAGE

    from ..core.session import env_home
    from ..resident import (
        EXIT_OK,
        EXIT_SESSION_INVALID,
        ResidentHealthError,
        read_resident_health,
    )

    try:
        health = read_resident_health(env_home(), args.session)
    except ResidentHealthError as exc:
        print(f"zeta resident health: {exc}", file=sys.stderr)
        return EXIT_SESSION_INVALID
    print(
        json.dumps(
            health.to_dict(),
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=True,
        )
    )
    return EXIT_OK


__all__ = ["add_resident_parser", "health_resident_cli", "run_resident_cli"]
