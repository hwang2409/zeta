"""CLI subcommands for fleet CI observation."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
from typing import IO

_EXIT_USAGE = 2
_MAX_PR = 2**63 - 1
_MIN_POLL_SECONDS = 60.0
_MIN_RATE_LIMIT_SECONDS = 300.0
_MAX_SLEEP_SECONDS = 86_400.0
_DEFAULT_DEADLINE_MINUTES = 60.0
_MAX_DEADLINE_MINUTES = 240.0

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


class _WatchInterrupted(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"stopped by signal {signum}")
        self.signum = signum


def _positive_pr(raw: str) -> int:
    if not raw.isdigit():
        raise argparse.ArgumentTypeError("PR number must be a positive integer")
    value = int(raw)
    if not 1 <= value <= _MAX_PR:
        raise argparse.ArgumentTypeError("PR number out of range")
    return value


def _bounded_float(raw: str, *, name: str, minimum: float, maximum: float, strict_min: bool = False) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be a number") from exc
    too_low = value <= minimum if strict_min else value < minimum
    if not math.isfinite(value) or too_low or value > maximum:
        op = ">" if strict_min else ">="
        raise argparse.ArgumentTypeError(f"{name} must be {op} {minimum:g} and <= {maximum:g}")
    return value


def _poll_seconds(raw: str) -> float:
    return _bounded_float(
        raw,
        name="--poll-seconds",
        minimum=_MIN_POLL_SECONDS,
        maximum=_MAX_SLEEP_SECONDS,
    )


def _rate_limit_seconds(raw: str) -> float:
    return _bounded_float(
        raw,
        name="--rate-limit-seconds",
        minimum=_MIN_RATE_LIMIT_SECONDS,
        maximum=_MAX_SLEEP_SECONDS,
    )


def _deadline_minutes(raw: str) -> float:
    return _bounded_float(
        raw,
        name="--deadline-minutes",
        minimum=0.0,
        maximum=_MAX_DEADLINE_MINUTES,
        strict_min=True,
    )


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    fleet = commands.add_parser("fleet", help="fleet CI observation commands")
    subcommands = fleet.add_subparsers(dest="fleet_action", required=True)
    watch_ci = subcommands.add_parser(
        "watch-ci",
        help="watch one PR head and publish typed CI snapshots to a child's ledger",
        description=(
            "Poll one GitHub pull request head through the existing gh CLI and "
            "publish typed check-run and legacy commit status snapshots via zeta.fleet_board. "
            "Exit 0 requires the main merge gate's required checks and, for a macos-labeled PR, "
            "same-head macOS coverage. Unavailable readiness metadata is not a pass."
        ),
        allow_abbrev=False,
    )
    watch_ci.add_argument("--repo", required=True, metavar="OWNER/REPO", help="GitHub repository (OWNER/REPO)")
    watch_ci.add_argument("--pr", required=True, type=_positive_pr, metavar="N", help="pull request number")
    watch_ci.add_argument("--root", required=True, metavar="ROOT", help="exact local root session ID")
    watch_ci.add_argument("--child", required=True, metavar="CHILD", help="exact local child instance ID")
    watch_ci.add_argument("--head", required=True, metavar="SHA", help="expected full commit SHA")
    watch_ci.add_argument(
        "--poll-seconds",
        type=_poll_seconds,
        default=_MIN_POLL_SECONDS,
        metavar="SECONDS",
        help="seconds between polls (minimum: 60, default: 60)",
    )
    watch_ci.add_argument(
        "--rate-limit-seconds",
        type=_rate_limit_seconds,
        default=_MIN_RATE_LIMIT_SECONDS,
        metavar="SECONDS",
        help="minimum backoff seconds on GitHub rate limits (minimum: 300, default: 300)",
    )
    watch_ci.add_argument(
        "--deadline-minutes",
        type=_deadline_minutes,
        default=_DEFAULT_DEADLINE_MINUTES,
        metavar="MINUTES",
        help="maximum total watch duration in minutes (default: 60, max: 240)",
    )


def _rejected_root_flag(args: argparse.Namespace) -> str | None:
    for attr, flag in _DISALLOWED_ROOT_FLAGS:
        value = getattr(args, attr, None)
        if value not in (None, False):
            return flag
    if getattr(args, "format", "text") != "text":
        return "--format"
    return None


def _run_watch_ci(
    args: argparse.Namespace,
    *,
    stdout: IO[str],
    stderr: IO[str],
) -> int:
    if (rejected := _rejected_root_flag(args)) is not None:
        print(
            f"zeta fleet watch-ci: root flag {rejected} is not allowed with fleet watch-ci",
            file=stderr,
        )
        return _EXIT_USAGE

    from ..core.session import SessionError, env_home
    from ..fleet_board import CiScope
    from ..fleet_board.watch_ci import (
        EXIT_DUPLICATE,
        EXIT_INCOMPLETE,
        EXIT_USAGE,
        DuplicateWatcherError,
        watch_ci,
    )

    try:
        scope = CiScope(args.root, args.child, args.repo, args.pr, args.head)
    except ValueError as exc:
        print(f"zeta fleet watch-ci: {exc}", file=stderr)
        return EXIT_USAGE

    previous_sigterm = None
    previous_sigint = None
    installed = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum: int, _frame: object) -> None:
        raise _WatchInterrupted(signum)

    if installed:
        previous_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
        previous_sigint = signal.signal(signal.SIGINT, _handle_signal)
    try:
        result = watch_ci(
            env_home(),
            scope,
            poll_seconds=args.poll_seconds,
            rate_limit_seconds=args.rate_limit_seconds,
            deadline_minutes=args.deadline_minutes,
        )
    except DuplicateWatcherError as exc:
        print(f"zeta fleet watch-ci: {exc}", file=stderr)
        return EXIT_DUPLICATE
    except (SessionError, FileNotFoundError, ValueError, OverflowError) as exc:
        print(f"zeta fleet watch-ci: {exc}", file=stderr)
        return EXIT_USAGE
    except (TimeoutError, OSError) as exc:
        print(f"zeta fleet watch-ci: {exc}", file=stderr)
        return EXIT_INCOMPLETE
    except _WatchInterrupted as exc:
        print(f"zeta fleet watch-ci: stopped by signal {exc.signum}", file=stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        return 130
    finally:
        if installed:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)

    print(
        json.dumps(
            result.to_dict(),
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=True,
        ),
        file=stdout,
    )
    if result.exit_code != 0 and result.reason is not None:
        print(f"zeta fleet watch-ci: {result.outcome}: {result.reason}", file=stderr)
    return result.exit_code


def run(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    if args.fleet_action == "watch-ci":
        return _run_watch_ci(args, stdout=out, stderr=err)
    print(f"zeta fleet: unknown action {args.fleet_action!r}", file=err)
    return _EXIT_USAGE


__all__ = ["add_subcommand", "run"]
