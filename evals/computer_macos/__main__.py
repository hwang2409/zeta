"""CLI entry point for the macOS computer-use everyday-task suite."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .desktop import DesktopBusyError, DesktopController, PreflightError
from .run import (
    DEFAULT_BUSY_WAIT_S,
    DEFAULT_MAX_TURNS,
    DEFAULT_MAX_WEEK_PCT,
    DEFAULT_MODEL,
    DEFAULT_TASK_TIMEOUT_S,
    SuiteConfig,
    default_account_home,
    default_fixture_root,
    default_runs_root,
    default_zeta_bin,
    parse_account_id,
    run_suite,
    zeta_supports_account_flag,
)
from .tasks import TASKS, select_tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.computer_macos",
        description="Run the macOS everyday-task computer-use evaluation suite.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="list available evaluation tasks")
    list_parser.add_argument("--json", dest="as_json", action="store_true")

    preflight_parser = subparsers.add_parser(
        "preflight", help="verify computer-use helper readiness"
    )
    preflight_parser.add_argument("--json", dest="as_json", action="store_true")
    preflight_parser.add_argument(
        "--busy-wait",
        type=float,
        default=0.0,
        help="seconds to wait if the helper lease is busy (default: 0)",
    )

    run_parser = subparsers.add_parser("run", help="run selected evaluation tasks")
    run_parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="task id to run (repeatable; defaults to all default-enabled tasks)",
    )
    run_parser.add_argument("--model", default=DEFAULT_MODEL)
    run_parser.add_argument(
        "--accounts",
        default=None,
        help=(
            "optional comma-separated provider:label accounts to rotate across "
            "(requires top-level `zeta --account` CLI support; omit to use the "
            "account store default without --account)"
        ),
    )
    run_parser.add_argument(
        "--max-week-pct",
        type=float,
        default=DEFAULT_MAX_WEEK_PCT,
        help="skip accounts at or above this cached 7d/7d-opus percent (default: 80)",
    )
    run_parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    run_parser.add_argument(
        "--task-timeout", type=float, default=DEFAULT_TASK_TIMEOUT_S
    )
    run_parser.add_argument("--busy-wait", type=float, default=DEFAULT_BUSY_WAIT_S)
    run_parser.add_argument("--trials", type=int, default=1)
    run_parser.add_argument("--fixture-root", type=Path, default=None)
    run_parser.add_argument("--runs-root", type=Path, default=None)
    run_parser.add_argument("--account-home", type=Path, default=None)
    run_parser.add_argument("--run-id", default=None)
    return parser


def _cmd_list(as_json: bool) -> int:
    rows = [
        {
            "id": task.id,
            "category": task.category,
            "apps": list(task.apps),
            "panel": task.panel,
            "osworld_analog": task.osworld_analog,
            "default_enabled": task.default_enabled,
        }
        for task in TASKS
    ]
    if as_json:
        print(json.dumps(rows, indent=2))
        return 0
    for row in rows:
        flags = []
        if row["panel"]:
            flags.append("panel")
        if not row["default_enabled"]:
            flags.append("off")
        suffix = f" [{' '.join(flags)}]" if flags else ""
        print(f"{row['id']} ({row['category']}) apps={','.join(row['apps'])}{suffix}")
    return 0


def _cmd_preflight(as_json: bool, busy_wait: float) -> int:
    desktop = DesktopController()
    try:
        result = desktop.preflight(busy_wait_s=busy_wait)
    except (DesktopBusyError, PreflightError) as exc:
        if as_json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"preflight failed: {exc}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps({"ok": True, "status": result.status}, indent=2))
    else:
        print("preflight ok")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.trials < 1 or args.max_turns < 1 or args.task_timeout <= 0:
        raise ValueError("trials, max-turns, and task-timeout must be positive")
    if not 0 < args.max_week_pct <= 100:
        raise ValueError("max-week-pct must be in (0, 100]")
    tasks = tuple(select_tasks(args.tasks))
    accounts = (
        tuple(parse_account_id(part) for part in args.accounts.split(",") if part.strip())
        if args.accounts
        else ()
    )
    if accounts and not zeta_supports_account_flag(default_zeta_bin()):
        raise ValueError(
            "--accounts requires top-level `--account` support in the installed zeta CLI "
            "(omit --accounts to use the account store default)"
        )
    config = SuiteConfig(
        tasks=tasks,
        model=args.model,
        accounts=accounts,
        max_week_pct=args.max_week_pct,
        max_turns=args.max_turns,
        task_timeout_s=args.task_timeout,
        busy_wait_s=args.busy_wait,
        trials=args.trials,
        fixture_root=args.fixture_root or default_fixture_root(),
        runs_root=args.runs_root or default_runs_root(),
        account_home=args.account_home or default_account_home(),
        run_id=args.run_id,
    )
    try:
        summary = run_suite(config)
    except KeyboardInterrupt:
        return 130
    print(summary["one_line"])
    failed = summary["total"] - summary["passed"] - summary.get("skipped", 0)
    return 0 if summary["status"] == "completed" and failed == 0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list(args.as_json)
    if args.command == "preflight":
        return _cmd_preflight(args.as_json, args.busy_wait)
    if args.command == "run":
        try:
            return _cmd_run(args)
        except (ValueError, RuntimeError, PreflightError, DesktopBusyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
