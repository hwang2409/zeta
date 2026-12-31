"""`zeta upgrade plan|apply|status`: the local upgrade coordinator's command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ...upgrade import coordinator


def add_upgrade_parser(commands: argparse._SubParsersAction) -> None:
    upgrade = commands.add_parser(
        "upgrade", help="move this home and its install to origin/main, keeping every session",
        description=("drain every zeta host on this home, back up the home, move the install to "
                     "origin/main, advance the stored format, and reopen the same sessions"),
    )
    actions = upgrade.add_subparsers(dest="upgrade_action", required=True)
    for name, text in (("plan", "show what an upgrade would do now"),
                       ("status", "show the current or last upgrade and any recovery steps")):
        parser = actions.add_parser(name, help=text)
        parser.add_argument("--json", action="store_true", help="print JSON")
    apply = actions.add_parser("apply", help="run an upgrade now")
    apply.add_argument("--target", metavar="SHA", help="the reviewed target commit; skips the prompt")
    upgrade.set_defaults(upgrade_handler=run)


def _home() -> Path:
    from ...core.session import env_home

    return env_home()


def run(args: argparse.Namespace) -> int:
    try:
        if args.upgrade_action == "plan":
            plan = coordinator.plan(_home())
            print(json.dumps(plan.to_json(), indent=2) if args.json else render_plan(plan.to_json()))
            return 0 if not plan.blockers else 1
        if args.upgrade_action == "status":
            value = coordinator.status(_home())
            print(json.dumps(value, indent=2) if args.json else render_status(value))
            return 0
        journal = coordinator.apply(_home(), target=args.target, confirm=_confirm, say=_say)
    except coordinator.UpgradeError as exc:
        print(f"zeta upgrade: {exc}", file=sys.stderr)
        return 2
    if journal is None:
        print("zeta upgrade: already up to date")
        return 0
    print(render_status(coordinator.status(_home())))
    return 0 if journal.state == "done" else 1


def _say(step: str) -> None:
    print(f"zeta upgrade: {step}", file=sys.stderr, flush=True)


def _confirm(plan: coordinator.Plan) -> bool:
    print(render_plan(plan.to_json()))
    if not sys.stdin.isatty():
        print("zeta upgrade: pass --target <sha> to confirm without a terminal", file=sys.stderr)
        return False
    return input("apply this upgrade? [y/N] ").strip().lower() in {"y", "yes"}


def _short(sha: str | None) -> str:
    return "-" if sha is None else sha[:12]


def render_plan(plan: dict) -> str:
    """Shared by the CLI, `/upgrade`, and serve clients that want text."""
    lines = [f"upgrade plan for {plan['home']}",
             f"  code    {_short(plan['from_sha'])} -> {_short(plan['to_sha'])}"
             + ("  (dependencies change: tool reinstall)" if plan["dependencies_changed"] else ""),
             f"  epoch   {plan['from_epoch']} -> {plan['to_epoch']}",
             (f"  backup  {plan['backup_bytes'] / (1 << 30):.1f} GiB of home data; "
              f"{plan['free_bytes'] / (1 << 30):.1f} GiB free (keeps {plan['free_floor_bytes'] >> 30} GiB)")]
    if plan["hosts"]:
        lines.append("  hosts")
        for host in plan["hosts"]:
            roots = ", ".join(host["roots"]) or "no sessions"
            state = "idle, can drain now" if host["idle"] else "busy, waits for its work to finish"
            lines.append(f"    {host['surface']} pid {host['pid']}: {roots} ({state})")
    else:
        lines.append("  hosts   none running; offline upgrade")
    lines += [f"  note    {note}" for note in plan["notes"]]
    if plan["blockers"]:
        lines += ["  blocked", *(f"    - {item}" for item in plan["blockers"])]
    elif plan["up_to_date"]:
        lines.append("  already up to date")
    else:
        lines.append(f"  ready: zeta upgrade apply --target {plan['to_sha']}")
    return "\n".join(lines)


def render_status(value: dict) -> str:
    attempt = value["attempt"]
    if attempt is None:
        return "no upgrade has run on this home" + (" (one is starting)" if value["running"] else "")
    lines = [f"upgrade {attempt['attempt_id'][:8]}: {value['state']}" + (" (running)" if value["running"] else ""),
             f"  code    {_short(attempt['from_sha'])} -> {_short(attempt['to_sha'])}",
             f"  epoch   {attempt['from_epoch']} -> {attempt['to_epoch']}",
             f"  step    {attempt['step']}"]
    if attempt["backup"]:
        lines.append(f"  backup  {attempt['backup']}")
    if attempt["error"]:
        lines.append(f"  reason  {attempt['error']}")
    if attempt["hosts"]:
        lines.append(f"  reopened {len(attempt['reopened'])} of {len(attempt['hosts'])} hosts")
    if value["steps"]:
        lines += ["  next", *(f"    {step}" for step in value["steps"])]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """The detached coordinator that `/upgrade apply` and serve `upgrade_apply` start."""
    parser = argparse.ArgumentParser(prog="zeta")
    add_upgrade_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["upgrade", *(sys.argv[1:] if argv is None else argv)])
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
