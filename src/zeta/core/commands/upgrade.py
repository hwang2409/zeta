"""`/upgrade`: plan, status, and a confirmed apply for this session's home (TUI and serve)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from .slash_registry import ServeSlash, SlashCommand, SlashCommandRegistry

# Blocking: cut a plan (False) or status (True) view to the caller's read scope.
type Scope = Callable[[dict, bool], dict]

USAGE = "use /upgrade, /upgrade status, /upgrade apply, or /upgrade apply <target sha>"
_CONFIRM = re.compile(r"apply ([0-9a-f]{7,40})")


def _mutates(args: str) -> bool:
    return _CONFIRM.fullmatch(args.strip()) is not None


def _reads(args: str) -> bool:
    # Only the read forms run beside a busy turn; anything else waits like any other command.
    return args.strip() in ("", "plan", "status", "apply")


def register_upgrade(registry: SlashCommandRegistry, home: str | Path | None) -> None:
    def prepare(session: object, args: str) -> tuple[str, str, Scope | None]:
        from ..session import env_home

        # A serve connection sees only its read scope; the local TUI owns the home and sees every host.
        scope = getattr(session, "upgrade_scope", None)
        return str(Path(home).expanduser() if home else env_home()), args.strip(), None if scope is None else scope()

    registry.register(SlashCommand.worker(
        "upgrade", prepare, run_upgrade, None,
        "upgrade this home and install to origin/main, reopening every session; /upgrade status",
        serve=ServeSlash(mutates=_mutates, runs_while_busy=_reads),
    ))


def run_upgrade(inputs: tuple[str, str, Scope | None]) -> str:
    """Worker thread: Git, disk, and record reads, then a detached coordinator for apply."""
    from ...upgrade import coordinator
    from ...upgrade.report import render_plan, render_status, target_moved

    home, args, scope = Path(inputs[0]), inputs[1], inputs[2] or (lambda view, status: view)
    try:
        if args in ("", "plan"):
            return render_plan(scope(coordinator.plan(home).to_json(), False))
        if args == "status":
            return render_status(scope(coordinator.status(home), True))
        if args == "apply":
            plan = coordinator.plan(home)
            text = render_plan(scope(plan.to_json(), False))
            if plan.blockers or plan.up_to_date:
                return text
            return f"{text}\nconfirm with /upgrade apply {plan.to_sha[:12]}"
        if (confirmed := _CONFIRM.fullmatch(args)) is None:
            return f"upgrade unchanged: {USAGE}"
        plan = coordinator.plan(home, fetch=False)
        view = scope(plan.to_json(), False)
        if plan.to_sha is None or not plan.to_sha.startswith(confirmed[1]):
            return f"upgrade unchanged: {target_moved(plan.to_sha, view['blockers'])}; run /upgrade apply again"
        if plan.blockers or plan.up_to_date:
            return render_plan(view)
        coordinator.spawn_apply(home, plan.to_sha)
    except (coordinator.UpgradeError, OSError) as exc:
        return f"upgrade unavailable: {exc}"
    return (f"upgrade to {plan.to_sha[:12]} started: each session reopens there once its work finishes "
            "· /upgrade status")
