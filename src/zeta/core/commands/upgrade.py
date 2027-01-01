"""`/upgrade`: plan, status, and a confirmed apply for this session's home (TUI and serve)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from .slash_registry import (
    ServeSlash,
    SlashCommand,
    SlashCommandRegistry,
    SlashSurface,
    delegate,
)

USAGE = "use /upgrade, /upgrade status, /upgrade apply, or /upgrade apply <target sha>"
_CONFIRM = re.compile(r"apply ([0-9a-f]{7,40})")


def _mutates(args: str) -> bool:
    return _CONFIRM.fullmatch(args.strip()) is not None


def _reads(args: str) -> bool:
    # Only the read forms run beside a busy turn; anything else waits like any other command.
    return args.strip() in ("", "plan", "status", "apply")


def register_upgrade(registry: SlashCommandRegistry, home: str | Path | None) -> None:
    description = "upgrade this home and install to origin/main, reopening every session; /upgrade status"
    serve = ServeSlash(mutates=_mutates, runs_while_busy=_reads)
    if registry.surface is SlashSurface.SERVE:
        # Serve cuts every view to the connection's read scope, which only its session holds.
        registry.register(SlashCommand.loop_safe(
            "upgrade", delegate("slash_upgrade", strip=True), description, serve=serve,
            reason="awaits the scoped upgrade read on a worker thread"))
        return

    def prepare(_session: object, args: str) -> tuple[str, str]:
        from ..session import env_home

        return str(Path(home).expanduser() if home else env_home()), args.strip()

    registry.register(SlashCommand.worker("upgrade", prepare, run_upgrade, None, description, serve=serve))


def _whole(view: dict, *, status: bool = False) -> dict:
    del status
    return view


def run_upgrade(inputs: tuple[str, str], view: Callable[..., dict] = _whole) -> str:
    """Worker thread: Git, disk, and record reads, then a detached coordinator for apply.

    ``view`` cuts a plan (or, with ``status=True``, a status) to what the caller may read.
    """
    from ...upgrade import coordinator
    from ...upgrade.report import render_plan, render_status, target_moved

    home, args = Path(inputs[0]), inputs[1]
    try:
        if args in ("", "plan"):
            return render_plan(view(coordinator.plan(home).to_json()))
        if args == "status":
            return render_status(view(coordinator.status(home), status=True))
        if args == "apply":
            plan = coordinator.plan(home)
            text = render_plan(view(plan.to_json()))
            if plan.blockers or plan.up_to_date:
                return text
            return f"{text}\nconfirm with /upgrade apply {plan.to_sha[:12]}"
        if (confirmed := _CONFIRM.fullmatch(args)) is None:
            return f"upgrade unchanged: {USAGE}"
        plan = coordinator.plan(home, fetch=False)
        shown = view(plan.to_json())
        if plan.to_sha is None or not plan.to_sha.startswith(confirmed[1]):
            return f"upgrade unchanged: {target_moved(plan.to_sha, shown['blockers'])}; run /upgrade apply again"
        if plan.blockers or plan.up_to_date:
            return render_plan(shown)
        coordinator.spawn_apply(home, plan.to_sha)
    except (coordinator.UpgradeError, OSError) as exc:
        return f"upgrade unavailable: {exc}"
    return (f"upgrade to {plan.to_sha[:12]} started: each session reopens there once its work finishes "
            "· /upgrade status")
