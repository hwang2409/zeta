"""Plain-text views of an upgrade plan and status, shared by the CLI, `/upgrade`, and docs."""

from __future__ import annotations

import re
from collections.abc import Iterable

OUT_OF_SCOPE = "a host outside this connection's read scope"


def _short(sha: str | None) -> str:
    return "unknown" if sha is None else sha[:12]


def _epoch(value: int | None) -> str:
    return "unknown" if value is None else str(value)


def target_moved(to_sha: str | None, blockers: tuple[str, ...] | list[str] = ()) -> str:
    """Why a reviewed target no longer matches the plan, in words."""
    if to_sha is not None:
        return f"the target is now {to_sha[:12]}"
    return "the target is unknown" + (f" ({'; '.join(blockers)})" if blockers else "")


def render_plan(plan: dict) -> str:
    """Shared by the CLI, `/upgrade`, and serve clients that want text."""
    lines = [f"upgrade plan for {plan['home']}",
             f"  code    {_short(plan['from_sha'])} -> {_short(plan['to_sha'])}"
             + ("  (dependencies change: tool reinstall)" if plan["dependencies_changed"] else ""),
             f"  epoch   {_epoch(plan['from_epoch'])} -> {_epoch(plan['to_epoch'])}",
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
    if attempt["parked"]:
        recreated = f" ({len(attempt['recreated'])} in a new pane)" if attempt["recreated"] else ""
        lines.append(f"  reopened {len(attempt['reopened'])} of {len(attempt['parked'])} closed hosts{recreated}")
    lines += [f"  fallback {item}" for item in attempt["failed"]]
    if attempt["log"]:
        lines.append(f"  log     {attempt['log']}")
    if value["steps"]:
        lines += ["  next", *(f"    {step}" for step in value["steps"])]
    return "\n".join(lines)


def scope_plan(plan: dict, visible: frozenset[str], own_pid: int) -> dict:
    """A plan as a scoped reader sees it: only hosts with a root in `visible` (and the
    reader's own `own_pid` server), only their visible roots, and no text naming the rest."""
    hosts, hidden = _scope_hosts(plan["hosts"], visible, own_pid)
    return {**plan, "hosts": hosts, "blockers": _redact(plan["blockers"], hidden)}


def scope_status(status: dict, visible: frozenset[str], own_pid: int) -> dict:
    attempt = status["attempt"]
    if attempt is None:
        return status
    hosts, hidden = _scope_hosts(attempt["hosts"], visible, own_pid)
    shown = {host["pid"] for host in hosts}
    error = attempt["error"] and "; ".join(_redact(attempt["error"].split("; "), hidden))
    return {**status, "steps": _redact(status["steps"], hidden, marker=False), "attempt": {
        **attempt, "hosts": hosts, "error": error, "failed": _redact(attempt["failed"], hidden, marker=False),
        "parked": [pid for pid in attempt["parked"] if pid in shown],
        "reopened": [pid for pid in attempt["reopened"] if pid in shown],
        "recreated": [pid for pid in attempt["recreated"] if pid in shown]}}


def _scope_hosts(hosts: list[dict], visible: frozenset[str], own_pid: int) -> tuple[list[dict], list[re.Pattern]]:
    shown, hidden = [], []
    for host in hosts:
        roots = [root for root in host["roots"] if root in visible]
        hidden += [re.compile(re.escape(root)) for root in host["roots"] if root not in visible]
        if roots or host["pid"] == own_pid:
            shown.append({**host, "roots": roots})
        else:
            hidden.append(re.compile(rf"\bpid {host['pid']}\b"))
    return shown, hidden


def _redact(texts: Iterable[str], hidden: list[re.Pattern], *, marker: bool = True) -> list[str]:
    texts = list(texts)
    kept = [text for text in texts if not any(pattern.search(text) for pattern in hidden)]
    return kept if len(kept) == len(texts) or not marker else [*kept, OUT_OF_SCOPE]
