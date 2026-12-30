"""Shared plain-text slash renderer for ``/fleet`` across TUI and serve."""

from __future__ import annotations

from pathlib import Path

from .machine import FleetMachineIdError
from .presence import FleetListSnapshot, FleetPresenceError, list_active_fleet_roots

_FLEET_USAGE = "usage: /fleet [list]"


def format_fleet_list(
    snapshot: FleetListSnapshot,
    *,
    current_session_id: str | None = None,
) -> str:
    """Render active fleet roots cleanly for both TUI and serve ``/fleet``."""
    host = f" ({snapshot.hostname})" if snapshot.hostname else ""
    count = len(snapshot.items)
    if count == 0:
        return f"fleet: no active roots (machine {snapshot.machine_id[:12]}{host})"
    noun = "root" if count == 1 else "roots"
    lines = [f"fleet: {count} active {noun} (machine {snapshot.machine_id[:12]}{host})"]
    for item in snapshot.items:
        marker = (
            " (this)"
            if current_session_id is not None and item.session_id == current_session_id
            else ""
        )
        project = item.project_id if item.project_id is not None else "none"
        name_part = f" name={item.name}" if item.name else ""
        lines.append(
            f"  {item.session_id}{marker} role={item.role} project={project} "
            f"surface={item.surface} activation={item.activation_id[:12]}{name_part}"
        )
    if snapshot.next_cursor is not None:
        lines.append("  ... more active roots available")
    return "\n".join(lines)


_FLEET_TUI_USAGE = "usage: /fleet [list|send <session-id>[@<activation-id>] <text>]"


def run_fleet_slash(
    home: Path,
    args: str,
    *,
    current_session_id: str | None = None,
    allow_send: bool = False,
    home_epoch: int | None = None,
) -> str:
    """Shared off-loop handler for TUI ``/fleet [list|send ...]`` and serve ``/fleet [list]``."""
    stripped = args.strip()
    head, _, rest = stripped.partition(" ")
    if head == "send":
        if not allow_send:
            return "fleet send is only available in the local TUI; use fleet.send over serve"
        from .send_slash import run_fleet_send_slash

        return run_fleet_send_slash(home, rest, home_epoch=home_epoch)
    tokens = stripped.split()
    if tokens and tokens != ["list"]:
        return _FLEET_TUI_USAGE if allow_send else _FLEET_USAGE
    try:
        snapshot = list_active_fleet_roots(home)
    except (FleetPresenceError, FleetMachineIdError) as exc:
        return f"fleet unavailable: {exc}"
    return format_fleet_list(snapshot, current_session_id=current_session_id)


__all__ = ["format_fleet_list", "run_fleet_slash"]
