"""Shared plain-text slash renderer for ``/fleet`` across TUI and serve."""

from __future__ import annotations

from pathlib import Path

from ..machine_identity import MachineIdError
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
        status = "no active roots in this page; more candidates available" if snapshot.next_cursor else "no active roots"
        return f"fleet: {status} (machine {snapshot.machine_id[:12]}{host})"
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
        lines.append("  ... more candidates available via fleet.list")
    return "\n".join(lines)


def run_fleet_slash(
    home: Path,
    args: str,
    *,
    current_session_id: str | None = None,
) -> str:
    """Shared off-loop handler for TUI and serve ``/fleet [list]``."""
    tokens = args.split()
    if tokens and tokens != ["list"]:
        return _FLEET_USAGE
    try:
        snapshot = list_active_fleet_roots(home)
    except (FleetPresenceError, MachineIdError) as exc:
        return f"fleet unavailable: {exc}"
    return format_fleet_list(snapshot, current_session_id=current_session_id)


__all__ = ["format_fleet_list", "run_fleet_slash"]
