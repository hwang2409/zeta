"""Shared plain-text slash renderer for ``/fleet`` across TUI and serve."""

from __future__ import annotations

from pathlib import Path

from ..machine_identity import MachineIdError
from ..read_page import InvalidParams
from .presence import FleetListSnapshot, FleetPresenceError, list_active_fleet_roots

_FLEET_USAGE = "usage: /fleet [list [cursor]]"


def format_fleet_list(
    snapshot: FleetListSnapshot,
    *,
    current_session_id: str | None = None,
) -> str:
    """Render active fleet roots cleanly for both TUI and serve ``/fleet``."""
    host = f" ({snapshot.hostname})" if snapshot.hostname else ""
    count = len(snapshot.items)
    if count:
        noun = "root" if count == 1 else "roots"
        status = f"{count} active {noun}"
    else:
        status = "no active roots in this page" if snapshot.next_cursor else "no active roots"
    lines = [f"fleet: {status} (machine {snapshot.machine_id[:12]}{host})"]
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
        lines.extend(("more candidates available; run:", f"/fleet list {snapshot.next_cursor}"))
    return "\n".join(lines)


_FLEET_TUI_USAGE = "usage: /fleet [list [cursor]] | /fleet send <session-id>[@<activation-id>] <text>"


def run_fleet_slash(
    home: Path,
    args: str,
    *,
    current_session_id: str | None = None,
    allow_send: bool = False,
    home_epoch: int | None = None,
) -> str:
    """Shared off-loop handler for fleet list in TUI and serve, and fleet send in TUI."""
    stripped = args.strip()
    head, _, rest = stripped.partition(" ")
    if head == "send":
        if not allow_send:
            return "fleet send is only available in the local TUI; use fleet.send over serve"
        from .send_slash import run_fleet_send_slash

        return run_fleet_send_slash(home, rest, home_epoch=home_epoch)
    tokens = stripped.split()
    if tokens and (tokens[0] != "list" or len(tokens) > 2):
        return _FLEET_TUI_USAGE if allow_send else _FLEET_USAGE
    try:
        snapshot = list_active_fleet_roots(home, cursor=tokens[1] if len(tokens) == 2 else None)
    except InvalidParams as exc:
        return f"fleet: {exc}\n{_FLEET_USAGE}"
    except (FleetPresenceError, MachineIdError) as exc:
        return f"fleet unavailable: {exc}"
    return format_fleet_list(snapshot, current_session_id=current_session_id)


__all__ = ["format_fleet_list", "run_fleet_slash"]
