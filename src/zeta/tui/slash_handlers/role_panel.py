"""`/role`: this project's durable roles, and a foreground takeover of one.

Reads run in `asyncio.to_thread`. `/role <id>` opens the role through the same
bootstrap as `zeta --role <id>` (a foreground open that may take it over), then
swaps this window to it the way a first-screen resume pick does.
"""

from __future__ import annotations

import asyncio
import re

_HEX = re.compile(r"[0-9a-f]{32}")


def role_lines(registry, sessions, project_id: str | None, own_root: str | None) -> str:
    """The `/role` listing: one line per role with its host, then its bounded brief header."""
    from ...durable_roles import RoleError, read_roles
    from ...durable_roles.host import role_holder

    if project_id is None or registry is None:
        return "roles: this session has no project"
    try:
        roles = read_roles(registry, project_id)
    except (RoleError, OSError) as exc:
        return f"roles unavailable: {exc}"
    if not roles:
        return "roles: none in this project · start one with zeta --role <id> --new"
    lines = []
    for record in sorted(roles.values(), key=lambda item: item.role_id):
        root = record.current_root
        host = "this window" if root == own_root else (role_holder(sessions, root) or "no host")
        lanes = sum(lane.lead is not None or bool(lane.queue) for lane in record.lanes)
        lines.append(
            f"role {record.role_id} · generation {record.generation} · root {root[:8]} · "
            f"{lanes} live lanes · {host}"
        )
    lines.append("take one over: /role <role-id>")
    return "\n".join(lines)


class RolePanelMixin:
    """Serve `/role` in the TUI; serve clients use `state_roles` and `role_open`."""

    async def slash_role(self, args: str) -> str:
        target = args.strip()
        loop = self.loop
        store = loop.store
        if not target:
            return await asyncio.to_thread(
                role_lines, loop.project_registry, store.session_dir.parent, loop.root_project_id, store.session_id,
            )
        if _HEX.fullmatch(target) is None:
            return "role unchanged: /role takes a 32-character role id"
        if self.active or self.pending_approvals:
            return "role unchanged: cannot switch while a turn or approval is active"
        opener = self.resume_choices.role_opener
        if opener is None:
            return "role unchanged: this window cannot open another session"
        try:
            opened = await asyncio.to_thread(opener, target)
        except Exception as exc:  # noqa: BLE001 - any failure keeps this session
            return f"role {target} not opened: {exc}"
        self.resume_choices.opened = opened
        self.request_exit()
        return f"opening role {target}..."
