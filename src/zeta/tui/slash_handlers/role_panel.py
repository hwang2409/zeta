"""`/role`: this project's durable roles, and a foreground takeover of one. `/lane`: its managed lanes.

Reads and lane commands run in `asyncio.to_thread`. `/role <name>` opens the role through the same
bootstrap as `zeta --role <name>` (a foreground open that may take it over), then
swaps this window to it the way a first-screen resume pick does.
"""

from __future__ import annotations

import asyncio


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
        return "roles: none in this project · start one with zeta --role <name> --new"
    lines = []
    for record in sorted(roles.values(), key=lambda item: item.role_id):
        root = record.current_root
        host = "this window" if root == own_root else (role_holder(sessions, root) or "no host")
        lanes = sum(lane.lead is not None or bool(lane.queue) for lane in record.lanes)
        lines.append(
            f"role {record.label} · generation {record.generation} · root {root[:8]} · "
            f"{lanes} live lanes · {host}"
        )
    lines.append("take one over: /role <name>")
    return "\n".join(lines)


_LANE_USAGE = (
    "usage: /lane · /lane hold|release|retry|skip <lane> · /lane queue <lane> <ticket>... · "
    "/lane create <name> <worktree> <ticket>..."
)


# `/lane <action> <lane> <words>...`: each action's adapter arguments from the words after the lane.
_LANE_ARGS = {
    "queue": lambda words: {"tickets": words},
    "skip": lambda words: {"ticket": words[0]} if words else {},
}


def _lane_action(registry, sessions, project_id: str, role_id: str | None, words: list[str], rows) -> str:
    from ...durable_roles.lane_control import lane_line, run_lane_command

    action, rest = words[0], words[1:]
    if action == "create":
        if len(rest) < 2:
            return _LANE_USAGE
        args = {"name": rest[0], "worktree": rest[1], "tickets": rest[2:]}
        return lane_line(run_lane_command(registry, sessions, project_id, action="create", role_id=role_id, args=args))
    if not rest:
        return _LANE_USAGE
    matches = [row for row in rows if str(row["lane_id"]).startswith(rest[0]) or row["name"] == rest[0]]
    if len(matches) != 1:
        return f"lane {rest[0]}: {'no such lane' if not matches else 'ambiguous; use more of its id'}"
    args = _LANE_ARGS.get(action, lambda _words: {})(rest[1:])
    row = run_lane_command(registry, sessions, project_id, action=action, lane_id=str(matches[0]["lane_id"]), args=args)
    return lane_line(row)


def lane_command(registry, sessions, project_id: str | None, role_id: str | None, args: str) -> str:
    """`/lane`: the lane listing, or one lane action through the shared lane adapter."""
    from ...durable_roles import LaneConflict, RoleError
    from ...durable_roles.lane_control import lane_line, lane_rows

    if project_id is None or registry is None:
        return "lanes: this session has no project"
    words = args.split()
    try:
        rows = lane_rows(registry, project_id)
        if not words:
            return "\n".join([lane_line(row) for row in rows] or ["lanes: none · create one with /lane create"])
        return _lane_action(registry, sessions, project_id, role_id, words, rows)
    except LaneConflict as exc:
        return f"lane unchanged: it changed meanwhile (revision {exc.revision}); queue is now {', '.join(exc.queue or ())}"
    except (RoleError, OSError) as exc:
        return f"lane unchanged: {exc}"


class RolePanelMixin:
    """Serve `/role` and `/lane` in the TUI; serve clients use `state_roles`, `role_open`, `state_lanes` and `lane_mutate`."""

    async def slash_lane(self, args: str) -> str:
        loop = self.loop
        opened = getattr(loop, "_role_opened", None)
        role_id = opened.record.role_id if opened is not None else None
        reply = await asyncio.to_thread(
            lane_command, loop.project_registry, loop.store.session_dir.parent, loop.root_project_id, role_id, args,
        )
        if args.strip() and loop._lane_supervisor is not None:
            loop._lane_supervisor.poke()
        return reply

    async def slash_role(self, args: str) -> str:
        from ...durable_roles import RoleError, resolve_role

        target = args.strip()
        loop = self.loop
        store = loop.store
        if not target:
            return await asyncio.to_thread(
                role_lines, loop.project_registry, store.session_dir.parent, loop.root_project_id, store.session_id,
            )
        try:
            resolve_role(target)
        except RoleError as exc:
            return f"role unchanged: {exc}"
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
