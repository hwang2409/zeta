"""The `lane` tool: list and steer this role's managed lanes.

Registered only on a role's current root. Every action goes through the one
lane adapter (`durable_roles.lane_control`), the same path as TUI `/lane` and
serve `lane_mutate`; the harness, not the model, starts and advances leads.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from ...durable_roles import LaneConflict, RoleError
from ...durable_roles.lane_control import (
    LANE_ACTIONS,
    lane_line,
    lane_rows,
    run_lane_command,
)
from ..registry import AbortSignal, ToolRegistry, text_block


def register(registry: ToolRegistry, loop: Any = None) -> None:
    # Module discovery registers every tool package with no loop; only a role root's composition passes one.
    if loop is None:
        return
    opened = loop._role_opened
    project_id, role_id = opened.metadata.project_id, opened.record.role_id

    async def lane(_registry: ToolRegistry, arguments: dict[str, Any], _abort: AbortSignal) -> dict[str, object]:
        projects = loop.project_registry
        action = arguments.get("action")
        try:
            if projects is None or project_id is None:
                raise RoleError("lanes need a project")
            if action == "list":
                rows = await asyncio.to_thread(lane_rows, projects, project_id)
                lines = [lane_line(row) for row in rows] or ["no lanes; create one with action create"]
                return {"content": [text_block("\n".join(lines))], "structuredContent": {"lanes": rows}, "isError": False}
            args = {key: arguments[key] for key in ("name", "worktree", "tickets", "ticket", "profile", "model")
                    if key in arguments}
            row = await asyncio.to_thread(
                run_lane_command, projects, loop.store.session_dir.parent, project_id, action=action,
                lane_id=arguments.get("lane_id"), role_id=role_id, args=args,
            )
        except LaneConflict as exc:
            text = f"lane changed (revision {exc.revision}); queue is now {json.dumps(exc.queue)}; nothing was applied"
            return {"content": [text_block(text)], "isError": True}
        except (RoleError, OSError) as exc:
            return {"content": [text_block(f"lane {action}: {exc}")], "isError": True}
        if loop._lane_supervisor is not None:
            loop._lane_supervisor.poke()
        return {"content": [text_block(lane_line(row))], "structuredContent": {"lane": row}, "isError": False}

    registry.register_session_tool(
        "lane", lane, binding="loop", requires_approval=False,
        description=(
            "List or change this role's managed lanes. A lane is a ticket queue with one worktree; the harness "
            "keeps one lead running per lane, starts the next ticket after a lead finishes done, and holds the "
            "lane after blocked or failed. create a lane (name, worktree: <repo>/.worktrees/<name>, tickets), "
            "replace its queue (queue, tickets; never retried on a conflict), hold or release its lead, retry the "
            "held ticket, or skip the head ticket. Never edit lane digest files; they are generated."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"enum": ["list", *LANE_ACTIONS]},
                "lane_id": {"type": "string", "minLength": 32, "maxLength": 32},
                "name": {"type": "string", "minLength": 1, "maxLength": 128},
                "worktree": {"type": "string", "minLength": 1, "maxLength": 4096},
                "tickets": {"type": "array", "items": {"type": "string", "maxLength": 64}, "maxItems": 128},
                "ticket": {"type": "string", "maxLength": 64},
                "profile": {"type": "string", "maxLength": 128},
                "model": {"type": "string", "maxLength": 120},
            },
            "required": ["action"], "additionalProperties": False,
        },
    )
