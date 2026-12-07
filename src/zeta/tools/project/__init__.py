"""Bounded project memory inspection."""

from __future__ import annotations

import asyncio
from typing import Any

from ...project_registry import ProjectRegistry, ProjectRegistryError
from ...protocol.types import StructuredToolResult
from ..registry import ToolRegistry, _success_result, text_block


def _error(message: str, *, kind: str = "project_memory") -> StructuredToolResult:
    return {
        "content": [text_block(message)],
        "isError": True,
        "structuredContent": {"error": {"kind": kind, "message": message}},
    }


def _project(registry: ToolRegistry, store: ProjectRegistry):
    bound_id = registry.project_id
    if bound_id is not None:
        return store.show_project(bound_id)
    project = store.find_for_directory(registry.cwd)
    if project is None:
        raise ProjectRegistryError("current directory is not associated with a project")
    return project


def _inspect_project_sync(
    registry: ToolRegistry, arguments: dict[str, Any]
) -> StructuredToolResult:
    try:
        state = getattr(registry, "project_registry_state", None)
        if state is not None and state.unavailable is not None:
            return _error(
                "project registry is temporarily unavailable; try again later",
                kind="project_registry_unavailable",
            )
        projects = registry.project_registry
        if projects is None:
            raise ProjectRegistryError("project registry capability is unavailable")
        project = _project(registry, projects)
        action = arguments.get("action", "inspect")
        if action == "sessions":
            links = projects.list_session_links(project.project_id, limit=100)
            return _success_result(
                text_block(f"{len(links)} recorded sessions for {project.name}"),
                structured_content={
                    "project": project.to_dict(),
                    "sessions": links,
                },
            )
        kind = arguments.get("kind")
        offset = arguments.get("offset", 0)
        memory = projects.memory_transactions.read(project.project_id).view(
            byte_cap=64 * 1024, kind=kind, offset=offset
        )
        entries = memory.get("entries")
        if not isinstance(entries, list):
            return _success_result(
                text_block(f"read bounded memory for project {project.name}"),
                structured_content={"project": project.to_dict(), "memory": memory},
            )
        next_offset = offset + len(entries) if memory["entries_truncated"] else None
        label = f"{kind} entries" if kind is not None else "entries"
        more = f"; more from offset {next_offset}" if next_offset is not None else "; no more"
        return _success_result(
            text_block(
                f"read {len(entries)} {label} from offset {offset} of project {project.name}{more}"
            ),
            structured_content={
                "project": project.to_dict(),
                "memory": memory,
                "next_offset": next_offset,
            },
        )
    except (ProjectRegistryError, OSError, TypeError, ValueError) as exc:
        return _error(str(exc))


async def _inspect_project(
    registry: ToolRegistry, arguments: dict[str, Any]
) -> StructuredToolResult:
    return await asyncio.to_thread(_inspect_project_sync, registry, arguments)


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "project",
        _inspect_project,
        binding="shared",
        description=(
            "Read the current project's bounded memory or recorded session references. "
            "Memory entries come in 64 KiB pages: pass `kind` to read one entry kind and "
            "pass the returned `next_offset` as `offset` for the next page. "
            "Offsets shift if memory changes between calls."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["inspect", "sessions"]},
                "kind": {
                    "type": "string",
                    "description": "Memory entry kind key, for example state or backlog. Default: every kind.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Index of the first entry to return. Default 0.",
                },
            },
            "additionalProperties": False,
        },
        requires_approval=False,
    )
