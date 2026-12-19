"""``computer_target`` tool for listing, selecting, and launching target apps."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from ...protocol.types import StructuredToolResult
from .._action_metadata import ToolAction
from .._results import _error_result, _success_result, text_block
from ..registry import ToolRegistry
from .executor import (
    ComputerExecutor,
    ExecutorFailure,
    TargetApp,
    format_failure,
)

DESCRIPTION = (
    "List running targetable apps, select a target window, or launch an app "
    "for the computer tool."
)

ACTIONS: dict[str, ToolAction] = {
    "list": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action"}),
        requires_approval=True,
        capability_class="read",
    ),
    "select": ToolAction(
        required_fields=frozenset({"bundle_id"}),
        allowed_fields=frozenset({"action", "bundle_id", "window_title"}),
        requires_approval=True,
        capability_class="write",
        approval_subject="bundle_id",
    ),
    "launch": ToolAction(
        required_fields=frozenset({"bundle_id"}),
        allowed_fields=frozenset({"action", "bundle_id"}),
        requires_approval=True,
        capability_class="write",
        approval_subject="bundle_id",
    ),
}

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "bundle_id": {"type": "string", "minLength": 1},
        "window_title": {"type": "string"},
    },
    "required": ["action"],
    "additionalProperties": False,
}


def _format_targets_text(targets: tuple[TargetApp, ...]) -> str:
    if not targets:
        return "no running targetable apps"
    lines: list[str] = []
    for app in targets:
        if not app.windows:
            lines.append(f"{app.bundle_id} (pid {app.pid}): (no windows)")
            continue
        rendered = ", ".join(
            f'[{win.id}] "{win.title}"' if win.title else f"[{win.id}]"
            for win in app.windows
        )
        lines.append(f"{app.bundle_id} (pid {app.pid}): {rendered}")
    return "\n".join(lines)


def _targets_structured(targets: tuple[TargetApp, ...]) -> dict[str, Any]:
    return {
        "targets": [
            {
                "bundle_id": app.bundle_id,
                "pid": app.pid,
                "windows": [
                    {"id": win.id, "title": win.title}
                    for win in app.windows
                ],
            }
            for app in targets
        ],
    }


async def _handle_action(
    executor: ComputerExecutor,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    action = arguments["action"]
    if action == "list":
        targets = await executor.list_targets()
        return _success_result(
            text_block(_format_targets_text(targets)),
            structured_content=_targets_structured(targets),
        )
    if action == "select":
        bundle_id = arguments["bundle_id"]
        window_title = arguments.get("window_title")
        selected = await executor.select_target(
            bundle_id, window_title=window_title
        )
        summary = (
            f'selected {selected.target} ("{selected.title}")'
            if selected.title
            else f"selected {selected.target}"
        )
        return _success_result(
            text_block(summary),
            structured_content={
                "target": selected.target,
                "title": selected.title,
            },
        )
    if action == "launch":
        bundle_id = arguments["bundle_id"]
        launched = await executor.launch_target(bundle_id)
        return _success_result(
            text_block(f"launched {launched.bundle_id} (pid {launched.pid})"),
            structured_content={
                "bundle_id": launched.bundle_id,
                "pid": launched.pid,
            },
        )
    return _error_result(f"bad_request: unsupported action {action!r}")


def make_handler(executor: ComputerExecutor):
    """Build the ``computer_target`` tool handler for one session executor."""

    async def _computer_target(
        _registry: ToolRegistry,
        arguments: dict[str, Any],
    ) -> StructuredToolResult:
        try:
            return await _handle_action(executor, arguments)
        except asyncio.CancelledError:
            raise
        except ExecutorFailure as exc:
            return _error_result(format_failure(exc))
        except Exception as exc:  # noqa: BLE001 - executor boundary maps unexpected errors to internal
            return _error_result(f"internal: {type(exc).__name__}")

    return _computer_target


__all__ = ["ACTIONS", "DESCRIPTION", "PARAMETERS", "make_handler"]
