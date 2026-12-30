"""Register the runtime-owned watch tool without granting provider credentials."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from ...watch.polling import RateLimited
from ..registry import AbortSignal, ToolRegistry, text_block


def register(
    registry: ToolRegistry, *, action: Callable[[dict[str, Any]], Awaitable[list[dict[str, Any]]]] | None = None,
) -> None:
    if action is None:
        return

    async def watch(
        _registry: ToolRegistry, arguments: dict[str, Any], _abort: AbortSignal,
    ) -> dict[str, object]:
        try:
            rows = await action(arguments)
        except (OSError, ValueError, RateLimited) as exc:
            message = str(exc) if isinstance(exc, ValueError | RateLimited) else "watch state is unavailable"
            return {"content": [text_block(message)], "isError": True}
        return {
            "content": [text_block(json.dumps(rows, ensure_ascii=True))],
            "structuredContent": {"watches": rows}, "isError": False,
        }

    registry.register_session_tool(
        "watch", watch, binding="loop", requires_approval=False,
        description=(
            "Register, list, or cancel durable watches. Pass child_run_id with action 'list' "
            "for read-only status of an exact child run. A terminal result is delivered independently of this call."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"enum": ["register", "list", "cancel", "retry"]},
                "child_run_id": {"type": "string", "minLength": 1, "maxLength": 256},
                "spec": {"type": "object", "properties": {
                    "selector": {"enum": ["child", "pr_checks", "gh_run"]},
                    "handle": {"type": "string", "maxLength": 256},
                    "handles": {"type": "array", "items": {"type": "string", "maxLength": 256}, "maxItems": 32},
                    "repo": {"type": "string", "maxLength": 201},
                    "pr": {"type": "integer", "minimum": 1},
                    "head": {"type": "string", "minLength": 40, "maxLength": 40},
                    "run_id": {"type": "integer", "minimum": 1},
                    "attempt": {"type": "integer", "minimum": 1},
                }, "required": ["selector"], "additionalProperties": False},
                "operation_id": {"type": "string", "maxLength": 46},
                "watch_id": {"type": "string", "maxLength": 32},
            },
            "required": ["action"], "additionalProperties": False,
        },
    )
