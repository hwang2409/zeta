"""Read-only retrieval of exact active-branch messages by seq range, or search of hidden ones."""

from __future__ import annotations

import asyncio
from typing import Any

from ...context_eviction import (
    RECALL_HARD_MAX_CHARS,
    recall_history,
)
from ..registry import ToolRegistry


async def _recall_history(registry: ToolRegistry, arguments: dict[str, Any]) -> str:
    return await asyncio.to_thread(
        recall_history,
        registry.session_store,
        query=arguments.get("query"),
        seq_start=arguments.get("seq_start"),
        seq_end=arguments.get("seq_end"),
        offset=arguments.get("offset", 0),
        max_chars=arguments.get("max_chars"),
        limit=arguments.get("limit"),
    )


TOOL_NAME = "recall_history"


def register(registry: ToolRegistry) -> None:
    """Register exact-history retrieval for eviction-compacted context."""

    registry.register_session_tool(
        TOOL_NAME,
        _recall_history,
        binding="shared",
        description=(
            "Read exact messages on the active branch by sequence range, or search "
            "messages hidden by compaction. Range results paginate "
            "the deterministic rendered text by character offset and max_chars "
            "(or its alias limit); continue with the exact offset shown."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "seq_start": {"type": "integer", "minimum": 1},
                "seq_end": {"type": "integer", "minimum": 1},
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Character offset into a rendered sequence range.",
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": RECALL_HARD_MAX_CHARS,
                    "description": "Maximum rendered-content characters per page.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": RECALL_HARD_MAX_CHARS,
                    "description": (
                        "Alias for max_chars: maximum rendered-content characters per page "
                        "(not a message or row count). Cannot conflict with max_chars."
                    ),
                },
            },
            "additionalProperties": False,
        },
        parallel_safe=True,
        requires_approval=False,
    )
