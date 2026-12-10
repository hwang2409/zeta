"""Send follow-up prompts to eligible live child agents."""

from __future__ import annotations

from typing import Any

from ...agent.pending_delivery import (  # noqa: F401
    AGENT_SEND_COMMIT_TIMEOUT_SECONDS,
    FollowUpQueued,
    send_to_run,
)
from ..registry import ToolRegistry, text_block


async def _agent_send(
    registry: ToolRegistry,
    arguments: dict[str, Any],
) -> dict[str, object]:
    child_instance_id = arguments.get("child_instance_id")
    sent = await send_to_run(
        registry.session_store,
        child_instance_id,
        arguments.get("message"),
        owner=registry._agent_owner,
        channel=registry._agent_owner.conversation_channel,
    )
    if not isinstance(sent, FollowUpQueued):
        return {
            "content": [text_block(f"agent_send error: {sent}")],
            "isError": True,
            "structuredContent": None,
        }
    return {
        "content": [
            text_block(
                f"queued follow-up {sent.prompt_id} for {child_instance_id}; a "
                "running child receives it after its current tool call, before "
                "its next model call; an idle child receives it at its next "
                "turn; agent_status shows its delivery state"
            )
        ],
        "isError": False,
        "structuredContent": {
            "child_instance_id": child_instance_id,
            "prompt_id": sent.prompt_id,
        },
    }
