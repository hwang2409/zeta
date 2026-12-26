"""Seed a durable approval request the way an ask writes it."""

from __future__ import annotations

from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, ToolCall, ToolUseContent


def seed_approval_request(
    store: ConversationStore,
    request_id: str,
    tool_call: ToolCall,
    *,
    parent_id: str | None = None,
) -> ConversationEntry:
    return store.append_message_with_approval_requests(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(tool_call)],
            metadata={"response_state": "synthetic"},
        ),
        [(request_id, tool_call)],
        parent_id=parent_id,
    )
