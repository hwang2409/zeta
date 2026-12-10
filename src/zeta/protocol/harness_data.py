"""Which system messages reach the model as harness-marked data, and their text.

Every provider and the context token count use this one rule, so the count of
a stored message matches the text a provider sends for it.
"""

from __future__ import annotations

from . import host_context
from .types import (
    HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
)


def is_harness_notification(message: Message) -> bool:
    """Return whether a message is harness data, always sent marked.

    Notifications, nudges, host context, and turn context are data from the
    harness or a client, never part of the system prompt.
    """
    metadata = message.metadata
    return metadata.get("zeta_event") == "agent_notifications" or (
        message.role is MessageRole.SYSTEM
        and (
            metadata.get(MESSAGE_ORIGIN_METADATA) == MessageOrigin.HARNESS_NUDGE.value
            or metadata.get(host_context.HOST_CONTEXT_METADATA) is True
            or metadata.get("turn_context") is True
        )
    )


def in_system_prompt(message: Message, *, at_head: bool) -> bool:
    """A system message joins the system prompt only in the leading system block.

    Any other system message is sent as a user turn with ``marked`` text.
    """
    return at_head and not is_harness_notification(message)


def marked(text: str) -> str:
    """The sent text of one harness-data text block."""
    return f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{text}"
