"""Shared provider payload constants."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..context_eviction.receipt_constructors import (
    REASONING_KIND,
    RECEIPT_FIELDS_METADATA,
    RECEIPT_KIND_METADATA,
    _valid_persisted_reasoning_receipt_metadata,
    is_receipt_echo,
    reasoning_marker,
    receipt_tokens,
)
from ..protocol import host_context
from ..protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    ContentBlock,
    ImageContent,
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolUseContent,
    harness_notice,
)

HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER = (
    "[harness-injected system message; not written by the user]"
)


def is_harness_notification(message: Message) -> bool:
    """Return whether a system-role message is conversational harness data."""
    return message.metadata.get("zeta_event") == "agent_notifications" or (
        message.role.value == "system"
        and (
            message.metadata.get(MESSAGE_ORIGIN_METADATA)
            == MessageOrigin.HARNESS_NUDGE.value
            or message.metadata.get(host_context.HOST_CONTEXT_METADATA) is True
        )
    )


def images_before_prompt(message: Message) -> list[ContentBlock]:
    """Place canonical user attachments before their prompt."""
    blocks = message.content
    if (
        message.metadata.get(MESSAGE_ORIGIN_METADATA) == MessageOrigin.USER
        and blocks
        and isinstance(blocks[0], TextContent)
        and all(isinstance(block, ImageContent) for block in blocks[1:])
    ):
        return [*blocks[1:], blocks[0]]
    return list(blocks)


def provider_messages(messages: Sequence[Message]) -> list[Message]:
    """Shape stored messages for the provider wire.

    A receipt sent as an assistant turn reads as something the model said, and
    models copy it as their next reply, so receipts become harness notices.
    A user message's host context becomes a harness-marked data message right
    before it. Stored views stay unchanged; this only shapes the request, and
    returns unchanged messages as the same objects.
    """
    projected: list[Message] = []
    for message in messages:
        shaped = _provider_message(message)
        if shaped is None:
            continue
        context = host_context.of(shaped) if shaped.role is MessageRole.USER else None
        if context is not None:
            projected.append(
                Message(
                    MessageRole.SYSTEM,
                    [TextContent(host_context.framed_text(context))],
                    metadata={host_context.HOST_CONTEXT_METADATA: True},
                )
            )
            metadata = dict(shaped.metadata)
            del metadata[host_context.HOST_CONTEXT_METADATA]
            shaped = Message(shaped.role, shaped.content, shaped.tool_result, metadata)
        projected.append(shaped)
    return projected


def _provider_message(message: Message) -> Message | None:
    if is_receipt_echo(message):
        return None
    metadata = message.metadata
    if metadata.get("context_evicted") is not True or message.tool_result is not None:
        return message
    has_tool_use = any(isinstance(block, ToolUseContent) for block in message.content)
    text = "".join(
        block.text for block in message.content if isinstance(block, TextContent)
    )
    kind = metadata.get(RECEIPT_KIND_METADATA)
    seq = metadata.get("source_seq")
    legacy = _valid_persisted_reasoning_receipt_metadata(metadata)
    # Receipts stored before eviction_receipt existed carry only the legacy
    # metadata; their whole text must parse as receipt grammar.
    tokens = (
        receipt_tokens(text)
        if not has_tool_use and (legacy or _legacy_collapsed_metadata(metadata))
        else None
    )
    if not has_tool_use and (kind in ("assistant", "range", "notification") or tokens):
        fields = metadata.get(RECEIPT_FIELDS_METADATA)
        if (isinstance(fields, Mapping) and fields.get("kind") == REASONING_KIND) or (
            tokens and all(token == reasoning_marker(seq) for token in tokens)
        ):
            return None
        return harness_notice(
            "context eviction", text, event="eviction_receipt", visible=False
        )
    last = message.content[-1] if message.content else None
    if (
        legacy
        and type(seq) is int
        and isinstance(last, TextContent)
        and last.text == reasoning_marker(seq)
    ):
        body = message.content[:-1]
        return Message(message.role, body, metadata=dict(metadata)) if body else None
    return message


def _legacy_collapsed_metadata(metadata: Mapping[str, object]) -> bool:
    rest = {key: value for key, value in metadata.items() if key != "collapsed_into_seq"}
    return type(metadata.get("collapsed_into_seq")) is int and (
        _valid_persisted_reasoning_receipt_metadata(rest)
    )
