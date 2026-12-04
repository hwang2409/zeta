"""Anthropic Messages request payload encoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..media.image_policy import ANTHROPIC_IMAGE_POLICY
from ..media.images import (
    SUPPORTED_IMAGE_MEDIA_TYPES,
    decoded_image_bytes,
    image_description,
    image_dimensions,
    image_signature_matches,
)
from ..protocol.tool_batches import complete_tool_batches
from ..protocol.types import (
    ContentBlock,
    ImageContent,
    Message,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingContent,
    ToolImageBlock,
    ToolResult,
    ToolSchema,
    ToolUseContent,
    flatten_tool_content,
)
from .payload_common import (
    HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER,
    images_before_prompt,
    is_harness_notification,
    provider_messages,
)

ANTHROPIC_MAX_BASE64_CHARACTERS = ANTHROPIC_IMAGE_POLICY.max_wire_size
ANTHROPIC_MAX_IMAGE_DIMENSION = ANTHROPIC_IMAGE_POLICY.max_dimension
_CACHEABLE_BLOCK_TYPES = frozenset({"text", "tool_use", "tool_result", "image"})
_TOOL_SCHEMA_SKIP_KEYS = frozenset({"name", "description", "cache_control"})


def _image_block_from_content(content: ImageContent) -> ToolImageBlock:
    block: ToolImageBlock = {
        "type": "image",
        "data": content.data,
        "mimeType": content.mime_type,
    }
    if content.path is not None:
        block["path"] = content.path
    if content.size is not None:
        block["size"] = content.size
    return block


def _image_wire_block(
    image: ToolImageBlock,
) -> tuple[dict[str, Any] | None, str | None]:
    mime_type = image["mimeType"]
    if mime_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
        return None, f"unsupported media type {mime_type}"
    data = decoded_image_bytes(image)
    if data is None:
        return None, "invalid base64 payload"
    raw_data = image["data"]
    if (
        ANTHROPIC_MAX_BASE64_CHARACTERS is not None
        and len(raw_data) > ANTHROPIC_MAX_BASE64_CHARACTERS
    ):
        return None, (
            f"encoded image is {len(raw_data)} characters; limit is "
            f"{ANTHROPIC_MAX_BASE64_CHARACTERS} characters"
        )
    if not image_signature_matches(mime_type, data):
        return None, "invalid image data"
    dimensions = image_dimensions(image, data)
    if dimensions is not None and (
        dimensions[0] > ANTHROPIC_MAX_IMAGE_DIMENSION
        or dimensions[1] > ANTHROPIC_MAX_IMAGE_DIMENSION
    ):
        return None, (
            f"image dimensions are {dimensions[0]}x{dimensions[1]}; "
            f"limit is {ANTHROPIC_MAX_IMAGE_DIMENSION}x"
            f"{ANTHROPIC_MAX_IMAGE_DIMENSION}"
        )
    return (
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime_type,
                "data": raw_data,
            },
        },
        None,
    )


def _wire_content(blocks: Sequence[ContentBlock]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    append = result.append
    for block in blocks:
        block_type = type(block)
        if block_type is TextContent:
            append({"type": "text", "text": block.text})
        elif block_type is ToolUseContent:
            tool_call = block.tool_call
            append(
                {
                    "type": "tool_use",
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "input": tool_call.arguments,
                }
            )
        elif block_type is ThinkingContent:
            if not block.signature:
                continue
            append(
                {
                    "type": "thinking",
                    "thinking": block.text,
                    "signature": block.signature,
                }
            )
        elif block_type is ImageContent:
            image = _image_block_from_content(block)
            wire, reason = _image_wire_block(image)
            if wire is not None:
                append(wire)
            else:
                append(
                    {
                        "type": "text",
                        "text": image_description(image, detailed=True, reason=reason),
                    }
                )
        elif block_type is RedactedThinkingContent:
            append({"type": "redacted_thinking", "data": block.data})
        elif isinstance(block, TextContent):
            append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            image = _image_block_from_content(block)
            wire, reason = _image_wire_block(image)
            if wire is not None:
                append(wire)
            else:
                append(
                    {
                        "type": "text",
                        "text": image_description(image, detailed=True, reason=reason),
                    }
                )
        elif isinstance(block, ThinkingContent):
            if not block.signature:
                continue
            append(
                {
                    "type": "thinking",
                    "thinking": block.text,
                    "signature": block.signature,
                }
            )
        elif isinstance(block, RedactedThinkingContent):
            append({"type": "redacted_thinking", "data": block.data})
        elif isinstance(block, ToolUseContent):
            tool_call = block.tool_call
            append(
                {
                    "type": "tool_use",
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "input": tool_call.arguments,
                }
            )
        else:
            raise ValueError("unsupported zeta content block")
    return result


def _wire_tool_result_content(result: ToolResult) -> str | list[dict[str, Any]]:
    """Encode tool images natively, with text fallback for API limits."""

    if result.content_blocks is None:
        return result.content
    has_native_image = False
    wire_blocks: list[dict[str, Any]] = []
    for block in result.content_blocks:
        if block["type"] != "image":
            wire_blocks.append(
                {"type": "text", "text": flatten_tool_content([block])}
            )
            continue
        image = block
        wire, reason = _image_wire_block(image)
        if wire is not None:
            caption = image.get("caption")
            if caption:
                wire_blocks.append({"type": "text", "text": f"caption: {caption}"})
            wire_blocks.append(wire)
            has_native_image = True
            continue
        wire_blocks.append(
            {
                "type": "text",
                "text": image_description(image, detailed=True, reason=reason),
            }
        )
    if has_native_image:
        return wire_blocks
    return "\n".join(block["text"] for block in wire_blocks)


def build_messages_payload(
    messages: Sequence[Message],
    tool_schemas: Sequence[ToolSchema],
    *,
    model: str,
    max_tokens: int,
    thinking_budget: int = 8_192,
) -> dict[str, Any]:
    _validate_thinking_parameters(max_tokens, thinking_budget)
    messages = provider_messages(complete_tool_batches(messages))
    system: list[dict[str, Any]] = []
    wire_messages: list[dict[str, Any]] = []
    system_at_head = True
    previous_message_was_nudge = False
    last_assistant = -1
    for message in messages:
        msg_role = message.role
        if msg_role is MessageRole.SYSTEM:
            content = _wire_content(message.content)
            if system_at_head and not is_harness_notification(message):
                if content and any(
                    block.get("type") != "text" or block.get("text", "").strip()
                    for block in content
                ):
                    system.extend(content)
            elif content:
                for block in content:
                    if block.get("type") == "text":
                        block["text"] = f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{block['text']}"
                if (
                    previous_message_was_nudge
                    and message.metadata.get("zeta_event") == "agent_notifications"
                    and wire_messages[-1]["role"] == "user"
                ):
                    wire_messages[-1]["content"].extend(content)
                else:
                    wire_messages.append({"role": "user", "content": content})
                system_at_head = False
            previous_message_was_nudge = (
                message.metadata.get("zeta_event") == "empty_turn_nudge"
            )
            continue
        system_at_head = False
        if msg_role is MessageRole.TOOL_RESULT:
            tool_result = message.tool_result
            if tool_result is None:
                raise ValueError("tool result message is missing its result")
            content = [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_result.tool_call_id,
                    "content": _wire_tool_result_content(tool_result),
                    "is_error": tool_result.is_error,
                }
            ]
            wire_messages.append({"role": "user", "content": content})
            previous_message_was_nudge = False
            continue
        is_assistant = msg_role is MessageRole.ASSISTANT
        role = "assistant" if is_assistant else "user"
        blocks = (
            images_before_prompt(message)
            if msg_role is MessageRole.USER
            else message.content
        )
        content = _wire_content(blocks)
        message_was_appended = bool(content or not is_assistant)
        if message_was_appended:
            if is_assistant:
                last_assistant = len(wire_messages)
            wire_messages.append({"role": role, "content": content})
        previous_message_was_nudge = (
            message_was_appended
            and not is_assistant
            and message.metadata.get("zeta_event") == "empty_turn_nudge"
        )

    if system:
        system[-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    tools = [_wire_tool_schema(schema) for schema in tool_schemas]
    if tools:
        tools[-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled", "budget_tokens": thinking_budget},
        "messages": wire_messages,
        "stream": True,
    }
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = tools
    # Keep the previous request's last user block in reach even when a tool
    # batch adds more than Anthropic's 20-block cache lookback limit.
    latest: dict[str, Any] | None = None
    previous: dict[str, Any] | None = None
    for index in range(len(wire_messages) - 1, -1, -1):
        message = wire_messages[index]
        content = message["content"]
        if type(content) is not list:
            continue
        for block in reversed(content):
            if _is_cacheable_block(block):
                if latest is None:
                    latest = block
                if (
                    previous is None
                    and index < last_assistant
                    and message["role"] == "user"
                ):
                    previous = block
                break
        if latest is not None and previous is not None:
            break
    for block in (previous, latest):
        if block is not None:
            block["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    return payload


def _is_cacheable_block(block: Mapping[str, Any]) -> bool:
    block_type = block.get("type")
    if block_type not in _CACHEABLE_BLOCK_TYPES:
        return False
    return block_type != "text" or bool(block.get("text", "").strip())


def _validate_thinking_parameters(max_tokens: int, thinking_budget: int) -> None:
    if thinking_budget < 1024:
        raise ValueError("thinking_budget must be at least 1024 tokens")
    if thinking_budget >= max_tokens:
        raise ValueError("max_tokens must exceed thinking_budget")


def _wire_tool_schema(schema: ToolSchema) -> dict[str, Any]:
    name = schema.get("name")
    if type(name) is not str or not name:
        raise ValueError("tool schema name must be a nonempty string")
    if "input_schema" in schema:
        input_schema = schema["input_schema"]
    else:
        input_schema = schema.get("parameters")
    if type(input_schema) is not dict and not isinstance(input_schema, Mapping):
        input_schema = {
            key: value
            for key, value in schema.items()
            if key not in _TOOL_SCHEMA_SKIP_KEYS
        }
    result: dict[str, Any] = {"name": name, "input_schema": dict(input_schema)}
    description = schema.get("description")
    if type(description) is str:
        result["description"] = description
    return result


__all__ = [
    "ANTHROPIC_MAX_BASE64_CHARACTERS",
    "ANTHROPIC_MAX_IMAGE_DIMENSION",
    "build_messages_payload",
]
