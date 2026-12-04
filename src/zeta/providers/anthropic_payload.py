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
_CACHEABLE_BLOCK_TYPES = {"text", "tool_use", "tool_result", "image"}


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
    data = decoded_image_bytes(image)
    dimensions = image_dimensions(image, data)
    if image["mimeType"] not in SUPPORTED_IMAGE_MEDIA_TYPES:
        return None, f"unsupported media type {image['mimeType']}"
    if data is None:
        return None, "invalid base64 payload"
    if (
        ANTHROPIC_MAX_BASE64_CHARACTERS is not None
        and len(image["data"]) > ANTHROPIC_MAX_BASE64_CHARACTERS
    ):
        return None, (
            f"encoded image is {len(image['data'])} characters; limit is "
            f"{ANTHROPIC_MAX_BASE64_CHARACTERS} characters"
        )
    if not image_signature_matches(image["mimeType"], data):
        return None, "invalid image data"
    if dimensions is not None and any(
        dimension > ANTHROPIC_MAX_IMAGE_DIMENSION for dimension in dimensions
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
                "media_type": image["mimeType"],
                "data": image["data"],
            },
        },
        None,
    )


def _wire_content(blocks: Sequence[ContentBlock]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, TextContent):
            result.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            image = _image_block_from_content(block)
            wire, reason = _image_wire_block(image)
            if wire is not None:
                result.append(wire)
            else:
                result.append(
                    {
                        "type": "text",
                        "text": image_description(image, detailed=True, reason=reason),
                    }
                )
        elif isinstance(block, ThinkingContent):
            if not block.signature:
                continue
            result.append(
                {
                    "type": "thinking",
                    "thinking": block.text,
                    "signature": block.signature,
                }
            )
        elif isinstance(block, RedactedThinkingContent):
            result.append({"type": "redacted_thinking", "data": block.data})
        elif isinstance(block, ToolUseContent):
            result.append(
                {
                    "type": "tool_use",
                    "id": block.tool_call.id,
                    "name": block.tool_call.name,
                    "input": block.tool_call.arguments,
                }
            )
        else:
            raise ValueError("unsupported zeta content block")
    return result


def _wire_tool_result_content(
    result: ToolResult, *, preserve_text_blocks: bool = False,
) -> str | list[dict[str, Any]]:
    """Encode tool images natively, with text fallback for API limits."""

    if result.content_blocks is None:
        return result.content
    has_native_image = False
    wire_blocks: list[dict[str, Any]] = []
    for block in result.content_blocks:
        if block["type"] == "text":
            wire_blocks.append({"type": "text", "text": flatten_tool_content([block])})
            continue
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
    if has_native_image or preserve_text_blocks:
        return wire_blocks
    return "\n".join(block["text"] for block in wire_blocks)


def build_messages_payload(
    messages: Sequence[Message],
    tool_schemas: Sequence[ToolSchema],
    *,
    model: str,
    max_tokens: int,
    thinking_budget: int = 8_192,
    normalize_history: bool = True,
) -> dict[str, Any]:
    _validate_thinking_parameters(max_tokens, thinking_budget)
    # The proxy already validates client history; it is not zeta session history.
    if normalize_history:
        messages = provider_messages(complete_tool_batches(messages))
    system: list[dict[str, Any]] = []
    wire_messages: list[dict[str, Any]] = []
    system_at_head = True
    previous_message_was_nudge = False
    for message in messages:
        if message.role is MessageRole.SYSTEM:
            content = _wire_content(message.content)
            if system_at_head and not is_harness_notification(message):
                if not normalize_history or (content and any(
                    block.get("type") != "text" or block.get("text", "").strip()
                    for block in content
                )):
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
        if message.role is MessageRole.TOOL_RESULT:
            if message.tool_result is None:
                raise ValueError("tool result message is missing its result")
            content = [
                {
                    "type": "tool_result",
                    "tool_use_id": message.tool_result.tool_call_id,
                    "content": _wire_tool_result_content(
                        message.tool_result, preserve_text_blocks=not normalize_history,
                    ),
                    "is_error": message.tool_result.is_error,
                }
            ]
            wire_messages.append({"role": "user", "content": content})
            previous_message_was_nudge = False
            continue
        role = "assistant" if message.role is MessageRole.ASSISTANT else "user"
        blocks = (
            images_before_prompt(message)
            if message.role is MessageRole.USER
            else message.content
        )
        content = _wire_content(blocks)
        message_was_appended = bool(content or role != "assistant" or not normalize_history)
        if message_was_appended:
            wire_messages.append({"role": role, "content": content})
        previous_message_was_nudge = (
            message_was_appended
            and role == "user"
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
        "messages": wire_messages,
        "stream": True,
    }
    if thinking_budget:
        payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = tools
    # Keep the previous request's last user block in reach even when a tool
    # batch adds more than Anthropic's 20-block cache lookback limit.
    last_assistant = next(
        (
            index
            for index in range(len(wire_messages) - 1, -1, -1)
            if wire_messages[index]["role"] == "assistant"
        ),
        -1,
    )
    latest: dict[str, Any] | None = None
    previous: dict[str, Any] | None = None
    for index in range(len(wire_messages) - 1, -1, -1):
        message = wire_messages[index]
        content = message["content"]
        if not isinstance(content, list):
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
    if thinking_budget == 0 and max_tokens > 0:
        return
    if thinking_budget < 1024:
        raise ValueError("thinking_budget must be at least 1024 tokens")
    if thinking_budget >= max_tokens:
        raise ValueError("max_tokens must exceed thinking_budget")


def _wire_tool_schema(schema: ToolSchema) -> dict[str, Any]:
    name = schema.get("name")
    if type(name) is not str or not name:
        raise ValueError("tool schema name must be a nonempty string")
    input_schema = schema.get("input_schema", schema.get("parameters"))
    if not isinstance(input_schema, Mapping):
        input_schema = {
            key: value
            for key, value in schema.items()
            if key not in {"name", "description", "cache_control"}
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
