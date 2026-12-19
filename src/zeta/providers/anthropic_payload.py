"""Anthropic Messages request payload encoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ..media.image_policy import ANTHROPIC_IMAGE_POLICY
from ..media.images import (
    SUPPORTED_IMAGE_MEDIA_TYPES,
    decoded_image_bytes,
    image_description,
    image_dimensions,
    image_signature_matches,
)
from ..protocol.harness_data import in_system_prompt, marked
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
    images_before_prompt,
    provider_messages,
)

ANTHROPIC_MAX_BASE64_CHARACTERS = ANTHROPIC_IMAGE_POLICY.max_wire_size
ANTHROPIC_MAX_IMAGE_DIMENSION = ANTHROPIC_IMAGE_POLICY.max_dimension
_CACHEABLE_BLOCK_TYPES = {"text", "tool_use", "tool_result", "image"}

COMPUTER_TOOLSET_TYPE = "computer_toolset_20260801"
COMPUTER_LEGACY_TYPE = "computer_20251124"
COMPUTER_LEGACY_BETA = "computer-use-2025-11-24"

TOOLSET_MODELS: frozenset[str] = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-fable-5",
    }
)
LEGACY_MODELS: frozenset[str] = frozenset(
    {
        "claude-sonnet-4-6",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-opus-4-5",
    }
)
COMPUTER_MEMBERS: tuple[str, ...] = (
    "screenshot",
    "zoom",
    "left_click",
    "right_click",
    "middle_click",
    "double_click",
    "triple_click",
    "left_click_drag",
    "mouse_move",
    "left_mouse_down",
    "left_mouse_up",
    "cursor_position",
    "scroll",
    "type",
    "key",
    "hold_key",
    "wait",
)


def computer_wire(model: str) -> Literal["toolset", "legacy"] | None:
    """Return the Anthropic computer wire shape for an exact model id, or None."""

    if model in TOOLSET_MODELS:
        return "toolset"
    if model in LEGACY_MODELS:
        return "legacy"
    return None


def request_betas(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Return extra Anthropic beta flags required by the built request payload."""

    tools = payload.get("tools")
    if isinstance(tools, Sequence):
        for tool in tools:
            if isinstance(tool, Mapping) and tool.get("type") == COMPUTER_LEGACY_TYPE:
                return (COMPUTER_LEGACY_BETA,)
    return ()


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


def _wire_content(
    blocks: Sequence[ContentBlock],
    *,
    computer_shape: Literal["toolset", "legacy", "plain"] = "plain",
    toolset_call_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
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
            call = block.tool_call
            if computer_shape == "toolset" and call.name == "computer":
                action = call.arguments.get("action")
                if type(action) is str and action:
                    raw_wire_input = call.arguments.get("wire_input")
                    wire_input = (
                        dict(raw_wire_input)
                        if isinstance(raw_wire_input, Mapping)
                        else {
                            key: value
                            for key, value in call.arguments.items()
                            if key != "action"
                        }
                    )
                    result.append(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": action,
                            "toolset_name": "computer",
                            "input": wire_input,
                        }
                    )
                    if toolset_call_ids is not None:
                        toolset_call_ids.add(call.id)
                    continue
            result.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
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
    tools, computer_shape = _wire_tools(tool_schemas, model=model)
    toolset_call_ids: set[str] = set()
    system: list[dict[str, Any]] = []
    wire_messages: list[dict[str, Any]] = []
    system_at_head = True
    previous_message_was_nudge = False
    for message in messages:
        if message.role is MessageRole.SYSTEM:
            content = _wire_content(message.content)
            if in_system_prompt(message, at_head=system_at_head):
                if not normalize_history or (content and any(
                    block.get("type") != "text" or block.get("text", "").strip()
                    for block in content
                )):
                    system.extend(content)
            elif content:
                for block in content:
                    if block.get("type") == "text":
                        block["text"] = marked(block["text"])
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
            tool_result_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": message.tool_result.tool_call_id,
                "content": _wire_tool_result_content(
                    message.tool_result, preserve_text_blocks=not normalize_history,
                ),
                "is_error": message.tool_result.is_error,
            }
            if message.tool_result.tool_call_id in toolset_call_ids:
                tool_result_block["toolset_name"] = "computer"
            wire_messages.append({"role": "user", "content": [tool_result_block]})
            previous_message_was_nudge = False
            continue
        role = "assistant" if message.role is MessageRole.ASSISTANT else "user"
        blocks = (
            images_before_prompt(message)
            if message.role is MessageRole.USER
            else message.content
        )
        content = _wire_content(
            blocks,
            computer_shape=computer_shape,
            toolset_call_ids=toolset_call_ids,
        )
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


def _allowed_computer_actions(schema: ToolSchema) -> set[str] | None:
    parameters = schema.get("input_schema", schema.get("parameters"))
    if not isinstance(parameters, Mapping):
        return None
    properties = parameters.get("properties")
    if not isinstance(properties, Mapping):
        return None
    action_schema = properties.get("action")
    if not isinstance(action_schema, Mapping):
        return None
    enum = action_schema.get("enum")
    if isinstance(enum, list) and all(type(item) is str for item in enum):
        return set(enum)
    return None


def _wire_computer_tool(
    schema: ToolSchema,
    marker: Mapping[str, Any],
    *,
    model: str,
) -> tuple[dict[str, Any] | None, Literal["toolset", "legacy", "plain"]]:
    wire = computer_wire(model)
    if wire is None:
        return None, "plain"
    zoom_enabled = bool(marker.get("zoom", True))
    if wire == "toolset":
        entry: dict[str, Any] = {"type": COMPUTER_TOOLSET_TYPE}
        allowed = _allowed_computer_actions(schema)
        configs: dict[str, dict[str, Any]] = {}
        for member in COMPUTER_MEMBERS:
            if (allowed is not None and member not in allowed) or (
                member == "zoom" and not zoom_enabled
            ):
                configs[member] = {"enabled": False}
        if configs:
            entry["configs"] = configs
        return entry, "toolset"
    return (
        {
            "type": COMPUTER_LEGACY_TYPE,
            "name": "computer",
            "display_width_px": int(marker["image_width"]),
            "display_height_px": int(marker["image_height"]),
            "enable_zoom": zoom_enabled,
        },
        "legacy",
    )


def _wire_tools(
    tool_schemas: Sequence[ToolSchema],
    *,
    model: str,
) -> tuple[list[dict[str, Any]], Literal["toolset", "legacy", "plain"]]:
    computer_entry: dict[str, Any] | None = None
    computer_shape: Literal["toolset", "legacy", "plain"] = "plain"
    ordinary: list[dict[str, Any]] = []
    for schema in tool_schemas:
        marker = schema.get("client_tool")
        if isinstance(marker, Mapping):
            if marker.get("kind") == "computer":
                computer_entry, computer_shape = _wire_computer_tool(
                    schema, marker, model=model
                )
            continue
        ordinary.append(_wire_tool_schema(schema))
    if computer_entry is not None:
        return [computer_entry, *ordinary], computer_shape
    return ordinary, computer_shape


def _wire_tool_schema(schema: ToolSchema) -> dict[str, Any]:
    name = schema.get("name")
    if type(name) is not str or not name:
        raise ValueError("tool schema name must be a nonempty string")
    input_schema = schema.get("input_schema", schema.get("parameters"))
    if not isinstance(input_schema, Mapping):
        input_schema = {
            key: value
            for key, value in schema.items()
            if key not in {"name", "description", "cache_control", "client_tool"}
        }
    result: dict[str, Any] = {"name": name, "input_schema": dict(input_schema)}
    description = schema.get("description")
    if type(description) is str:
        result["description"] = description
    return result


__all__ = [
    "ANTHROPIC_MAX_BASE64_CHARACTERS",
    "ANTHROPIC_MAX_IMAGE_DIMENSION",
    "COMPUTER_LEGACY_BETA",
    "COMPUTER_LEGACY_TYPE",
    "COMPUTER_MEMBERS",
    "COMPUTER_TOOLSET_TYPE",
    "LEGACY_MODELS",
    "TOOLSET_MODELS",
    "build_messages_payload",
    "computer_wire",
    "request_betas",
]
