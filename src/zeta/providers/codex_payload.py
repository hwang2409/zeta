"""Codex Responses request payload encoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from operator import itemgetter
from typing import Any

from zeta.protocol._fast_json import dumps_str as fast_json_dumps_str

from ..codex import CodexHTTPError
from ..media.images import (
    SUPPORTED_IMAGE_MEDIA_TYPES,
    decoded_image_bytes,
    image_description,
    image_signature_matches,
)
from ..protocol.tool_batches import complete_tool_batches
from ..protocol.types import (
    ContentBlock,
    ImageContent,
    Message,
    MessageRole,
    TextContent,
    ThinkingContent,
    ToolImageBlock,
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

_TOOL_NAME_KEY = itemgetter("name")


def _image_input_block(image: ToolImageBlock) -> dict[str, Any] | None:
    mime_type = image["mimeType"]
    if mime_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
        return None
    data = decoded_image_bytes(image)
    if data is None or not image_signature_matches(mime_type, data):
        return None
    return {
        "type": "input_image",
        "image_url": f"data:{mime_type};base64,{image['data']}",
    }


def _wire_text(blocks: Sequence[ContentBlock], *, output: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    append = result.append
    text_type = "output_text" if output else "input_text"
    for block in blocks:
        block_type = type(block)
        if block_type is TextContent:
            append({"type": text_type, "text": block.text})
        elif block_type is ToolUseContent:
            if output:
                tool_call = block.tool_call
                append(
                    {
                        "type": "function_call",
                        "call_id": tool_call.id,
                        "name": tool_call.name,
                        "arguments": fast_json_dumps_str(
                            tool_call.arguments, sort_keys=True
                        ),
                    }
                )
            else:
                raise CodexHTTPError("tool calls are not valid user content")
        elif block_type is ThinkingContent:
            if output:
                reasoning: dict[str, Any] = {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": block.text}],
                }
                if block.signature:
                    reasoning["encrypted_content"] = block.signature
                append(reasoning)
        elif block_type is ImageContent:
            if output:
                raise CodexHTTPError("image content is not valid assistant output")
            image: ToolImageBlock = {
                "type": "image",
                "data": block.data,
                "mimeType": block.mime_type,
            }
            if block.path is not None:
                image["path"] = block.path
            if block.size is not None:
                image["size"] = block.size
            wire = _image_input_block(image)
            append(
                wire
                or {
                    "type": "input_text",
                    "text": image_description(image, detailed=True),
                }
            )
        elif isinstance(block, TextContent):
            append({"type": text_type, "text": block.text})
        elif isinstance(block, ImageContent):
            if output:
                raise CodexHTTPError("image content is not valid assistant output")
            image = {
                "type": "image",
                "data": block.data,
                "mimeType": block.mime_type,
            }
            if block.path is not None:
                image["path"] = block.path
            if block.size is not None:
                image["size"] = block.size
            wire = _image_input_block(image)
            append(
                wire
                or {
                    "type": "input_text",
                    "text": image_description(image, detailed=True),
                }
            )
        elif isinstance(block, ThinkingContent):
            if output:
                reasoning = {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": block.text}],
                }
                if block.signature:
                    reasoning["encrypted_content"] = block.signature
                append(reasoning)
        elif isinstance(block, ToolUseContent):
            if output:
                tool_call = block.tool_call
                append(
                    {
                        "type": "function_call",
                        "call_id": tool_call.id,
                        "name": tool_call.name,
                        "arguments": fast_json_dumps_str(
                            tool_call.arguments, sort_keys=True
                        ),
                    }
                )
            else:
                raise CodexHTTPError("tool calls are not valid user content")
        else:
            raise CodexHTTPError("unsupported zeta content block")
    return result


def _copy_json_value(value: Any) -> Any:
    value_type = type(value)
    if value_type is dict:
        return {k: _copy_json_value(v) for k, v in value.items()}
    if value_type is list:
        return [_copy_json_value(item) for item in value]
    if (
        value_type is str
        or value_type is int
        or value_type is bool
        or value is None
        or value_type is float
    ):
        return value
    if isinstance(value, Mapping):
        return {k: _copy_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_json_value(item) for item in value]
    return value


def _normalize_assistant_item(item: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    raw_content = item.get("content")
    if item.get("role") != "assistant" or not isinstance(raw_content, list):
        return normalized
    content = []
    for part in raw_content:
        if type(part) is not dict and not isinstance(part, Mapping):
            content.append(part)
            continue
        normalized_part = dict(part)
        if normalized_part.get("type") == "input_text":
            normalized_part["type"] = "output_text"
        content.append(normalized_part)
    normalized["content"] = content
    return normalized


def build_responses_payload(
    messages: Sequence[Message],
    tool_schemas: Sequence[ToolSchema],
    *,
    model: str,
) -> dict[str, Any]:
    """Build a Responses request.

    Codex receives tool images as a following user image input. The function
    output remains a text receipt because it cannot carry image content here.
    """
    messages = provider_messages(complete_tool_batches(messages))
    instructions: list[str] = []
    input_items: list[dict[str, Any]] = []
    system_at_head = True
    for message in messages:
        if message.role is MessageRole.SYSTEM:
            if system_at_head and not is_harness_notification(message):
                instructions.extend(
                    block.text
                    for block in message.content
                    if isinstance(block, TextContent)
                )
            else:
                wire_blocks = _wire_text(message.content, output=False)
                for block in wire_blocks:
                    if block.get("type") == "input_text":
                        block["text"] = f"{HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER}\n{block['text']}"
                if wire_blocks:
                    input_items.append({"role": "user", "content": wire_blocks})
                system_at_head = False
            continue
        system_at_head = False
        if message.role is MessageRole.TOOL_RESULT:
            if message.tool_result is None:
                raise CodexHTTPError("tool result message is missing its result")
            blocks = message.tool_result.content_blocks
            images: list[dict[str, Any]] = []
            if blocks is None:
                receipt = message.tool_result.content
            else:
                receipt_blocks = []
                has_text_block = any(block["type"] == "text" for block in blocks)
                for block in blocks:
                    if block["type"] == "image":
                        wire = _image_input_block(block)
                        if wire is not None:
                            images.append(wire)
                            if not has_text_block:
                                description = image_description(block, detailed=True)
                                receipt_blocks.append(
                                    {
                                        "type": "text",
                                        "text": description,
                                        "truncated": False,
                                        "full_size": len(description.encode()),
                                    }
                                )
                            continue
                    receipt_blocks.append(block)
                receipt = flatten_tool_content(receipt_blocks, detailed_images=True)
                if not receipt and images:
                    receipt = "image attached"
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_result.tool_call_id,
                    "output": receipt,
                }
            )
            if images:
                input_items.append({"role": "user", "content": images})
        else:
            output = message.role is MessageRole.ASSISTANT
            if output and "codex_output_items" in message.metadata:
                replayed = message.metadata["codex_output_items"]
                if type(replayed) is not list or any(
                    type(item) is not dict and not isinstance(item, Mapping)
                    for item in replayed
                ):
                    raise CodexHTTPError("Codex replay output items are invalid")
                input_items.extend(_normalize_assistant_item(item) for item in replayed)
                continue
            blocks = (
                images_before_prompt(message)
                if message.role is MessageRole.USER
                else message.content
            )
            wire_blocks = _wire_text(blocks, output=output)
            if not output:
                input_items.append({"role": "user", "content": wire_blocks})
                continue
            text_blocks: list[dict[str, Any]] = []
            for block in wire_blocks:
                if block.get("type") == "output_text":
                    text_blocks.append(block)
                    continue
                if text_blocks:
                    input_items.append({"role": "assistant", "content": text_blocks})
                    text_blocks = []
                input_items.append(block)
            if text_blocks:
                input_items.append({"role": "assistant", "content": text_blocks})

    tools: list[dict[str, Any]] = []
    for schema in tool_schemas:
        name = schema.get("name")
        if type(name) is not str or not name:
            raise CodexHTTPError("tool schema name must be a nonempty string")
        if "parameters" in schema:
            parameters = schema["parameters"]
        elif "input_schema" in schema:
            parameters = schema["input_schema"]
        else:
            parameters = {"type": "object", "properties": {}}
        if type(parameters) is not dict and not isinstance(parameters, Mapping):
            raise CodexHTTPError("tool schema parameters must be an object")
        tool: dict[str, Any] = {
            "type": "function",
            "name": name,
            "parameters": _copy_json_value(parameters),
            "strict": False,
        }
        description = schema.get("description")
        if type(description) is str:
            tool["description"] = description
        tools.append(tool)
    payload: dict[str, Any] = {
        "model": model,
        "store": False,
        "stream": True,
        "instructions": "\n\n".join(instructions) or "You are a helpful assistant.",
        "input": input_items,
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "reasoning": {"summary": "auto"},
        "include": ["reasoning.encrypted_content"],
    }
    if tools:
        payload["tools"] = tools
        if model.startswith("gpt-5.6-"):
            allowed = (
                messages[0].metadata.get("zeta_allowed_tools") if messages else None
            )
            names = (
                {name for name in allowed if type(name) is str}
                if isinstance(allowed, list)
                else None
            )
            choices = [
                {"type": "function", "name": tool["name"]}
                for tool in tools
                if names is None or tool["name"] in names
            ]
            payload["tool_choice"] = (
                {"type": "allowed_tools", "mode": "auto", "tools": choices}
                if choices
                else "none"
            )
    return payload


def _cache_affinity_prefix(
    static_prefix: Mapping[str, Any], messages: Sequence[Message], model: str
) -> dict[str, Any]:
    """Keep GPT-5.6 routing stable when plan mode changes only policy."""

    affinity = dict(static_prefix)
    if model.startswith("gpt-5.6-"):
        affinity.pop("tool_choice", None)
        if (
            messages
            and messages[0].metadata.get("zeta_allowed_tools")
            and messages[0].content
        ):
            preamble = messages[0].content[0]
            if isinstance(preamble, TextContent):
                affinity["instructions"] = affinity["instructions"].removeprefix(
                    preamble.text + "\n\n"
                )
    return affinity


def _cache_affinity_json(
    payload: dict[str, Any], messages: Sequence[Message], model: str
) -> str:
    """Build a canonical cache key without changing the request payload."""

    static = {key: value for key, value in payload.items() if key != "input"}
    tools = static.get("tools")
    if isinstance(tools, list):
        static["tools"] = sorted(tools, key=_TOOL_NAME_KEY)
    affinity = _cache_affinity_prefix(static, messages, model)
    return fast_json_dumps_str(affinity, sort_keys=True)


__all__ = ["build_responses_payload"]
