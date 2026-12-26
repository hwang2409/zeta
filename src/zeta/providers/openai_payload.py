"""Chat Completions history encoding and private reasoning replay."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ..media.images import (
    SUPPORTED_IMAGE_MEDIA_TYPES,
    decoded_image_bytes,
    image_signature_matches,
)
from ..models.catalog import OpenAIModelMetadata
from ..protocol.harness_data import in_system_prompt, marked
from ..protocol.tool_batches import complete_tool_batches
from ..protocol.types import (
    ImageContent,
    Message,
    MessageRole,
    TextContent,
    ToolSchema,
    ToolUseContent,
)
from .openai_errors import OpenAICompatError
from .payload_common import images_before_prompt, provider_messages

_REASONING_METADATA = "openai_reasoning"
_REASONING_MAX_BYTES = 64 * 1024
REASONING_FIELDS = ("reasoning_details", "extra_content", "thought_signature")


def validate_reasoning(value: dict[str, Any]) -> None:
    try:
        size = len(json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode())
    except (TypeError, ValueError, RecursionError):
        raise OpenAICompatError("OpenAI-compatible reasoning metadata is not valid JSON") from None
    if size > _REASONING_MAX_BYTES:
        raise OpenAICompatError("OpenAI-compatible reasoning metadata exceeds 64 KiB")


def reasoning_metadata(scope: str, fields: dict, calls: dict) -> dict[str, Any]:
    if not fields and not calls:
        return {}
    envelope = {"scope": scope, "message": fields, "calls": calls}
    validate_reasoning(envelope)
    return {_REASONING_METADATA: envelope}


def _replay(message: Message, scope: str) -> tuple[dict, dict]:
    envelope = message.metadata.get(_REASONING_METADATA)
    if not isinstance(envelope, dict) or envelope.get("scope") != scope:
        return {}, {}
    validate_reasoning(envelope)
    fields, calls = envelope.get("message"), envelope.get("calls")
    if not isinstance(fields, dict) or not isinstance(calls, dict):
        raise OpenAICompatError("OpenAI-compatible reasoning metadata is malformed")
    return fields, calls


def _image(block: dict, metadata: OpenAIModelMetadata) -> dict:
    if "image" not in metadata.input_modalities:
        raise OpenAICompatError("OpenAI-compatible model does not support image input", code="invalid_request")
    data = decoded_image_bytes(block)
    mime = block["mimeType"]
    if data is None or mime not in SUPPORTED_IMAGE_MEDIA_TYPES or not image_signature_matches(mime, data):
        raise OpenAICompatError("OpenAI-compatible image input is invalid", code="invalid_request")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{block['data']}"}}


def _message_row(
    message: Message, capabilities: OpenAIModelMetadata, scope: str, *, harness: bool,
) -> dict[str, Any] | None:
    parts, calls = [], []
    assistant = message.role is MessageRole.ASSISTANT
    fields, call_fields = _replay(message, scope) if assistant else ({}, {})
    role = message.role.value if message.role in (MessageRole.SYSTEM, MessageRole.ASSISTANT) else "user"
    if harness:
        role = "user"
    for block in images_before_prompt(message):
        if isinstance(block, TextContent):
            parts.append({"type": "text", "text": marked(block.text) if harness else block.text})
        elif isinstance(block, ImageContent):
            if role != "user":
                raise OpenAICompatError("OpenAI-compatible images require a user message", code="invalid_request")
            parts.append(_image(block.to_dict(), capabilities))
        elif isinstance(block, ToolUseContent) and assistant:
            call = block.tool_call
            extra = call_fields.get(call.id, {})
            calls.append({
                "id": call.id, "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments, allow_nan=False)},
                **{key: extra[key] for key in REASONING_FIELDS if key in extra},
            })
    content = parts if any(p["type"] == "image_url" for p in parts) else "".join(p["text"] for p in parts)
    if assistant and not content and not calls and not fields:
        return None
    row = {"role": role, "content": content or (None if assistant else "")}
    if calls:
        row["tool_calls"] = calls
    row.update({key: fields[key] for key in REASONING_FIELDS if key in fields})
    return row


def chat_payload(
    messages: Sequence[Message], schemas: Sequence[ToolSchema], *,
    model: str, capabilities: OpenAIModelMetadata, scope: str,
) -> dict[str, Any]:
    rows: list[dict] = []
    tool_images: list[dict] = []
    system_at_head = True
    for message in provider_messages(complete_tool_batches(messages)):
        # Only the leading system block is the system prompt; later system rows are marked data.
        harness = message.role is MessageRole.SYSTEM and not in_system_prompt(message, at_head=system_at_head)
        system_at_head = system_at_head and message.role is MessageRole.SYSTEM and not harness
        if message.role is MessageRole.TOOL_RESULT:
            if message.tool_result is None:
                raise OpenAICompatError("OpenAI-compatible tool message has no result", code="invalid_request")
            result = message.tool_result
            rows.append({"role": "tool", "tool_call_id": result.tool_call_id, "content": result.content})
            tool_images.extend(
                _image(block, capabilities) for block in result.content_blocks or []
                if block["type"] == "image"
            )
            continue
        if tool_images:
            rows.append({"role": "user", "content": tool_images})
            tool_images = []
        row = _message_row(message, capabilities, scope, harness=harness)
        if row is not None:
            rows.append(row)
    if tool_images:
        rows.append({"role": "user", "content": tool_images})
    payload: dict[str, Any] = {"model": model, "messages": rows}
    parameters = capabilities.supported_parameters
    if "stream" in parameters:
        payload["stream"] = True
        if "stream_options" in parameters:
            payload["stream_options"] = {"include_usage": True}
    if capabilities.tools and schemas:
        payload["tools"] = [
            {"type": "function", "function": {
                "name": schema["name"], "description": schema.get("description", ""),
                "parameters": schema.get("input_schema", schema.get("parameters", {})),
            }} for schema in schemas
        ]
        if "tool_choice" in parameters:
            payload["tool_choice"] = "auto"
        if "parallel_tool_calls" in parameters:
            payload["parallel_tool_calls"] = True
    return payload
