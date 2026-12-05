"""The text and client-tool subset of non-stream Anthropic Messages."""

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import uuid4

from ..protocol.tool_batches import validate_tool_batches
from ..protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    TextContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
)
from .errors import Fault, Rejected
from .request import check_json

MESSAGES = 1024
BLOCKS = 1024
TOOLS = 256
_USAGE = (
    "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
)
_STOPS = ("end_turn", "tool_use", "max_tokens", "pause_turn", "refusal")


@dataclass(frozen=True, slots=True)
class MessagesRequest:
    model: str
    max_tokens: int
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...]


def _object(value: object, required: set[str], optional: tuple[str, ...] = ()) -> dict:
    if not isinstance(value, dict) or required - value.keys() or value.keys() - required - set(optional):
        raise Rejected()
    return value


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise Rejected()
    return value


def _id(value: object, limit: int = 256) -> str:
    text = _text(value)
    if not text or len(text.encode("utf-8")) > limit:
        raise Rejected()
    return text


def _array(value: object, limit: int, *, minimum: int = 0) -> list:
    if not isinstance(value, list) or not minimum <= len(value) <= limit:
        raise Rejected()
    return value


def _text_block(value: object) -> TextContent:
    block = _object(value, {"type", "text"})
    if block["type"] != "text":
        raise Rejected()
    return TextContent(_text(block["text"]))


def _text_blocks(value: object) -> list[TextContent]:
    if isinstance(value, str):
        return [TextContent(value)]
    return [_text_block(block) for block in _array(value, BLOCKS, minimum=1)]


def parse(body: object) -> MessagesRequest:
    data = _object(body, {"model", "max_tokens", "messages"}, ("system", "tools", "stream"))
    stream = data.get("stream", False)
    if type(stream) is not bool:
        raise Rejected()
    if stream:
        raise Rejected(Fault.STREAM)
    model = _id(data["model"], 512)
    max_tokens = data["max_tokens"]
    if type(max_tokens) is not int or max_tokens < 1:
        raise Rejected()
    messages: list[Message] = []
    if "system" in data:
        messages.append(Message(MessageRole.SYSTEM, _text_blocks(data["system"])))
    for value in _array(data["messages"], MESSAGES, minimum=1):
        message = _object(value, {"role", "content"})
        if message["role"] not in ("user", "assistant"):
            raise Rejected()
        role = MessageRole(message["role"])
        content = message["content"]
        if isinstance(content, str):
            messages.append(Message(role, [TextContent(content)]))
            continue
        blocks: list[TextContent | ToolUseContent] = []
        results: list[Message] = []
        for value in _array(content, BLOCKS):
            if not isinstance(value, dict):
                raise Rejected()
            kind = value.get("type")
            if kind == "text":
                blocks.append(_text_block(value))
            elif kind == "tool_use" and role is MessageRole.ASSISTANT:
                block = _object(value, {"type", "id", "name", "input"})
                if not isinstance(block["input"], dict):
                    raise Rejected()
                blocks.append(ToolUseContent(ToolCall(_id(block["id"]), _id(block["name"]), block["input"])))
            elif kind == "tool_result" and role is MessageRole.USER and not blocks:
                block = _object(value, {"type", "tool_use_id", "content"}, ("is_error",))
                is_error = block.get("is_error", False)
                if type(is_error) is not bool:
                    raise Rejected()
                text = _text_blocks(block["content"])
                result = ToolResult(
                    _id(block["tool_use_id"]), "\n".join(part.text for part in text), is_error,
                    content_blocks=None if isinstance(block["content"], str) else [
                        {"type": "text", "text": part.text, "truncated": False} for part in text
                    ],
                )
                results.append(Message(MessageRole.TOOL_RESULT, text, tool_result=result))
            else:
                raise Rejected()
        messages.extend(results)
        if blocks or not results:
            messages.append(Message(role, blocks))
    if not validate_tool_batches(messages):
        raise Rejected()
    tools = []
    for value in _array(data.get("tools", []), TOOLS):
        tool = _object(value, {"name", "input_schema"}, ("description",))
        _id(tool["name"])
        schema = tool["input_schema"]
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise Rejected()
        if "description" in tool:
            _text(tool["description"])
        tools.append(tool)
    return MessagesRequest(model, max_tokens, tuple(messages), tuple(tools))


def project(event: StreamEvent, model: str) -> dict:
    message = event.message
    usage = event.data.get("usage")
    stop = event.data.get("stop_reason")
    if (
        not isinstance(message, Message) or message.role is not MessageRole.ASSISTANT
        or event.data.get("truncated", False) is not False
        or event.data.get("has_stop_sequence", False) is not False or stop not in _STOPS
        or not isinstance(usage, Mapping) or not {"input_tokens", "output_tokens"} <= usage.keys()
    ):
        raise Rejected(Fault.UPSTREAM)
    public_usage = {key: usage[key] for key in _USAGE if key in usage}
    if any(type(value) is not int or value < 0 for value in public_usage.values()):
        raise Rejected(Fault.UPSTREAM)
    content = []
    try:
        for block in message.content:
            if isinstance(block, TextContent) and isinstance(block.text, str):
                block.text.encode("utf-8")
                content.append({"type": "text", "text": block.text})
            elif isinstance(block, ToolUseContent) and isinstance(block.tool_call, ToolCall):
                call = block.tool_call
                if not isinstance(call.arguments, dict):
                    raise Rejected()
                check_json(call.arguments)
                content.append({"type": "tool_use", "id": _id(call.id), "name": _id(call.name), "input": call.arguments})
            else:
                raise Rejected()
    except (Rejected, TypeError, ValueError):
        raise Rejected(Fault.UPSTREAM) from None
    return {
        "id": f"msg_{uuid4().hex}", "type": "message", "role": "assistant",
        "content": content, "model": model, "stop_reason": stop, "stop_sequence": None,
        "usage": public_usage,
    }
