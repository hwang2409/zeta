"""The text and client-tool subset of Anthropic Messages."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import uuid4

from ..protocol.tool_batches import validate_tool_batches
from ..protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
)
from ..providers.anthropic import MessagesEvent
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
    stream: bool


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
    return MessagesRequest(model, max_tokens, tuple(messages), tuple(tools), stream)


def _usage(usage: object, *, initial: bool = False) -> dict:
    if not isinstance(usage, Mapping) or "input_tokens" not in usage or (not initial and "output_tokens" not in usage):
        raise Rejected(Fault.UPSTREAM)
    public = {key: usage[key] for key in _USAGE if key in usage}
    if any(type(value) is not int or value < 0 for value in public.values()):
        raise Rejected(Fault.UPSTREAM)
    if initial:
        public.setdefault("output_tokens", 0)
    return public


def _tool(id_: object, name: object, arguments: object) -> dict:
    if not isinstance(arguments, dict):
        raise Rejected()
    check_json(arguments)
    return {"type": "tool_use", "id": _id(id_), "name": _id(name), "input": arguments}


def _message(model: str, content: list, stop: str | None, usage: dict) -> dict:
    return {
        "id": f"msg_{uuid4().hex}", "type": "message", "role": "assistant",
        "content": content, "model": model, "stop_reason": stop, "stop_sequence": None,
        "usage": usage,
    }


def project(event: StreamEvent, model: str) -> dict:
    message = event.message
    stop = event.data.get("stop_reason")
    if (
        not isinstance(message, Message) or message.role is not MessageRole.ASSISTANT
        or event.data.get("truncated", False) is not False
        or event.data.get("has_stop_sequence", False) is not False or stop not in _STOPS
    ):
        raise Rejected(Fault.UPSTREAM)
    usage = _usage(event.data.get("usage"))
    content = []
    try:
        for block in message.content:
            if isinstance(block, TextContent) and isinstance(block.text, str):
                block.text.encode("utf-8")
                content.append({"type": "text", "text": block.text})
            elif isinstance(block, ToolUseContent) and isinstance(block.tool_call, ToolCall):
                call = block.tool_call
                content.append(_tool(call.id, call.name, call.arguments))
            else:
                raise Rejected()
    except (Rejected, TypeError, ValueError):
        raise Rejected(Fault.UPSTREAM) from None
    return _message(model, content, stop, usage)


def _sse(payload: dict) -> bytes:
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"event: {payload['type']}\ndata: {data}\n\n".encode()


class Stream:
    def __init__(self, model: str) -> None:
        self._model = model
        self._next_index = 0
        self._block_open = False

    def delta(self, event: StreamEvent) -> bytes | None:
        if not isinstance(event, MessagesEvent):
            return None
        frame = event.frame
        try:
            if event.type is StreamEventType.MESSAGE_START:
                usage = _usage(frame["usage"], initial=True)
                return _sse({"type": "message_start", "message": _message(self._model, [], None, usage)})
            if frame["index"] != self._next_index:
                raise Rejected()
            kind = frame["type"]
            if kind == "content_block_start":
                if self._block_open:
                    raise Rejected()
                block = frame["content_block"]
                if block["type"] == "tool_use":
                    _tool(block["id"], block["name"], block["input"])
                elif block["type"] != "text":
                    raise Rejected()
                self._block_open = True
            elif not self._block_open:
                raise Rejected()
            elif kind == "content_block_stop":
                self._block_open = False
                self._next_index += 1
            return _sse(frame)
        except (Rejected, TypeError, ValueError, RecursionError):
            raise Rejected(Fault.UPSTREAM) from None

    def finish(self, event: StreamEvent) -> bytes:
        if self._block_open:
            raise Rejected(Fault.UPSTREAM)
        message = project(event, self._model)
        return _sse({"type": "message_delta", "delta": {
            "stop_reason": message["stop_reason"], "stop_sequence": None,
        }, "usage": message["usage"]}) + _sse({"type": "message_stop"})

    @staticmethod
    def failure(fault: Fault) -> bytes:
        _, kind, message = fault.value
        return _sse({"type": "error", "error": {"type": kind, "message": message}})
