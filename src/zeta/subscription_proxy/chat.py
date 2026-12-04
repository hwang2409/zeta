"""Closed Chat Completions text and function projection."""

import json
import re
from dataclasses import dataclass
from time import time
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
from .request import decode_json

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")
_ID = re.compile(r"[!-~]{1,256}")


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...]
    stream: bool


def _object(value, required, optional="") -> dict:
    needed = set(required.split())
    if type(value) is not dict or not needed <= value.keys() <= needed | set(optional.split()):
        raise Rejected()
    return value


def _text(value, pattern=None) -> str:
    if type(value) is not str or (pattern is not None and pattern.fullmatch(value) is None):
        raise Rejected()
    return value


def _array(value, maximum, minimum=0) -> list:
    if type(value) is not list or not minimum <= len(value) <= maximum:
        raise Rejected()
    return value


def _function(value, *, call=False):
    wrapper = _object(value, "id type function" if call else "type function")
    if wrapper["type"] != "function":
        raise Rejected()
    return wrapper["function"]


def _call(value) -> ToolUseContent:
    function = _object(_function(value, call=True), "name arguments")
    args = decode_json(_text(function["arguments"]).encode())
    if type(args) is not dict:
        raise Rejected()
    return ToolUseContent(ToolCall(_text(value["id"], _ID), _text(function["name"], _NAME), args))


def _message(value) -> Message:
    obj = _object(value, "role content", "tool_calls tool_call_id")
    role, content = obj["role"], obj["content"]
    if role == "assistant" and "tool_calls" in obj:
        _object(obj, "role content tool_calls")
        if content is not None:
            raise Rejected()
        return Message(MessageRole.ASSISTANT, [_call(call) for call in _array(obj["tool_calls"], 256, 1)])
    text = _text(content)
    if role == "tool":
        _object(obj, "role content tool_call_id")
        return Message(MessageRole.TOOL_RESULT, [TextContent(text)], tool_result=ToolResult(_text(obj["tool_call_id"], _ID), text))
    _object(obj, "role content")
    if role not in ("system", "user", "assistant"):
        raise Rejected()
    return Message(MessageRole(role), [TextContent(text)])


def _tool(value) -> ToolSchema:
    tool = _object(_function(value), "name parameters", "description")
    if type(tool["parameters"]) is not dict:
        raise Rejected()
    _text(tool["name"], _NAME)
    if "description" in tool:
        _text(tool["description"])
    return tool


def parse(body: object) -> ChatRequest:
    data = _object(body, "model messages", "tools stream")
    model = _text(data["model"])
    stream = data.get("stream", False)
    if not 1 <= len(model.encode()) <= 512 or type(stream) is not bool:
        raise Rejected()
    messages = tuple(_message(value) for value in _array(data["messages"], 1024, 1))
    systems = sum(message.role is MessageRole.SYSTEM for message in messages)
    if systems > 256 or systems == len(messages) or any(
        message.role is MessageRole.SYSTEM for message in messages[systems:]
    ) or sum(len(message.content) for message in messages) > 4096:
        raise Rejected()
    if not validate_tool_batches(messages):
        raise Rejected()
    tools = tuple(_tool(value) for value in _array(data.get("tools", []), 256))
    if len({tool["name"] for tool in tools}) != len(tools):
        raise Rejected()
    return ChatRequest(model, messages, tools, stream)


def _tool_call(call: ToolCall) -> dict:
    return {
        "id": call.id, "type": "function", "function": {
            "name": call.name,
            "arguments": json.dumps(call.arguments, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True),
        },
    }


class Response:
    def __init__(self, model: str) -> None:
        self._metadata = {"id": f"chatcmpl_{uuid4().hex}", "created": int(time()), "model": model}
        self._tool_index = 0

    def project(self, terminal: StreamEvent) -> dict:
        message = terminal.message
        if message is None:
            raise Rejected(Fault.UPSTREAM)
        calls = [_tool_call(block.tool_call) for block in message.content if isinstance(block, ToolUseContent)]
        reply = {"role": "assistant", "content": None if calls else "".join(
            block.text for block in message.content if isinstance(block, TextContent)
        )}
        if calls:
            reply["tool_calls"] = calls
        return {
            **self._metadata, "object": "chat.completion",
            "choices": [{"index": 0, "message": reply, "finish_reason": terminal.data["stop_reason"]}],
            "usage": terminal.data["usage"],
        }

    def chunk(self, delta: dict, finish=None) -> bytes:
        value = {
            **self._metadata, "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return b"data: " + json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode() + b"\n\n"

    def delta(self, event: StreamEvent) -> bytes | None:
        if event.delta is not None:
            return self.chunk({"content": event.delta})
        if event.tool_call is not None:
            frame = self.chunk({"tool_calls": [{"index": self._tool_index, **_tool_call(event.tool_call)}]})
            self._tool_index += 1
            return frame
        return None


def error(fault: Fault) -> tuple[int, dict]:
    status, kind, message = fault.value
    return status, {"error": {
        "message": "Invalid Chat request." if fault is Fault.INVALID else message,
        "type": kind, "param": None, "code": None,
    }}
