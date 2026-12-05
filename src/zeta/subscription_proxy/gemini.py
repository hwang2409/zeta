"""Closed Gemini generateContent adapter over canonical completion."""

import json
from dataclasses import dataclass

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
from ..providers.google_wire import (
    _CALL_ID,
    _FINISH,
    _FUNCTION_NAME,
    _USAGE_CAP,
    _compact,
)
from .errors import Fault, Rejected
from .request import BODY, STRING, check_json

_FINISH_REASON = {canonical: native for native, canonical in _FINISH.items()}
_STATUS = {
    400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 404: "NOT_FOUND",
    413: "RESOURCE_EXHAUSTED", 429: "RESOURCE_EXHAUSTED",
    502: "UNAVAILABLE", 500: "INTERNAL",
}


@dataclass(frozen=True, slots=True)
class GeminiRequest:
    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...]


def _shape(value, required, optional="") -> dict:
    keys = set(required.split())
    if type(value) is not dict or not keys <= value.keys() <= keys | set(optional.split()):
        raise Rejected()
    return value


def _parts(value, maximum=256) -> list:
    if type(value) is not list or not 1 <= len(value) <= maximum:
        raise Rejected()
    return value


def _text(value, pattern=None) -> str:
    if type(value) is not str or (pattern is not None and pattern.fullmatch(value) is None):
        raise Rejected()
    return value


def _bounded_object(value) -> dict:
    if type(value) is not dict or len(_compact(value)) > STRING:
        raise Rejected()
    return value


def _declarations(value) -> tuple[ToolSchema, ...]:
    tool = _shape(_parts(value, 1)[0], "functionDeclarations")
    declarations = []
    names = set()
    for declaration in _parts(tool["functionDeclarations"]):
        obj = _shape(declaration, "name parameters", "description")
        name = _text(obj["name"], _FUNCTION_NAME)
        if name in names:
            raise Rejected()
        names.add(name)
        _text(obj.get("description", ""))
        _bounded_object(obj["parameters"])
        declarations.append(obj)
    return tuple(declarations)


def _text_part(part) -> TextContent:
    return TextContent(_text(_shape(part, "text")["text"]))


def _call_part(part) -> ToolUseContent:
    call = _shape(_shape(part, "functionCall")["functionCall"], "id name args")
    return ToolUseContent(ToolCall(
        _text(call["id"], _CALL_ID), _text(call["name"], _FUNCTION_NAME), _bounded_object(call["args"]),
    ))


def _results(parts, calls: dict[str, str]) -> list[Message]:
    results = {}
    for part in parts:
        obj = _shape(_shape(part, "functionResponse")["functionResponse"], "id name response")
        call_id = _text(obj["id"], _CALL_ID)
        if call_id in results or calls.get(call_id) != _text(obj["name"], _FUNCTION_NAME):
            raise Rejected()
        text = _text(_shape(obj["response"], "result")["result"])
        results[call_id] = Message(MessageRole.TOOL_RESULT, [TextContent(text)], tool_result=ToolResult(call_id, text))
    if results.keys() != calls.keys():
        raise Rejected()
    return [results[call_id] for call_id in calls]


def _contains(part, key: str) -> bool:
    return type(part) is dict and key in part


def _contents(values: list, messages: list[Message]) -> None:
    calls = {}
    count = len(messages)
    for value in values:
        content = _shape(value, "role parts")
        role, parts = content["role"], _parts(content["parts"])
        count += len(parts)
        if count > 4096 or role not in ("user", "model"):
            raise Rejected()
        if role == "user" and _contains(parts[0], "functionResponse"):
            messages.extend(_results(parts, calls))
        elif role == "model" and _contains(parts[0], "functionCall"):
            blocks = [_call_part(part) for part in parts]
            messages.append(Message(MessageRole.ASSISTANT, blocks))
            calls = {block.tool_call.id: block.tool_call.name for block in blocks}
            continue
        else:
            canonical = MessageRole.USER if role == "user" else MessageRole.ASSISTANT
            messages.append(Message(canonical, [_text_part(part) for part in parts]))
        calls = {}


def parse(body: object, model: str) -> GeminiRequest:
    data = _shape(body, "contents", "systemInstruction tools generationConfig")
    if "generationConfig" in data:
        count = _shape(data["generationConfig"], "candidateCount")["candidateCount"]
        if type(count) is not int or count != 1:
            raise Rejected()
    messages = []
    if "systemInstruction" in data:
        system = _shape(data["systemInstruction"], "parts")
        messages.extend(Message(MessageRole.SYSTEM, [_text_part(part)]) for part in _parts(system["parts"]))
    _contents(_parts(data["contents"], 1024), messages)
    # System parts and result batches expand to separate messages at the Google seam.
    if len(messages) > 1024 or not validate_tool_batches(messages):
        raise Rejected()
    tools = _declarations(data["tools"]) if "tools" in data else ()
    return GeminiRequest(model, tuple(messages), tools)


def _response_part(block) -> dict:
    if isinstance(block, TextContent) and block.path is None and block.size is None:
        return {"text": _text(block.text)}
    if isinstance(block, ToolUseContent):
        call = block.tool_call
        return {"functionCall": {
            "id": _text(call.id, _CALL_ID), "name": _text(call.name, _FUNCTION_NAME),
            "args": _bounded_object(call.arguments),
        }}
    raise Rejected()


def _usage(value) -> dict:
    usage = _shape(value, "prompt_tokens completion_tokens total_tokens")
    if any(type(n) is not int or not 0 <= n <= _USAGE_CAP for n in usage.values()):
        raise Rejected()
    prompt, completion, total = (usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if prompt + completion != total:
        raise Rejected()
    return {"promptTokenCount": prompt, "candidatesTokenCount": completion, "totalTokenCount": total}


def _candidate(terminal: StreamEvent) -> dict:
    message = terminal.message
    if message is None or message.role is not MessageRole.ASSISTANT or message.tool_result is not None:
        raise Rejected()
    reason = _FINISH_REASON.get(_text(terminal.data.get("stop_reason")))
    parts = [_response_part(block) for block in _parts(message.content)]
    calls = [part["functionCall"]["id"] for part in parts if "functionCall" in part]
    if reason is None or (len(parts) if reason == "FUNCTION_CALL" else 0) != len(calls) or len(calls) != len(set(calls)):
        raise Rejected()
    return {"index": 0, "content": {"role": "model", "parts": parts}, "finishReason": reason}


def project(terminal: StreamEvent) -> dict:
    try:
        data = {"candidates": [_candidate(terminal)], "usageMetadata": _usage(terminal.data.get("usage"))}
        check_json(data)
        if len(json.dumps(data, allow_nan=False, separators=(",", ":"))) > BODY:
            raise Rejected()
    except (Rejected, AttributeError, ValueError, TypeError, RecursionError):
        raise Rejected(Fault.UPSTREAM) from None
    return data


def error(fault: Fault) -> tuple[int, dict]:
    status, _, message = fault.value
    if status == 400:
        message = "Invalid Gemini request."
    return status, {"error": {"code": status, "message": message, "status": _STATUS[status]}}
