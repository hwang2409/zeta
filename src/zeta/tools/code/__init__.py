"""The code tool and its guest result bridge."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from ...protocol import _fast_json
from ...protocol.types import ToolCall, ToolResult
from ...runtime.execution import NestedToolParent, ToolExecutionContext
from .._results import text_block
from ._guest import FRAME, GuestError, run_guest

if TYPE_CHECKING:
    from ..registry import ToolRegistry


def _bounded_output(data: bytes) -> str:
    if len(data) <= FRAME:
        return data.decode()
    # The marker stays valid JSON even if the head and tail cut the original JSON.
    size = FRAME // 2 - 128
    while True:
        head = data[:size].decode(errors="ignore")
        tail = data[-size:].decode(errors="ignore")
        omitted = len(data) - len(head.encode()) - len(tail.encode())
        text = _fast_json.dumps_str({"head": head, "omitted_bytes": omitted, "tail": tail})
        if len(text.encode()) <= FRAME:
            return text
        size //= 2


async def _code(arguments, abort_signal, *, execution_context: ToolExecutionContext):
    call = execution_context.tool_call
    execute = execution_context.nested_tool_executor
    if execute is None:
        return ToolResult(call.id, "code mode needs an owning AgentLoop", is_error=True)
    summaries = []

    async def dispatch(name, arguments, index):
        inner_id = f"{call.id}:code:{index}"
        result = await execute(ToolCall(inner_id, name, arguments), NestedToolParent(call.id, index))
        structured = result.structured_content or {}
        error = structured.get("error") or {}
        state = "canceled" if result.is_canceled else "error" if result.is_error else "completed"
        error_class = (
            "AbortError" if result.is_canceled else "ToolDenied"
            if isinstance(error, dict) and error.get("kind") == "denied" else "ToolError"
        )
        unexposed = result.content.startswith(f"tool {name!r} is not exposed to code mode")
        if not unexposed:
            summary = f"{name}: {state} ({len(result.content.encode(errors='surrogatepass'))} bytes)"
            if state != "completed":
                summary += f" [{error_class}]"
            summaries.append({
                "id": inner_id, "name": name, "index": index,
                "state": state, "summary": summary,
            })
        if result.is_error or result.is_canceled:
            return {"ok": False, "error": {
                "name": error_class,
                "tool": name, "callId": index, "content": result.content,
                "structuredContent": result.structured_content, "canceled": result.is_canceled,
            }}
        return {"ok": True, "value": {
            "content": result.content, "structuredContent": result.structured_content,
            "isCanceled": result.is_canceled,
        }}

    source = arguments["script"]
    error = False
    emitted = b""
    try:
        emitted = await run_guest(source, sorted(execute.exposed_names), dispatch)
        content = _bounded_output(emitted)
    except (GuestError, TimeoutError, UnicodeError) as exc:
        error = True
        content = str(exc) or "code mode wall deadline exceeded"
    summaries.sort(key=lambda summary: summary["index"])
    projection = {
        "version": 1, "state": "error" if error else "completed",
        "source_sha256": hashlib.sha256(source.encode(errors="surrogatepass")).hexdigest(),
        "calls": summaries, "output_bytes": len(emitted), "omitted_calls": 0,
    }
    while summaries and len(_fast_json.dumps_bytes(projection)) > FRAME:
        summaries.pop()
        projection["omitted_calls"] += 1
    return {"content": [text_block(content)], "isError": error,
            "structuredContent": {"code_mode": projection}}


def register(registry: ToolRegistry) -> None:
    if registry.code_mode_enabled:
        registry.register(
            "code", _code, binding="shared", requires_approval=False,
            parameters={"type": "object", "properties": {"script": {"type": "string"}},
                        "required": ["script"], "additionalProperties": False},
        )
