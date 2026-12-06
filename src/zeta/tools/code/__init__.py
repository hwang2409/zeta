"""The code tool and its guest result bridge."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from ...protocol.types import StructuredToolResult, ToolCall, ToolResult
from ...runtime.execution import NestedToolParent, ToolExecutionContext
from .._results import _ERROR_KINDS, text_block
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
        text = json.dumps({"head": head, "omitted_bytes": omitted, "tail": tail}, ensure_ascii=False)
        if len(text.encode()) <= FRAME:
            return text
        size //= 2


def _nested_error(result: ToolResult, error_class: str) -> dict[str, str | int | bool]:
    # Only copy closed categories, process scalars and the generated spill ID.
    structured = result.structured_content or {}
    error = structured.get("error")
    kind = error.get("kind") if isinstance(error, dict) else None
    diagnostic: dict[str, str | int | bool] = {
        "class": error_class,
        "kind": "canceled" if result.is_canceled else
        kind if isinstance(kind, str) and kind in _ERROR_KINDS else "error",
    }
    exit_code = structured.get("exit_code")
    if type(exit_code) is int and -(2**31) <= exit_code < 2**31:
        diagnostic["exit_code"] = exit_code
    timed_out = structured.get("timed_out")
    if type(timed_out) is bool:
        diagnostic["timed_out"] = timed_out
    for block in result.content_blocks or ():
        path = block.get("spill_path")
        if isinstance(path, str) and (match := re.fullmatch(r"-([0-9a-f]{32})\.txt", path[-37:])):
            diagnostic["spill_id"] = match[1]
            break
    return diagnostic


def _finalize_result(
    source: str, content: str, output_bytes: int, summaries: list[dict[str, Any]], *, error: bool,
) -> StructuredToolResult:
    calls = sorted(summaries, key=lambda summary: summary["index"])
    if not error:
        calls = [{key: value for key, value in row.items() if key != "error"} for row in calls]
    projection = {
        "version": 1, "state": "error" if error else "completed",
        "source_sha256": hashlib.sha256(source.encode(errors="surrogatepass")).hexdigest(),
        "calls": calls, "output_bytes": output_bytes, "omitted_calls": 0,
    }
    while calls and len(json.dumps(projection).encode()) > FRAME:
        calls.pop()
        projection["omitted_calls"] += 1
    if error:
        for row in calls:
            if (diagnostic := row.get("error")) is not None:
                content += f"\nNested call {row['index']}: {row['name']} ({diagnostic['kind']}"
                if "exit_code" in diagnostic:
                    content += f", exit {diagnostic['exit_code']}"
                content += ")."
                break
    return {"content": [text_block(content)], "isError": error,
            "structuredContent": {"code_mode": projection}}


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
        if name in execute.exposed_names and not unexposed:
            summary = f"{name}: {state} ({len(result.content.encode(errors='surrogatepass'))} bytes)"
            row = {"id": inner_id, "name": name, "index": index, "state": state, "summary": summary}
            if state != "completed":
                row["summary"] += f" [{error_class}]"
                row["error"] = _nested_error(result, error_class)
            summaries.append(row)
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
    return _finalize_result(source, content, len(emitted), summaries, error=error)


def register(registry: ToolRegistry) -> None:
    if registry.code_mode_enabled:
        registry.register(
            "code", _code, binding="shared", requires_approval=False,
            parameters={"type": "object", "properties": {"script": {"type": "string"}},
                        "required": ["script"], "additionalProperties": False},
        )
