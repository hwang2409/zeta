"""The code tool and its guest result bridge."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from ...protocol.types import (
    StructuredToolResult,
    ToolCall,
    ToolContentBlock,
    ToolResult,
)
from ...runtime.execution import NestedToolParent, ToolExecutionContext
from .._results import _ERROR_KINDS, text_block
from ._guest import (
    FRAME,
    NESTED_TOOL_ERROR_LIMIT,
    GuestError,
    _bound_utf8,
    _json_bytes,
    run_guest,
)

if TYPE_CHECKING:
    from ..registry import ToolRegistry


# Text budget of one inner result; the rest of the frame holds the reply
# envelope, the spill note, and the structured content that still fits.
INNER_TEXT_BYTES = FRAME - 8 * 1024


def output_budget(registry: ToolRegistry, context: ToolExecutionContext | None) -> int:
    """Characters a tool may produce: one bridge frame for an inner `code` call."""
    return INNER_TEXT_BYTES if context is not None and context.code_frame else registry.max_output_chars


def inner_text_limit(blocks: list[ToolContentBlock]) -> int:
    """Characters of an inner result's text that fit the frame after JSON escaping."""
    text = "".join(block["text"] for block in blocks if block["type"] == "text")
    limit = INNER_TEXT_BYTES
    while (size := len(_json_bytes(text[:limit]))) > INNER_TEXT_BYTES:
        limit = limit * INNER_TEXT_BYTES // size
    return limit


def _fit_frame(reply: dict[str, Any], holder: dict[str, Any]) -> dict[str, Any]:
    """Drop the largest structured keys until the reply fits one bridge frame."""
    structured = holder["structuredContent"]
    if not isinstance(structured, dict):
        return reply
    try:
        if len(_json_bytes(reply)) <= FRAME:
            return reply
        sizes = {key: len(_json_bytes({key: value})) for key, value in structured.items()}
        holder["structuredContent"] = {"omitted_keys": list(structured)}
        room = FRAME - len(_json_bytes(reply))
    except (ValueError, TypeError, RecursionError):
        return reply  # the bridge reports a reply that is not JSON-compatible
    kept = dict(structured)
    for key in sorted(sizes, key=sizes.__getitem__, reverse=True):
        if sum(sizes[name] for name in kept) <= room:
            break
        del kept[key]
    holder["structuredContent"] = {**kept, "omitted_keys": [key for key in structured if key not in kept]}
    return reply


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
    started: list[str], uncaught_call: int | None,
) -> StructuredToolResult:
    calls = sorted(summaries, key=lambda summary: summary["index"])
    projection = {
        "version": 1, "state": "error" if error else "completed",
        "source_sha256": hashlib.sha256(source.encode(errors="surrogatepass")).hexdigest(),
        "calls": calls, "output_bytes": output_bytes, "omitted_calls": 0,
    }
    while calls and len(json.dumps(projection).encode()) > FRAME:
        calls.pop()
        projection["omitted_calls"] += 1
    failed = next((row for row in calls if row["index"] == uncaught_call and "error" in row), None)
    if failed is not None:
        diagnostic = failed["error"]
        exit_suffix = f", exit {diagnostic['exit_code']}" if "exit_code" in diagnostic else ""
        content += f"\nNested call {failed['index']}: {failed['name']} ({diagnostic['kind']}{exit_suffix})."
    if error and started:
        # The children keep running after a failed script; the model must know their handles.
        content += f"\nStarted background agents: {', '.join(started)}."
    return {"content": [text_block(content)], "isError": error,
            "structuredContent": {"code_mode": projection}}


def _is_bash_exit_nonzero(name: str, result: ToolResult) -> bool:
    """True when bash ran to completion with a nonzero exit code rather than failing."""
    if name != "bash" or not result.is_error or result.is_canceled:
        return False
    structured = result.structured_content
    if not isinstance(structured, dict) or structured.get("timed_out") is True:
        return False
    error = structured.get("error")
    if not isinstance(error, dict) or error.get("kind") != "exit_nonzero":
        return False
    exit_code = structured.get("exit_code")
    return type(exit_code) is int and exit_code > 0


async def _code(arguments, abort_signal, *, execution_context: ToolExecutionContext):
    call = execution_context.tool_call
    execute = execution_context.nested_tool_executor
    if execute is None:
        return ToolResult(call.id, "code mode needs an owning AgentLoop", is_error=True)
    summaries = []
    started: list[str] = []

    async def dispatch(name, arguments, index, approval_wait, wall_left):
        inner_id = f"{call.id}:code:{index}"
        parent = NestedToolParent(call.id, index, approval_wait, wall_left)
        result = await execute(ToolCall(inner_id, name, arguments), parent)
        structured = result.structured_content or {}
        error = structured.get("error") or {}
        if name == "agent" and not result.is_error and isinstance(handle := structured.get("child_instance_id"), str):
            started.append(handle)
        bash_nonzero = _is_bash_exit_nonzero(name, result)
        rejected = (result.is_error or result.is_canceled) and not bash_nonzero
        state = "canceled" if result.is_canceled else "error" if rejected else "completed"
        error_class = (
            "AbortError" if result.is_canceled else "ToolDenied"
            if isinstance(error, dict) and error.get("kind") == "denied" else "ToolError"
        )
        unexposed = result.content.startswith(f"tool {name!r} is not exposed to code mode")
        if name in execute.exposed_names and not unexposed:
            exit_code = structured.get("exit_code") if name == "bash" else None
            exit_note = f", exit {exit_code}" if bash_nonzero and type(exit_code) is int else ""
            summary = f"{name}: {state} ({len(result.content.encode(errors='surrogatepass'))} bytes{exit_note})"
            row: dict[str, Any] = {"id": inner_id, "name": name, "index": index, "state": state, "summary": summary}
            if name == "bash" and type(exit_code) is int and not rejected:
                row["exit_code"] = exit_code
            if state != "completed":
                row["summary"] += f" [{error_class}]"
                row["error"] = _nested_error(result, error_class)
            summaries.append(row)
        if rejected:
            holder = {
                "name": error_class,
                "tool": name, "callId": index, "content": result.content,
                "structuredContent": result.structured_content, "canceled": result.is_canceled,
            }
            # Catch gets the whole retry payload. Uncaught reporting gets only text
            # deliberately supplied as a diagnostic by the tool or its gate.
            message = error.get("message") if isinstance(error, dict) else None
            diagnostic = _bound_utf8(message, NESTED_TOOL_ERROR_LIMIT) if isinstance(message, str) else ""
            return _fit_frame({"ok": False, "error": holder, "diagnostic": diagnostic}, holder)
        holder = {
            "content": result.content, "structuredContent": result.structured_content,
            "isCanceled": result.is_canceled,
        }
        if name == "bash" and type(structured.get("exit_code")) is int:
            holder["exit_code"] = structured["exit_code"]
        return _fit_frame({"ok": True, "value": holder}, holder)

    source = arguments["script"]
    error = False
    emitted = b""
    uncaught_call = None
    try:
        emitted = await run_guest(source, sorted(execute.exposed_names), dispatch)
        content = _bounded_output(emitted)
    except (GuestError, TimeoutError, UnicodeError) as exc:
        error = True
        content = str(exc) or "code mode wall deadline exceeded"
        if isinstance(exc, GuestError):
            uncaught_call = exc.call_index
    return _finalize_result(
        source, content, len(emitted), summaries, error=error, started=started, uncaught_call=uncaught_call,
    )


def register(registry: ToolRegistry) -> None:
    if registry.code_mode_enabled:
        registry.register(
            "code", _code, binding="shared", requires_approval=False,
            parameters={"type": "object", "properties": {"script": {"type": "string"}},
                        "required": ["script"], "additionalProperties": False},
        )
