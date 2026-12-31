"""Text blocks and normalized tool execution results."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from ..protocol.types import (
    StructuredContentValue,
    StructuredToolResult,
    ToolContentBlock,
    ToolResult,
    ToolTextBlock,
)
from ._spill import SpillArtifact
from ._validation import validate_tool_result

_logger = logging.getLogger("zeta.tools.registry")


class _BoundedText:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._parts: list[str] = []
        self._length = 0
        self._full_size = 0
        self._has_line = False
        self.truncated = False

    @property
    def retained_chars(self) -> int:
        return self._length

    @property
    def full_size(self) -> int:
        return self._full_size

    def append(self, value: str) -> None:
        self._full_size += len(value.encode("utf-8"))
        remaining = self.limit - self._length
        if remaining > 0:
            retained = value[:remaining]
            self._parts.append(retained)
            self._length += len(retained)
        if len(value) > remaining:
            self.truncated = True

    def add_truncated_bytes(self, byte_count: int) -> None:
        self._full_size += byte_count


    def begin_line(self) -> None:
        if self._has_line:
            self.append("\n")
        self._has_line = True


    def render(self, *, full_size: int | None = None) -> ToolTextBlock:
        return text_block(
            "".join(self._parts),
            full_size=self.full_size if full_size is None else full_size,
        )


def text_block(
    text: str,
    *,
    cap: int | None = None,
    full_size: int | None = None,
) -> ToolTextBlock:
    """Build a text block and expose any output cap to the caller."""

    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("text block cap must be a positive integer")
    if full_size is not None and (type(full_size) is not int or full_size < 0):
        raise ValueError("text block full_size must be a nonnegative integer")
    original_size = len(text.encode("utf-8")) if full_size is None else full_size
    shown = text if cap is None else text[:cap]
    truncated = shown != text or original_size > len(shown.encode("utf-8"))
    return {
        "type": "text",
        "text": shown,
        "truncated": truncated,
        "full_size": original_size,
    }


def _success_result(
    block: ToolTextBlock,
    *,
    structured_content: Mapping[str, StructuredContentValue] | None = None,
) -> StructuredToolResult:
    normalized_content = (
        None if structured_content is None else dict(structured_content)
    )
    return {
        "content": [block],
        "isError": False,
        "structuredContent": normalized_content,
    }


def _error_result(
    message: str,
    *,
    kind: str = "error",
    hint: str = "",
    diagnostic: str | None = None,
) -> StructuredToolResult:
    """Build an error; its diagnostic must be safe apart from any retry payload."""
    return {
        "content": [text_block(message)],
        "isError": True,
        "structuredContent": {
            "error": {"kind": kind, "hint": hint, "message": message if diagnostic is None else diagnostic},
        },
    }


_ERROR_HINTS: dict[str, str] = {
    "timeout": "increase the timeout or use run_background for long-running work",
    "signal": "the process was terminated by a signal",
    "output_pipe": "the process output could not be captured",
    "launch": "check that Bash is installed and executable on PATH",
    "exit_nonzero": "check stderr; the process ran but exited nonzero",
    "unknown_tool": "call one of the registered tools listed in the schemas",
    "code_only_tool": "call this tool inside `code` (await tools.<name>(...)), not as a top-level tool call",
    "invalid_tool_action": "use one of the actions listed in the tool schema",
    "tool_action_not_allowed": "use an action allowed by the session tool policy",
    "invalid_arguments": "reread the tool schema and retry with correct arguments",
    "denied": "the user denied approval; do not retry without new context",
    "canceled": "the tool call was canceled; retry only if still useful",
    "sandbox_violation": "retarget to a path inside the session cwd",
    "invalid_result": "the tool handler returned a malformed result",
    "account_limit": "the account reached its usage limit; retry after the reset or switch accounts",
    "refused": "the provider refused the request; change the request before retrying",
    "unavailable": "the service or account is not available; read the message before retrying",
    "error": "",
}
_ERROR_KINDS: frozenset[str] = frozenset(_ERROR_HINTS)


def _extract_error_message(result: StructuredToolResult) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    for block in content:
        if isinstance(block, Mapping) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                return text
    return ""


def _infer_error_kind(
    result: StructuredToolResult, structured: Mapping[str, Any]
) -> str:
    if structured.get("timed_out") is True:
        return "timeout"
    exit_code = structured.get("exit_code")
    if isinstance(exit_code, int) and exit_code != 0:
        return "exit_nonzero"
    message = _extract_error_message(result).lower()
    if not message:
        return "error"
    if message.startswith("tool execution canceled"):
        return "canceled"
    if message.startswith("tool execution denied"):
        return "denied"
    if message.startswith("unknown tool"):
        return "unknown_tool"
    if message.startswith("invalid arguments"):
        return "invalid_arguments"
    if message.startswith("invalid tool "):
        return "invalid_result"
    if "path escaped" in message or "sandbox integrity" in message:
        return "sandbox_violation"
    return "error"


def _apply_error_governance(
    result: StructuredToolResult, tool_name: str, *, copy_message: bool = True,
) -> StructuredToolResult:
    """Ensure every tool error carries structuredContent.error = {tool, kind, hint}.

    ``kind`` is normalized against the closed :data:`_ERROR_KINDS` taxonomy;
    unknown values are logged and remapped through :func:`_infer_error_kind`.
    ``tool`` and ``hint`` follow the same fallback pattern: caller-provided
    strings win, and the seam only fills in defaults when the caller left
    the field empty.
    """

    if not result.get("isError"):
        return result
    raw_structured = result.get("structuredContent")
    structured: dict[str, Any] = (
        dict(raw_structured) if isinstance(raw_structured, Mapping) else {}
    )
    existing = structured.get("error")
    error: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
    kind = error.get("kind")
    if not isinstance(kind, str) or not kind:
        kind = _infer_error_kind(result, structured)
    elif kind not in _ERROR_KINDS:
        _logger.warning(
            "unknown error kind %r from tool %r; normalizing to inferred kind",
            kind,
            tool_name,
        )
        kind = _infer_error_kind(result, structured)
    hint = error.get("hint")
    if not isinstance(hint, str) or not hint:
        hint = _ERROR_HINTS.get(kind, "")
    existing_tool = error.get("tool")
    if not isinstance(existing_tool, str) or not existing_tool:
        error["tool"] = tool_name
    error["kind"] = kind
    error["hint"] = hint
    # Code rejections reserve error.message for producer-authored diagnostics.
    # In particular, a retry payload in the text block is not a diagnostic.
    if copy_message and "message" not in error:
        message = _extract_error_message(result)
        if message:
            error["message"] = message
    structured["error"] = error
    return {**result, "structuredContent": structured}


def _legacy_result(result: ToolResult) -> StructuredToolResult:
    if type(result.content) is not str:
        return _error_result("invalid tool result: content", kind="invalid_result")
    blocks = (
        result.content_blocks
        if result.content_blocks is not None
        else [text_block(result.content)]
    )
    try:
        structured_result: dict[str, object] = {
            "content": blocks,
            "isError": result.is_error,
            "structuredContent": None,
        }
        if result.is_canceled:
            structured_result["isCanceled"] = True
        return validate_tool_result(structured_result)
    except ValueError as exc:
        return _error_result(f"invalid tool result: {exc}", kind="invalid_result")


def _spill_preview(
    text: str,
    path: Path,
    full_size: int,
    limit: int,
    *,
    tail: str | None = None,
    partial: str | None = None,
) -> str:
    if limit <= 0:
        return ""
    saved = (
        f"full output saved to {path}"
        if partial is None
        else f"output saved to {path} ({partial})"
    )
    note = (
        f"\n\n[output truncated: {full_size} bytes total; {saved}. "
        "Read it with read using offset/limit.]\n\n"
    )
    if len(note) >= limit:
        return text[:limit]
    available = limit - len(note)
    tail_size = min(256, available // 5)
    head_size = available - tail_size
    tail_text = text if tail is None else tail
    shown_tail = tail_text[-tail_size:] if tail_size else ""
    return text[:head_size] + note + shown_tail


async def _normalize_result_async(
    result: StructuredToolResult,
    max_output_chars: int,
    *,
    spill: Callable[[Mapping[str, str]], Awaitable[Mapping[str, SpillArtifact]]],
) -> StructuredToolResult:
    """Normalize output and preserve oversized blocks as one result group."""

    spill_texts: dict[str, str] = {}
    # The display budget is measured in characters, so len() is a conservative,
    # constant-time spill decision that does not encode complete output here.
    remaining = max_output_chars
    for index, block in enumerate(result["content"]):
        if block["type"] != "text":
            continue
        original = block["text"]
        if len(original) > remaining and block.get("spill_path") is None:
            spill_texts[str(index)] = original
        remaining -= min(len(original), remaining)
    spill_paths = await spill(spill_texts) if spill_texts else {}

    content: list[ToolContentBlock] = []
    remaining = max_output_chars
    for index, block in enumerate(result["content"]):
        if block["type"] != "text":
            content.append(block)
            continue
        original = block["text"]
        spill_path = block.get("spill_path")
        if len(original) > remaining and spill_path is None:
            artifact = spill_paths[str(index)]
            full_size = artifact.byte_size
            shown = _spill_preview(
                original, artifact.path, full_size, remaining
            )
            spill_path = str(artifact.path)
        else:
            full_size = block["full_size"]
            shown = original[:remaining]
        normalized = text_block(shown, full_size=full_size)
        if "annotations" in block:
            normalized["annotations"] = block["annotations"]
        if "_meta" in block:
            normalized["_meta"] = dict(block["_meta"])
        normalized["truncated"] = block["truncated"] or shown != original
        if "full_size_chars" in block:
            normalized["full_size_chars"] = block["full_size_chars"]
        if "next_offset" in block:
            normalized["next_offset"] = block["next_offset"]
        if spill_path is not None:
            normalized["spill_path"] = spill_path
        remaining -= len(shown)
        content.append(normalized)
    return {**result, "content": content}
