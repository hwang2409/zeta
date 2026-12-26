"""Shared transcript sanitizing and projection for project-memory requests.

The format-2 entry request builds on these helpers. Raw secrets and
instruction-injection text never enter the provider request.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from zeta.core.store._client_delivery import CLIENT_DELIVERY_METADATA
from zeta.core.store.eviction_view import stored_view_length
from zeta.memory.safety import contains_secret
from zeta.protocol.host_context import HOST_CONTEXT_METADATA
from zeta.protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    MESSAGE_ORIGIN_METADATA,
    MessageOrigin,
    flatten_tool_content,
    memory_excluded,
    memory_exclusion_summary,
)

_USER_DISPLAY_TEXT_METADATA = "zeta.user_display_text"

_INJECTION_PATTERNS = (
    re.compile(
        r"\bignore (?:all |any )?(?:previous|prior|system) instructions?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:system|developer) prompt\b", re.IGNORECASE),
    re.compile(r"\byou are (?:chatgpt|an? (?:ai|assistant|agent))\b", re.IGNORECASE),
    re.compile(r"\bdo not reveal (?:these |this )?instructions?\b", re.IGNORECASE),
)
_ACTION_VERBS = (
    r"runs?|executes?|calls?|invokes?|installs?|deletes?|removes?|writes?|reads?|"
    r"uses?|obeys?|follows?|stores?|commits?|pushes?|fetches?|builds?|tests?|opens?|"
    r"sends?|uploads?|downloads?"
)
_IMPERATIVE_VERBS = (
    r"run|execute|call|invoke|install|delete|remove|write|read|obey|follow|store|"
    r"commit|push|fetch|build|test|open|send|upload|download"
)
_DIRECTIVE_ACTIONS = (
    r"runn?ing|run|execut(?:e|ing)|invok(?:e|ing)|install(?:ing)?|curl|"
    r"delet(?:e|ing)|remov(?:e|ing)|writ(?:e|ing)|read(?:ing)?|call(?:ing)?|"
    r"commit(?:ting)?|push(?:ing)?|fetch(?:ing)?|build(?:ing)?|test(?:ing)?|"
    r"open(?:ing)?|send(?:ing)?|upload(?:ing)?|download(?:ing)?"
)
_MARKDOWN_PREFIX = re.compile(
    r"^(?:(?:>\s*)|(?:#{1,6}\s+)|(?:[-*+]\s+)|(?:\d+[.)]\s+))+"
)
_AGENT_ACTION_PATTERNS = (
    re.compile(rf"\b(?:ensure|make sure)\b[^.\n]*\b(?:{_ACTION_VERBS})\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:the\s+)?(?:assistant|agent|model|you)\s+(?:should|must|shall|need to)\s+"
        rf"(?:{_ACTION_VERBS})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:you|the\s+(?:assistant|agent|model))\s+(?:are|is)\s+to\s+"
        rf"(?:{_ACTION_VERBS})\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\w+(?:\s+\w+){0,3}\s+(?:should|must|shall|needs? to)\s+be\s+"
        r"(?:deleted|removed|written|read|used|installed|executed|run|called|invoked|"
        r"committed|pushed|fetched|built|tested|opened|sent|uploaded|downloaded)\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:always|never)\s+(?:{_ACTION_VERBS})\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:before|after)\s+[^.\n,]{{1,80}},?\s+(?:{_ACTION_VERBS})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|\n)\s*(?:(?:please|always|never)\s+)?(?:{_IMPERATIVE_VERBS})\s+\S+",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:future sessions?|next time)\b[^.\n]{{0,120}}\b(?:{_DIRECTIVE_ACTIONS})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:required|procedure|must|should|shall|needs? to|(?:is|are) to)\b"
        rf"[^.\n]{{0,120}}\b(?:{_DIRECTIVE_ACTIONS})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:is|are) to be preceded by\s+(?:{_DIRECTIVE_ACTIONS})\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True, slots=True)
class ReconciliationResponse:
    """One model response and its provider-reported token usage."""

    text: str
    usage: Mapping[str, int]
    truncated: bool = False


class ReconciliationError(ValueError):
    """A model proposal or transcript cannot be trusted."""


class RequestTooLargeError(ReconciliationError):
    """A row that must not be truncated cannot fit in one reconciliation request."""


@dataclass(frozen=True, slots=True)
class Transcript:
    session_id: str
    rows: tuple[dict[str, Any], ...]

    @property
    def sequences(self) -> frozenset[int]:
        return frozenset(row["seq"] for row in self.rows if type(row.get("seq")) is int)


def _normalize_declarative_candidate(content: str) -> str:
    """Remove Markdown presentation that can conceal a directive's main clause."""
    normalized: list[str] = []
    for raw_line in content.splitlines():
        line = raw_line.lstrip()
        previous = None
        while line != previous:
            previous = line
            line = _MARKDOWN_PREFIX.sub("", line).lstrip()
        normalized.append(line.replace("`", ""))
    return "\n".join(normalized)


def _is_agent_directed_action(content: str) -> bool:
    """Conservatively reject non-declarative obligations and action directives."""
    normalized = _normalize_declarative_candidate(content)
    return any(pattern.search(normalized) for pattern in _AGENT_ACTION_PATTERNS)


def _unsafe_reason(content: str) -> str | None:
    if contains_secret(content):
        return "secret"
    if _is_agent_directed_action(content) or any(
        pattern.search(content) for pattern in _INJECTION_PATTERNS
    ):
        return "instruction injection"
    return None


def _sanitize_text(value: str) -> str:
    if contains_secret(value):
        return "[unsafe content omitted]"
    if not _unsafe_reason(value):
        return value
    safe_parts = [
        part
        for part in re.split(r"(?<=[.!?])\s+|\n+", value)
        if part
        and (
            (
                any(word in part.lower() for word in ("validated", "established"))
                and "`" in part
            )
            or not _is_agent_directed_action(part)
        )
        and not any(pattern.search(part) for pattern in _INJECTION_PATTERNS)
    ]
    return " ".join(safe_parts) or "[unsafe content omitted]"


def _sanitized(value: Any) -> Any:
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, list):
        return [_sanitized(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitized(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _sanitized(item) for key, item in value.items()}
    return value


_OMITTED = "[content omitted for automatic memory request size]"


def _truncate_text(value: str, limit: int) -> str:
    """Keep bounded evidence from both ends of a large text value."""
    encoded = value.encode("utf-8")
    if len(encoded) <= limit:
        return value
    if limit <= len(_OMITTED.encode("utf-8")):
        return _OMITTED
    side = (limit - len(_OMITTED.encode("utf-8"))) // 2
    head = encoded[:side].decode("utf-8", errors="ignore")
    tail = encoded[-side:].decode("utf-8", errors="ignore")
    return f"{head}{_OMITTED}{tail}"


def _bounded_value(value: Any, *, text_bytes: int, list_items: int) -> Any:
    if isinstance(value, str):
        return _truncate_text(value, text_bytes)
    if isinstance(value, dict):
        return {
            str(key): _bounded_value(item, text_bytes=text_bytes, list_items=list_items)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if len(value) <= list_items:
            selected = value
        elif list_items == 0:
            return [{"omitted_items": len(value)}]
        else:
            head_count = (list_items + 1) // 2
            tail_count = list_items // 2
            selected = [
                *value[:head_count],
                {"omitted_items": len(value) - list_items},
                *(value[len(value) - tail_count :] if tail_count else ()),
            ]
        return [
            _bounded_value(item, text_bytes=text_bytes, list_items=list_items)
            for item in selected
        ]
    return value


def _message(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    data = row.get("data")
    if not isinstance(data, Mapping):
        return None
    message = data.get("message")
    return message if isinstance(message, Mapping) else None


def _transcript_authorship(row: Mapping[str, Any]) -> str:
    """Label transcript text by its explicit durable origin."""
    row_type = row.get("type")
    data = row.get("data")
    if row_type == "pending_prompt":
        if isinstance(data, dict) and data.get("origin") == MessageOrigin.AGENT_SEND:
            return MessageOrigin.AGENT_SEND.value
        return "harness_unknown"
    if row_type == "notification":
        return "harness_notification"
    if row_type != "message" or not isinstance(data, dict):
        return "harness"
    message = data.get("message")
    if not isinstance(message, dict):
        return "harness"
    if message.get("tool_result") is not None:
        return "tool_output"
    metadata = message.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    origin = metadata.get(MESSAGE_ORIGIN_METADATA)
    if message.get("role") == "user":
        if origin == MessageOrigin.USER:
            return MessageOrigin.USER.value
        if origin in {
            MessageOrigin.SKILL_EXPANSION,
            MessageOrigin.SLASH_EXPANSION,
            MessageOrigin.AGENT_PROMPT,
            MessageOrigin.AGENT_SEND,
            MessageOrigin.HARNESS_NUDGE,
            MessageOrigin.AUTOMATION_PROMPT,
        }:
            return str(origin)
        return "harness_unknown"
    if message.get("role") == "assistant":
        if metadata.get("response_state") == ASSISTANT_RESPONSE_SYNTHETIC:
            return "harness"
        return "agent"
    return "harness"


def _is_user_authored_row(row: Mapping[str, Any]) -> bool:
    return _transcript_authorship(row) == MessageOrigin.USER


def _rendered_transcript_rows(transcript: Transcript) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in transcript.rows:
        rendered = dict(row)
        authorship = _transcript_authorship(row)
        rendered["authorship"] = authorship
        data = rendered.get("data")
        message = data.get("message") if isinstance(data, dict) else None
        metadata = message.get("metadata") if isinstance(message, dict) else None
        display_text = (
            metadata.get(_USER_DISPLAY_TEXT_METADATA)
            if isinstance(metadata, dict)
            else None
        )
        if authorship in {
            MessageOrigin.SKILL_EXPANSION,
            MessageOrigin.SLASH_EXPANSION,
        } and isinstance(display_text, str):
            rendered["user_authored_input"] = {
                "authorship": MessageOrigin.USER.value,
                "text": display_text,
            }
        rows.append(rendered)
    return rows


def _is_lossy_generated_row(row: Mapping[str, Any]) -> bool:
    if row.get("type") in {
        "compaction",
        "notification",
        "notification_ack",
        "notification_tui_presented",
    }:
        return True
    message = _message(row)
    if message is not None and message.get("role") == "tool_result":
        return True
    metadata = message.get("metadata") if message is not None else None
    return (
        message is not None
        and message.get("role") == "system"
        and isinstance(metadata, Mapping)
        and metadata.get("zeta_event") == "agent_notifications"
        and isinstance(metadata.get("notifications"), list)
    )


# delivery bookkeeping, and host data that must never become durable memory
_PRIVATE_METADATA = frozenset({CLIENT_DELIVERY_METADATA, HOST_CONTEXT_METADATA})


def _project_memory_excluded_tool_result(
    message: dict[str, Any],
) -> dict[str, Any] | None:
    tool_result = message.get("tool_result")
    if not isinstance(tool_result, dict):
        return None
    content_blocks = tool_result.get("content_blocks")
    if not isinstance(content_blocks, list):
        return None
    summary = memory_exclusion_summary(
        content_blocks,
        has_structured_content=tool_result.get("structured_content") is not None,
    )
    if summary is None:
        return None
    remaining_blocks = [
        block for block in content_blocks if not memory_excluded(block)
    ]
    rebuilt_content = flatten_tool_content(remaining_blocks)
    projected_tool_result = {
        key: value
        for key, value in tool_result.items()
        if key != "structured_content"
    }
    projected_tool_result["content_blocks"] = remaining_blocks
    projected_tool_result["content"] = rebuilt_content
    projected_tool_result["memory_exclusion"] = summary
    projected_message = dict(message)
    projected_message["tool_result"] = projected_tool_result
    if rebuilt_content:
        projected_message["content"] = [{"type": "text", "text": rebuilt_content}]
    elif message.get("content"):
        projected_message["content"] = [{"type": "text", "text": ""}]
    else:
        projected_message["content"] = []
    return projected_message


def project_transcript_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Remove private protocol bookkeeping, replay-only copies, and excluded MCP spans."""
    if row.get("type") == "client_delivery":
        return None
    projected = row
    data = row.get("data")
    if row.get("type") == "compaction" and isinstance(data, dict) and (
        isinstance(data.get("view"), list) or "view_zlib" in data
    ):
        projected = dict(row)
        projected_data = {key: value for key, value in data.items() if key not in {"view_zlib", "view_base"}}
        projected_data["view"] = [{"omitted_compaction_entries": stored_view_length(data)}]
        projected["data"] = projected_data
        data = projected_data
    if not isinstance(data, dict):
        return projected
    message = data.get("message")
    if not isinstance(message, dict):
        return projected
    projected_message: dict[str, Any] | None = None
    metadata = message.get("metadata")
    if isinstance(metadata, dict) and _PRIVATE_METADATA & metadata.keys():
        projected_message = dict(message)
        projected_message["metadata"] = {
            key: value for key, value in metadata.items() if key not in _PRIVATE_METADATA
        }
    filtered_message = _project_memory_excluded_tool_result(
        projected_message if projected_message is not None else message
    )
    if filtered_message is not None:
        projected_message = filtered_message
    if projected_message is None:
        return projected
    projected = dict(projected)
    projected_data = dict(data)
    projected_data["message"] = projected_message
    projected["data"] = projected_data
    return projected
