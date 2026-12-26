"""Deterministic bounded search-unit rendering for transcript rows."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from zeta.core.checkpoints import ConversationEntry, active_branch
from zeta.memory.safety import redact_secrets
from zeta.protocol.types import MESSAGE_ORIGIN_METADATA, MessageOrigin
from zeta.transcript_search.source import _SAFE_ARGUMENTS, MAX_DIAGNOSTIC_CHARS

MAX_UNIT_BYTES = 12 * 1024
MAX_TOOL_DIGEST_BYTES = 4 * 1024
_UNIT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class TranscriptUnit:
    """One bounded search document with a trusted source range."""

    schema_version: int
    unit_id: str
    turn_id: str
    project_id: str
    session_id: str
    seq_start: int
    seq_end: int
    started_at: str | None
    ended_at: str | None
    origin: str
    kind: Literal["turn", "child_report"]
    chunk_index: int
    chunk_count: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TranscriptUnit:
        return cls(**dict(value))


@dataclass(slots=True)
class _Turn:
    rows: list[Mapping[str, Any]]
    human: list[str]
    inputs: list[str]
    assistant: list[str]
    tools: list[str]
    completed: bool = False


@dataclass(frozen=True, slots=True)
class RenderedTranscript:
    """Search units plus the first seq of the turn still open at the end."""

    units: tuple[TranscriptUnit, ...]
    open_turn_seq: int | None


def render_transcript(
    project_id: str,
    session_id: str,
    rows: Iterable[Mapping[str, Any]],
) -> RenderedTranscript:
    """Render completed turns and parent-visible child reports deterministically.

    A turn starts at the first message after a completed turn (a user prompt or
    a background-notification nudge), so rendering any suffix that starts at a
    turn boundary yields the same units as rendering the whole transcript.
    """

    entries = sorted(
        (
            ConversationEntry.from_dict(row)
            for row in rows
            if type(row.get("seq")) is int and row.get("type") != "header"
        ),
        key=lambda entry: entry.seq,
    )
    ordered = [entry.to_dict() for entry in active_branch(entries)]
    units: list[TranscriptUnit] = []
    turn: _Turn | None = None
    call_names: dict[str, str] = {}
    for row in ordered:
        report = _child_report(row)
        if report is not None:
            units.extend(_report_units(project_id, session_id, row, report))
            continue
        message = _message(row)
        if message is None:
            continue
        if turn is not None and turn.completed:
            units.extend(_turn_units(project_id, session_id, turn))
            turn = None
        if turn is None:
            turn = _Turn([], [], [], [], [])
        turn.rows.append(row)
        role = message.get("role")
        if role == "user":
            text = _message_text(message)
            if text:
                if _is_human(message, row):
                    turn.human.append(text)
                else:
                    turn.inputs.append(text)
        elif role == "assistant":
            text = _message_text(message)
            if (
                text
                and message.get("metadata", {}).get("response_state") != "synthetic"
            ):
                turn.assistant.append(text)
            for call in _tool_calls(message):
                call_id = call.get("id")
                name = call.get("name")
                if isinstance(call_id, str) and isinstance(name, str):
                    call_names[call_id] = name
                turn.tools.append(_tool_call_digest(call))
            turn.completed = _completed_assistant(message)
        elif role == "tool_result":
            result = message.get("tool_result")
            if isinstance(result, Mapping):
                turn.tools.append(_tool_result_digest(result, call_names))
    open_turn_seq = None
    if turn is not None:
        if turn.completed:
            units.extend(_turn_units(project_id, session_id, turn))
        else:
            open_turn_seq = int(turn.rows[0]["seq"])
    return RenderedTranscript(
        tuple(
            sorted(
                units, key=lambda unit: (unit.seq_start, unit.kind, unit.chunk_index)
            )
        ),
        open_turn_seq,
    )


def _message(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if row.get("type") != "message":
        return None
    data = row.get("data")
    message = data.get("message") if isinstance(data, Mapping) else None
    return message if isinstance(message, Mapping) else None


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    values = [
        block["text"]
        for block in content
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]
    return "\n".join(value.strip() for value in values if value.strip())


def _is_human(message: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    metadata = message.get("metadata")
    origin = (
        metadata.get(MESSAGE_ORIGIN_METADATA) if isinstance(metadata, Mapping) else None
    )
    return origin == MessageOrigin.USER.value


def _completed_assistant(message: Mapping[str, Any]) -> bool:
    # Tool calls are persisted as completed before they run; their results follow.
    if _tool_calls(message):
        return False
    metadata = message.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    state = metadata.get("response_state")
    if state is not None:
        return state == "completed"
    return not metadata.get("turn_failed")


def _tool_calls(message: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    calls: list[Mapping[str, Any]] = []
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                continue
            call = block.get("tool_call")
            if isinstance(call, Mapping):
                calls.append(call)
    return calls


def _tool_call_digest(call: Mapping[str, Any]) -> str:
    name = str(call.get("name") or "unknown")
    arguments = call.get("arguments")
    fields: list[str] = []
    if isinstance(arguments, Mapping):
        keys = sorted(str(key) for key in arguments)
        fields.append("arguments=" + ",".join(keys[:24]))
        for key in _SAFE_ARGUMENTS:
            value = arguments.get(key)
            if isinstance(value, str) and value:
                fields.append(f"{key}={_bounded_text(redact_secrets(value), 320)}")
    return _bounded_text(f"Tool {name} call: {'; '.join(fields)}", 720)


def _tool_result_digest(result: Mapping[str, Any], names: Mapping[str, str]) -> str:
    call_id = result.get("tool_call_id")
    name = names.get(call_id, "unknown") if isinstance(call_id, str) else "unknown"
    status = "error" if result.get("is_error") else "success"
    content = result.get("content")
    text = content if isinstance(content, str) else ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    diagnostic = ""
    if lines:
        selected = [lines[0]] if len(lines) == 1 else [lines[0], lines[-1]]
        diagnostic = "; diagnostics=" + " | ".join(
            _bounded_text(line, MAX_DIAGNOSTIC_CHARS) for line in selected
        )
    projected_size = result.get("source_bytes")
    size = (
        projected_size
        if type(projected_size) is int and projected_size >= 0
        else len(content.encode("utf-8"))
        if isinstance(content, str)
        else 0
    )
    return _bounded_text(f"Tool {name} result: {status}; bytes={size}{diagnostic}", 720)


def _child_report(row: Mapping[str, Any]) -> tuple[str, str, str] | None:
    if row.get("type") != "notification":
        return None
    data = row.get("data")
    if not isinstance(data, Mapping) or data.get("kind") != "agent_completion":
        return None
    text = data.get("text")
    if not isinstance(text, str) or not text:
        return None
    return (
        str(data.get("description") or "child agent"),
        str(data.get("status") or "unknown"),
        text,
    )


def _turn_units(project_id: str, session_id: str, turn: _Turn) -> list[TranscriptUnit]:
    sections: list[str] = []
    sections.extend(f"Human: {text}" for text in turn.human)
    sections.extend(f"Input: {text}" for text in turn.inputs)
    sections.extend(f"Agent: {text}" for text in turn.assistant)
    if turn.tools:
        digest = _bounded_utf8("\n".join(turn.tools), MAX_TOOL_DIGEST_BYTES)
        sections.append("Tool activity:\n" + digest)
    origin = "human" if turn.human else "unverified_input"
    return _make_units(
        project_id, session_id, turn.rows, origin, "turn", "\n\n".join(sections)
    )


def _report_units(
    project_id: str,
    session_id: str,
    row: Mapping[str, Any],
    report: tuple[str, str, str],
) -> list[TranscriptUnit]:
    description, status, text = report
    rendered = f"Child report ({description}, {status}):\n{text}"
    return _make_units(
        project_id, session_id, [row], "parent_visible_child", "child_report", rendered
    )


def _make_units(
    project_id: str,
    session_id: str,
    rows: list[Mapping[str, Any]],
    origin: str,
    kind: Literal["turn", "child_report"],
    text: str,
) -> list[TranscriptUnit]:
    text = redact_secrets(text)
    if not text.strip():
        return []
    seq_start = int(rows[0]["seq"])
    seq_end = int(rows[-1]["seq"])
    turn_id = _stable_id(session_id, kind, seq_start, seq_end)
    chunks = _split_utf8(text, MAX_UNIT_BYTES)
    timestamps = [_timestamp(row) for row in rows]
    timestamps = [value for value in timestamps if value is not None]
    base = TranscriptUnit(
        schema_version=_UNIT_SCHEMA_VERSION,
        unit_id="",
        turn_id=turn_id,
        project_id=project_id,
        session_id=session_id,
        seq_start=seq_start,
        seq_end=seq_end,
        started_at=timestamps[0] if timestamps else None,
        ended_at=timestamps[-1] if timestamps else None,
        origin=origin,
        kind=kind,
        chunk_index=0,
        chunk_count=len(chunks),
        text="",
    )
    return [
        replace(
            base,
            unit_id=_stable_id(turn_id, str(index)),
            chunk_index=index,
            text=chunk,
        )
        for index, chunk in enumerate(chunks)
    ]


def _timestamp(row: Mapping[str, Any]) -> str | None:
    data = row.get("data")
    if not isinstance(data, Mapping):
        return None
    value = data.get("created_at") or data.get("timestamp")
    return value if isinstance(value, str) else None


def _stable_id(*parts: str | int) -> str:
    source = "\0".join(str(part) for part in parts).encode()
    return hashlib.sha256(source).hexdigest()[:32]


def _bounded_text(value: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", value).strip()
    return clean if len(clean) <= max_chars else clean[: max_chars - 1] + "…"


def _bounded_utf8(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore") + "…"


def _split_utf8(value: str, max_bytes: int) -> list[str]:
    remaining = value.strip()
    chunks: list[str] = []
    while len(remaining.encode("utf-8")) > max_bytes:
        encoded = remaining.encode("utf-8")
        prefix = encoded[:max_bytes].decode("utf-8", errors="ignore")
        split = max(prefix.rfind("\n\n"), prefix.rfind("\n"), prefix.rfind(" "))
        if split < max_bytes // 2:
            split = len(prefix)
        chunk = prefix[:split].rstrip()
        chunks.append(chunk)
        remaining = remaining[len(prefix[:split]) :].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks or [""]
