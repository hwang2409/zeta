"""Deterministic bounded search-unit rendering for transcript rows."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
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


def _is_mapping(value: Any) -> bool:
    return type(value) is dict or isinstance(value, Mapping)


def render_transcript_units(
    project_id: str,
    session_id: str,
    rows: Iterable[Mapping[str, Any]],
) -> tuple[TranscriptUnit, ...]:
    """Render completed turns and parent-visible child reports deterministically."""

    entries = sorted(
        (
            ConversationEntry.from_dict(row)
            for row in rows
            if type(row.get("seq")) is int and row.get("type") != "header"
        ),
        key=lambda entry: entry.seq,
    )
    ordered = [entry.to_dict() for entry in active_branch(entries)]
    return _render_ordered_rows(project_id, session_id, ordered)


def _render_ordered_rows(
    project_id: str,
    session_id: str,
    ordered: Sequence[Mapping[str, Any]],
    *,
    already_redacted: bool = False,
) -> tuple[TranscriptUnit, ...]:
    units, _ = _render_ordered_rows_with_tail(
        project_id, session_id, ordered, already_redacted=already_redacted
    )
    return units


def _render_ordered_rows_with_tail(
    project_id: str,
    session_id: str,
    ordered: Sequence[Mapping[str, Any]],
    *,
    already_redacted: bool = False,
) -> tuple[tuple[TranscriptUnit, ...], tuple[Mapping[str, Any], ...]]:
    units: list[TranscriptUnit] = []
    turn: _Turn | None = None
    turn_start: int | None = None
    call_names: dict[str, str] = {}
    for index, row in enumerate(ordered):
        row_type = row.get("type")
        if row_type == "notification":
            report = _child_report(row)
            if report is not None:
                units.extend(
                    _report_units(
                        project_id,
                        session_id,
                        row,
                        report,
                        already_redacted=already_redacted,
                    )
                )
            continue
        if row_type != "message":
            continue
        data = row.get("data")
        if type(data) is not dict and not isinstance(data, Mapping):
            continue
        message = data.get("message")
        if type(message) is not dict and not isinstance(message, Mapping):
            continue
        role = message.get("role")
        if role == "user":
            if turn is not None and turn.completed:
                units.extend(
                    _turn_units(
                        project_id,
                        session_id,
                        turn,
                        already_redacted=already_redacted,
                    )
                )
                turn = None
            if turn is None:
                turn = _Turn([], [], [], [], [])
                turn_start = index
            turn.rows.append(row)
            text = _message_text(message)
            if text:
                if _is_human(message, row):
                    turn.human.append(text)
                else:
                    turn.inputs.append(text)
            continue
        if turn is None:
            continue
        turn.rows.append(row)
        if role == "assistant":
            text = _message_text(message)
            if text:
                metadata = message.get("metadata")
                if not (
                    (type(metadata) is dict or isinstance(metadata, Mapping))
                    and metadata.get("response_state") == "synthetic"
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
            if type(result) is dict or isinstance(result, Mapping):
                turn.tools.append(_tool_result_digest(result, call_names))
    active_tail: tuple[Mapping[str, Any], ...] = ()
    if turn is not None:
        if turn.completed:
            units.extend(
                _turn_units(
                    project_id,
                    session_id,
                    turn,
                    already_redacted=already_redacted,
                )
            )
        elif turn_start is not None:
            active_tail = tuple(ordered[turn_start:])
    return (
        tuple(
            sorted(units, key=lambda unit: (unit.seq_start, unit.kind, unit.chunk_index))
        ),
        active_tail,
    )


def _message(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if row.get("type") != "message":
        return None
    data = row.get("data")
    message = data.get("message") if _is_mapping(data) else None
    return message if _is_mapping(message) else None


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if type(content) is not list and not isinstance(content, list):
        return ""
    if len(content) == 1:
        block = content[0]
        if (type(block) is dict or isinstance(block, Mapping)) and block.get(
            "type"
        ) == "text":
            text = block.get("text")
            if type(text) is str or isinstance(text, str):
                return text.strip()
        return ""
    values = [
        stripped
        for block in content
        if (type(block) is dict or isinstance(block, Mapping))
        and block.get("type") == "text"
        and isinstance((text := block.get("text")), str)
        and (stripped := text.strip())
    ]
    return "\n".join(values)


def _is_human(message: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    metadata = message.get("metadata")
    origin = (
        metadata.get(MESSAGE_ORIGIN_METADATA) if _is_mapping(metadata) else None
    )
    return origin == MessageOrigin.USER.value


def _completed_assistant(message: Mapping[str, Any]) -> bool:
    metadata = message.get("metadata")
    metadata = metadata if _is_mapping(metadata) else {}
    state = metadata.get("response_state")
    if state is not None:
        return state == "completed"
    return not metadata.get("turn_failed")


def _tool_calls(message: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    calls: list[Mapping[str, Any]] = []
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if not _is_mapping(block) or block.get("type") != "tool_use":
                continue
            call = block.get("tool_call")
            if _is_mapping(call):
                calls.append(call)
    return calls


def _tool_call_digest(call: Mapping[str, Any]) -> str:
    name = str(call.get("name") or "unknown")
    arguments = call.get("arguments")
    fields: list[str] = []
    if _is_mapping(arguments):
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
    if not _is_mapping(data) or data.get("kind") != "agent_completion":
        return None
    text = data.get("text")
    if not isinstance(text, str) or not text:
        return None
    return (
        str(data.get("description") or "child agent"),
        str(data.get("status") or "unknown"),
        text,
    )


def _turn_units(
    project_id: str,
    session_id: str,
    turn: _Turn,
    *,
    already_redacted: bool = False,
) -> list[TranscriptUnit]:
    sections: list[str] = []
    if turn.human:
        sections.extend(f"Human: {text}" for text in turn.human)
    if turn.inputs:
        sections.extend(f"Input: {text}" for text in turn.inputs)
    if turn.assistant:
        sections.extend(f"Agent: {text}" for text in turn.assistant)
    if turn.tools:
        digest = _bounded_utf8("\n".join(turn.tools), MAX_TOOL_DIGEST_BYTES)
        sections.append("Tool activity:\n" + digest)
    origin = "human" if turn.human else "unverified_input"
    return _make_units(
        project_id,
        session_id,
        turn.rows,
        origin,
        "turn",
        "\n\n".join(sections),
        already_redacted=already_redacted,
    )


def _report_units(
    project_id: str,
    session_id: str,
    row: Mapping[str, Any],
    report: tuple[str, str, str],
    *,
    already_redacted: bool = False,
) -> list[TranscriptUnit]:
    description, status, text = report
    rendered = f"Child report ({description}, {status}):\n{text}"
    return _make_units(
        project_id,
        session_id,
        [row],
        "parent_visible_child",
        "child_report",
        rendered,
        already_redacted=already_redacted,
    )


def _make_units(
    project_id: str,
    session_id: str,
    rows: list[Mapping[str, Any]],
    origin: str,
    kind: Literal["turn", "child_report"],
    text: str,
    *,
    already_redacted: bool = False,
) -> list[TranscriptUnit]:
    if not already_redacted:
        text = redact_secrets(text)
    if not text.strip():
        return []
    seq_start = int(rows[0]["seq"])
    seq_end = int(rows[-1]["seq"])
    turn_id = hashlib.sha256(
        f"{session_id}\0{kind}\0{seq_start}\0{seq_end}".encode()
    ).hexdigest()[:32]
    chunks = _split_utf8(text, MAX_UNIT_BYTES)
    started_at: str | None = None
    ended_at: str | None = None
    for row in rows:
        ts = _timestamp(row)
        if ts is not None:
            if started_at is None:
                started_at = ts
            ended_at = ts
    chunk_count = len(chunks)
    if chunk_count == 1:
        return [
            TranscriptUnit(
                schema_version=_UNIT_SCHEMA_VERSION,
                unit_id=hashlib.sha256(f"{turn_id}\00".encode()).hexdigest()[:32],
                turn_id=turn_id,
                project_id=project_id,
                session_id=session_id,
                seq_start=seq_start,
                seq_end=seq_end,
                started_at=started_at,
                ended_at=ended_at,
                origin=origin,
                kind=kind,
                chunk_index=0,
                chunk_count=1,
                text=chunks[0],
            )
        ]
    return [
        TranscriptUnit(
            schema_version=_UNIT_SCHEMA_VERSION,
            unit_id=hashlib.sha256(f"{turn_id}\0{index}".encode()).hexdigest()[:32],
            turn_id=turn_id,
            project_id=project_id,
            session_id=session_id,
            seq_start=seq_start,
            seq_end=seq_end,
            started_at=started_at,
            ended_at=ended_at,
            origin=origin,
            kind=kind,
            chunk_index=index,
            chunk_count=chunk_count,
            text=chunk,
        )
        for index, chunk in enumerate(chunks)
    ]


def _timestamp(row: Mapping[str, Any]) -> str | None:
    data = row.get("data")
    if type(data) is not dict and not isinstance(data, Mapping):
        return None
    value = data.get("created_at") or data.get("timestamp")
    return value if type(value) is str or isinstance(value, str) else None


def _stable_id(*parts: str | int) -> str:
    source = "\0".join(str(part) for part in parts).encode()
    return hashlib.sha256(source).hexdigest()[:32]


def _bounded_text(value: str, max_chars: int) -> str:
    clean = " ".join(value.split())
    return clean if len(clean) <= max_chars else clean[: max_chars - 1] + "…"


def _bounded_utf8(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore") + "…"


def _split_utf8(value: str, max_bytes: int) -> list[str]:
    remaining = value.strip()
    if len(remaining) * 4 <= max_bytes:
        return [remaining] if remaining else [""]
    chunks: list[str] = []
    while True:
        encoded = remaining.encode("utf-8")
        if len(encoded) <= max_bytes:
            break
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
