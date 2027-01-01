"""The built-in bounded sub-agent tool."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ...accounts.status import (
    AccountStatus,
    account_status_text,
    project_account_status,
)
from ...agent.explicit_finish import (
    format_idle_resource_usage,
    idle_resource_usage,
)
from ...agent.presets import (
    GENERAL_PRESET,
    AgentPreset,
    AgentType,
)
from ...agent.receipt import (
    MAX_AGENT_RESULT_BYTES,
    agent_stats,
    build_agent_progress,
    build_agent_receipt,
    encode_json,
    format_agent_stats,
    terminal_state,
)
from ...agent.turn_limit import parse_turn_limit_result
from ...core.agent_progress import live_agent_lifecycle
from ...core.agent_state import (
    BrokenAgentLifecycle,
    LoadedAgentLifecycle,
    MissingAgentLifecycle,
    read_agent_lifecycle_state,
)
from ...core.checkpoints import (
    ConversationEntry,
    ConversationIntegrityError,
)
from ...core.child_lifecycle import (
    NEON_MODELS,
    resolve_recorded_child_model,
    select_legacy_child_lifecycle,
    valid_child_model,
)
from ...core.child_runs import progress_age, provider_switch_field, read_child_lifecycle
from ...core.process.os_sandbox import describe_sandbox
from ...core.store import ConversationStore
from ...core.transcript_recovery.stream import TranscriptObservation
from ...models.catalog import (
    live_model_names,
    provider_for_model,
    refused_everywhere,
    suggested_model_names,
)
from ...protocol.terminal_error import TerminalError, read_terminal_error
from ...protocol.types import (
    Message,
    StructuredContentValue,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from ...skills.agent_catalog import AgentCatalog
from ...worktrees.child import read_record as read_worktree_record
from ..agent_send import _agent_send
from ..code import output_budget
from ..registry import (
    AbortSignal,
    ToolExecutionContext,
    ToolRegistry,
    ToolStreamPublisher,
    text_block,
)
from .approval import ChildApprovalPolicy  # noqa: F401

_TRUNCATION_NOTE = "\n[truncated]"
_TERMINAL_AGENT_STATES = frozenset(
    {"completed", "failed", "canceled", "turn_limit"}
)
_DURABLE_TERMINAL_AGENT_STATES = frozenset({"completed", "failed", "canceled"})
_AGENT_STATES_REQUIRING_OWNER = frozenset({"running", "idle", "parked", "finishing"})
_NONTERMINAL_AGENT_STATES = _AGENT_STATES_REQUIRING_OWNER | {"suspended"}
_VALID_AGENT_STATES = _NONTERMINAL_AGENT_STATES | _DURABLE_TERMINAL_AGENT_STATES
_STATUS_REASON_FALLBACK = "child status unavailable"
_STATUS_REASON_MAX_BYTES = MAX_AGENT_RESULT_BYTES
_STATUS_ROW_STRING_FIELDS = (
    "latest_update",
    "final_result",
    "description",
    "current_step",
    "agent_type",
    "reason",
    "started_at",
    "finished_at",
    "cwd",
)
_MISSING = object()
_AGENT_OUTPUT_CACHE_MAX_ENTRIES = 4
_AGENT_OUTPUT_CACHE_MAX_CHARS = 32 * 1024 * 1024


def _agent_error(message: str, max_bytes: int) -> dict[str, object]:
    result = {
        "content": [text_block(f"agent error: {message}")],
        "isError": True,
        "structuredContent": None,
    }
    if len(encode_json(result)) <= max_bytes:
        return result
    return {
        "content": [text_block("agent error: response exceeds response limit")],
        "isError": True,
        "structuredContent": None,
    }


def _bounded_agent_result(
    result: dict[str, object], max_bytes: int
) -> dict[str, object]:
    if len(encode_json(result)) <= max_bytes:
        return result
    return _agent_error("response exceeds response limit", max_bytes)


def _agent_status_elapsed(
    started_at: str,
    finished_at: str | None,
    *,
    started_monotonic: float | None = None,
    monotonic_pid: int | None = None,
    stored_elapsed: object = _MISSING,
) -> float:
    try:
        started = datetime.fromisoformat(started_at)
        ended = (
            datetime.fromisoformat(finished_at)
            if finished_at is not None
            else datetime.now(UTC)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid child timestamps") from exc
    if finished_at is not None and stored_elapsed is not _MISSING:
        elapsed = max(0.0, float(stored_elapsed))
    elif type(started_monotonic) in {int, float} and monotonic_pid == os.getpid():
        elapsed = max(0.0, time.monotonic() - started_monotonic)
    else:
        elapsed = max(0.0, (ended - started).total_seconds())
    if not math.isfinite(elapsed):
        raise ValueError("invalid child metadata elapsed")
    return elapsed


def _status_int(value: object, field: str, default: int = 0, minimum: int = 0) -> int:
    if value is _MISSING:
        value = default
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid child metadata {field}")
    return value


def _status_text(value: object, field: str, default: str = "") -> str:
    if value is _MISSING:
        return default
    if type(value) is not str:
        if field == "final_result":
            raise TypeError("invalid child final_result")
        raise TypeError(f"invalid child metadata {field}")
    return value


def _sanitize_status_reason(value: object) -> str:
    try:
        text = str(value)
        sanitized = "".join(
            character if ord(character) >= 32 and ord(character) != 127 else " "
            for character in text
        ).strip()
    except BaseException:  # noqa: BLE001 - formatting must not break the boundary
        return _STATUS_REASON_FALLBACK
    return _truncate_status_text(
        sanitized or _STATUS_REASON_FALLBACK,
        _STATUS_REASON_MAX_BYTES,
    )


def _canonical_child_path(session_dir: Path, value: object) -> Path | None:
    if type(value) is not str or not value:
        return None
    try:
        session_root = session_dir.absolute()
        child_path = Path(value).absolute()
        relative = child_path.relative_to(session_root)
    except (OSError, RuntimeError, ValueError):
        return None
    parts = relative.parts
    if (
        len(parts) < 2
        or len(parts) % 2
        or any(parts[index] != "agents" for index in range(0, len(parts), 2))
        or any(not parts[index].isdigit() for index in range(1, len(parts), 2))
    ):
        return None
    return child_path


def _active_agent_receipts(store: object) -> dict[str, Path]:
    receipt_data = getattr(store, "active_agent_receipts", None)
    session_dir = getattr(store, "session_dir", None)
    if not callable(receipt_data) or not isinstance(session_dir, Path):
        raise TypeError("agent status is unavailable outside an agent session")
    receipts: dict[str, Path] = {}

    def add_receipt(handle: object, child_path: object) -> None:
        if type(handle) is not str or not handle:
            return
        canonical_path = _canonical_child_path(session_dir, child_path)
        if canonical_path is not None:
            receipts.setdefault(handle, canonical_path)

    for handle, child_path in receipt_data():
        add_receipt(handle, child_path)

    agent_children = getattr(store, "agent_children", None)
    if callable(agent_children):
        for marker in agent_children().values():
            if type(marker) is not dict:
                continue
            raw_tool_call = marker.get("tool_call")
            if type(raw_tool_call) is not dict:
                continue
            try:
                tool_call = ToolCall.from_dict(raw_tool_call)
            except ValueError:
                continue
            if tool_call.name.casefold() != "agent":
                continue
            add_receipt(
                marker.get("child_instance_id"),
                marker.get("child_session_path"),
            )
    return receipts


def _agent_output_text(message: Message) -> str:
    parts: list[str] = []
    for block in message.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, ToolUseContent):
            arguments = json.dumps(
                block.tool_call.arguments, ensure_ascii=False, sort_keys=True
            )
            parts.append(f"[tool call: {block.tool_call.name} {arguments}]")
    if message.tool_result is not None and not parts:
        parts.append(message.tool_result.content)
    return "\n".join(parts)


def _serialize_agent_transcript(messages: list[Message]) -> str:
    lines: list[str] = []
    for message in messages:
        text = _agent_output_text(message)
        if text:
            lines.append(f"{message.role.value}: {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def _agent_output_page(
    output: str,
    *,
    handle: str,
    offset: int,
    limit: int | None,
    max_bytes: int,
    full_size: int | None = None,
) -> dict[str, object] | None:
    total = len(output)
    full_bytes = len(output.encode("utf-8")) if full_size is None else full_size
    requested_end = total if limit is None else min(total, offset + limit)

    def build(candidate: str, candidate_end: int) -> dict[str, object]:
        block = text_block(candidate, full_size=full_bytes)
        block["full_size_chars"] = total
        block["truncated"] = candidate_end < total
        if candidate_end < total:
            block["next_offset"] = candidate_end
        return {
            "content": [block],
            "isError": False,
            "structuredContent": {
                "handle": handle,
                "offset": offset,
                "truncated": candidate_end < total,
                "total": total,
                **({"next_offset": candidate_end} if candidate_end < total else {}),
            },
        }

    low = offset
    high = min(requested_end, offset + max_bytes)
    while low < high:
        middle = (low + high + 1) // 2
        result = build(output[offset:middle], middle)
        if len(encode_json(result)) <= max_bytes:
            low = middle
        else:
            high = middle - 1
    result = build(output[offset:low], low)
    return result if len(encode_json(result)) <= max_bytes else None


def _read_child_lifecycle(
    store: ConversationStore, child_path: Path, *, recovery: Callable[[], bool] | None = None
) -> tuple[object, str | None]:
    return read_child_lifecycle(
        store, child_path, read_state=read_agent_lifecycle_state, recovery=recovery
    )


def _transcript_entries(
    rows: Iterable[tuple[bytes, bool, Callable[[], object], ConversationEntry | None]],
    child_path: Path,
) -> list[ConversationEntry]:
    entries = []
    for index, (line, final, decode, entry) in enumerate(rows):
        try:
            row = decode()
        except ConversationIntegrityError as exc:
            if final and not line.endswith(b"\n") and isinstance(
                exc.__cause__, (json.JSONDecodeError, UnicodeError)
            ):
                break
            raise ConversationIntegrityError(
                f"invalid conversation row {index + 1}: {child_path}"
            ) from exc
        if index == 0:
            if not isinstance(row, dict) or row.get("type") != "header":
                raise ConversationIntegrityError(
                    f"unsupported conversation schema: {child_path}"
                )
            continue
        if not isinstance(row, dict):
            raise ConversationIntegrityError(
                f"conversation row {index + 1} is not an object: {child_path}"
            )
        entries.append(entry if entry is not None else ConversationEntry.from_dict(row))
    return entries


def _transcript_messages(entries: list[ConversationEntry]) -> Iterable[ConversationEntry]:
    by_id = {entry.id: entry for entry in entries}
    current = entries[-1] if entries else None
    branch: list[ConversationEntry] = []
    seen: set[str] = set()
    while current is not None:
        if current.id in seen:
            raise ConversationIntegrityError(f"conversation parent cycle at {current.id}")
        seen.add(current.id)
        branch.append(current)
        current = by_id.get(current.parent_id) if current.parent_id else None
    return (entry for entry in reversed(branch) if entry.type == "message")


def _observed_transcript_messages(
    child_path: Path, observation: TranscriptObservation
) -> list[Message]:
    # Discovery rejects some transcripts status/output can still display (e.g. a torn tail).
    entries = _transcript_entries(
        ((row.data, row.final, lambda row=row: observation.decode(row),
          observation.entries.get(row.row_number)) for row in observation.rows()),
        child_path,
    )
    validated = {
        id(observation.entries[number]): message
        for number, message in observation.messages.items()
    }
    messages = [
        validated[id(entry)]
        if id(entry) in validated
        else Message.from_dict(entry.data["message"])
        for entry in _transcript_messages(entries)
    ]
    observation.finish_digest()
    return messages


def _unreadable_agent_status(
    handle: str, *, reason: str, started_at: object = None
) -> dict[str, StructuredContentValue]:
    return {
        "handle": handle,
        "state": "failed",
        "started_at": (started_at if type(started_at) is str else "unknown"),
        "finished_at": "unknown",
        "elapsed": 0.0,
        "turns_used": 0,
        "tool_calls": 0,
        "current_step": "unreadable",
        "depth": 0,
        "agent_type": "general",
        "description": "",
        "reason": f"unreadable: {reason}",
    }


def _lost_agent_status(
    item: dict[str, StructuredContentValue], *, requested: bool
) -> dict[str, StructuredContentValue]:
    lost = dict(item)
    lost.pop("account_status", None)
    lost.update(
        state="failed",
        finished_at="unknown",
        elapsed=0.0,
        current_step="lost",
        seconds_since_progress=None,
        reason="lost: owner process exited",
    )
    if requested:
        lost["final_result"] = "lost: owner process exited"
    return lost


def _project_agent_status(
    lifecycle: object,
    handle: str,
    child_path: Path,
    *,
    report_status: str | None = None,
    latest_update: str | None = None,
    requested_handle: str | None = None,
) -> dict[str, StructuredContentValue]:
    if type(lifecycle) is not dict:
        raise ValueError("lifecycle data is not an object")
    if lifecycle.get("handle") != handle:
        raise ValueError("child handle mismatch")

    started_at = lifecycle.get("started_at", "unknown")
    finished_value = lifecycle.get("finished_at", _MISSING)
    finished_at = None if finished_value is _MISSING else finished_value
    state = _status_text(lifecycle.get("state", _MISSING), "state", "unknown")
    if state not in _VALID_AGENT_STATES:
        raise ValueError("invalid child metadata state")
    if state in _DURABLE_TERMINAL_AGENT_STATES and finished_at is None:
        raise ValueError("terminal state has no finished_at")
    if state in _NONTERMINAL_AGENT_STATES and finished_at is not None:
        raise ValueError("non-terminal state has finished_at")

    elapsed = _agent_status_elapsed(
        started_at,
        finished_at,
        started_monotonic=lifecycle.get("started_monotonic"),
        monotonic_pid=lifecycle.get("monotonic_pid"),
        stored_elapsed=lifecycle.get("elapsed", _MISSING),
    )
    turns_used = _status_int(lifecycle.get("turns_used", _MISSING), "turns_used")
    tool_calls = _status_int(lifecycle.get("tool_calls", _MISSING), "tool_calls")
    depth = _status_int(lifecycle.get("depth", _MISSING), "depth", minimum=1)
    current_step = _status_text(
        lifecycle.get("current_step", _MISSING), "current_step", "unknown"
    )
    agent_type = _status_text(
        lifecycle.get("agent_type", _MISSING), "agent_type", "general"
    )
    description = _status_text(lifecycle.get("description", _MISSING), "description")
    cwd = _status_text(lifecycle.get("cwd", _MISSING), "cwd", "")
    projection = (
        parse_turn_limit_result(lifecycle.get("final_result"), child_path)
        if state == "completed"
        else None
    )
    if projection is not None:
        state = projection.status
    item: dict[str, StructuredContentValue] = {
        "handle": handle,
        "state": state,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed": elapsed,
        "turns_used": turns_used,
        "tool_calls": tool_calls,
        "current_step": current_step,
        **({"parked_count": _status_int(lifecycle.get("parked_count", _MISSING), "parked_count", minimum=1)}
           if state == "parked" else {}),
        **progress_age(lifecycle),
        "depth": depth,
        "agent_type": agent_type,
        "description": description,
        "cwd": cwd,
        "model": resolve_recorded_child_model(lifecycle).model,
        **provider_switch_field(lifecycle),
    }
    if state in _NONTERMINAL_AGENT_STATES and (
        account_status := project_account_status(lifecycle.get("account_status"))
    ) is not None:
        item["account_status"] = dict(account_status)
    if projection is not None:
        item["handoff_path"] = projection.handoff_path
        item["final_result"] = projection.readable_text
    if state == "failed" and (error := read_terminal_error(lifecycle.get("terminal_error"))) is not None:
        item["terminal_error"] = dict(error)
    if (worktree := read_worktree_record(lifecycle)) is not None:
        item["worktree"] = f"{worktree['path']}: {worktree.get('state', 'in use')}" + _worktree_snapshot_text(worktree)
    if state == "canceled" and type(reason := lifecycle.get("cancel_reason")) is str:
        item["cancel_reason"] = reason
    if state == "idle":
        idle_since = lifecycle.get("idle_since")
        if type(idle_since) is str:
            item["idle_since"] = idle_since
    if report_status is not None:
        item["report_status"] = report_status
    if latest_update is not None:
        item["latest_update"] = latest_update
    final_result = (
        _status_text(lifecycle.get("final_result", _MISSING), "final_result")
        if finished_at is not None
        else ""
    )
    if state == "failed" and final_result.startswith(("lost:", "unreadable:")):
        item["reason"] = final_result
    if finished_at is not None and requested_handle is not None:
        item["final_result"] = (
            projection.readable_text if projection is not None else final_result
        )
    return item


def _is_finished_agent_status(child: dict[str, StructuredContentValue]) -> bool:
    reason = child.get("reason")
    return (
        type(child.get("state")) is str
        and child.get("state") in _TERMINAL_AGENT_STATES
        and child.get("finished_at") is not None
        and not (
            isinstance(reason, str)
            and reason.startswith(("lost:", "unreadable:"))
        )
    )


_RECENT_TERMINAL_LIMIT = 10
_RECENT_TERMINAL_DESCRIPTION_BYTES = 120


def _settled_at(child: dict[str, StructuredContentValue]) -> datetime:
    settled = datetime.fromisoformat(str(child["finished_at"]))
    return settled if settled.tzinfo is not None else settled.replace(tzinfo=UTC)


def _recent_terminal(
    finished: Sequence[dict[str, StructuredContentValue]],
) -> list[dict[str, StructuredContentValue]]:
    """The newest settled children, newest first, so a caller can find their handles.

    Lost and unreadable children stay in the active listing instead: they need
    attention and have no settlement time.
    """
    newest = sorted(
        finished, key=lambda child: (_settled_at(child), str(child["handle"])), reverse=True
    )
    return [
        {
            "handle": child["handle"],
            "state": child["state"],
            "finished_at": child["finished_at"],
            "description": _truncate_status_text(
                str(child.get("description", "")), _RECENT_TERMINAL_DESCRIPTION_BYTES
            ),
        }
        for child in newest[:_RECENT_TERMINAL_LIMIT]
    ]


def _recent_terminal_text(recent: Sequence[dict[str, StructuredContentValue]]) -> str:
    if not recent:
        return ""
    return "\nrecent finished children (newest first):" + "".join(
        f"\nfinished {child['handle']}: state: {child['state']}; "
        f"finished_at: {child['finished_at']}; description: {child['description']}"
        for child in recent
    )


def _truncate_status_text(value: str, max_bytes: int) -> str:
    if len(encode_json(value)) <= max_bytes:
        return value
    note_size = len(encode_json(_TRUNCATION_NOTE))
    if max_bytes <= note_size:
        return ""
    low = 0
    high = len(value)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = value[:middle] + _TRUNCATION_NOTE
        if len(encode_json(candidate)) <= max_bytes:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def _progress_text(child: dict[str, StructuredContentValue]) -> str:
    if child.get("state") not in _NONTERMINAL_AGENT_STATES:
        return ""
    seconds = child.get("seconds_since_progress")
    return f"last_progress: {seconds:.1f}s ago; " if isinstance(seconds, float) else "last_progress: unknown; "


def _provider_switch_text(record: object) -> str:
    if type(record) is not dict:
        return ""
    source = record.get("from_model")
    return f"; provider_switch: {record.get('state')}" + (f" from {source}" if source else "")


def _sandbox_text(record: object) -> str:
    """The child's live write-sandbox state (``sandbox: on``), absent for finished children."""

    if type(record) is not dict:
        return ""
    reason = record.get("reason")
    state = describe_sandbox(str(record.get("state")), reason if isinstance(reason, str) else None, record.get("denials"))
    return f"; sandbox: {state}"


def _follow_ups_text(record: object) -> str:
    if type(record) is not dict:
        return ""
    counts = ", ".join(f"{count} {state}" for state, count in record["counts"].items())
    recent = ", ".join(f"{item['prompt_id']} {item['state']}" for item in record["recent"])
    return f"; follow_ups: {counts} (newest: {recent})"


def _status_response(
    children: list[dict[str, StructuredContentValue]],
    *,
    offset: int,
    total: int,
    truncated: bool,
    next_offset: int | None,
    finished_omitted: int,
    idle_usage: dict[str, object] | None = None,
    session_accounts: Sequence[AccountStatus] = (),
    recent_terminal: Sequence[dict[str, StructuredContentValue]] = (),
) -> dict[str, object]:
    details = "\n".join(
        (
            "child {handle}: state: {state}; started_at: {started_at}; "
            "finished_at: {finished_at}; elapsed: {elapsed:.2f}s; "
            "turns_used: {turns_used}; step: {current_step}; "
            "{progress_field}{cwd_field}{worktree_field}result: {final_result}{report_status_field}{reason_field}"
        ).format(
            **{
                **child,
                "final_result": child.get("final_result", ""),
                "cwd_field": (
                    f"cwd: {child['cwd']}; " if child.get("cwd") else ""
                ),
                "worktree_field": (
                    f"worktree: {child['worktree']}; " if child.get("worktree") else ""
                ),
                "progress_field": _progress_text(child),
                "report_status_field": (
                    f"; report_status: {child['report_status']}"
                    if child.get("report_status")
                    else ""
                ),
                "reason_field": (
                    f"; reason: {child['reason']}" if child.get("reason") else ""
                ) + (
                    f"; cancel_reason: {child['cancel_reason']}" if child.get("cancel_reason") else ""
                ),
            }
        )
        + format_agent_stats(child)
        + (f"; account: {account_status_text(status)}" if (
            status := project_account_status(child.get("account_status"))
        ) is not None else "")
        + (f"; model: {child['model']}" if child.get("model") else "")
        + _sandbox_text(child.get("sandbox"))
        + _provider_switch_text(child.get("provider_switch"))
        + _follow_ups_text(child.get("follow_ups"))
        + (f"; latest update: {child['latest_update']}" if "latest_update" in child else "")
        for child in children
    )
    omission_notice = (
        f"\n{finished_omitted} finished children omitted (query by handle for results)"
        if finished_omitted
        else ""
    )
    notice = (
        f"\nmore children available: call agent_status with offset={next_offset}"
        if truncated and next_offset is not None
        else ""
    )
    details_text = f"\n{details}" if details else ""
    idle_usage = idle_usage or idle_resource_usage(children)
    resource_text = (
        "\n" + format_idle_resource_usage(idle_usage)
        if idle_usage["idle_child_count"]
        else ""
    )
    account_text = "".join(
        f"\nsession account: {account_status_text(status)}" for status in session_accounts
    )
    content_text = (
        f"agent status: {len(children)} children{resource_text}{account_text}"
        f"{details_text}{notice}{omission_notice}{_recent_terminal_text(recent_terminal)}"
    )
    structured: dict[str, object] = {
        "children": children,
        "offset": offset,
        "truncated": truncated,
        "total": total,
    }
    if session_accounts:
        structured["session_account_status"] = list(session_accounts)
    if idle_usage["idle_child_count"]:
        structured.update(idle_usage)
    if finished_omitted:
        structured["finished_omitted"] = finished_omitted
    if recent_terminal:
        structured["recent_terminal"] = list(recent_terminal)
    if truncated and next_offset is not None:
        structured["next_offset"] = next_offset
    return {
        "content": [text_block(content_text)],
        "isError": False,
        "structuredContent": structured,
    }


def _status_row_fits(
    row: dict[str, StructuredContentValue],
    *,
    offset: int,
    total: int,
    truncated: bool,
    next_offset: int | None,
    finished_omitted: int,
    max_bytes: int,
) -> bool:
    try:
        result = _status_response(
            [row],
            offset=offset,
            total=total,
            truncated=truncated,
            next_offset=next_offset,
            finished_omitted=finished_omitted,
        )
        return len(encode_json(result)) <= max_bytes
    except (OverflowError, RecursionError, TypeError, ValueError, UnicodeError):
        return False


def _fit_status_row(
    row: dict[str, StructuredContentValue],
    *,
    offset: int,
    total: int,
    truncated: bool,
    next_offset: int | None,
    finished_omitted: int,
    max_bytes: int,
) -> dict[str, StructuredContentValue] | None:
    candidate = dict(row)
    if _status_row_fits(
        candidate,
        offset=offset,
        total=total,
        truncated=truncated,
        next_offset=next_offset,
        finished_omitted=finished_omitted,
        max_bytes=max_bytes,
    ):
        return candidate

    for _ in range(16):
        changed = False
        for field in _STATUS_ROW_STRING_FIELDS:
            value = candidate.get(field)
            if type(value) is not str:
                continue
            encoded_size = len(encode_json(value))
            shortened = _truncate_status_text(value, encoded_size // 2)
            if shortened != value:
                candidate[field] = shortened
                changed = True
            if _status_row_fits(
                candidate,
                offset=offset,
                total=total,
                truncated=truncated,
                next_offset=next_offset,
                finished_omitted=finished_omitted,
                max_bytes=max_bytes,
            ):
                return candidate
        if not changed:
            break

    minimal = _unreadable_agent_status(
        str(row.get("handle", "")),
        reason="row too large",
    )
    if _status_row_fits(
        minimal,
        offset=offset,
        total=total,
        truncated=truncated,
        next_offset=next_offset,
        finished_omitted=finished_omitted,
        max_bytes=max_bytes,
    ):
        return _fit_status_row(
            minimal,
            offset=offset,
            total=total,
            truncated=truncated,
            next_offset=next_offset,
            finished_omitted=finished_omitted,
            max_bytes=max_bytes,
        )
    for _ in range(16):
        handle = minimal["handle"]
        if type(handle) is not str:
            break
        shortened = _truncate_status_text(handle, len(encode_json(handle)) // 2)
        if shortened == handle:
            break
        minimal["handle"] = shortened
        if _status_row_fits(
            minimal,
            offset=offset,
            total=total,
            truncated=truncated,
            next_offset=next_offset,
            finished_omitted=finished_omitted,
            max_bytes=max_bytes,
        ):
            return minimal
    return None


def _read_agent_status(
    store: object,
    *,
    requested_handle: str | None = None,
    running_handles: frozenset[str] | None = None,
) -> list[dict[str, StructuredContentValue]]:
    session_dir = getattr(store, "session_dir", None)
    if not isinstance(session_dir, Path):
        raise TypeError("agent status is unavailable outside an agent session")
    active_receipts = _active_agent_receipts(store)
    if requested_handle is not None and requested_handle not in active_receipts:
        raise ValueError("unknown child handle")
    children: list[dict[str, StructuredContentValue]] = []
    report_statuses = getattr(store, "agent_report_statuses", dict)()
    latest_updates = getattr(store, "agent_latest_updates", dict)()
    for handle, child_path in active_receipts.items():
        if requested_handle is not None and handle != requested_handle:
            continue
        try:
            lifecycle_read, owner_state = _read_child_lifecycle(store, child_path)
            if isinstance(lifecycle_read, MissingAgentLifecycle):
                item = _unreadable_agent_status(
                    handle, reason="missing lifecycle record"
                )
            elif isinstance(lifecycle_read, BrokenAgentLifecycle):
                item = _unreadable_agent_status(
                    handle, reason=lifecycle_read.reason
                )
            elif isinstance(lifecycle_read, LoadedAgentLifecycle):
                live = live_agent_lifecycle(
                    child_path / "agent_lifecycle.json"
                )
                lifecycle = select_legacy_child_lifecycle(
                    lifecycle_read.value, live
                )
                item = _project_agent_status(
                    lifecycle,
                    handle,
                    child_path,
                    report_status=report_statuses.get(handle),
                    latest_update=latest_updates.get(handle),
                    requested_handle=requested_handle,
                )
                if (
                    running_handles is not None
                    and handle not in running_handles
                    and owner_state in {None, "recovery"}
                    and item["state"] in _AGENT_STATES_REQUIRING_OWNER
                ):
                    item = _lost_agent_status(
                        item, requested=requested_handle is not None
                    )
            else:
                raise TypeError("unknown lifecycle read result")
        except Exception as exc:  # noqa: BLE001 - every child needs a safe row
            children.append(
                _unreadable_agent_status(
                    handle,
                    reason=_sanitize_status_reason(exc),
                )
            )
            continue
        children.append(item)
    return sorted(children, key=lambda child: str(child["started_at"]))


async def _agent_status(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
    stream_publisher: object = None,
    execution_context: ToolExecutionContext | None = None,
) -> dict[str, object]:
    del abort_signal, stream_publisher, execution_context
    max_bytes = registry.max_output_chars
    requested = arguments.get("handle")
    if requested is not None and (type(requested) is not str or not requested):
        return _agent_error("handle must be a nonempty string", max_bytes)
    offset = arguments.get("offset", 0)
    limit = arguments.get("limit")
    if type(offset) is not int or offset < 0:
        return _agent_error("offset must be a nonnegative integer", max_bytes)
    if limit is not None and (type(limit) is not int or limit < 1):
        return _agent_error("limit must be a positive integer", max_bytes)
    owner = registry._agent_owner
    running_handles = owner.active_instance_ids if owner is not None else None
    sandbox_states = {
        handle: scope.status_wire()
        for handle in running_handles or ()
        if (child := owner.loop_for_run(handle)) is not None
        and (scope := child.tool_registry.write_scope) is not None
    }
    from .subtree import read_status_result

    try:
        return await asyncio.to_thread(
            read_status_result,
            registry.session_store,
            # Read on the owner thread: an O(1) reference to the installed
            # fold's immutable index, not a reopen of this transcript.
            delivery_fold=registry.session_store.delivery_fold,
            requested_handle=requested,
            offset=offset,
            limit=limit,
            max_bytes=max_bytes,
            running_handles=running_handles,
            account_context=registry.account_context,
            sandbox_states=sandbox_states,
        )
    except (TypeError, ValueError) as exc:
        return _agent_error(str(exc), max_bytes)


async def _agent_output(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
    stream_publisher: object = None,
    execution_context: ToolExecutionContext | None = None,
) -> dict[str, object]:
    del abort_signal, stream_publisher
    max_bytes = output_budget(registry, execution_context)
    handle = arguments.get("handle")
    if type(handle) is not str or not handle:
        return _agent_error("handle must be a nonempty string", max_bytes)
    offset = arguments.get("offset", 0)
    limit = arguments.get("limit")
    if type(offset) is not int or offset < 0:
        return _agent_error("offset must be a nonnegative integer", max_bytes)
    if limit is not None and (type(limit) is not int or limit < 1):
        return _agent_error("limit must be a positive integer", max_bytes)
    try:
        from .subtree import read_output_result

        child_path, identity, output, full_bytes, cacheable, result = await asyncio.to_thread(
            read_output_result,
            registry.session_store,
            requested_handle=handle,
            offset=offset,
            limit=limit,
            max_bytes=max_bytes,
            cached_outputs=dict(registry._agent_output_cache),
        )
        previous = registry._agent_output_cache.pop(child_path, None)
        if previous is not None:
            registry._agent_output_cache_chars -= len(previous[1])
        if cacheable and len(output) <= _AGENT_OUTPUT_CACHE_MAX_CHARS:
            registry._agent_output_cache[child_path] = (identity, output, full_bytes)
            registry._agent_output_cache_chars += len(output)
            registry._agent_output_cache.move_to_end(child_path)
            while (
                len(registry._agent_output_cache) > _AGENT_OUTPUT_CACHE_MAX_ENTRIES
                or registry._agent_output_cache_chars > _AGENT_OUTPUT_CACHE_MAX_CHARS
            ):
                _, evicted = registry._agent_output_cache.popitem(last=False)
                registry._agent_output_cache_chars -= len(evicted[1])
        return _bounded_agent_result(result, max_bytes)
    except (TypeError, ValueError) as exc:
        return _agent_error(str(exc), max_bytes)


def agent_result(
    text: str,
    *,
    tool_call_id: str = "",
    error: bool,
    turns_used: int,
    child_session_path: str,
    agent_type: AgentType | None = None,
    status: str | None = None,
    child_instance_id: str | None = None,
    description: str | None = None,
    depth: int | None = None,
    stats: dict[str, object],
    include_stats: bool = True,
    canceled: bool = False,
    notice: str | None = None,
    notice_items: Sequence[str] | None = None,
    terminal_error: TerminalError | None = None,
    max_bytes: int = MAX_AGENT_RESULT_BYTES,
    sandbox: dict[str, object] | None = None,
) -> dict[str, object]:
    structured_content: dict[str, object] = {
        "turns_used": turns_used,
        "child_session_path": child_session_path,
    }
    if agent_type is not None and agent_type != GENERAL_PRESET.name:
        structured_content["agent_type"] = agent_type
    if status is not None:
        structured_content["status"] = status
    if child_instance_id is not None:
        structured_content["child_instance_id"] = child_instance_id
    if description is not None:
        structured_content["description"] = description
    # Keep depth-one result payloads byte-compatible with the pre-nesting shape.
    if depth is not None and depth != 1:
        structured_content["depth"] = depth
    if sandbox is not None:  # the child's live write-sandbox state, inside the byte bound
        structured_content["sandbox"] = sandbox
    if status == "running":
        return build_agent_progress(
            text,
            stats,
            structured_content=structured_content,
            tool_call_id=tool_call_id,
            max_bytes=max_bytes,
            include_stats=include_stats,
        )
    state = terminal_state(error=error, canceled=canceled, status=status)
    if state == "failed" and terminal_error is not None:
        structured_content["terminal_error"] = terminal_error
    return build_agent_receipt(
        state,
        text,
        stats,
        structured_content=structured_content,
        tool_call_id=tool_call_id,
        max_bytes=max_bytes,
        notice=notice,
        notice_items=notice_items,
    )


async def _agent(
    registry: ToolRegistry,
    arguments: dict[str, Any],
    abort_signal: AbortSignal,
    stream_publisher: ToolStreamPublisher | None = None,
    execution_context: ToolExecutionContext | None = None,
) -> dict[str, object]:
    del registry
    runner = execution_context.agent_runner if execution_context is not None else None
    call = execution_context.tool_call if execution_context is not None else None
    if runner is None or call is None:
        return agent_result(
            "agent error: agent tool is unavailable outside an agent loop",
            error=True,
            turns_used=0,
            child_session_path="",
            stats=agent_stats({}, status="failed", turns_used=0),
        )
    return await runner(
        call,
        arguments,
        abort_signal,
        stream_publisher,
        execution_context,
    )


@dataclass(frozen=True, slots=True)
class PresetModelPolicy:
    preset: AgentPreset
    rule: Literal["native", "agy_neon", "model_forbidden"]
    implicit_model: str | None
    implicit_allowed: bool

    def provider_rule(self) -> str:
        """State the model rule that admit() enforces, for the model-facing description."""
        if self.rule == "model_forbidden":
            return f"{self.preset.name}: do not pass model"
        if self.rule == "agy_neon":
            return f"{self.preset.name}: model required, one of: " + ", ".join(NEON_MODELS)
        if self.implicit_allowed:
            return f"{self.preset.name}: model optional (default {self.implicit_model})"
        return f"{self.preset.name}: model required"


@dataclass(frozen=True, slots=True)
class AgentModelAdmission:
    preset: AgentPreset | None
    requested_model: str | None = None
    effective_model: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AgentModelPolicy:
    registered_description: str
    registered_parameters: dict[str, object]
    provider_description: str
    presets: tuple[PresetModelPolicy, ...]

    def admit(self, arguments: Mapping[str, object]) -> AgentModelAdmission:
        if "preset" in arguments and "agent_type" in arguments:
            return AgentModelAdmission(None, error="pass only one of preset and agent_type")
        name = arguments.get("preset", arguments.get("agent_type", GENERAL_PRESET.name))
        selected = next((entry for entry in self.presets if entry.preset.name == name), None)
        if selected is None:
            names = ", ".join(entry.preset.name for entry in self.presets)
            return AgentModelAdmission(None, error=f"unknown agent_type/preset; expected one of: {names}")
        pin_provider = arguments.get("pin_provider", False)
        if type(pin_provider) is not bool:
            return AgentModelAdmission(selected.preset, error="pin_provider must be a boolean")
        if pin_provider and selected.preset.harness is not None:
            return AgentModelAdmission(selected.preset, error="pin_provider applies only to native children")
        model = arguments.get("model")
        if "model" not in arguments:
            if selected.implicit_allowed:
                return AgentModelAdmission(selected.preset, effective_model=selected.implicit_model)
            error = "agy requires an explicit Neon model" if selected.rule == "agy_neon" else "no allowed native default model; pass an explicit model"
        elif not isinstance(model, str) or not valid_child_model(model):
            error = "model must be a nonempty bounded string"
        elif selected.rule == "model_forbidden":
            error = "this harness does not accept a model selector"
        elif selected.rule == "agy_neon":
            if model in NEON_MODELS:
                return AgentModelAdmission(selected.preset, model, model)
            error = "agy requires an explicit Neon model"
        elif model in NEON_MODELS:
            error = "Neon models require an agy preset"
        else:
            return AgentModelAdmission(selected.preset, model, model)
        return AgentModelAdmission(selected.preset, error=error)


def _known_provider(model: str | None) -> str | None:
    try:
        return provider_for_model(model) if model else None
    except ValueError:
        return None


def _suggested_models(named: Sequence[str | None]) -> tuple[str, ...]:
    """Up to 8 native models: the configured, inherited, and profile models, then live listings.

    The fill comes from the published listings of the inherited model's provider and of
    every other native provider with a listing; the static table stands in only for a
    provider with none. A model no account of its provider can serve is left out.
    """
    parent = _known_provider(named[1])
    providers = [
        provider for provider in dict.fromkeys((parent, "claude", "codex", "ollama"))
        if provider is not None and (provider == parent or live_model_names(provider))
    ]
    shown: list[str] = []
    for model in (*named, *suggested_model_names(providers)):
        provider = _known_provider(model)
        if (
            model and model not in NEON_MODELS and model not in shown
            and (provider is None or not refused_everywhere(provider, model))
        ):
            shown.append(model)
    return tuple(shown[:8])


def agent_model_policy(
    catalog: AgentCatalog, *, configured_model: str | None = None, inherited_model: str | None = None,
) -> AgentModelPolicy:
    """Build the registered and provider views from the same admission rules."""
    rules = []
    for preset in catalog.agents:
        implicit = preset.model if preset.model is not None else inherited_model
        if preset.harness == "agy":
            rule = PresetModelPolicy(preset, "agy_neon", None, False)
        elif preset.harness is not None:
            rule = PresetModelPolicy(preset, "model_forbidden", None, True)
        else:
            rule = PresetModelPolicy(preset, "native", implicit, valid_child_model(implicit) and implicit not in NEON_MODELS)
        rules.append(rule)

    agent_names = catalog.names()
    agent_description = catalog.description()
    cwd_required = ", ".join(preset.name for preset in catalog.agents if preset.requires_cwd)
    description = (
        "Delegate multi-step exploration or research that would pollute the "
        "main context. The child has its own bounded context and may spawn "
        "one level of grandchildren, but grandchildren cannot spawn agents. "
        "Any provider model may be passed for a native child, except Neon. "
        "Pass cwd to start the child in another "
        "directory or git worktree so its bash session and relative file "
        "paths resolve there instead of your own working directory, or "
        "worktree to create a new git worktree for the child. The "
        "returned child_instance_id is the "
        "stable handle for agent_status. Background completion is announced "
        "automatically: while you run, after your current tool call and "
        "before your next model call; while you are idle, at your next "
        "turn. Do not poll. "
        "Built-in types: "
        f"{agent_description}"
    )
    suggestions = _suggested_models((configured_model, inherited_model, *catalog.model_names()))
    if suggestions:
        description += " Suggested native models: " + ", ".join(suggestions) + "."
    parameters: dict[str, object] = {
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "description": {"type": "string"},
            "agent_type": {
                "type": "string",
                "enum": agent_names,
                "description": agent_description,
            },
            "preset": {
                "type": "string",
                "enum": agent_names,
                "description": (
                    "Alias for agent_type. Select a preset from the session catalog."
                ),
            },
            "model": {
                "type": "string",
                "minLength": 1,
                "maxLength": 256,
                "description": (
                    "Native: override the preset or inherited model; Neon is excluded. "
                    "An agy preset requires one explicit model: " + ", ".join(NEON_MODELS) + ". "
                    "Other harnesses do not accept model. An explicit model implies background "
                    "unless background is set; --print runs native children synchronously."
                ),
            },
            "cwd": {
                "type": "string",
                "description": (
                    "Starting directory for the child. Absolute, or relative to "
                    "your bash session cwd, which follows cd; must be an "
                    "existing directory (a symlinked directory is rejected). "
                    "Pass this when delegating work in another directory or "
                    "git worktree so the child does not run in your checkout. "
                    "Omit to inherit your starting directory unless the preset requires cwd."
                    + (f" Required for these presets: {cwd_required}." if cwd_required else "")
                ),
            },
            "worktree": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Directory name under <repo>/.worktrees/."},
                    "base": {"type": "string", "description": "Revision the new branch starts from."},
                    "branch": {"type": "string", "description": "New branch; defaults to name."},
                },
                "required": ["name", "base"],
                "additionalProperties": False,
                "description": (
                    "Create a new git worktree <repo>/.worktrees/<name> on a new branch from base, "
                    "in the repository of your bash session cwd, and start the child there. "
                    "Pass cwd or worktree, not both; unavailable in plan mode. When the child ends, "
                    "the worktree is removed if it is clean and its HEAD is base or pushed; otherwise "
                    "it stays, and the completion or agent_status says why. A canceled child's "
                    "worktree always stays, with its HEAD and dirty state. The branch always stays. "
                    "Gitignored files in the worktree are removed with it."
                ),
            },
            "background": {
                "type": "boolean",
                "description": "Keep the child running across parent turns and return a handle.",
            },
            "max_turns": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum model completions across the child's lifetime.",
            },
            "pin_provider": {
                "type": "boolean",
                "description": (
                    "true keeps this child on its model even when its provider is held "
                    "(for fixed-model experiments). Native children only."
                ),
            },
        },
        "required": ["prompt", "description"],
        "additionalProperties": False,
    }
    # Provider schema subsets differ (Anthropic rejects top-level allOf/anyOf/oneOf), so the
    # model rules go to the model as text; admit() enforces them on every call.
    provider_description = (
        f"{description} Pass only one of preset and agent_type. Model rules per preset: "
        + "; ".join(rule.provider_rule() for rule in rules) + "."
    )
    return AgentModelPolicy(description, parameters, provider_description, tuple(rules))


def register(registry: ToolRegistry) -> None:
    policy = agent_model_policy(registry.agent_catalog)
    registry.register_session_tool(
        "agent",
        _agent,
        binding="shared",
        description=policy.registered_description,
        parameters=policy.registered_parameters,
        requires_approval=False,
        parallel_safe=True,
    )
    registry.register_session_tool(
        "agent_status",
        _agent_status,
        binding="shared",
        description=(
            "Inspect child agents from this session. Pass a child handle for "
            "one child, or omit it to list unfinished children plus terminal "
            "lost or unreadable records. Other finished children are omitted from "
            "list responses; their count comes from lifecycle records and includes "
            "every finished descendant of a finished child, and a finished child with "
            "a damaged transcript counts as finished there. Query by handle for their "
            "results. "
            "Without a handle, shows session account selections and cached usage before "
            "fan-out. Child account status is a snapshot from spawn or hold; a held "
            "child moves to another account of its provider with cached headroom; "
            "otherwise it may switch provider once, and model and provider_switch show it. A zero "
            "count means no alternative with confirmed cached headroom, not provider "
            "exhaustion. Parent switches apply to new children only. "
            "Rows include the latest durable child update when available. "
            "Completion is announced automatically. Use this for on-demand "
            "inspection, not polling."
        ),
        parameters={
            "type": "object",
            "properties": {
                "handle": {
                    "type": "string",
                    "description": "Stable child handle returned by the agent tool.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Child index for a status page continuation.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum number of children in this status page.",
                },
            },
            "additionalProperties": False,
        },
        parallel_safe=True,
        requires_approval=False,
    )
    registry.register_session_tool(
        "agent_output",
        _agent_output,
        binding="shared",
        description=(
            "Read a child agent transcript by handle. Output is bounded and "
            "paginated by character offset. This is read-only."
        ),
        parameters={
            "type": "object",
            "properties": {
                "handle": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Stable child handle returned by the agent tool.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Readable transcript character offset.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum readable transcript characters.",
                },
            },
            "required": ["handle"],
            "additionalProperties": False,
        },
        parallel_safe=True,
        requires_approval=False,
    )
    registry.register_session_tool(
        "agent_send",
        _agent_send,
        binding="shared",
        description=(
            "Send a follow-up to an eligible child you started. A running child "
            "receives it after its current tool call, before its next model call. "
            "An idle child receives it at its next turn. When answering ask_parent, "
            'start the message with the exact prefix "Re <question_id>: ", '
            "using the question id from the notification."
        ),
        parameters={
            "type": "object",
            "properties": {
                "child_instance_id": {"type": "string", "minLength": 1},
                "message": {"type": "string", "minLength": 1},
            },
            "required": ["child_instance_id", "message"],
            "additionalProperties": False,
        },
        requires_approval=False,
        parallel_safe=True,
    )


def _worktree_snapshot_text(worktree: dict) -> str:
    """The observed HEAD and dirty state a canceled child's kept worktree recorded."""
    head = worktree.get("head")
    dirty = worktree.get("dirty")
    if type(head) is not str:
        return ""
    return f" (HEAD {head[:12]}" + (", dirty)" if dirty is True else ", clean)" if dirty is False else ")")
