"""Bounded, sanitized transcript source snapshots for the search index."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import PersistedAppend, TranscriptLoadError
from zeta.memory.safety import redact_secrets
from zeta.protocol._fast_json import loads as _json_loads
from zeta.protocol.types import MESSAGE_ORIGIN_METADATA

MAX_DIAGNOSTIC_CHARS = 240
MAX_TRANSCRIPT_BYTES = 2 * 1024 * 1024 * 1024
MAX_ROW_BYTES = 32 * 1024 * 1024
# shortcut: only the first 64 KiB detects prefix edits; use chunked hashes for full coverage.
PREFIX_DIGEST_BYTES = 64 * 1024
_SAFE_ARGUMENTS = ("command", "path", "url", "query", "name", "cwd")


@dataclass(frozen=True, slots=True)
class _Cursor:
    byte_offset: int
    last_seq: int
    source_device: int
    source_inode: int
    source_mtime_ns: int
    source_ctime_ns: int
    source_size: int
    incremental_ready: bool
    last_entry_id: str | None
    active_tail: tuple[dict[str, Any], ...]
    prefix_digest: str | None


@dataclass(frozen=True, slots=True)
class _ReadResult:
    rows: tuple[dict[str, Any], ...]
    byte_offset: int
    last_seq: int
    source_device: int
    source_inode: int
    source_mtime_ns: int
    source_ctime_ns: int
    source_size: int
    last_entry_id: str | None
    full: bool
    bytes_read: int
    prefix_digest: str


def _bounded_text(value: str, max_chars: int) -> str:
    clean = " ".join(value.split())
    return clean if len(clean) <= max_chars else clean[: max_chars - 1] + "…"


def _is_mapping(value: Any) -> bool:
    return type(value) is dict or isinstance(value, Mapping)


def _project_entry_fields(
    seq: int,
    entry_id: str,
    parent_id: str | None,
    lane: str,
    entry_type: str,
    entry_data: dict[str, Any],
) -> dict[str, Any]:
    """Retain only sanitized evidence and branch fields needed for later rendering."""

    data: dict[str, Any] = {}
    created_at = entry_data.get("created_at")
    if type(created_at) is str or isinstance(created_at, str):
        data["created_at"] = redact_secrets(created_at)
    timestamp = entry_data.get("timestamp")
    if type(timestamp) is str or isinstance(timestamp, str):
        data["timestamp"] = redact_secrets(timestamp)
    if entry_type == "message":
        message = entry_data.get("message")
        if type(message) is dict or isinstance(message, Mapping):
            projected = _project_message(message)
            if projected is not None:
                data["message"] = projected
    elif entry_type == "notification" and entry_data.get("kind") == "agent_completion":
        data.update(
            {
                "kind": "agent_completion",
                "description": redact_secrets(
                    str(entry_data.get("description") or "child agent")
                ),
                "status": redact_secrets(str(entry_data.get("status") or "unknown")),
                "text": redact_secrets(str(entry_data.get("text") or "")),
            }
        )
    return {
        "seq": seq,
        "id": entry_id,
        "parent_id": parent_id,
        "lane": lane,
        "type": entry_type,
        "data": data,
    }


def _project_entry(entry: ConversationEntry) -> dict[str, Any]:
    """Retain only sanitized evidence and branch fields needed for later rendering."""

    return _project_entry_fields(
        entry.seq,
        entry.id,
        entry.parent_id,
        entry.lane,
        entry.type,
        entry.data,
    )


def _project_message(message: Mapping[str, Any]) -> dict[str, Any] | None:
    role = message.get("role")
    if type(role) is not str and not isinstance(role, str):
        return None
    metadata = message.get("metadata")
    projected_metadata: dict[str, str | bool] = {}
    if type(metadata) is dict or isinstance(metadata, Mapping):
        val = metadata.get(MESSAGE_ORIGIN_METADATA)
        if type(val) is str or type(val) is bool or isinstance(val, (str, bool)):
            projected_metadata[MESSAGE_ORIGIN_METADATA] = val
        val = metadata.get("response_state")
        if type(val) is str or type(val) is bool or isinstance(val, (str, bool)):
            projected_metadata["response_state"] = val
        val = metadata.get("turn_failed")
        if type(val) is str or type(val) is bool or isinstance(val, (str, bool)):
            projected_metadata["turn_failed"] = val
    content: list[dict[str, Any]] = []
    blocks = message.get("content")
    if type(blocks) is list or isinstance(blocks, list):
        for block in blocks:
            if type(block) is not dict and not isinstance(block, Mapping):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text_val = block.get("text")
                if type(text_val) is str or isinstance(text_val, str):
                    content.append({"type": "text", "text": redact_secrets(text_val)})
            elif block_type == "tool_use":
                call = block.get("tool_call")
                if type(call) is dict or isinstance(call, Mapping):
                    content.append(
                        {"type": "tool_use", "tool_call": _project_tool_call(call)}
                    )
    projected: dict[str, Any] = {
        "role": role,
        "content": content,
        "metadata": projected_metadata,
    }
    result = message.get("tool_result")
    if result is not None and (type(result) is dict or isinstance(result, Mapping)):
        raw = result.get("content")
        text = raw if isinstance(raw, str) else ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        selected = lines if len(lines) <= 1 else [lines[0], lines[-1]]
        projected["tool_result"] = {
            "tool_call_id": result.get("tool_call_id"),
            "content": "\n".join(
                _bounded_text(redact_secrets(line), MAX_DIAGNOSTIC_CHARS)
                for line in selected
            ),
            "source_bytes": len(text.encode("utf-8")),
            "is_error": result.get("is_error") is True,
        }
    return projected


def _project_tool_call(call: Mapping[str, Any]) -> dict[str, Any]:
    arguments = call.get("arguments")
    projected_arguments: dict[str, str] = {}
    if _is_mapping(arguments):
        for key in _SAFE_ARGUMENTS:
            value = arguments.get(key)
            if isinstance(value, str):
                projected_arguments[key] = _bounded_text(redact_secrets(value), 320)
    return {
        "id": call.get("id"),
        "name": call.get("name"),
        "arguments": projected_arguments,
    }


def _read_transcript(
    path: Path,
    cursor: _Cursor | None,
    append_receipts: tuple[PersistedAppend, ...] | None = None,
    *,
    session_id: str,
) -> _ReadResult:
    flags = os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_TRANSCRIPT_BYTES:
            raise ValueError("transcript is not a bounded regular file")
        unchanged = (
            cursor is not None
            and cursor.incremental_ready
            and cursor.prefix_digest is not None
            and _source_identity(info) == _cursor_identity(cursor)
        )
        if unchanged:
            full = False
            prefix_digest = cursor.prefix_digest  # type: ignore[union-attr]
            if cursor.byte_offset >= info.st_size:  # type: ignore[union-attr]
                return _ReadResult(
                    (),
                    cursor.byte_offset,  # type: ignore[union-attr]
                    cursor.last_seq,  # type: ignore[union-attr]
                    info.st_dev,
                    info.st_ino,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                    info.st_size,
                    cursor.last_entry_id,  # type: ignore[union-attr]
                    False,
                    0,
                    prefix_digest,
                )
        else:
            verified = (
                cursor is not None
                and cursor.incremental_ready
                and append_receipts is not None
                and _receipts_extend_cursor(fd, info, cursor, append_receipts)
            )
            prefix_verified = (
                not verified
                and cursor is not None
                and cursor.incremental_ready
                and _prefix_extends_cursor(fd, info, cursor)
            )
            full = cursor is None or not (verified or prefix_verified)
            if (
                prefix_verified
                and cursor is not None
                and cursor.prefix_digest is not None
                and cursor.source_size >= PREFIX_DIGEST_BYTES
            ):
                prefix_digest = cursor.prefix_digest
            else:
                prefix_digest = _prefix_digest(fd, info.st_size)
        offset = 0 if full else cursor.byte_offset
        os.lseek(fd, offset, os.SEEK_SET)
        rows: list[dict[str, Any]] = []
        last_seq = 0 if full else cursor.last_seq
        last_entry_id = None if full else cursor.last_entry_id
        bytes_read = 0
        physical_row = 0

        def corrupt(
            reason_code: str, *, kind: str = "invalid_row"
        ) -> TranscriptLoadError:
            # Reuse #1100's typed, path-free diagnosis so the project rebuild can
            # skip and name one bad session with the same wording as /repair.
            return TranscriptLoadError(
                kind=kind,  # type: ignore[arg-type]
                session_id=session_id,
                row_number=row,
                byte_offset=None,
                valid_prefix_end=None,
                reason_code=reason_code,
                repairable=False,
                repair_available=False,
                source_device=0,
                source_inode=0,
                source_size=0,
                prefix_digest="",
            )

        st_size = info.st_size
        with os.fdopen(fd, "rb", closefd=False) as handle:
            while offset < st_size:
                remaining = st_size - offset
                line = handle.readline(min(MAX_ROW_BYTES + 1, remaining))
                if not line:
                    break
                physical_row += 1
                line_len = len(line)
                bytes_read += line_len
                row = physical_row if full else None
                if line_len > MAX_ROW_BYTES:
                    raise corrupt("invalid_payload")
                if not line.endswith(b"\n"):
                    break
                offset += line_len
                try:
                    value = _json_loads(line)
                except ValueError as exc:
                    raise corrupt("invalid_json") from exc
                if not isinstance(value, dict):
                    raise corrupt("invalid_payload")
                entry_type = value.get("type")
                if entry_type == "header":
                    if not full or rows:
                        if not full:
                            return _read_transcript(path, None, session_id=session_id)
                        raise corrupt(
                            "unrecoverable_header", kind="unrecoverable_header"
                        )
                    continue
                if entry_type == "message":
                    seq = value.get("seq")
                    entry_id = value.get("id")
                    parent_id = value.get("parent_id")
                    lane = value.get("lane")
                    entry_data = value.get("data")
                    if (
                        type(seq) is int
                        and type(entry_id) is str
                        and entry_id
                        and (
                            parent_id is None
                            or (type(parent_id) is str and parent_id)
                        )
                        and lane == "main"
                        and type(entry_data) is dict
                    ):
                        if seq != last_seq + 1:
                            if not full:
                                return _read_transcript(
                                    path, None, session_id=session_id
                                )
                            raise corrupt("invalid_sequence")
                        rows.append(
                            _project_entry_fields(
                                seq, entry_id, parent_id, lane, entry_type, entry_data
                            )
                        )
                        last_seq = seq
                        last_entry_id = entry_id
                        continue
                try:
                    entry = ConversationEntry.from_dict(value)
                except (ValueError, TypeError) as exc:
                    raise corrupt("invalid_payload") from exc
                if entry.seq != last_seq + 1:
                    if not full:
                        return _read_transcript(path, None, session_id=session_id)
                    raise corrupt("invalid_sequence")
                rows.append(_project_entry(entry))
                last_seq = entry.seq
                last_entry_id = entry.id
        return _ReadResult(
            tuple(rows),
            offset,
            last_seq,
            info.st_dev,
            info.st_ino,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_size,
            last_entry_id,
            full,
            bytes_read,
            prefix_digest,
        )
    finally:
        os.close(fd)


def _source_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _cursor_identity(cursor: _Cursor) -> tuple[int, int, int, int, int]:
    return (
        cursor.source_device,
        cursor.source_inode,
        cursor.source_size,
        cursor.source_mtime_ns,
        cursor.source_ctime_ns,
    )


def _prefix_digest(fd: int, size: int) -> str:
    prefix = os.pread(fd, min(PREFIX_DIGEST_BYTES, size), 0)
    return hashlib.sha256(prefix).hexdigest()


def _prefix_extends_cursor(fd: int, info: os.stat_result, cursor: _Cursor) -> bool:
    return (
        cursor.byte_offset == cursor.source_size
        and info.st_dev == cursor.source_device
        and info.st_ino == cursor.source_inode
        and info.st_size >= cursor.source_size
        and cursor.prefix_digest is not None
        and _prefix_digest(fd, cursor.source_size) == cursor.prefix_digest
    )


def _receipts_extend_cursor(
    fd: int,
    info: os.stat_result,
    cursor: _Cursor,
    receipts: tuple[PersistedAppend, ...],
) -> bool:
    if not receipts or cursor.byte_offset != cursor.source_size:
        return False
    expected_offset = cursor.source_size
    expected_identity = (
        cursor.source_device,
        cursor.source_inode,
        cursor.source_mtime_ns,
        cursor.source_ctime_ns,
    )
    for receipt in receipts:
        before_identity = (
            receipt.source_device,
            receipt.source_inode,
            receipt.before_mtime_ns,
            receipt.before_ctime_ns,
        )
        if (
            receipt.start_offset != expected_offset
            or before_identity != expected_identity
        ):
            return False
        length = receipt.end_offset - receipt.start_offset
        if length <= 0:
            return False
        appended = os.pread(fd, length, receipt.start_offset)
        if (
            len(appended) != length
            or hashlib.sha256(appended).hexdigest() != receipt.digest
        ):
            return False
        expected_offset = receipt.end_offset
        expected_identity = (
            receipt.source_device,
            receipt.source_inode,
            receipt.after_mtime_ns,
            receipt.after_ctime_ns,
        )
    current_identity = (
        info.st_dev,
        info.st_ino,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
    return expected_offset == info.st_size and expected_identity == current_identity
