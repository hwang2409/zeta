"""Bounded observational output batches, sent independently of provider input."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..protocol.types import StreamEvent, StreamEventType, ThinkingContent
from ..tools._shared._external_identity import identity
from .capture_client import CaptureFacts, FrameType, encode_frame, recv_frame
from .capture_path import capture_address
from .capture_sender import sender_for
from .owner import CaptureOwner, SessionOwner, owner_to_wire
from .redaction import canonicalize
from .spool import CAPTURE_SOCKET_NAME

if TYPE_CHECKING:
    from ..core.checkpoints import ConversationEntry

TELEMETRY_RECORD_PREFIX_BYTES = 64 * 1024
_BATCH_BYTES = 2 * TELEMETRY_RECORD_PREFIX_BYTES
_PENDING_BYTES = 2 * _BATCH_BYTES
_ACTIVE = threading.BoundedSemaphore(16)
_LINKS = threading.BoundedSemaphore(4)
_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zeta-attempt-output")


@lru_cache(maxsize=1)
def _birth(pid: int) -> tuple[int, ...]:
    try:
        actor = identity(pid)
        return actor.birth if actor is not None else ()
    except OSError:
        return ()


def _prefix(text: str, maximum: int) -> tuple[str, int]:
    """Measure only a bounded slice, never encode a large parser-owned string."""
    as_utf8 = text[:maximum].encode("utf-8", "replace")
    if len(text) <= maximum and len(as_utf8) <= maximum:
        return text, len(as_utf8)
    return as_utf8[:maximum].decode("utf-8", "ignore"), maximum + 1


def _bounded(value: object, budget: list[int], depth: int = 0) -> object:
    if budget[0] <= 0 or depth > 48:
        budget[0] = -1
        return None
    budget[0] -= 8  # Allow for structural overhead and bound total items.
    if isinstance(value, str):
        prefix, size = _prefix(value, max(0, budget[0]))
        budget[0] -= size
        return prefix
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, child in value.items():
            if not isinstance(key, str) or budget[0] <= 0:
                budget[0] = -1
                break
            _, size = _prefix(key, budget[0])
            budget[0] -= size
            if budget[0] <= 0:
                break  # Never shorten a key into a different redaction context.
            result[key] = _bounded(child, budget, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        parts = []
        for child in value:
            if budget[0] <= 0:
                budget[0] = -1
                break
            parts.append(_bounded(child, budget, depth + 1))
        return parts
    return value


class AttemptOutput:
    """The parser offers values and seals; the worker writes ordered bounded batches."""

    @classmethod
    def open(cls, home: Path, owner: CaptureOwner, attempt_id: str, facts: CaptureFacts,
             socket_path: Path | None) -> AttemptOutput | None:
        if not _ACTIVE.acquire(blocking=False):
            sender_for(home).count("queue_full")
            return None
        return cls(home, owner, attempt_id, facts, socket_path)

    def __init__(self, home: Path, owner: CaptureOwner, attempt_id: str, facts: CaptureFacts,
                 socket_path: Path | None) -> None:
        self._home = home
        self._owner = owner
        self.attempt_id = attempt_id
        self._socket_path = socket_path
        self._lock = threading.Lock()
        self._pending: deque[bytes] = deque()
        self._pending_bytes = 0
        self._terminal: str | None = None
        self._worker = False
        self._lost = False
        self._ordinal = 0
        self._fragments: dict[tuple[object, ...], list[tuple[int, str]] | None] = {}
        self._scalar_budget = TELEMETRY_RECORD_PREFIX_BYTES
        self._scalar_count = 0
        self._channel_overflow = False
        self._record_ordinal = 0
        self.observe("open", {"group_id": facts.group_id, "attempt_ordinal": facts.attempt_ordinal})

    def observe(self, disposition: str, value: object, *, incomplete: str | None = None) -> None:
        try:
            budget = [TELEMETRY_RECORD_PREFIX_BYTES]
            bounded = _bounded(value, budget)
            ordinal = self._record_ordinal
            self._record_ordinal += 1
            row = {"disposition": disposition, "value": bounded, "record_ordinal": ordinal}
            if incomplete or budget[0] < 0:
                row.update(content_incomplete=True, incomplete_reason=incomplete or "telemetry_record_budget")
            body = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(body) >= _BATCH_BYTES:
                body = b'{"content_incomplete":true,"incomplete_reason":"telemetry_record_budget"}'
        except Exception:  # noqa: BLE001 - outside input must not affect provider parsing
            sender_for(self._home).count("content_invalid")
            return
        self._put(body)

    def _put(self, body: bytes) -> None:
        with self._lock:
            if self._terminal is not None or self._lost:
                return
            if self._pending_bytes + len(body) + 1 > _PENDING_BYTES:
                sender_for(self._home).count("queue_full")
                self._lost = True
                return
            self._pending.append(body)
            self._pending_bytes += len(body) + 1
            self._schedule()

    def event(self, event: StreamEvent, *, identity: tuple[object, ...] = ()) -> None:
        """Observe before the completion owner may reset or discard the event."""
        try:
            value = event.to_dict()
            if event.type is StreamEventType.MESSAGE_END:
                self.close_scalar()
            if event.delta is not None:
                self.scalar_delta(("text", *identity), event.delta)
                value.pop("delta", None)
            if isinstance(event.content, ThinkingContent):
                self.scalar_delta(("thinking", *identity), event.content.text)
                value.pop("content", None)
            for key in ("tool_call_delta", "thinking_signature_delta"):
                field = event.data.get(key)
                if isinstance(field, str):
                    self.scalar_delta((key, *identity), field)
                    if value["data"] is event.data:
                        value["data"] = event.data.copy()
                    value["data"].pop(key, None)
            self.observe("accepted", value)
        except Exception:  # noqa: BLE001 - observation must not alter the stream
            sender_for(self._home).count("content_invalid")

    def raw_event(self, name: str, label: str | None, item: dict[str, object]) -> None:
        field = item.get("delta")
        if name.endswith(".delta") and isinstance(field, str):
            # Use only product-bounded numeric indices as in-memory channel keys.
            key = tuple(item.get(k) if type(item.get(k)) is int else None for k in (
                "output_index", "content_index", "summary_index",
            ))
            self.scalar_delta((name, *key), field)
            item = {k: v for k, v in item.items() if k != "delta"}
        self.observe("raw", {"event": label, "payload": item})

    def rejected_text(self, value: str, *, eof: bool = False, incomplete: str | None = None) -> None:
        prefix, _ = _prefix(value, TELEMETRY_RECORD_PREFIX_BYTES)
        reason = incomplete or ("decode_ambiguity" if "\ufffd" in value else "eof_ambiguity" if eof else None)
        # An escape in malformed structured input could hide a sensitive key from
        # the v2 text scanner. Do not store that unclassifiable record as clear text.
        self.observe("rejected", "[secret omitted]" if "\\" in prefix else value, incomplete=reason)

    def rejected_bytes(self, value: bytes | bytearray, *, incomplete: str | None = None) -> None:
        prefix = bytes(value[:TELEMETRY_RECORD_PREFIX_BYTES])
        if len(value) > len(prefix) and incomplete is None:
            incomplete = "telemetry_record_budget"
        try:
            text = prefix.decode("utf-8")
        except UnicodeError:
            text = prefix.decode("utf-8", "replace")
            incomplete = incomplete or "undecodable"
        self.rejected_text(text, incomplete=incomplete)

    def finish_provider(self, primary: BaseException | None, *, completed: bool) -> None:
        if isinstance(primary, asyncio.CancelledError):
            terminal = "cancelled"
        elif isinstance(primary, GeneratorExit):
            terminal = "success" if completed else "generator_closed"
        else:
            terminal = "success" if primary is None and completed else "transport_error"
        self.finish(terminal)

    def scalar_delta(self, channel: tuple[object, ...], value: str) -> None:
        """Never submit substrings of a still-open logical scalar for redaction."""
        ordinal = self._record_ordinal
        self._record_ordinal += 1
        if channel not in self._fragments:
            if len(self._fragments) == 64:
                self._channel_overflow = True
                return
            self._fragments[channel] = []
        fragments = self._fragments[channel]
        if fragments is None:
            return
        room = max(0, self._scalar_budget - 32)
        _, size = _prefix(value, room)
        if size > room or self._scalar_count >= 512:
            self._fragments[channel] = None
        else:
            self._scalar_budget -= size + 32
            self._scalar_count += 1
            fragments.append((ordinal, value))

    def close_scalar(self) -> None:
        for channel, fragments in self._fragments.items():
            if fragments is None:
                self.observe("scalar", {"channel": channel}, incomplete="telemetry_record_budget")
            else:
                text = "".join(piece for _, piece in fragments)
                self.observe("scalar", {
                    "channel": channel, "text": text,
                    "fragments": [(ordinal, len(piece)) for ordinal, piece in fragments],
                })
        if self._channel_overflow:
            self.observe("scalar", None, incomplete="telemetry_record_budget")
        self._fragments.clear()
        self._scalar_budget = TELEMETRY_RECORD_PREFIX_BYTES
        self._scalar_count = 0
        self._channel_overflow = False

    def finish(self, terminal: str) -> None:
        self.close_scalar()
        with self._lock:
            if self._terminal is None:
                self._terminal = terminal
                self._schedule()

    def _schedule(self) -> None:
        if not self._worker:
            self._worker = True
            _WRITER.submit(self._flush)

    def link_transcript(self, entry: ConversationEntry, child_run_id: str | None = None) -> None:
        """Offer the exact durable append result; keep the output blob regardless."""
        if not isinstance(self._owner, SessionOwner) or self._terminal != "success" or entry.type != "message":
            return
        if not _LINKS.acquire(blocking=False):
            sender_for(self._home).count("queue_full")
            return
        _WRITER.submit(self._write_link, entry, child_run_id)

    def _write_link(self, entry: ConversationEntry, child_run_id: str | None) -> None:
        try:
            digest = canonicalize(entry.to_dict()).hash
            payload = json.dumps({
                **owner_to_wire(self._owner), "attempt_id": self.attempt_id,
                "entry_seq": entry.seq, "entry_id": entry.id, "redacted_hash": digest,
                "child_run_id": child_run_id,
            }, separators=(",", ":")).encode()
            self._exchange(encode_frame(FrameType.OUTPUT_LINK, payload))
        except Exception:  # noqa: BLE001 - a link never blocks or changes the transcript append
            sender_for(self._home).count("content_invalid")
        finally:
            _LINKS.release()

    def _send(self, payload: bytes, terminal: str | None) -> bool:
        pid = os.getpid()
        header = json.dumps({
            **owner_to_wire(self._owner), "attempt_id": self.attempt_id,
            "ordinal": self._ordinal, "terminal": terminal, "pid": pid, "birth": _birth(pid),
        }, separators=(",", ":")).encode()
        frame = encode_frame(FrameType.OUTPUT_BATCH, header + b"\n" + payload)
        if not self._exchange(frame):
            return False
        self._ordinal += 1
        return True

    def _exchange(self, frame: bytes) -> bool:
        target = self._socket_path or (self._home / "telemetry" / CAPTURE_SOCKET_NAME)
        # A local disconnect can happen after commit but before the receipt.
        # Repeat exactly the same frame; the receiver checks the ordinal and hash.
        for _ in range(2):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn, capture_address(target) as address:
                    conn.settimeout(5)
                    conn.connect(address)
                    conn.sendall(frame)
                    kind, result = recv_frame(conn)
                break
            except (OSError, EOFError):
                continue
        else:
            sender_for(self._home).count("receiver_unavailable")
            return False
        if kind is not FrameType.COMPLETE:
            sender_for(self._home).count(json.loads(result)["reason"])
            return False
        return True

    def _flush(self) -> None:
        while True:
            with self._lock:
                if not self._pending and self._terminal is None:
                    self._worker = False
                    return
                rows: list[bytes] = []
                size = 2
                while self._pending and size + len(self._pending[0]) + 1 <= _BATCH_BYTES + 2:
                    row = self._pending.popleft()
                    size += len(row) + 1
                    self._pending_bytes -= len(row) + 1
                    rows.append(row)
                terminal = None if self._pending else self._terminal
                if terminal is not None and self._lost:
                    rows.append(b'{"content_incomplete":true,"incomplete_reason":"telemetry_queue_budget"}')
            try:
                written = self._send(b"[" + b",".join(rows) + b"]", terminal)
            except Exception:  # noqa: BLE001 - capture fails closed off-loop
                sender_for(self._home).count("content_invalid")
                written = False
            if terminal is not None:
                _ACTIVE.release()
                return
            if not written:
                with self._lock:
                    self._lost = True
                    self._pending.clear()
                    self._pending_bytes = 0
