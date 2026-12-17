"""Bounded observational output batches, sent independently of provider input."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..protocol.types import StreamEvent, StreamEventType, ThinkingContent
from ..tools._shared._external_identity import identity
from .capture_client import (
    ATTEMPT_TERMINALS,
    OUTPUT_RECEIPT_REASONS,
    FrameType,
    encode_frame,
    recv_frame,
)
from .capture_path import capture_address
from .capture_sender import sender_for
from .owner import CaptureOwner, SessionOwner, owner_to_wire
from .redaction import canonicalize
from .spool import CAPTURE_SOCKET_NAME

if TYPE_CHECKING:
    from ..core.checkpoints import ConversationEntry
    from .operation import OperationHandle

TELEMETRY_RECORD_PREFIX_BYTES = 64 * 1024
_BATCH_BYTES = 2 * TELEMETRY_RECORD_PREFIX_BYTES
_PENDING_BYTES = 2 * _BATCH_BYTES
MAX_ACTIVE_OUTPUTS = 16
MAX_FACT_OPERATIONS = 16
CAPTURE_DRAIN_SECONDS = 5.0


class _Lane:
    """One bounded admission lane on the ordered capture writer.

    Admission never blocks a producer. An output's lease covers its whole
    lifetime, from open until the writer has sent its terminal. A receipt,
    fact, or link lease lasts until the writer has sent that work. An idle
    lane has nothing left in this process.
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._held = 0
        self._idle = threading.Condition()

    def admit(self) -> bool:
        with self._idle:
            if self._held == self._capacity:
                return False
            self._held += 1
            return True

    def release(self) -> None:
        with self._idle:
            if not self._held:
                raise ValueError("lane released more times than admitted")
            self._held -= 1
            if not self._held:
                self._idle.notify_all()

    def wait_idle(self, deadline: float) -> bool:
        with self._idle:
            return self._idle.wait_for(lambda: not self._held, max(0.0, deadline - time.monotonic()))


# Each lane has one owner: output lifetimes, refused-output receipts, operations
# with queued facts, and transcript links. They never take each other's capacity.
_OUTPUTS = _Lane(MAX_ACTIVE_OUTPUTS)
_RECEIPTS = _Lane(32)
_FACTS = _Lane(MAX_FACT_OPERATIONS)
_LINKS = _Lane(4)
# A finished output offers its outcome fact and receipt, and a link follows its
# output, so drain in that order. One FIFO writer keeps each owner's sends ordered.
_DRAIN_ORDER = (_OUTPUTS, _RECEIPTS, _FACTS, _LINKS)
_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zeta-attempt-output")


def drain_capture(timeout: float = CAPTURE_DRAIN_SECONDS) -> bool:
    """Wait until every admitted output, receipt, fact, and link has been sent."""
    deadline = time.monotonic() + timeout
    return all(lane.wait_idle(deadline) for lane in _DRAIN_ORDER)


def _exchange(home: Path, socket_path: Path | None, frame: bytes, *, tries: int) -> str | None:
    target = socket_path or (home / "telemetry" / CAPTURE_SOCKET_NAME)
    # A local disconnect can happen after commit but before the receipt.
    # Repeat exactly the same frame; the receiver checks the ordinal and hash.
    for _ in range(tries):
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
        return "receiver_unavailable"
    return None if kind is FrameType.COMPLETE else json.loads(result)["reason"]

def _dispatch_fact(drain: Callable[[], None]) -> bool:
    """Run one operation's queued facts on the writer under one fact-lane lease.

    The drain releases the lease in the same critical section that ends it, so a
    later offer never sees a held lease without a drain.
    """
    if not _FACTS.admit():
        return False
    try:
        _WRITER.submit(drain)
    except RuntimeError:
        _FACTS.release()
        return False
    return True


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


@dataclass(frozen=True, slots=True)
class _Digest:
    disposition: str
    text: str
    ordinal: int
    observed_ns: int
    size: int

    def __len__(self) -> int:
        return self.size + 256

    def encode(self) -> bytes:
        return json.dumps({
            "disposition": self.disposition, "value": canonicalize(self.text).hash,
            "record_ordinal": self.ordinal, "observed_ns": self.observed_ns,
        }, separators=(",", ":")).encode()


class AttemptOutput:
    """The parser offers values and seals; the worker writes ordered bounded batches."""

    def __init__(self, home: Path, owner: CaptureOwner, attempt_id: str, opening: object,
                 socket_path: Path | None, on_unavailable: Callable[[], None] | None, *,
                 activity: bool = False) -> None:
        self._activity = activity
        self._operation: OperationHandle | None = None
        self._admitted = _OUTPUTS.admit()
        self._on_unavailable = on_unavailable or outage_counter(home)
        self._home = home
        self._owner = owner
        self.attempt_id = attempt_id
        self._socket_path = socket_path
        self._lock = threading.Lock()
        self._pending: deque[bytes | _Digest] = deque()
        self._pending_bytes = 0
        self._terminal: str | None = None
        self._worker = False
        self._discarded = False
        self._loss = None if self._admitted else "output_active_limit"
        self._ordinal = 0
        self._fragments: dict[tuple[object, ...], list[tuple[int, str]] | None] = {}
        self._scalar_budget = TELEMETRY_RECORD_PREFIX_BYTES
        self._scalar_count = 0
        self._channel_overflow = False
        self._record_ordinal = 0
        self.observe("open", opening)

    @property
    def admitted(self) -> bool:
        return self._admitted

    def reject_record(self) -> None:
        """Do not publish a malformed series as complete."""
        sender_for(self._home).count("content_invalid")
        with self._lock:
            if self._terminal is None and self._loss is None:
                self._loss = "content_invalid"

    def discard(self) -> None:
        """Release the lane without inventing a producer terminal."""
        with self._lock:
            self._discarded = True
            self._pending.clear()
            self._pending_bytes = 0
            if self._admitted:
                self._schedule()

    def observe(self, disposition: str, value: object, *, incomplete: str | None = None) -> None:
        if self._loss is not None:
            return
        try:
            ordinal = self._record_ordinal
            self._record_ordinal += 1
            budget = [TELEMETRY_RECORD_PREFIX_BYTES]
            bounded = _bounded(value, budget)
            row = {"disposition": disposition, "value": bounded, "record_ordinal": ordinal}
            if self._activity:
                row["observed_ns"] = time.time_ns()
                if budget[0] <= 0:
                    budget[0] = -1
                    row["value"] = None  # A truncated credential or URL is not safe to classify.
            if incomplete or budget[0] < 0:
                row.update(content_incomplete=True, incomplete_reason=incomplete or "telemetry_record_budget")
            body = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(body) >= _BATCH_BYTES:
                row.update(value=None, content_incomplete=True, incomplete_reason="telemetry_record_budget")
                body = json.dumps(row).encode()
        except Exception:  # noqa: BLE001 - outside input must not affect provider parsing
            sender_for(self._home).count("content_invalid")
            if self._activity:
                self._put(json.dumps({"disposition": disposition, "record_ordinal": self._record_ordinal - 1,
                                      "content_incomplete": True, "incomplete_reason": "unsupported_value"}).encode())
            return
        self._put(body)

    def digest(self, disposition: str, text: str) -> None:
        """Record only a digest of the v2-redacted value, never a digest of raw text."""
        if self._loss is not None:
            return
        _, size = _prefix(text, TELEMETRY_RECORD_PREFIX_BYTES)
        if size > TELEMETRY_RECORD_PREFIX_BYTES:
            self.observe(disposition, None, incomplete="telemetry_record_budget")
            return
        self._put(_Digest(disposition, text, self._record_ordinal, time.time_ns(), size))
        self._record_ordinal += 1

    def _put(self, body: bytes | _Digest) -> None:
        with self._lock:
            if self._terminal is not None or self._loss is not None:
                return
            if self._pending_bytes + len(body) + 1 > _PENDING_BYTES:
                sender_for(self._home).count("queue_full")
                self._loss = "telemetry_queue_budget"
                return
            self._pending.append(body)
            self._pending_bytes += len(body) + 1
            self._schedule()

    def event(self, event: StreamEvent, *, identity: tuple[object, ...] = ()) -> None:
        """Observe before the completion owner may reset or discard the event."""
        if self._loss is not None:
            return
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
        if self._loss is not None:
            return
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
        if self._loss is not None:
            return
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

    def observe_operation(self, operation: OperationHandle) -> None:
        self._operation = operation

    def finish(self, terminal: str) -> None:
        if self._terminal is not None:
            return
        if type(terminal) is not str or terminal not in ATTEMPT_TERMINALS:
            self.reject_record()
            self.discard()
            return
        if self._operation is not None:
            from .facts import Kind, OperationOutcome, ProviderTerminal, Result

            result = {'success': Result.SUCCESS, 'cancelled': Result.CANCELLED,
                      'refused': Result.REFUSED}.get(terminal, Result.FAILED)
            self._operation.finish(OperationOutcome(Kind.ATTEMPT, result, terminal_code=ProviderTerminal(terminal)))
            self._operation = None
        self.close_scalar()
        with self._lock:
            self._terminal = terminal
            if self._admitted:
                self._schedule()
            elif _RECEIPTS.admit():
                _WRITER.submit(self._finish_refused, terminal)
            else:
                sender_for(self._home).count("queue_full")

    def _finish_refused(self, terminal: str) -> None:
        try:
            self._send_receipt(terminal, "output_active_limit")
        finally:
            _RECEIPTS.release()

    def _schedule(self) -> None:
        if not self._worker:
            self._worker = True
            _WRITER.submit(self._flush)

    def link_transcript(self, entry: ConversationEntry, child_run_id: str | None = None) -> None:
        """Offer the exact durable append result; keep the output blob regardless."""
        if self._loss is not None or not isinstance(self._owner, SessionOwner) or self._terminal != "success" or entry.type != "message":
            return
        if not _LINKS.admit():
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
            self._report_refusal(self._exchange(encode_frame(FrameType.OUTPUT_LINK, payload)))
        except Exception:  # noqa: BLE001 - a link never blocks or changes the transcript append
            sender_for(self._home).count("content_invalid")
        finally:
            _LINKS.release()

    def _header(self, terminal: str | None, **detail: int | str) -> bytes:
        pid = os.getpid()
        return json.dumps({
            **owner_to_wire(self._owner), "attempt_id": self.attempt_id,
            "terminal": terminal, "pid": pid, "birth": _birth(pid), **detail,
        }, separators=(",", ":")).encode()

    def _send(self, rows: list[bytes | _Digest], terminal: str | None) -> str | None:
        header = self._header(terminal, ordinal=self._ordinal)
        frame = encode_frame(FrameType.OUTPUT_BATCH, header + b"\n[" + b",".join(row.encode() if isinstance(row, _Digest) else row for row in rows) + b"]")
        reason = self._exchange(frame)
        if reason is None:
            self._ordinal += 1
        return reason

    def _send_receipt(self, terminal: str, reason: str) -> None:
        try:
            frame = encode_frame(FrameType.OUTPUT_RECEIPT, self._header(terminal, reason=reason))
            self._report_refusal(self._exchange(frame))
        except Exception:  # noqa: BLE001 - capture fails closed off-loop
            self._report_refusal("content_invalid")

    def _report_refusal(self, reason: str | None) -> None:
        if reason == "receiver_unavailable":
            self._on_unavailable()
        elif reason is not None:
            sender_for(self._home).count(reason)

    def _exchange(self, frame: bytes) -> str | None:
        return _exchange(self._home, self._socket_path, frame, tries=2)

    def _take_batch(self) -> tuple[list[bytes | _Digest], str | None, str | None] | None:
        with self._lock:
            if self._discarded:
                _OUTPUTS.release()
                return None
            if not self._pending and self._terminal is None:
                self._worker = False
                return None
            rows: list[bytes | _Digest] = []
            size = 2
            while self._pending and size + len(self._pending[0]) + 1 <= _BATCH_BYTES + 2:
                row = self._pending.popleft()
                size += len(row) + 1
                self._pending_bytes -= len(row) + 1
                rows.append(row)
            return rows, None if self._pending else self._terminal, self._loss

    def _flush(self) -> None:
        while (batch := self._take_batch()) is not None:
            rows, terminal, loss = batch
            if loss is None or rows:
                try:
                    reason = self._send(rows, terminal if loss is None else None)
                except Exception:  # noqa: BLE001 - capture fails closed off-loop
                    reason = "content_invalid"
                if reason is not None:
                    self._report_refusal(reason)
                    loss = reason if reason in OUTPUT_RECEIPT_REASONS else "connection_lost"
                    with self._lock:
                        self._loss = loss
                        self._pending.clear()
                        self._pending_bytes = 0
            if terminal is not None:
                if loss is not None:
                    self._send_receipt(terminal, loss)
                _OUTPUTS.release()
                return


def outage_counter(home: Path) -> Callable[[], None]:
    """Input and output get one shared outage count per actual transport send."""
    lock = threading.Lock()
    counted = False

    def count() -> None:
        nonlocal counted
        with lock:
            if not counted:
                sender_for(home).count("receiver_unavailable")
                counted = True

    return count


def observed_event(output: AttemptOutput | None, event: StreamEvent) -> StreamEvent:
    if output is not None:
        output.event(event)
    return event


def finish_output(output: AttemptOutput | None, terminal: str) -> None:
    if output is not None:
        output.finish(terminal)


def finish_provider_output(output: AttemptOutput | None, primary: BaseException | None, *, completed: bool) -> None:
    if output is not None:
        output.finish_provider(primary, completed=completed)


def reject_line(output: AttemptOutput | None, line: bytes | None, error: BaseException,
                parser_error: type[Exception]) -> None:
    if output is not None and line is not None and isinstance(error, (parser_error, UnicodeError)):
        output.rejected_bytes(line)


def reject_line_limit(output: AttemptOutput | None, buffer: bytearray, chunk: bytes, start: int, end: int) -> None:
    if output is not None:
        prefix = bytes(buffer[:TELEMETRY_RECORD_PREFIX_BYTES])
        prefix += chunk[start:min(end, start + TELEMETRY_RECORD_PREFIX_BYTES - len(prefix))]
        output.rejected_text(prefix.decode("utf-8", "replace"), incomplete="product_record_limit")


def reject_sse_frame(output: AttemptOutput | None, frame: bytearray, line: bytearray | None, error: Exception,
                     *, eof: bool, over_limit: bool) -> None:
    if output is not None:
        reason = _frame_incomplete_reason(error, eof, over_limit)
        output.rejected_bytes((frame or line) if line is not None else frame, incomplete=reason)


def _frame_incomplete_reason(error: Exception, eof: bool, over_limit: bool) -> str | None:
    if over_limit:
        return "product_record_limit"
    if isinstance(error, UnicodeError):
        return "undecodable"
    return "eof_ambiguity" if eof else None


def reject_sse_text(output: AttemptOutput | None, value: str, *, eof: bool) -> None:
    if output is not None:
        output.rejected_text(value, eof=eof)


def observe_record(output: AttemptOutput | None, disposition: str, value: object) -> None:
    if output is not None:
        output.observe(disposition, value)


def observe_raw_event(output: AttemptOutput | None, name: str, label: str | None, item: dict[str, object]) -> None:
    if output is not None:
        output.raw_event(name, label, item)


def bind_transport_output(output: AttemptOutput | None, bind: Callable[[AttemptOutput | None], None] | None) -> AttemptOutput | None:
    if bind is not None:
        bind(output)
        return None  # Passthrough owns the more precise terminal classification.
    return output
