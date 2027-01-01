"""Immutable-body capture client: one upload into the receiver spool, and closed local-stream framing."""

from __future__ import annotations

import errno
import json
import os
import re
import selectors
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Literal, Protocol, get_args

from .capture_control import (
    CONTROL_FRAME_BYTES,
    KINDS,
    TERMINALS,
    ControlRefused,
    Terminal,
)
from .capture_path import capture_address
from .capture_sender import all_senders, count_unavailable, sender_for
from .owner import CaptureOwner, owner_liveness, owner_storage_key, owner_to_wire
from .spool import CAPTURE_SOCKET_NAME, capture_socket_name

MAX_CHUNK_BYTES = 65_536
# Control recovery may need a new connection per phase: a lease resume, closing a
# sealed old lease, replacing a fresh lease the receiver did not accept, then the
# current state. More connections than that mean the receiver never recovers.
RECOVER_CONNECTIONS = 6
_FRAME_HEADER = struct.Struct("!IB")
_CHUNK_PREFIX = struct.Struct("!QQ")
_MAX_FRAME_PAYLOAD = MAX_CHUNK_BYTES + 4096

_ALLOWED_METHODS = frozenset({"POST", "GET", "PUT", "PATCH", "DELETE"})
_ALLOWED_ENDPOINTS = frozenset(
    {"messages", "responses", "chat", "websearch", "image_generation", "probe", "raw_proxy", "tool"}
)
_ALLOWED_OWNER_CLASSES = frozenset({"session", "compaction", "memory", "proxy_normalized", "proxy_raw", "probe", "model_tool"})


ATTEMPT_TERMINALS = frozenset({
    "success", "transport_error", "cancelled", "generator_closed", "frame_rejected",
    "upstream_status", "header_rejected", "auth_replay", "transient_replay",
    "connect_replay", "client_disconnected", "closing", "partial",
    "failed", "refused", "timeout", "process_exit",
})

OUTPUT_RECEIPT_REASONS = frozenset({
    "output_active_limit", "capacity_refused", "telemetry_queue_budget", "content_invalid",
    "receiver_unavailable", "queue_full", "connection_lost",
})

# One grammar per join identity, shared by facts, effects, and the series header.
# A child run id is "<root>:<n>" with one ":<n>" step per nesting level.
CHILD_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}(:[1-9][0-9]{0,9}){1,16}")
ACTIVITY_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")

SeriesKind = Literal["provider_attempt", "native_tool", "effect", "acp_process", "acp_prompt"]
SERIES_KINDS: tuple[SeriesKind, ...] = get_args(SeriesKind)
_ACP_SERIES = ("acp_process", "acp_prompt")


@dataclass(frozen=True, slots=True)
class SeriesJoin:
    """The closed join identity of one output series, sent in every output header.

    Construction never raises; the producer helpers that open a series call
    ``validate`` once and count ``content_invalid`` instead of opening it.
    """

    kind: SeriesKind
    child_run_id: str | None = None
    tool_activity_id: str | None = None

    def validate(self) -> None:
        if self.kind not in SERIES_KINDS:
            raise ValueError("unknown series kind")
        run, activity = self.child_run_id, self.tool_activity_id
        if (self.kind in _ACP_SERIES) != (run is not None) or (self.kind == "effect") != (activity is not None):
            raise ValueError("series identity does not match its kind")
        if run is not None and (type(run) is not str or len(run.encode()) > 128 or not CHILD_RUN_ID.fullmatch(run)):
            raise ValueError("invalid child run id")
        if activity is not None and (type(activity) is not str or not ACTIVITY_ID.fullmatch(activity)):
            raise ValueError("invalid tool activity id")

    def to_wire(self) -> dict[str, str]:
        wire = {"kind": self.kind, "child_run_id": self.child_run_id, "tool_activity_id": self.tool_activity_id}
        return {key: value for key, value in wire.items() if value is not None}

    @classmethod
    def from_wire(cls, value: object) -> SeriesJoin:
        if type(value) is not dict:
            raise ValueError("series is not an object")
        kind = value.get("kind")
        required = "child_run_id" if kind in _ACP_SERIES else "tool_activity_id" if kind == "effect" else None
        if value.keys() != {"kind", required} - {None}:
            raise ValueError("series keys do not match its kind")
        series = cls(kind, value.get("child_run_id"), value.get("tool_activity_id"))  # type: ignore[arg-type]
        series.validate()
        return series


class FrameType(IntEnum):
    HELLO = 1
    ADMIT = 2
    REFUSE = 3
    PASS1_BEGIN = 4
    PASS1_CHUNK = 5
    PASS1_END = 6
    PASS1_READY = 7
    PASS2_BEGIN = 8
    PASS2_CHUNK = 9
    PASS2_END = 10
    COMPLETE = 11
    ERROR = 12
    CANCEL = 13
    INIT_LEASE_REQUEST = 14
    INIT_LEASE = 15
    CLIENT_HELLO = 16
    CLIENT_STATE = 17
    CONTROL_BATCH = 18
    CONTROL_ACK = 19
    CONTROL_DRAIN = 20
    CONTROL_DRAIN_ACK = 21
    CLIENT_CLOSE = 22
    CLIENT_CLOSE_ACK = 23
    PROGRESS = 24
    OUTPUT_BATCH = 26
    OUTPUT_LINK = 27
    OUTPUT_RECEIPT = 28
    FACT_BATCH = 29
    UPLOAD_BEGIN = 30
    UPLOAD_CHUNK = 31
    UPLOAD_END = 32
    UPLOADED = 33
    # Frozen for every protocol >= 1, so a newer producer can retire any older receiver.
    RETIRE = 34


class ProtocolFrameError(RuntimeError):
    """Malformed or truncated frame on the local capture stream."""


class _ClientCancelled(RuntimeError):
    """Internal wakeup signal when ``CaptureHandle.cancel()`` cancels an active stream."""


class FinalBodyLease(Protocol):
    """Immutable reference to the exact final transport body."""

    @property
    def total_bytes(self) -> int: ...

    @property
    def released(self) -> bool: ...

    def read_at(self, offset: int, max_bytes: int) -> bytes: ...

    def release(self) -> None: ...


class BytesBodyRef:
    """Zero-copy immutable body lease over an existing ``bytes``/``memoryview`` object."""

    __slots__ = ("_lock", "_released", "_view", "read_calls", "read_passes", "total_bytes_read")

    def __init__(self, body: bytes | memoryview) -> None:
        self._view: memoryview | None = memoryview(body)
        self._lock = threading.Lock()
        self._released = False
        self.read_passes = 0
        self.total_bytes_read = 0
        self.read_calls = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return 0 if (self._released or self._view is None) else len(self._view)

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    def read_at(self, offset: int, max_bytes: int) -> bytes:
        if offset < 0 or max_bytes <= 0 or max_bytes > MAX_CHUNK_BYTES:
            raise ValueError("invalid read_at window")
        with self._lock:
            if self._released or self._view is None:
                raise RuntimeError("body lease revoked")
            if offset == 0:
                self.read_passes += 1
            if offset >= len(self._view):
                return b""
            chunk = bytes(self._view[offset : offset + max_bytes])
            self.read_calls += 1
            self.total_bytes_read += len(chunk)
            return chunk

    def release(self) -> None:
        with self._lock:
            if not self._released:
                self._released = True
                if self._view is not None:
                    self._view.release()
                    self._view = None


@dataclass(frozen=True, slots=True)
class CaptureFacts:
    """Closed safe transport facts; never contains URLs, queries, headers, previews, or raw hashes."""

    method: str
    endpoint_class: str
    media_type: str
    serializer_version: str
    wire_bytes: int
    logical_owner_class: str
    attempt_ordinal: int
    group_id: str
    kind: str = "provider_attempt"

    def __post_init__(self) -> None:
        if self.method not in _ALLOWED_METHODS:
            raise ValueError("invalid capture method")
        if self.endpoint_class not in _ALLOWED_ENDPOINTS:
            raise ValueError("invalid endpoint_class")
        if (
            not isinstance(self.media_type, str)
            or not self.media_type
            or len(self.media_type) > 128
            or not self.media_type.isascii()
            or any(ch in self.media_type for ch in "?#\r\n")
        ):
            raise ValueError("invalid media_type")
        if (
            not isinstance(self.serializer_version, str)
            or not self.serializer_version
            or len(self.serializer_version) > 32
            or not self.serializer_version.isascii()
        ):
            raise ValueError("invalid serializer_version")
        if type(self.wire_bytes) is not int or self.wire_bytes < 0:
            raise ValueError("invalid wire_bytes")
        if self.logical_owner_class not in _ALLOWED_OWNER_CLASSES:
            raise ValueError("invalid logical_owner_class")
        if type(self.attempt_ordinal) is not int or not 0 <= self.attempt_ordinal < 2**63:
            raise ValueError("invalid attempt_ordinal")
        if (
            not isinstance(self.group_id, str)
            or not self.group_id
            or len(self.group_id) > 128
            or not self.group_id.isascii()
        ):
            raise ValueError("invalid group_id")
        if self.kind not in KINDS:
            raise ValueError("invalid observation kind")

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "attempt_ordinal": self.attempt_ordinal,
            "endpoint_class": self.endpoint_class,
            "group_id": self.group_id,
            "kind": self.kind,
            "logical_owner_class": self.logical_owner_class,
            "media_type": self.media_type,
            "method": self.method,
            "serializer_version": self.serializer_version,
            "wire_bytes": self.wire_bytes,
        }

    def to_safe_json(self) -> str:
        return json.dumps(self.to_safe_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_safe_dict(cls, raw: object) -> CaptureFacts:
        if not isinstance(raw, dict):
            raise TypeError("facts must be a dict")
        allowed = {
            "method",
            "endpoint_class",
            "media_type",
            "serializer_version",
            "wire_bytes",
            "logical_owner_class",
            "attempt_ordinal",
            "group_id",
            "kind",
        }
        if set(raw) != allowed:
            raise ValueError("unexpected or missing safe facts")
        return cls(**raw)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class CaptureOutcome:
    """``uploaded``: the receiver owns the capture and writes its terminal.
    ``uploaded_unknown``: the whole body was sent but no reply was read; the
    receiver decides. Neither is a terminal; any other status is one.
    """

    status: str
    attempt_id: str


def _frame_limit(frame_type: FrameType) -> int:
    if frame_type == FrameType.OUTPUT_RECEIPT:
        return 4096
    if frame_type == FrameType.OUTPUT_BATCH:
        return 2 * MAX_CHUNK_BYTES + 4096
    return CONTROL_FRAME_BYTES if frame_type == FrameType.CONTROL_BATCH else _MAX_FRAME_PAYLOAD


def encode_frame(frame_type: FrameType, payload: bytes) -> bytes:
    if len(payload) > _frame_limit(frame_type):
        raise ProtocolFrameError("frame payload too large")
    return _FRAME_HEADER.pack(len(payload), int(frame_type)) + payload


def encode_json_frame(frame_type: FrameType, obj: dict[str, object]) -> bytes:
    return encode_frame(frame_type, json.dumps(obj, separators=(",", ":")).encode())


def send_json_frame(sock: socket.socket, frame_type: FrameType, obj: dict[str, object]) -> None:
    sock.sendall(encode_json_frame(frame_type, obj))


def _recv_exact(sock: socket.socket, size: int, deadline: float | None) -> bytes:
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        if deadline is not None:
            remaining_time = deadline - time.monotonic()
            if remaining_time <= 0:
                raise TimeoutError("partial capture frame")
            sock.settimeout(remaining_time)
        part = sock.recv(remaining)
        if not part:
            raise EOFError("stream closed")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def recv_frame(sock: socket.socket) -> tuple[FrameType, bytes]:
    timeout = sock.gettimeout()
    deadline = time.monotonic() + timeout if timeout is not None and timeout > 0 else None
    try:
        raw_hdr = _recv_exact(sock, _FRAME_HEADER.size, deadline)
        length, raw_type = _FRAME_HEADER.unpack(raw_hdr)
        try:
            frame_type = FrameType(raw_type)
        except ValueError as exc:
            raise ProtocolFrameError("unknown frame type") from exc
        if length > _frame_limit(frame_type):
            raise ProtocolFrameError("incoming frame exceeds bound")
        return frame_type, _recv_exact(sock, length, deadline)
    finally:
        sock.settimeout(timeout)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolFrameError("duplicate JSON field")
        result[key] = value
    return result


def decode_json_payload(payload: bytes) -> dict[str, object]:
    try:
        parsed = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise ProtocolFrameError("invalid JSON control frame") from exc
    if not isinstance(parsed, dict):
        raise ProtocolFrameError("control frame must be an object")
    return parsed


def pack_chunk_payload(seq: int, offset: int, data: bytes) -> bytes:
    return _CHUNK_PREFIX.pack(seq, offset) + data


def unpack_chunk_payload(payload: bytes) -> tuple[int, int, bytes]:
    if len(payload) < _CHUNK_PREFIX.size:
        raise ProtocolFrameError("truncated chunk header")
    seq, offset = _CHUNK_PREFIX.unpack_from(payload, 0)
    return seq, offset, payload[_CHUNK_PREFIX.size :]


class _CancellableStream:
    """Nonblocking AF_UNIX client wrapper woken immediately by a cancel self-pipe."""

    def __init__(self, sock: socket.socket, wake_r: int, is_cancelled: threading.Event, timeout: float) -> None:
        self._sock = sock
        self._wake_r = wake_r
        self._cancelled = is_cancelled
        self._timeout = timeout
        sock.setblocking(False)

    def _wait(self, event: int, timeout: float | None) -> None:
        if self._cancelled.is_set():
            raise _ClientCancelled()
        selector = selectors.DefaultSelector()
        try:
            selector.register(self._sock, event, data="sock")
            if self._wake_r >= 0:
                selector.register(self._wake_r, selectors.EVENT_READ, data="wake")
            ready = selector.select(timeout=timeout)
        finally:
            selector.close()
        if not ready:
            raise TimeoutError("capture socket timed out")
        for key, _ in ready:
            if key.data == "wake":
                raise _ClientCancelled()
        if self._cancelled.is_set():
            raise _ClientCancelled()

    def send_raw(self, data: bytes, *, timeout: float | None = None) -> None:
        view = memoryview(data)
        sent = 0
        total = len(view)
        limit = 2 if timeout is None else timeout
        deadline = time.monotonic() + limit
        while sent < total:
            if self._cancelled.is_set():
                raise _ClientCancelled()
            try:
                n = self._sock.send(view[sent:])
            except BlockingIOError:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("capture write timed out") from None
                self._wait(selectors.EVENT_WRITE, rem)
                continue
            if n <= 0:
                raise EOFError("stream closed during write")
            sent += n
            deadline = time.monotonic() + limit

    def send_frame(self, frame_type: FrameType, payload: bytes, *, timeout: float | None = None) -> None:
        self.send_raw(encode_frame(frame_type, payload), timeout=timeout)

    def send_json(self, frame_type: FrameType, obj: dict[str, object]) -> None:
        self.send_raw(encode_json_frame(frame_type, obj))

    def _recv_exact(self, size: int, deadline: float) -> bytes:
        if size == 0:
            return b""
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            if self._cancelled.is_set():
                raise _ClientCancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError("partial capture frame")
            try:
                part = self._sock.recv(remaining)
            except BlockingIOError:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("capture read timed out") from None
                self._wait(selectors.EVENT_READ, rem)
                continue
            if not part:
                raise EOFError("stream closed")
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def recv_frame(self, *, timeout: float | None = None) -> tuple[FrameType, bytes]:
        deadline = time.monotonic() + (self._timeout if timeout is None else timeout)
        raw_hdr = self._recv_exact(_FRAME_HEADER.size, deadline)
        length, raw_type = _FRAME_HEADER.unpack(raw_hdr)
        try:
            frame_type = FrameType(raw_type)
        except ValueError as exc:
            raise ProtocolFrameError(f"unknown frame type {raw_type}") from exc
        if length > _frame_limit(frame_type):
            raise ProtocolFrameError("incoming frame exceeds bound")
        return frame_type, self._recv_exact(length, deadline)


class CaptureHandle:
    """Async/thread-safe handle returned by ``ObservationRecorder.begin_final_body``."""

    def __init__(
        self,
        *,
        attempt_id: str,
        body_ref: FinalBodyLease,
        on_finish: Callable[[CaptureOutcome], None] | None = None,
    ) -> None:
        self._attempt_id = attempt_id
        self._body_ref = body_ref
        self._done = threading.Event()
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._wake_w: int = -1
        self._outcome: CaptureOutcome | None = None
        self._on_finish = on_finish
        self._thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def _attach_wake(self, wake_w: int) -> None:
        with self._lock:
            self._wake_w = wake_w
            if self._cancelled.is_set():
                try:
                    os.write(wake_w, b"x")
                except OSError:
                    pass

    def _detach_wake(self) -> int:
        with self._lock:
            fd = self._wake_w
            self._wake_w = -1
            return fd

    def _finish(self, outcome: CaptureOutcome) -> None:
        with self._lock:
            if self._outcome is not None:
                return
            self._outcome = outcome
        if self._on_finish is not None:
            self._on_finish(outcome)
        self._body_ref.release()
        self._done.set()

    def cancel(self) -> None:
        """Idempotently cancel capture, wake the feeder stream, and release the body lease."""
        self._cancelled.set()
        with self._lock:
            wake_w = self._wake_w
        if wake_w >= 0:
            try:
                os.write(wake_w, b"x")
            except OSError:
                pass
        self._body_ref.release()

    def wait(self, timeout: float | None = None) -> CaptureOutcome:
        if not self._done.wait(timeout=timeout):
            raise TimeoutError(f"capture {self._attempt_id} did not finish within {timeout}s")
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        assert self._outcome is not None
        return self._outcome


def _chunk_plan(total_bytes: int, chunk_size: int, chunk_sizes: tuple[int, ...] | None) -> list[int]:
    if total_bytes == 0:
        return []
    if chunk_sizes:
        sizes: list[int] = []
        remaining = total_bytes
        idx = 0
        while remaining > 0:
            want = max(1, min(chunk_sizes[min(idx, len(chunk_sizes) - 1)], MAX_CHUNK_BYTES, remaining))
            sizes.append(want)
            remaining -= want
            idx += 1
        return sizes
    step = max(1, min(chunk_size, MAX_CHUNK_BYTES))
    sizes = []
    remaining = total_bytes
    while remaining > 0:
        take = min(step, remaining)
        sizes.append(take)
        remaining -= take
    return sizes


def _stream_upload(
    stream: _CancellableStream,
    body_ref: FinalBodyLease,
    effective_chunk: int,
    chunk_sizes: tuple[int, ...] | None,
) -> int:
    stream.send_json(FrameType.UPLOAD_BEGIN, {})
    total = body_ref.total_bytes
    plan = _chunk_plan(total, effective_chunk, chunk_sizes)
    offset = 0
    for seq, size in enumerate(plan):
        chunk = body_ref.read_at(offset, size)
        if len(chunk) != size:
            raise RuntimeError("body lease changed during upload")
        stream.send_frame(FrameType.UPLOAD_CHUNK, pack_chunk_payload(seq, offset, chunk), timeout=UPLOAD_PROGRESS_SECONDS)
        offset += len(chunk)
    if not plan:
        body_ref.read_at(0, 1)
    stream.send_json(FrameType.UPLOAD_END, {"total_wire_bytes": offset})
    return offset


def _error_outcome(attempt_id: str, msg: dict[str, object]) -> CaptureOutcome:
    return CaptureOutcome(status=str(msg.get("reason", "connection_lost")), attempt_id=attempt_id)


# The admission wait: the client's per-client body slot, then the receiver's
# reply to HELLO (which may itself wait up to the same bound for upload credits).
ADMISSION_WAIT_SECONDS = 1.0
# r7 partial-write deadline for each upload frame and for the reply after it.
UPLOAD_PROGRESS_SECONDS = 2.0

_uploads = threading.Condition()
_uploads_active = 0


def _slot_refusal() -> str:
    """A per-client body slot not free within the admission wait is a full queue, never the cap."""
    return "queue_full"


def _control_exchange(stream: _CancellableStream):
    def exchange(name: str, payload: dict, reply: str) -> dict:
        stream.send_raw(encode_json_frame(FrameType[name], payload), timeout=1)
        kind, data = stream.recv_frame(timeout=1)
        msg = decode_json_payload(data)
        if kind in (FrameType.ERROR, FrameType.REFUSE):
            raise ControlRefused(str(msg.get("reason", "control_invalid")))
        if kind != FrameType[reply]:
            raise ControlRefused("control_ack_mismatch")
        return msg

    return exchange


def flush_controls(timeout: float) -> None:
    """Send every sender's unsent terminals before the process exits.

    Terminals otherwise ride only the next capture's control recovery, so the
    last ones of a session would never leave the process. Best effort: a refusal,
    a missing receiver, or the deadline ends it.
    """
    deadline = time.monotonic() + timeout
    for sender in all_senders():
        target = sender.target
        while target is not None and sender.has_pending() and time.monotonic() < deadline:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock, capture_address(target) as address:
                    sock.settimeout(1)
                    sock.connect(address)
                    stream = _CancellableStream(sock, -1, threading.Event(), 1)
                    if sender.recover(_control_exchange(stream), target):
                        break
            except (ControlRefused, OSError, EOFError, ProtocolFrameError, ValueError):
                break


RETIRE_REPLY_SECONDS = 1.0


def retire_receiver(home: Path, receiver_protocol: int, producer_protocol: int, *, upgrade: bool = False) -> str:
    """Ask ``home``'s receiver of ``receiver_protocol`` to exit; it decides under its own lock.

    ``upgrade`` asks an idle supervised receiver of the same protocol to exit for a
    local upgrade drain; without it only a newer producer can retire one.

    Returns ``complete``, the receiver's refusal reason (``busy``, ``not_owned``, ``not_stale``,
    ``stopping``, ...), or ``unanswered`` when it was not reachable, closed, or did not answer in
    time: a receiver that already decided another RETIRE closes new connections unanswered.
    """
    target = home / "telemetry" / capture_socket_name(receiver_protocol)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock, capture_address(target) as address:
            sock.settimeout(RETIRE_REPLY_SECONDS)
            sock.connect(address)
            body = {"capture_protocol": producer_protocol, **({"reason": "upgrade"} if upgrade else {})}
            send_json_frame(sock, FrameType.RETIRE, body)
            kind, payload = recv_frame(sock)
            reason = decode_json_payload(payload).get("reason") if kind is FrameType.REFUSE else None
    except (OSError, EOFError, ProtocolFrameError):
        return "unanswered"
    if kind is FrameType.COMPLETE:
        return "complete"
    return reason if isinstance(reason, str) else "invalid"


def wait_uploads(timeout: float) -> bool:
    """Wait until no capture in this process is still uploading; False on timeout."""
    with _uploads:
        return _uploads.wait_for(lambda: _uploads_active == 0, timeout)


def start_capture(
    *,
    home: Path,
    owner: CaptureOwner,
    attempt_id: str,
    body_ref: FinalBodyLease,
    facts: CaptureFacts,
    socket_path: Path | None = None,
    chunk_size: int = MAX_CHUNK_BYTES,
    chunk_sizes: tuple[int, ...] | None = None,
    on_unavailable: Callable[[], None] | None = None,
    connect_timeout: float = 2.0,
    io_timeout: float = 30.0,
) -> CaptureHandle:
    """Start a non-blocking one-upload capture over this protocol's capture socket using ``body_ref``."""
    if not attempt_id or len(attempt_id) > 128 or not attempt_id.isascii():
        body_ref.release()
        raise ValueError("invalid attempt_id")
    owner_id, owner_incarnation = owner_storage_key(owner)
    wire_owner = owner_to_wire(owner)
    sender = sender_for(home)

    def submit_terminal(outcome: CaptureOutcome) -> None:
        if outcome.status not in TERMINALS:
            return
        if outcome.status == "receiver_unavailable":
            if on_unavailable is None:
                count_unavailable(home)
            else:
                on_unavailable()
            return
        try:
            sender.record(Terminal.parse(Terminal(owner_id, owner_incarnation,
                                                 attempt_id, outcome.status).wire()))
        except ControlRefused:
            sender.count("content_invalid")

    handle = CaptureHandle(attempt_id=attempt_id, body_ref=body_ref, on_finish=submit_terminal)
    target = socket_path or (home / "telemetry" / CAPTURE_SOCKET_NAME)

    def feed_worker() -> None:
        global _uploads_active
        sock: socket.socket | None = None
        wake_r = -1
        slot = False
        sent_end = False
        try:
            if handle._cancelled.is_set():
                raise _ClientCancelled()
            state = owner_liveness(owner, home)
            if state != "live":
                handle._finish(CaptureOutcome(status=state, attempt_id=attempt_id))
                return
            # Slots bound concurrent uploads only; an upload lasts milliseconds.
            slot = sender.raw_slots.acquire(timeout=ADMISSION_WAIT_SECONDS)
            if not slot:
                handle._finish(CaptureOutcome(status=_slot_refusal(), attempt_id=attempt_id))
                return
            wake_r, wake_w = os.pipe()
            handle._attach_wake(wake_w)
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            for _ in range(RECOVER_CONNECTIONS):
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(min(connect_timeout, 1))
                try:
                    with capture_address(target) as address:
                        sock.connect(address)
                except OSError:
                    handle._finish(CaptureOutcome(status="receiver_unavailable", attempt_id=attempt_id))
                    return
                stream = _CancellableStream(sock, wake_r, handle._cancelled, io_timeout)
                if sender.recover(_control_exchange(stream), target):
                    break
                sock.close()
                sock = None
            else:
                # A receiver that never confirms the control history must not hold a raw slot forever.
                handle._finish(CaptureOutcome(status="connection_lost", attempt_id=attempt_id))
                return
            stream.send_json(
                FrameType.HELLO,
                {
                    **wire_owner,
                    "attempt_id": attempt_id,
                    "facts": facts.to_safe_dict(),
                },
            )
            try:
                # The receiver may wait up to the admission bound for upload credits.
                ftype, payload = stream.recv_frame(timeout=2 * ADMISSION_WAIT_SECONDS)
            except TimeoutError:
                handle._finish(CaptureOutcome(status="admission_timeout", attempt_id=attempt_id))
                return
            msg = decode_json_payload(payload)
            if ftype == FrameType.UPLOADED:
                handle._finish(CaptureOutcome(status="uploaded", attempt_id=attempt_id))
                return
            if ftype in (FrameType.REFUSE, FrameType.ERROR):
                handle._finish(_error_outcome(attempt_id, msg))
                return
            if ftype != FrameType.ADMIT:
                handle._finish(CaptureOutcome(status="connection_lost", attempt_id=attempt_id))
                return
            effective_chunk = max(1, min(chunk_size, int(msg.get("chunk_size", MAX_CHUNK_BYTES)), MAX_CHUNK_BYTES))
            with _uploads:
                _uploads_active += 1
            try:
                _stream_upload(stream, body_ref, effective_chunk, chunk_sizes)
                # From here the receiver owns every outcome: only an explicit refusal is ours to record.
                sent_end = True
                ftype, payload = stream.recv_frame(timeout=UPLOAD_PROGRESS_SECONDS)
            finally:
                with _uploads:
                    _uploads_active -= 1
                    _uploads.notify_all()
            if ftype == FrameType.UPLOADED:
                handle._finish(CaptureOutcome(status="uploaded", attempt_id=attempt_id))
            elif ftype == FrameType.REFUSE:
                handle._finish(_error_outcome(attempt_id, decode_json_payload(payload)))
            else:
                handle._finish(CaptureOutcome(status="uploaded_unknown", attempt_id=attempt_id))
        except _ClientCancelled:
            if sent_end:
                handle._finish(CaptureOutcome(status="uploaded_unknown", attempt_id=attempt_id))
            else:
                if sock is not None:
                    try:
                        sock.sendall(encode_json_frame(FrameType.CANCEL, {"attempt_id": attempt_id}))
                    except OSError:
                        pass
                handle._finish(CaptureOutcome(status="cancelled", attempt_id=attempt_id))
        except ControlRefused as refused:
            handle._finish(CaptureOutcome(status=str(refused), attempt_id=attempt_id))
        except (EOFError, OSError, RuntimeError, KeyError, TypeError, ValueError, ProtocolFrameError):
            if sent_end:
                handle._finish(CaptureOutcome(status="uploaded_unknown", attempt_id=attempt_id))
                return
            reason = "cancelled" if handle._cancelled.is_set() else "connection_lost"
            if reason != "cancelled" and sock is not None:
                # If the server sent a terminal REFUSE before closing while we were writing, read it.
                try:
                    sock.setblocking(True)
                    sock.settimeout(0.5)
                    ftype, payload = recv_frame(sock)
                    if ftype in (FrameType.ERROR, FrameType.REFUSE):
                        reason = str(decode_json_payload(payload).get("reason", reason))
                except (EOFError, OSError, ProtocolFrameError):
                    pass
            handle._finish(CaptureOutcome(status=reason, attempt_id=attempt_id))
        finally:
            if slot:
                sender.raw_slots.release()
            detached_w = handle._detach_wake()
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            for fd in (wake_r, detached_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError as exc:
                        if exc.errno != errno.EBADF:
                            pass
            body_ref.release()

    thread = threading.Thread(target=feed_worker, name=f"zeta-capture-{attempt_id[:16]}", daemon=True)
    handle._thread = thread
    thread.start()
    return handle
