"""Two-pass immutable-body capture client and closed local-stream framing."""

from __future__ import annotations

import json
import socket
import struct
import threading
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Protocol

from ..session_incarnation import SessionOwner
from .receiver.content import KINDS
from .spool import CAPTURE_SOCKET_NAME

MAX_CHUNK_BYTES = 65_536
_FRAME_HEADER = struct.Struct("!IB")
_CHUNK_PREFIX = struct.Struct("!QQ")
_MAX_FRAME_PAYLOAD = MAX_CHUNK_BYTES + 4096

_ALLOWED_METHODS = frozenset({"POST", "GET", "PUT", "PATCH", "DELETE"})
_ALLOWED_ENDPOINTS = frozenset({"messages", "responses", "chat", "websearch", "probe", "raw_proxy", "tool"})
_ALLOWED_OWNER_CLASSES = frozenset({"session", "compaction", "memory", "proxy_normalized", "proxy_raw", "probe"})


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


class ProtocolFrameError(RuntimeError):
    """Malformed or truncated frame on the local capture stream."""


class FinalBodyLease(Protocol):
    """Immutable, rewindable reference to the exact final transport body."""

    @property
    def total_bytes(self) -> int: ...

    @property
    def generation(self) -> int: ...

    @property
    def released(self) -> bool: ...

    def read_at(self, offset: int, max_bytes: int) -> bytes: ...

    def release(self) -> None: ...


class BytesBodyRef:
    """Zero-copy immutable body lease over an existing ``bytes``/``memoryview`` object."""

    __slots__ = ("_view", "_generation", "_lock", "_released", "read_passes", "total_bytes_read", "read_calls")

    def __init__(self, body: bytes | memoryview, *, generation: int = 1) -> None:
        self._view: memoryview | None = memoryview(body)
        self._generation = generation
        self._lock = threading.Lock()
        self._released = False
        self.read_passes = 0
        self.total_bytes_read = 0
        self.read_calls = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            if self._released or self._view is None:
                return 0
            return len(self._view)

    @property
    def generation(self) -> int:
        return self._generation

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
            raise ValueError("facts must be a dict")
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
        return cls(
            method=raw["method"],
            endpoint_class=raw["endpoint_class"],
            media_type=raw["media_type"],
            serializer_version=raw["serializer_version"],
            wire_bytes=raw["wire_bytes"],
            logical_owner_class=raw["logical_owner_class"],
            attempt_ordinal=raw["attempt_ordinal"],
            group_id=raw["group_id"],
            kind=raw["kind"],
        )


@dataclass(frozen=True, slots=True)
class CaptureOutcome:
    status: str
    attempt_id: str
    redacted_hash: str | None = None
    canonical_bytes: int | None = None
    receiver_generation: str | None = None
    representation_version: int = 2


def send_frame(sock: socket.socket, frame_type: FrameType, payload: bytes) -> None:
    if len(payload) > _MAX_FRAME_PAYLOAD:
        raise ProtocolFrameError("frame payload too large")
    header = _FRAME_HEADER.pack(len(payload), int(frame_type))
    sock.sendall(header + payload)


def send_json_frame(sock: socket.socket, frame_type: FrameType, obj: dict[str, object]) -> None:
    send_frame(sock, frame_type, json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        part = sock.recv(remaining)
        if not part:
            raise EOFError("stream closed")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def recv_frame(sock: socket.socket) -> tuple[FrameType, bytes]:
    raw_hdr = _recv_exact(sock, _FRAME_HEADER.size)
    length, raw_type = _FRAME_HEADER.unpack(raw_hdr)
    if length > _MAX_FRAME_PAYLOAD:
        raise ProtocolFrameError("incoming frame exceeds bound")
    try:
        frame_type = FrameType(raw_type)
    except ValueError as exc:
        raise ProtocolFrameError(f"unknown frame type {raw_type}") from exc
    payload = _recv_exact(sock, length)
    return frame_type, payload


def decode_json_payload(payload: bytes) -> dict[str, object]:
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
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


class CaptureHandle:
    """Async/thread-safe handle returned by ``ObservationRecorder.begin_final_body``."""

    def __init__(
        self,
        *,
        attempt_id: str,
        body_ref: FinalBodyLease,
        immediate: CaptureOutcome | None = None,
    ) -> None:
        self._attempt_id = attempt_id
        self._body_ref = body_ref
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._cancelled = False
        self._sock: socket.socket | None = None
        self._outcome: CaptureOutcome | None = immediate
        self._thread: threading.Thread | None = None
        if immediate is not None:
            self._body_ref.release()
            self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def _attach_socket(self, sock: socket.socket) -> bool:
        with self._lock:
            if self._cancelled:
                return False
            self._sock = sock
            return True

    def _clear_socket(self) -> None:
        with self._lock:
            self._sock = None

    def _finish(self, outcome: CaptureOutcome) -> None:
        with self._lock:
            if self._outcome is None:
                self._outcome = outcome
        self._body_ref.release()
        self._done.set()

    def cancel(self) -> None:
        """Idempotently cancel capture, close the client stream, and release the body lease."""
        with self._lock:
            self._cancelled = True
            sock = self._sock
            self._sock = None
        self._body_ref.release()
        if sock is not None:
            try:
                sock.settimeout(0.0)
                send_json_frame(sock, FrameType.CANCEL, {"attempt_id": self._attempt_id})
            except OSError:
                pass
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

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
            want = chunk_sizes[min(idx, len(chunk_sizes) - 1)]
            want = max(1, min(want, MAX_CHUNK_BYTES, remaining))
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


def start_capture(
    *,
    home: Path,
    owner: SessionOwner,
    attempt_id: str,
    body_ref: FinalBodyLease,
    facts: CaptureFacts,
    socket_path: Path | None = None,
    chunk_size: int = MAX_CHUNK_BYTES,
    chunk_sizes: tuple[int, ...] | None = None,
    connect_timeout: float = 2.0,
    io_timeout: float = 30.0,
) -> CaptureHandle:
    """Start a non-blocking two-pass capture over ``capture-v2.sock`` using ``body_ref``."""
    state = owner.liveness(home)
    if state != "live":
        return CaptureHandle(
            attempt_id=attempt_id,
            body_ref=body_ref,
            immediate=CaptureOutcome(status=state, attempt_id=attempt_id),
        )
    if not attempt_id or len(attempt_id) > 128 or not attempt_id.isascii():
        body_ref.release()
        raise ValueError("invalid attempt_id")

    handle = CaptureHandle(attempt_id=attempt_id, body_ref=body_ref)
    target = socket_path or (home / "telemetry" / CAPTURE_SOCKET_NAME)

    def feed_worker() -> None:
        sock: socket.socket | None = None
        receiver_gen: str | None = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(connect_timeout)
            if not handle._attach_socket(sock):
                handle._finish(CaptureOutcome(status="cancelled", attempt_id=attempt_id))
                return
            try:
                sock.connect(str(target))
            except OSError:
                handle._finish(CaptureOutcome(status="receiver_unavailable", attempt_id=attempt_id))
                return
            sock.settimeout(io_timeout)

            send_json_frame(
                sock,
                FrameType.HELLO,
                {
                    "source_session_id": owner.source_session_id,
                    "source_incarnation_id": owner.source_incarnation_id,
                    "attempt_id": attempt_id,
                    "facts": facts.to_safe_dict(),
                },
            )
            ftype, payload = recv_frame(sock)
            msg = decode_json_payload(payload)
            if ftype == FrameType.COMPLETE:
                handle._finish(
                    CaptureOutcome(
                        status="available",
                        attempt_id=attempt_id,
                        redacted_hash=str(msg["redacted_hash"]),
                        canonical_bytes=int(msg["canonical_bytes"]),
                        receiver_generation=str(msg.get("receiver_generation", "")),
                        representation_version=int(msg.get("representation_version", 2)),
                    )
                )
                return
            if ftype in (FrameType.REFUSE, FrameType.ERROR):
                handle._finish(
                    CaptureOutcome(
                        status=str(msg.get("reason", "connection_lost")),
                        attempt_id=attempt_id,
                        receiver_generation=str(msg["receiver_generation"]) if "receiver_generation" in msg else None,
                    )
                )
                return
            if ftype != FrameType.ADMIT:
                handle._finish(CaptureOutcome(status="connection_lost", attempt_id=attempt_id))
                return

            receiver_gen = str(msg["receiver_generation"])
            server_chunk = int(msg.get("chunk_size", MAX_CHUNK_BYTES))
            effective_chunk = max(1, min(chunk_size, server_chunk, MAX_CHUNK_BYTES))

            start_gen = body_ref.generation
            total = body_ref.total_bytes
            plan = _chunk_plan(total, effective_chunk, chunk_sizes)

            # Pass 1: read from offset 0 through the immutable body lease.
            send_json_frame(sock, FrameType.PASS1_BEGIN, {"generation": start_gen})
            offset = 0
            for seq, size in enumerate(plan):
                chunk = body_ref.read_at(offset, size)
                if len(chunk) != size:
                    raise RuntimeError("body lease changed during pass 1")
                send_frame(sock, FrameType.PASS1_CHUNK, pack_chunk_payload(seq, offset, chunk))
                offset += len(chunk)
            if not plan:
                # Explicitly register pass-1 read on empty body lease.
                body_ref.read_at(0, 1)
            send_json_frame(sock, FrameType.PASS1_END, {"total_wire_bytes": offset})

            ftype, payload = recv_frame(sock)
            msg = decode_json_payload(payload)
            if ftype in (FrameType.ERROR, FrameType.REFUSE):
                handle._finish(
                    CaptureOutcome(
                        status=str(msg.get("reason", "connection_lost")),
                        attempt_id=attempt_id,
                        receiver_generation=receiver_gen,
                    )
                )
                return
            if ftype != FrameType.PASS1_READY or int(msg.get("total_wire_bytes", -1)) != offset:
                handle._finish(
                    CaptureOutcome(status="body_changed", attempt_id=attempt_id, receiver_generation=receiver_gen)
                )
                return

            # Pass 2: rewind the exact same immutable body lease to offset 0.
            pass2_gen = body_ref.generation
            send_json_frame(sock, FrameType.PASS2_BEGIN, {"generation": pass2_gen})
            offset2 = 0
            total2 = body_ref.total_bytes
            plan2 = _chunk_plan(total2, effective_chunk, chunk_sizes)
            for seq, size in enumerate(plan2):
                chunk = body_ref.read_at(offset2, size)
                send_frame(sock, FrameType.PASS2_CHUNK, pack_chunk_payload(seq, offset2, chunk))
                offset2 += len(chunk)
            if not plan2:
                body_ref.read_at(0, 1)
            send_json_frame(sock, FrameType.PASS2_END, {"total_wire_bytes": offset2})

            ftype, payload = recv_frame(sock)
            msg = decode_json_payload(payload)
            if ftype == FrameType.COMPLETE:
                handle._finish(
                    CaptureOutcome(
                        status="available",
                        attempt_id=attempt_id,
                        redacted_hash=str(msg["redacted_hash"]),
                        canonical_bytes=int(msg["canonical_bytes"]),
                        receiver_generation=receiver_gen,
                        representation_version=int(msg.get("representation_version", 2)),
                    )
                )
                return
            if ftype in (FrameType.ERROR, FrameType.REFUSE):
                handle._finish(
                    CaptureOutcome(
                        status=str(msg.get("reason", "connection_lost")),
                        attempt_id=attempt_id,
                        receiver_generation=receiver_gen,
                    )
                )
                return
            handle._finish(
                CaptureOutcome(status="connection_lost", attempt_id=attempt_id, receiver_generation=receiver_gen)
            )
        except (EOFError, OSError, ProtocolFrameError, RuntimeError):
            with handle._lock:
                cancelled = handle._cancelled
            reason = "cancelled" if cancelled else "connection_lost"
            if not cancelled and sock is not None:
                # If the server sent a terminal ERROR/REFUSE before closing while we were writing, read it.
                try:
                    sock.settimeout(0.5)
                    ftype, payload = recv_frame(sock)
                    if ftype in (FrameType.ERROR, FrameType.REFUSE):
                        msg = decode_json_payload(payload)
                        reason = str(msg.get("reason", reason))
                        if "receiver_generation" in msg:
                            receiver_gen = str(msg["receiver_generation"])
                except (EOFError, OSError, ProtocolFrameError):
                    pass
            handle._finish(
                CaptureOutcome(
                    status=reason,
                    attempt_id=attempt_id,
                    receiver_generation=receiver_gen,
                )
            )
        finally:
            handle._clear_socket()
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            body_ref.release()

    thread = threading.Thread(target=feed_worker, name=f"zeta-capture-{attempt_id[:16]}", daemon=True)
    handle._thread = thread
    thread.start()
    return handle
