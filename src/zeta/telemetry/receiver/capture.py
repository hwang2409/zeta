"""Receiver-side capture-v2 socket acceptor, two-pass transform worker, and sole-writer handoff.

The capture transform never opens ``telemetry.sqlite3`` directly: finalized
canonical v2 output is submitted to ``store.Writer`` (the receiver's sole
SQLite writer thread) after encryption keys and staging ciphertext are destroyed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import selectors
import socket
import stat
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..capture_client import (
    ATTEMPT_TERMINALS,
    MAX_CHUNK_BYTES,
    OUTPUT_RECEIPT_REASONS,
    CaptureFacts,
    FrameType,
    ProtocolFrameError,
    SeriesJoin,
    _unique_fields,
    decode_json_payload,
    encode_frame,
    pack_chunk_payload,
    recv_frame,
    send_json_frame,
    unpack_chunk_payload,
)
from ..capture_control import ControlRefused, fields, integer
from ..capture_path import capture_address
from ..effects import (
    is_effect_group,
    validate_effect_batch,
    validate_redacted_effect_batch,
)
from ..encrypted_stage import (
    CaptureCancelledError,
    FaultCallback,
    TransformIntegrityError,
)
from ..facts import decode as decode_fact_batch
from ..health import CapacityState, CaptureMode, CaptureState, _capture_health
from ..owner import (
    CaptureOwner,
    SessionOwner,
    owner_from_wire,
    owner_liveness,
    owner_storage_key,
)
from ..redaction import canonicalize
from ..spool import (
    CAPTURE_PROTOCOL,
    CAPTURE_SOCKET_NAME,
    CapacityRefused,
    SpoolLedger,
    UnsafeSpoolError,
    disable_core_dumps,
)
from ..transform import (
    REPRESENTATION_VERSION,
    is_supported_media_type,
    normalize_media_type,
)
from . import content
from ._capture_ipc import BadIPC
from ._capture_worker import CaptureWorker
from ._raw_spool import RawSpool
from .control_stream import recover
from .store import Writer

_MAX_HANDSHAKES = 32
_RAW_CREDIT_WINDOW = 32  # credits are MAX_CHUNK_BYTES (64 KiB) each
_CLIENT_RAW_WINDOW = 16
# The normal-path fixture expanded 8,388,594 wire bytes to 14,668,729 canonical
# bytes (1.75x). This charge is a soft admission estimate, not a physical limit.
STAGING_FACTOR = 2
# Admitted captures, counted from ADMIT and including uploads in progress.
MAX_QUEUED_CAPTURES = 1024
# r7 admission response deadline: waits for credits end here with ``queue_full``.
ADMISSION_WAIT_SECONDS = 1.0
# r7 partial-write deadline: an upload with no progress for this long is cut off.
UPLOAD_PROGRESS_SECONDS = 2.0
# With no live worker for this long, queued captures fail and admission closes.
WORKER_FAILED_SECONDS = 30.0
# The pump replays the body to the child as one fixed body generation.
_REPLAY_GENERATION = 1
# A RETIRE is refused as ``busy`` until no capture connection closed for this long.
RETIRE_QUIET_SECONDS = 5.0


@dataclass(slots=True, eq=False)
class _Grant:
    charge: int
    owned: bool = False
    released: bool = False


class CaptureAdmission:
    """The one owner of receiver capture admission: handshakes, upload credits,
    the admitted count, and the cap reservation, behind one lock.

    A grant holds its upload credits from ADMIT until the cut (``own``), and its
    count and reservation until the job's terminal state (``release``).
    While any grant is held, the receiver must not idle-exit: each admit and each
    sweep tick with a held grant calls ``touch_idle``.
    """

    def __init__(self, cond: threading.Condition, capacity: Any, touch_idle: Callable[[], None]) -> None:
        self._cond = cond
        self._capacity = capacity
        self._touch_idle = touch_idle
        self.credits = self.credits_high_water = 0
        self.admitted = 0
        self.reserved = self.reserved_high_water = 0
        self.stopping = False
        self.worker_failed = False

    def accept_connection(self, connections: int) -> bool:
        """Caller holds the lock. Uploads in progress do not count against handshakes."""
        return not self.stopping and connections - self.credits // _CLIENT_RAW_WINDOW < _MAX_HANDSHAKES

    def admit(self, wire_bytes: int, record: _AttemptRecord) -> _Grant | str:
        """Return a grant, set on ``record`` under the lock, or the closed refusal reason.

        Only the cap gives ``capacity_refused``.
        """
        charge = STAGING_FACTOR * wire_bytes
        deadline = time.monotonic() + ADMISSION_WAIT_SECONDS
        with self._cond:
            while True:
                if self.stopping:
                    return "stopping"
                if self.worker_failed:
                    return "receiver_unavailable"
                # Linearize against one complete published sample under the lock.
                # No sample yet means "not proven below the cap".
                snap = self._capacity.snapshot()
                if (
                    snap.capacity_state != CapacityState.AVAILABLE
                    or snap.used_bytes is None
                    or charge > snap.max_bytes - snap.used_bytes - self.reserved
                ):
                    return "capacity_refused"
                if self.admitted >= MAX_QUEUED_CAPTURES:
                    return "queue_full"
                if self.credits + _CLIENT_RAW_WINDOW <= _RAW_CREDIT_WINDOW:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "queue_full"
                self._cond.wait(remaining)
            self.credits += _CLIENT_RAW_WINDOW
            self.admitted += 1
            self.reserved += charge
            self.credits_high_water = max(self.credits_high_water, self.credits)
            self.reserved_high_water = max(self.reserved_high_water, self.reserved)
            # Set under the lock, so a shutdown snapshot sees every admission.
            record.grant = _Grant(charge)
            self._touch_idle()
            return record.grant

    def touch_idle_if_held(self) -> None:
        with self._cond:
            if self.admitted:
                self._touch_idle()

    def own_locked(self, grant: _Grant) -> None:
        """The cut: the upload is done, so its credits return. Caller holds the lock."""
        if not grant.owned and not grant.released:
            grant.owned = True
            self.credits -= _CLIENT_RAW_WINDOW
            self._cond.notify_all()

    def release(self, grant: _Grant) -> None:
        with self._cond:
            if grant.released:
                return
            grant.released = True
            if not grant.owned:
                self.credits -= _CLIENT_RAW_WINDOW
            self.admitted -= 1
            self.reserved -= grant.charge
            self._cond.notify_all()


@dataclass(slots=True, eq=False)
class _AttemptRecord:
    facts_json: str
    owner: CaptureOwner
    connection: socket.socket | None
    cancelling: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    decided: threading.Event = field(default_factory=threading.Event)
    status: str = "in_flight"
    owned: bool = False
    grant: _Grant | None = None
    job: _QueuedCapture | None = None


@dataclass(slots=True, eq=False)
class _QueuedCapture:
    record: _AttemptRecord
    attempt_id: str
    facts: CaptureFacts
    raw: RawSpool
    grant: _Grant
    popped: bool = False


class _ReplayPump:
    """One thread per transform: replays the sealed body to the child as pass 1 and pass 2."""

    def __init__(self, sock: socket.socket, raw: RawSpool) -> None:
        self._sock = sock
        self._raw = raw
        self.failure: str | None = None
        self._thread = threading.Thread(target=self._run, name="zeta-capture-v2-replay", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        if self._thread.ident is not None:
            self._thread.join(timeout=2.0)
        self._sock.close()

    def _replay(self, begin: FrameType, chunk: FrameType, end: FrameType) -> None:
        send_json_frame(self._sock, begin, {"generation": _REPLAY_GENERATION})
        for seq, (offset, data) in enumerate(self._raw.chunks()):
            self._sock.sendall(encode_frame(chunk, pack_chunk_payload(seq, offset, data)))
        send_json_frame(self._sock, end, {"total_wire_bytes": self._raw.total})

    def _reply(self) -> tuple[FrameType, bytes]:
        while True:
            kind, body = recv_frame(self._sock)
            if kind is not FrameType.PROGRESS:
                return kind, body

    def _run(self) -> None:
        try:
            self._replay(FrameType.PASS1_BEGIN, FrameType.PASS1_CHUNK, FrameType.PASS1_END)
            kind, body = self._reply()
            if kind is not FrameType.PASS1_READY or decode_json_payload(body).get("total_wire_bytes") != self._raw.total:
                return
            self._replay(FrameType.PASS2_BEGIN, FrameType.PASS2_CHUNK, FrameType.PASS2_END)
            # The body is no longer needed: drop the raw file and its key before finalize.
            self._raw.purge()
            while True:
                self._reply()
        except TransformIntegrityError:
            self.failure = "transform_integrity_failed"
        except (FileNotFoundError, CapacityRefused):
            # The owner sweep purged the file: a deleted session, never a capacity refusal.
            self.failure = "cancelled"
        except (OSError, EOFError, ProtocolFrameError, ValueError):
            pass
        finally:
            try:
                self._sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass


def _output_header(packet: bytes, extra: str) -> tuple:
    try:
        raw = fields(decode_json_payload(packet), "owner_scope", "source_session_id", "source_incarnation_id",
                     "attempt_id", "terminal", "pid", "birth", extra, "series")
        owner = owner_from_wire(raw)
        attempt, terminal = raw["attempt_id"], raw["terminal"]
        if not isinstance(attempt, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", attempt):
            raise ValueError("invalid attempt")
        if terminal is not None and terminal not in ATTEMPT_TERMINALS:
            raise ValueError("invalid terminal")
        pid = integer(raw["pid"], 2**31 - 1, 1)
        birth = raw["birth"]
        if not isinstance(birth, list) or len(birth) > 2:
            raise ValueError("invalid process birth")
        birth = tuple(integer(value, 2**63 - 1) for value in birth)
        detail = raw[extra]
        if extra == "ordinal":
            detail = integer(detail, 2**63 - 2)
        elif detail not in OUTPUT_RECEIPT_REASONS:
            raise ValueError("invalid incomplete reason")
        series = SeriesJoin.from_wire(raw["series"])
        if (series.kind == "effect") != is_effect_group(attempt):
            raise ValueError("series kind does not match the attempt id")
        return owner, attempt, terminal, pid, birth, detail, series
    except (ValueError, TypeError, KeyError):
        raise ControlRefused("content_invalid") from None


class CaptureServer:
    """Local AF_UNIX capture-v2 server backed by ``SpoolLedger`` and sole-writer ``Writer``."""

    def __init__(
        self,
        directory: Path,
        writer: Writer,
        *,
        home: Path | None = None,
        socket_path: Path | None = None,
        fault_hook: FaultCallback | None = None,
        force_tx_spill: bool = False,
        owner_sweep_interval: float = content.SWEEP_INTERVAL_SECONDS,
        worker_failed_after: float = WORKER_FAILED_SECONDS,
        touch_idle: Callable[[], None] = lambda: None,
        retire: Callable[[], None] | None = None,
    ) -> None:
        self._directory = directory
        self._home = home or directory.parent
        self._writer = writer
        self._socket_path = socket_path or (directory / CAPTURE_SOCKET_NAME)
        self._ledger = SpoolLedger(directory)
        self._fault_hook = fault_hook
        self._force_tx_spill = force_tx_spill
        self._owner_sweep_interval = owner_sweep_interval
        self._worker_failed_after = worker_failed_after
        # Only an idle-exit receiver (one a supervisor started) can be retired by a newer producer.
        self._retire = retire
        self._retire_handlers: set[threading.Thread] = set()
        self._last_capture_close = float("-inf")
        self._closed = False

        self._generation_bytes = secrets.token_bytes(16)
        self._generation_hex = self._generation_bytes.hex()
        self._lock = threading.Lock()
        self._attempts: dict[tuple[str, str, str], _AttemptRecord] = {}
        # Each connection submits at most one job. Body admission is bounded
        # separately from the pre-admission handshake limit.
        self._connections: dict[threading.Thread, socket.socket] = {}
        self._ingress = threading.Condition(self._lock)
        self._pending: deque[_QueuedCapture] = deque()
        self._transform_thread: threading.Thread | None = None
        self._worker = CaptureWorker(self._generation_bytes)
        self._worker_death_counted = False
        self._restart_at = 0.0
        self._output_receipts = threading.BoundedSemaphore(4)
        self._output_admission = threading.BoundedSemaphore(1)
        self._admission = CaptureAdmission(self._ingress, writer.capacity, touch_idle)
        # ready | restarting | failed; queued jobs wait while a replacement starts.
        self._worker_state = "ready"
        self._worker_down_since = 0.0
        self._unrecorded_attempts: int | None = None
        self._stopping = threading.Event()
        self._ready = threading.Event()
        self._listener: socket.socket | None = None
        self._wake_r: int = -1
        self._wake_w: int = -1
        self._accept_thread: threading.Thread | None = None
        self._state = CaptureState.STARTING
        self._crash_count = 0
        self._shutdown_count = 0
        self._worker_restart_count = 0
        self._health_snapshot: dict[str, Any] = {}
        self._publish_health_locked()

    @property
    def generation(self) -> str:
        return self._generation_hex

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def ledger(self) -> SpoolLedger:
        return self._ledger

    @property
    def health_snapshot(self) -> dict[str, Any]:
        """Latest cached immutable capture-health snapshot; reads perform no I/O or locking."""
        return self._health_snapshot

    def _publish_health_locked(self) -> None:
        snapshot = _capture_health({
            "mode": CaptureMode.RECEIVER_CHILD,
            "selected_mode": CaptureMode.RECEIVER_CHILD,
            "qualification_evidence_version": "zeta501-2d-r2",
            "state": self._state,
            "receiver_generation": self._generation_hex[:8],
            "active_streams": len(self._connections),
            "raw_credits": self._admission.credits,
            "raw_credits_high_water": self._admission.credits_high_water,
            "receiver_down_unrecorded_attempts": self._unrecorded_attempts,
            "crash_count": self._crash_count,
            "shutdown_count": self._shutdown_count,
            "worker_restart_count": self._worker_restart_count,
            "outcomes_not_durable_while_receiver_down": True,
        })
        assert snapshot is not None
        self._health_snapshot = snapshot

    def start(self) -> int:
        """Disable core dumps, purge leftover spools, verify directory/socket safety, and listen."""
        try:
            disable_core_dumps()
            removed = self._ledger.open_and_cleanup()
            # A dead receiver loses its queued captures with no terminal. Each left a raw
            # file; one transform past its raw file may also have been lost (upper bound).
            lost = removed.get("raw", 0) + any(kind != "raw" for kind in removed)
            with self._lock:
                self._unrecorded_attempts = lost
                self._publish_health_locked()
            self._writer.attach_capture_ledger(self._ledger)
            self._writer.capacity.sample("startup")
            self._worker.start()
            self._writer.record_sandbox_ready()
            self._bind_socket()
        except BaseException:
            with self._lock:
                self._state = CaptureState.FAILED
                self._publish_health_locked()
            self._writer.attach_capture_ledger(None)
            self._worker.close()
            self._ledger.close()
            raise
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="zeta-capture-v2-accept",
            daemon=True,
        )
        self._transform_thread = threading.Thread(
            target=self._drain_ingress,
            name="zeta-capture-v2-transform",
            daemon=True,
        )
        self._transform_thread.start()
        self._accept_thread.start()
        self._ready.wait(timeout=5.0)
        return sum(removed.values())

    def _bind_socket(self) -> None:
        sock_path = self._socket_path
        try:
            info = os.lstat(sock_path)
        except FileNotFoundError:
            info = None
        if info is not None:
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise UnsafeSpoolError(f"unsafe existing capture socket path {sock_path}")
            os.unlink(sock_path)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with capture_address(sock_path) as address:
                listener.bind(address)
            os.chmod(sock_path, 0o600)
            after = os.lstat(sock_path)
            if (
                not stat.S_ISSOCK(after.st_mode)
                or after.st_uid != os.getuid()
                or stat.S_IMODE(after.st_mode) != 0o600
            ):
                raise UnsafeSpoolError(f"capture socket {sock_path} mode/owner verification failed")
            listener.listen(_MAX_HANDSHAKES)
            listener.setblocking(False)
        except BaseException:
            listener.close()
            try:
                os.unlink(sock_path)
            except OSError:
                pass
            raise
        self._listener = listener

    def _accept_loop(self) -> None:
        assert self._listener is not None
        selector = selectors.DefaultSelector()
        selector.register(self._listener, selectors.EVENT_READ, data="accept")
        selector.register(self._wake_r, selectors.EVENT_READ, data="wake")
        with self._lock:
            if not self._stopping.is_set():
                self._state = CaptureState.READY
                self._publish_health_locked()
        self._ready.set()
        next_sweep = time.monotonic() + self._owner_sweep_interval
        try:
            while not self._stopping.is_set():
                now = time.monotonic()
                if now >= next_sweep:
                    self._sweep_active_owners()
                    self._admission.touch_idle_if_held()
                    next_sweep = now + self._owner_sweep_interval
                for key, _ in selector.select(min(0.25, max(0, next_sweep - now))):
                    if key.data == "wake":
                        return
                    try:
                        conn, _ = self._listener.accept()
                    except OSError:
                        continue
                    self._admit_connection(conn)
        finally:
            selector.close()

    def _sweep_active_owners(self) -> None:
        admitted = self._writer.capacity.admitted_in_flight
        with self._lock:
            items = list(self._attempts.items())
        for (session, inc, attempt_id), record in items:
            if record.done.is_set() or owner_liveness(record.owner, self._home) == "live":
                continue
            if admitted is not None and ((session, inc), attempt_id) == (admitted.owner_tag, admitted.attempt_id):
                self._writer.request_owner_purge()
                continue
            record.cancelling.set()
            with self._ingress:
                job = record.job
                dropped = job is not None and not job.popped and job in self._pending
                if dropped:
                    # Deleted-session content does not wait for the queue.
                    self._pending.remove(job)
            if dropped:
                self._finish_job(job, None)
            elif record.connection is not None:
                try:
                    record.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _admit_connection(self, conn: socket.socket) -> None:
        with self._lock:
            if self._stopping.is_set():
                conn.close()
                return
            if self._admission.accept_connection(len(self._connections)):
                conn.settimeout(1.0)
                handler = threading.Thread(
                    target=self._handle_connection,
                    args=(conn,),
                    name="zeta-capture-v2-connection",
                    daemon=True,
                )
                self._connections[handler] = conn
                self._publish_health_locked()
                handler.start()
                return
        # Refusal must not block the accept loop on an overloaded peer.
        conn.setblocking(False)
        try:
            self._send_error(conn, "queue_full", frame_type=FrameType.REFUSE)
        finally:
            conn.close()

    def _handle_connection(self, conn: socket.socket) -> None:
        try:
            self._serve_one(conn)
        except ControlRefused as exc:
            self._send_error(conn, str(exc), frame_type=FrameType.REFUSE)
        except (EOFError, OSError, ProtocolFrameError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with self._lock:
                handler = threading.current_thread()
                if handler in self._retire_handlers:
                    self._retire_handlers.discard(handler)
                else:
                    self._last_capture_close = time.monotonic()
                self._connections.pop(handler, None)
                self._publish_health_locked()
                if not self._connections:
                    self._ingress.notify_all()

    def wait_idle(self, *, timeout: float = 5.0) -> bool:
        """Wait until every connection handler and every admitted capture has finished and purged spools."""
        with self._ingress:
            return self._ingress.wait_for(lambda: not self._connections and not self._admission.admitted, timeout=timeout)

    def _send_error(self, conn: socket.socket, reason: str, *, frame_type: FrameType = FrameType.ERROR) -> None:
        try:
            send_json_frame(conn, frame_type, {"reason": reason, "receiver_generation": self._generation_hex})
        except OSError:
            pass

    def _serve_facts(self, conn: socket.socket, packet: bytes) -> None:
        if not self._output_admission.acquire(blocking=False):
            raise ControlRefused("queue_full")
        try:
            try:
                batch = decode_fact_batch(packet)
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
                raise ControlRefused("content_invalid") from exc
            if self._fault_hook is not None:
                self._fault_hook("before_fact_commit", {"operation_id": batch.operation_id})
            if (reason := self._writer.commit_facts(batch)) is not None:
                raise ControlRefused(reason)
            if self._fault_hook is not None:
                self._fault_hook("after_fact_commit_before_ack", {"operation_id": batch.operation_id})
        finally:
            self._output_admission.release()
        send_json_frame(conn, FrameType.COMPLETE, {})

    def _serve_output(self, conn: socket.socket, packet: bytes) -> None:
        if not self._output_admission.acquire(blocking=False):
            raise ControlRefused("queue_full")
        try:
            header, sep, body = packet.partition(b"\n")
            if not sep or len(header) > 4096 or not 0 < len(body) <= 2 * MAX_CHUNK_BYTES + 256:
                raise ControlRefused("content_invalid")
            raw = _output_header(header, "ordinal")
            owner, attempt, terminal, pid, birth, ordinal, series = raw
            state = owner_liveness(owner, self._home)
            if state != "live":
                raise ControlRefused(state)
            if not self._writer.capacity.admits_raw():
                raise ControlRefused("capacity_refused")
            try:
                if is_effect_group(attempt):
                    validate_effect_batch(json.loads(body, object_pairs_hook=_unique_fields))
                canonical = canonicalize(body, media_type="application/json")
                if is_effect_group(attempt):
                    validate_redacted_effect_batch(json.loads(canonical.data))
                self._writer.commit_output(content.OutputBatch(
                    owner, attempt, ordinal, terminal, pid, birth, canonical, content._stream_compress_bytes(canonical.data),
                    series,
                ))
            except content.ContentRefused as exc:
                raise ControlRefused(str(exc)) from None
            except (ProtocolFrameError, ValueError, RecursionError):
                raise ControlRefused("content_invalid") from None
            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": f"{attempt}-o{ordinal}"})
        finally:
            self._output_admission.release()
        # An acknowledged batch can be replayed immediately on another connection.
        send_json_frame(conn, FrameType.COMPLETE, {})

    def _serve_output_receipt(self, conn: socket.socket, packet: bytes) -> None:
        if not self._output_receipts.acquire(blocking=False):
            raise ControlRefused("queue_full")
        try:
            owner, attempt, terminal, pid, birth, reason, series = _output_header(packet, "reason")
            if terminal is None:
                raise ControlRefused("content_invalid")
            try:
                self._writer.commit_output(content.OutputReceipt(owner, attempt, terminal, pid, birth, reason, series))
            except content.ContentRefused as exc:
                raise ControlRefused(str(exc)) from None
            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": f"{attempt}-receipt"})
            send_json_frame(conn, FrameType.COMPLETE, {})
        finally:
            self._output_receipts.release()

    def _serve_output_link(self, conn: socket.socket, packet: bytes) -> None:
        if len(packet) > 4096:
            raise ControlRefused("content_invalid")
        if not self._output_admission.acquire(blocking=False):
            raise ControlRefused("queue_full")
        try:
            try:
                raw = fields(decode_json_payload(packet), "owner_scope", "source_session_id", "source_incarnation_id",
                             "attempt_id", "entry_seq", "entry_id", "redacted_hash", "child_run_id")
                owner = owner_from_wire(raw)
                attempt = raw["attempt_id"]
                if not isinstance(owner, SessionOwner) or not isinstance(attempt, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", attempt):
                    raise ValueError("invalid output link")
                ref = content.TranscriptRef(
                    owner, owner.source_session_id, integer(raw["entry_seq"], 2**63 - 1), raw["entry_id"],
                    raw["redacted_hash"], raw["child_run_id"],
                )
            except (ValueError, TypeError, KeyError):
                raise ControlRefused("content_invalid") from None
            try:
                self._writer.commit_output(content.OutputLink(attempt, ref))
            except content.ContentRefused as exc:
                raise ControlRefused(str(exc)) from None
            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": f"{attempt}-link"})
        finally:
            self._output_admission.release()
        # Release before the ack: the ordered writer sends its next frame at once.
        send_json_frame(conn, FrameType.COMPLETE, {})

    def _parse_hello(self, conn: socket.socket, packet: bytes) -> tuple[CaptureOwner, str, CaptureFacts] | None:
        hello = decode_json_payload(packet)
        try:
            if hello.keys() != {"owner_scope", "source_session_id", "source_incarnation_id", "attempt_id", "facts"}:
                raise ValueError("invalid capture hello")
            attempt_id = hello["attempt_id"]
            if not isinstance(attempt_id, str):
                raise TypeError("invalid capture identity")
            owner = owner_from_wire(hello)
            if not attempt_id or len(attempt_id) > 128 or not attempt_id.isascii():
                raise ValueError("invalid attempt_id")
            facts = CaptureFacts.from_safe_dict(hello["facts"])
        except (KeyError, TypeError, ValueError):
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return None
        state = owner_liveness(owner, self._home)
        if state != "live":
            self._send_error(conn, state, frame_type=FrameType.REFUSE)
            return None
        if not is_supported_media_type(normalize_media_type(facts.media_type)):
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return None
        return owner, attempt_id, facts

    def _serve_one(self, conn: socket.socket) -> None:
        if self._stopping.is_set():
            raise ControlRefused("stopping")
        kind, packet = recover(conn, self.generation, self._writer.capture_control, self._fault_hook)
        if kind is FrameType.FACT_BATCH:
            self._serve_facts(conn, packet)
            return
        if kind is FrameType.OUTPUT_BATCH:
            self._serve_output(conn, packet)
            return
        if kind is FrameType.OUTPUT_RECEIPT:
            self._serve_output_receipt(conn, packet)
            return
        if kind is FrameType.OUTPUT_LINK:
            self._serve_output_link(conn, packet)
            return
        if kind is FrameType.RETIRE:
            self._serve_retire(conn, packet)
            return
        parsed = self._parse_hello(conn, packet)
        if parsed is None:
            return
        owner, attempt_id, facts = parsed
        facts_json = facts.to_safe_json()
        owner_id, owner_incarnation = owner_storage_key(owner)
        key = (owner_id, owner_incarnation, attempt_id)
        with self._lock:
            existing = self._attempts.get(key)
            if existing is None:
                record = self._attempts[key] = _AttemptRecord(facts_json, owner, conn)
        if existing is not None:
            self._reply_to_duplicate(conn, existing, facts_json)
            return
        try:
            if self._fault_hook is not None:
                self._fault_hook("after_hello", {"attempt_id": attempt_id})
            self._admit_capture(conn, record, attempt_id, facts)
        finally:
            with self._lock:
                record.connection = None
                record.decided.set()
                if not record.owned:
                    record.done.set()
                    self._attempts.pop(key, None)

    def _serve_retire(self, conn: socket.socket, packet: bytes) -> None:
        """Exit for a newer producer, or for a local upgrade, only when owned (idle-exit)
        and idle; decided under the lock."""
        body = decode_json_payload(packet)
        upgrade = isinstance(body, dict) and body.get("reason") == "upgrade"
        body = fields(body, "capture_protocol", *(("reason",) if upgrade else ()))
        protocol = integer(body["capture_protocol"], 1 << 31)
        with self._lock:
            # This connection is not capture work; a capture connection whose first frame
            # is not read yet still counts as busy.
            self._retire_handlers.add(threading.current_thread())
            if self._retire is None:
                raise ControlRefused("not_owned")
            if protocol <= CAPTURE_PROTOCOL and not upgrade:
                raise ControlRefused("not_stale")
            if (
                len(self._connections) > len(self._retire_handlers)
                or self._admission.admitted
                or time.monotonic() - self._last_capture_close < RETIRE_QUIET_SECONDS
            ):
                raise ControlRefused("busy")
            self._stop_admission_locked()
        try:  # admission is stopped: exit even when the producer closed before this reply
            send_json_frame(conn, FrameType.COMPLETE, {})
        finally:
            self._retire()

    def _stop_admission_locked(self) -> None:
        self._stopping.set()
        self._admission.stopping = True
        self._state = CaptureState.STOPPING
        self._publish_health_locked()

    def _admit_capture(self, conn: socket.socket, record: _AttemptRecord, attempt_id: str, facts: CaptureFacts) -> None:
        # One attempt has one outcome: committed content replays, a durable terminal refuses.
        status, _, _ = self._writer.lookup_committed_attempt(record.owner, attempt_id, record.facts_json)
        if status == "available":
            record.status = status
            send_json_frame(conn, FrameType.UPLOADED, {"total_wire_bytes": facts.wire_bytes})
            return
        if status != "absent":
            record.status = status
            self._send_error(conn, status, frame_type=FrameType.REFUSE)
            return
        grant = self._admission.admit(facts.wire_bytes, record)
        if isinstance(grant, str):
            # Refused before any body byte: the client reads this reply and records it.
            record.status = grant
            self._send_error(conn, grant, frame_type=FrameType.REFUSE)
            return
        with self._lock:
            self._publish_health_locked()
        raw: RawSpool | None = None
        reason: str
        try:
            send_json_frame(conn, FrameType.ADMIT, {"receiver_generation": self.generation,
                                                    "chunk_size": MAX_CHUNK_BYTES})
            raw = RawSpool(self._ledger, owner_storage_key(record.owner), attempt_id)
            reason = self._upload(conn, raw, facts)
            if reason == "uploaded":
                reason = self._cut(record, attempt_id, facts, raw, grant)
                if reason == "uploaded":
                    try:
                        send_json_frame(conn, FrameType.UPLOADED, {"total_wire_bytes": raw.total})
                    except OSError:
                        pass  # the receiver owns the capture; a lost reply changes nothing
                    return
        except (OSError, CapacityRefused):
            reason = "stopping" if self._stopping.is_set() else "connection_lost"
        # Admitted but not owned: the receiver writes this attempt's terminal.
        record.status = reason
        try:
            if raw is not None:
                raw.purge()
            self._ledger.purge_attempt(owner_storage_key(record.owner), attempt_id)
            self._writer.commit_capture_terminals([(record.owner, attempt_id, reason)])
        finally:
            self._admission.release(grant)
            with self._lock:
                self._publish_health_locked()
        self._send_error(conn, reason, frame_type=FrameType.REFUSE)

    def _upload(self, conn: socket.socket, raw: RawSpool, facts: CaptureFacts) -> str:
        """Seal the client body into ``raw``; return ``uploaded`` or the closed failure reason."""
        conn.settimeout(UPLOAD_PROGRESS_SECONDS)
        try:
            kind, _ = recv_frame(conn)
            if kind is FrameType.CANCEL:
                return "cancelled"
            if kind is not FrameType.UPLOAD_BEGIN:
                return "content_invalid"
            seq = 0
            while True:
                kind, body = recv_frame(conn)
                if kind is FrameType.CANCEL:
                    return "cancelled"
                if kind is FrameType.UPLOAD_END:
                    total = decode_json_payload(body).get("total_wire_bytes")
                    if total != raw.total or total != facts.wire_bytes:
                        return "content_invalid"
                    raw.finish()
                    return "uploaded"
                if kind is not FrameType.UPLOAD_CHUNK:
                    return "content_invalid"
                actual_seq, offset, data = unpack_chunk_payload(body)
                # Refuse at once past the declared size, so disk never passes the reservation.
                if actual_seq != seq or offset != raw.total or not data or offset + len(data) > facts.wire_bytes:
                    return "content_invalid"
                raw.append(data)
                seq += 1
        except (ProtocolFrameError, ValueError, TypeError):
            return "content_invalid"
        except (OSError, EOFError):
            return "stopping" if self._stopping.is_set() else "connection_lost"

    def _cut(self, record: _AttemptRecord, attempt_id: str, facts: CaptureFacts, raw: RawSpool, grant: _Grant) -> str:
        """Move ownership to the receiver, or return why it cannot; the job is queued before any reply."""
        state = owner_liveness(record.owner, self._home)
        with self._ingress:
            if self._stopping.is_set():
                return "stopping"
            if self._worker_state == "failed":
                return "connection_lost"
            if state != "live":
                return state
            self._admission.own_locked(grant)
            job = _QueuedCapture(record, attempt_id, facts, raw, grant)
            record.job = job
            record.owned = True
            self._pending.append(job)
            self._publish_health_locked()
            self._ingress.notify_all()
        return "uploaded"

    def _drain_ingress(self) -> None:
        try:
            while not self._stopping.is_set():
                self._restore_worker()
                failed: list[_QueuedCapture] = []
                with self._ingress:
                    if self._stopping.is_set():
                        return
                    if self._worker_state == "restarting" and \
                            time.monotonic() - self._worker_down_since >= self._worker_failed_after:
                        self._worker_state = "failed"
                        self._admission.worker_failed = True
                        failed = list(self._pending)
                        self._pending.clear()
                        self._ingress.notify_all()
                    elif self._worker_state != "ready" or not self._pending:
                        self._ingress.wait(timeout=0.05 if self._worker_state != "ready" else 0.25)
                        continue
                    else:
                        job = self._pending.popleft()
                        job.popped = True
                if failed:
                    self._fail_queued(failed)
                    continue
                status = "connection_lost"
                try:
                    status = self._run_transform(job)
                except Exception:  # isolate per-attempt failures from the FIFO owner
                    logging.getLogger(__name__).exception("capture transform failed unexpectedly")
                finally:
                    self._finish_job(job, status)
        finally:
            self._worker.close()

    def _fail_queued(self, jobs: list[_QueuedCapture]) -> None:
        """A worker that cannot start: every queued job gets one durable terminal, then its resources return."""
        self._writer.commit_capture_terminals([(job.record.owner, job.attempt_id, "connection_lost") for job in jobs])
        for job in jobs:
            self._finish_job(job, None)

    def _finish_job(self, job: _QueuedCapture, status: str | None) -> None:
        """Release a receiver-owned job. ``status`` is written unless already durable (None)."""
        record = job.record
        try:
            job.raw.purge()
            self._ledger.purge_attempt(owner_storage_key(record.owner), job.attempt_id)
            if status is not None and status != "available":
                self._writer.commit_capture_terminals([(record.owner, job.attempt_id, status)])
        finally:
            self._admission.release(job.grant)
            with self._lock:
                record.status = status or "connection_lost"
                record.done.set()
                key = (*owner_storage_key(record.owner), job.attempt_id)
                if self._attempts.get(key) is record:
                    self._attempts.pop(key)
                self._publish_health_locked()

    def _record_worker_death(self, *, restart_delay: float | None = None) -> None:
        """Close a dead/broken worker and count its crash once on the transform owner."""
        if self._worker_death_counted:
            return
        self._worker_death_counted = True
        self._worker.close()
        if restart_delay is not None:
            self._restart_at = time.monotonic() + restart_delay
        with self._lock:
            self._crash_count += 1
            if self._worker_state == "ready":
                self._worker_state = "restarting"
                self._worker_down_since = time.monotonic()
            if not self._stopping.is_set():
                self._state = CaptureState.DEGRADED
            self._publish_health_locked()

    def _restore_worker(self) -> None:
        if self._worker.alive() or self._stopping.is_set() or time.monotonic() < self._restart_at:
            return
        self._record_worker_death()
        replacement = CaptureWorker(secrets.token_bytes(16))
        try:
            replacement.start()
        except (BadIPC, OSError, EOFError):
            self._restart_at = time.monotonic() + 1
            with self._lock:
                if not self._stopping.is_set():
                    self._state = CaptureState.DEGRADED
                self._publish_health_locked()
        else:
            self._worker = replacement
            self._worker_death_counted = False
            with self._ingress:
                self._generation_hex = replacement.generation.hex()
                self._worker_restart_count += 1
                self._worker_state = "ready"
                self._admission.worker_failed = False
                if not self._stopping.is_set():
                    self._state = CaptureState.READY
                self._publish_health_locked()
                self._ingress.notify_all()
            if self._fault_hook is not None:
                self._fault_hook("worker_replaced", {"generation": self.generation})

    def _reply_to_duplicate(self, conn: socket.socket, record: _AttemptRecord, facts_json: str) -> None:
        """A duplicate HELLO gets a reply only: the first admission owns the attempt's terminal."""
        if record.facts_json != facts_json:
            self._send_error(conn, "redacted_conflict", frame_type=FrameType.REFUSE)
            return
        if not record.decided.wait(timeout=ADMISSION_WAIT_SECONDS) and not record.owned:
            self._send_error(conn, "queue_full", frame_type=FrameType.REFUSE)
        elif record.owned or record.status == "available":
            facts = CaptureFacts.from_safe_dict(json.loads(facts_json))
            send_json_frame(conn, FrameType.UPLOADED, {"total_wire_bytes": facts.wire_bytes})
        else:
            self._send_error(conn, record.status, frame_type=FrameType.REFUSE)

    def _run_transform(self, job: _QueuedCapture) -> str:
        """Transform one receiver-owned job from its raw spool; return its terminal status."""
        record = job.record
        owner = record.owner
        attempt_id, facts = job.attempt_id, job.facts
        owner_tag = owner_storage_key(owner)

        def check_active() -> None:
            # A receiver-owned job has no client socket: only stopping, the owner
            # sweep, and owner liveness can cancel it.
            if self._stopping.is_set():
                raise CaptureCancelledError("stopping")
            if record.cancelling.is_set():
                raise CaptureCancelledError("cancelled")
            state = owner_liveness(owner, self._home)
            if state != "live":
                raise CaptureCancelledError(state)

        parent, child = socket.socketpair()
        pump = _ReplayPump(parent, job.raw)
        try:
            check_active()
            pump.start()
            try:
                result = self._worker.transform(
                    child, self._ledger, owner_tag, attempt_id, facts,
                    check_active, self._fault_hook, self._force_tx_spill,
                )
            except (OSError, BadIPC, EOFError):
                # A broken child cannot keep a named file alive past cleanup.
                self._record_worker_death(restart_delay=0.1)
                return "connection_lost"
            if pump.failure is not None:
                return pump.failure
            if isinstance(result, str):
                return result
            finalized, validated_wire_bytes = result
            check_active()
            if self._fault_hook is not None:
                self._fault_hook("after_finalize_before_commit", {
                    "attempt_id": attempt_id, "redacted_hash": finalized.redacted_hash,
                    "canonical_bytes": finalized.canonical_bytes, "compressed_file": finalized.compressed_file,
                    "redacted_file": finalized.redacted_file,
                })
            # Release the redundant uncompressed spool before sole-writer SQLite copy; only compressed_file is pinned.
            self._ledger.purge_file(finalized.redacted_file)
            check_active()
            obs = content.FinalizedObservation(
                owner=owner, attempt_id=attempt_id, group_id=facts.group_id, kind=facts.kind,
                ordinal=facts.attempt_ordinal, redacted_hash=finalized.redacted_hash,
                canonical_bytes=finalized.canonical_bytes, compressed_bytes=finalized.compressed_bytes,
                compressed_fd=finalized.compressed_file.fd, safe_facts_json=record.facts_json,
                representation_version=REPRESENTATION_VERSION,
                validated_wire_bytes=validated_wire_bytes,
            )
            # The commit writes the content and its ``available`` terminal in one transaction.
            self._writer.submit_finalized_sync(
                obs, spool=finalized.compressed_file, fault_hook=self._fault_hook, check_active=check_active,
            )
            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": attempt_id})
            return "available"
        except CaptureCancelledError as exc:
            return exc.reason
        except TransformIntegrityError:
            return "transform_integrity_failed"
        except CapacityRefused:
            return "capacity_refused"
        except content.RedactedConflictError:
            return "redacted_conflict"
        except content.ContentRefused as exc:
            return str(exc) or "content_invalid"
        except (OSError, TimeoutError):
            return "connection_lost"
        finally:
            pump.stop()
            child.close()

    def close(self) -> bool:
        """Close capture and report whether every write owner actually stopped."""
        with self._ingress:
            first_close = not self._closed
            self._closed = True
            if first_close:
                self._shutdown_count += 1
            self._stop_admission_locked()
            # Every admitted capture, uploading or owned, gets a durable terminal
            # before any socket closes. A refusal the client never reads is still recorded.
            admitted = [(record.owner, key[2]) for key, record in self._attempts.items()
                        if not record.done.is_set() and record.grant is not None
                        and (record.owned or record.connection is not None)]
        if first_close:
            self._writer.commit_capture_terminals([(owner, attempt, "stopping") for owner, attempt in admitted])
        if self._wake_w >= 0:
            try:
                os.write(self._wake_w, b"x")
            except OSError:
                pass
        with self._ingress:
            self._ingress.notify_all()
            handlers = list(self._connections)
            for conn in self._connections.values():
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=5.0)
        if self._transform_thread is not None:
            self._transform_thread.join()
        with self._ingress:
            leftover = list(self._pending)
            self._pending.clear()
        for job in leftover:
            # ``stopping`` is already durable for each; release its spool, key, and reservation.
            self._finish_job(job, None)
        for handler in handlers:
            handler.join(timeout=5.0)
        if self._listener is not None:
            self._listener.close()
            self._listener = None
            try:
                os.unlink(self._socket_path)
            except FileNotFoundError:
                pass
        for fd in (self._wake_r, self._wake_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._wake_r = self._wake_w = -1
        self._writer.attach_capture_ledger(None)
        self._ledger.close()
        return not (self._accept_thread is not None and self._accept_thread.is_alive()) and not any(
            handler.is_alive() for handler in handlers
        )
