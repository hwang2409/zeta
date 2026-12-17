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
import select
import selectors
import socket
import stat
import threading
import time
from collections import deque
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
    _unique_fields,
    decode_json_payload,
    send_json_frame,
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
from .control_stream import recover
from .store import Writer

_MAX_HANDSHAKES = 32
_RAW_CREDIT_WINDOW = 32  # credits are MAX_CHUNK_BYTES (64 KiB) each
_CLIENT_RAW_WINDOW = 16
# The normal-path fixture expanded 8,388,594 wire bytes to 14,668,729 canonical
# bytes (1.75x). This charge is a soft admission estimate, not a physical limit.
STAGING_FACTOR = 2


@dataclass(slots=True)
class _AttemptRecord:
    facts_json: str
    owner: CaptureOwner
    connection: socket.socket
    cancelling: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    status: str = "in_flight"
    redacted_hash: str | None = None
    canonical_bytes: int | None = None


@dataclass(slots=True, eq=False)
class _QueuedCapture:
    record: _AttemptRecord
    attempt_id: str
    facts: CaptureFacts
    generation: str
    started: bool = False
    finished: threading.Event = field(default_factory=threading.Event)


def _output_header(packet: bytes, extra: str) -> tuple:
    try:
        raw = fields(decode_json_payload(packet), "owner_scope", "source_session_id", "source_incarnation_id",
                     "attempt_id", "terminal", "pid", "birth", extra)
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
        return owner, attempt, terminal, pid, birth, detail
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
    ) -> None:
        self._directory = directory
        self._home = home or directory.parent
        self._writer = writer
        self._socket_path = socket_path or (directory / CAPTURE_SOCKET_NAME)
        self._ledger = SpoolLedger(directory)
        self._fault_hook = fault_hook
        self._force_tx_spill = force_tx_spill
        self._owner_sweep_interval = owner_sweep_interval

        self._generation_bytes = secrets.token_bytes(16)
        self._generation_hex = self._generation_bytes.hex()
        self._lock = threading.Lock()
        self._idle_cond = threading.Condition(self._lock)
        self._attempts: dict[tuple[str, str, str, str], _AttemptRecord] = {}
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
        self._raw_credits = 0
        self._raw_credits_high_water = 0
        self._reserved_bytes = 0
        self._reserved_bytes_high_water = 0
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
            "qualification_evidence_version": "zeta501-2d-r1",
            "state": self._state,
            "receiver_generation": self._generation_hex[:8],
            "active_streams": len(self._connections),
            "raw_credits": self._raw_credits,
            "raw_credits_high_water": self._raw_credits_high_water,
            "crash_count": self._crash_count,
            "shutdown_count": self._shutdown_count,
            "worker_restart_count": self._worker_restart_count,
            "outcomes_not_durable_while_receiver_down": True,
        })
        assert snapshot is not None
        self._health_snapshot = snapshot

    def start(self) -> int:
        """Disable core dumps, purge leftover spools, verify directory/socket safety, and listen."""
        disable_core_dumps()
        removed = self._ledger.open_and_cleanup()
        self._writer.attach_capture_ledger(self._ledger)
        try:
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
        return removed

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
        for (session, inc, attempt_id, _gen), record in items:
            if not record.done.is_set() and owner_liveness(record.owner, self._home) != "live":
                if admitted is not None and ((session, inc), attempt_id) == (admitted.owner_tag, admitted.attempt_id):
                    self._writer.request_owner_purge()
                    continue
                record.cancelling.set()
                try:
                    record.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _admit_connection(self, conn: socket.socket) -> None:
        with self._lock:
            if self._stopping.is_set():
                conn.close()
                return
            if len(self._connections) - self._raw_credits // _CLIENT_RAW_WINDOW < _MAX_HANDSHAKES:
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
            self._send_error(conn, "capacity_refused", frame_type=FrameType.REFUSE)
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
                self._connections.pop(threading.current_thread(), None)
                self._publish_health_locked()
                if not self._connections:
                    self._idle_cond.notify_all()

    def wait_idle(self, *, timeout: float = 5.0) -> bool:
        """Wait until all active connection handlers have finished and purged spools."""
        with self._idle_cond:
            return self._idle_cond.wait_for(lambda: not self._connections, timeout=timeout)

    def _send_error(self, conn: socket.socket, reason: str, *, frame_type: FrameType = FrameType.ERROR) -> None:
        try:
            send_json_frame(conn, frame_type, {"reason": reason, "receiver_generation": self._generation_hex})
        except OSError:
            pass

    def _send_complete(self, conn: socket.socket, redacted_hash: str, canonical_bytes: int) -> None:
        send_json_frame(
            conn,
            FrameType.COMPLETE,
            {
                "redacted_hash": redacted_hash,
                "canonical_bytes": canonical_bytes,
                "receiver_generation": self._generation_hex,
                "representation_version": REPRESENTATION_VERSION,
            },
        )

    def _serve_facts(self, conn: socket.socket, packet: bytes) -> None:
        if not self._output_admission.acquire(blocking=False):
            raise ControlRefused("capacity_refused")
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
            raise ControlRefused("capacity_refused")
        try:
            header, sep, body = packet.partition(b"\n")
            if not sep or len(header) > 4096 or not 0 < len(body) <= 2 * MAX_CHUNK_BYTES + 256:
                raise ControlRefused("content_invalid")
            raw = _output_header(header, "ordinal")
            owner, attempt, terminal, pid, birth, ordinal = raw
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
            owner, attempt, terminal, pid, birth, reason = _output_header(packet, "reason")
            if terminal is None:
                raise ControlRefused("content_invalid")
            try:
                self._writer.commit_output(content.OutputReceipt(owner, attempt, terminal, pid, birth, reason))
            except content.ContentRefused as exc:
                raise ControlRefused(str(exc)) from None
            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": f"{attempt}-receipt"})
            send_json_frame(conn, FrameType.COMPLETE, {})
        finally:
            self._output_receipts.release()

    def _serve_output_link(self, conn: socket.socket, packet: bytes) -> None:
        if len(packet) > 4096 or not self._output_admission.acquire(blocking=False):
            raise ControlRefused("capacity_refused")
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

    def _parse_hello(self, conn: socket.socket, packet: bytes, generation: str) -> tuple[CaptureOwner, str, CaptureFacts, str] | None:
        hello = decode_json_payload(packet)
        if generation != self.generation:
            self._send_error(conn, "connection_lost", frame_type=FrameType.REFUSE)
            return None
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
        return owner, attempt_id, facts, generation

    def _serve_one(self, conn: socket.socket) -> None:
        if self._stopping.is_set():
            raise ControlRefused("stopping")
        generation = self.generation
        kind, packet = recover(conn, generation, self._writer.capture_control, self._fault_hook)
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
        admitted = self._parse_hello(conn, packet, generation)
        if admitted is None:
            return
        owner, attempt_id, facts, generation = admitted
        facts_json = facts.to_safe_json()
        owner_id, owner_incarnation = owner_storage_key(owner)
        key = (owner_id, owner_incarnation, attempt_id, generation)
        with self._lock:
            existing = self._attempts.get(key)
            if existing is None:
                record = self._attempts[key] = _AttemptRecord(facts_json, owner, conn)

        if existing is not None:
            self._reply_to_duplicate(conn, owner, existing, facts_json)
            return

        try:
            if self._fault_hook is not None:
                self._fault_hook("after_hello", {"attempt_id": attempt_id})
            self._queue_capture(_QueuedCapture(record, attempt_id, facts, generation))
            if record.status == "capacity_refused" and not record.done.is_set():
                # A committed exact replay needs no raw reservation.
                status, digest, size = self._writer.lookup_committed_attempt(owner, attempt_id, facts_json)
                if status == "available" and digest is not None and size is not None:
                    record.status = status
                    record.redacted_hash = digest
                    record.canonical_bytes = size
                    record.done.set()
                    self._send_complete(conn, digest, size)
                    return
                if status in ("redacted_conflict", "source_absent", "source_replaced", "stopping"):
                    record.status = status
                record.done.set()
                self._send_error(conn, record.status, frame_type=FrameType.REFUSE)
        finally:
            with self._lock:
                if not record.done.is_set():
                    if record.status == "in_flight":
                        record.status = "connection_lost"
                    record.done.set()
                self._attempts.pop(key, None)

    def _queue_capture(self, job: _QueuedCapture) -> None:
        record = job.record
        conn = record.connection
        charge = STAGING_FACTOR * job.facts.wire_bytes
        reserved = False
        try:
            with self._ingress:
                if self._stopping.is_set():
                    record.status = "stopping"
                elif job.generation != self.generation:
                    record.status = "connection_lost"
                elif record.cancelling.is_set():
                    record.status = "cancelled"
                else:
                    # Linearize against one complete published sample while holding
                    # the ingress lock. Later samples affect only new admissions.
                    snap = self._writer.capacity.snapshot()
                    if (
                        snap.capacity_state != CapacityState.AVAILABLE
                        or snap.used_bytes is None
                        or self._raw_credits + _CLIENT_RAW_WINDOW > _RAW_CREDIT_WINDOW
                        or charge > snap.max_bytes - snap.used_bytes - self._reserved_bytes
                    ):
                        record.status = "capacity_refused"
                        return
                    self._raw_credits += _CLIENT_RAW_WINDOW
                    self._reserved_bytes += charge
                    reserved = True
                    self._raw_credits_high_water = max(self._raw_credits_high_water, self._raw_credits)
                    self._reserved_bytes_high_water = max(self._reserved_bytes_high_water, self._reserved_bytes)
                    self._publish_health_locked()
                    # The small reply and insertion are ordered under this lock.
                    # Do not let a stalled peer hold it; no raw bytes arrive until START.
                    conn.setblocking(False)
                    send_json_frame(conn, FrameType.ADMIT, {"receiver_generation": job.generation})
                    conn.settimeout(2)
                    self._pending.append(job)
                    self._ingress.notify_all()
                    try:
                        while not job.started:
                            if self._stopping.is_set() or record.cancelling.is_set() or select.select([conn], [], [], 0)[0]:
                                record.status = "cancelled"
                                break
                            self._ingress.wait(timeout=0.05)
                    finally:
                        if not job.started:
                            self._pending.remove(job)
            if job.started:
                # The transform owner borrows the socket through terminal and spool cleanup.
                job.finished.wait()
            elif record.status != "cancelled":
                self._send_error(conn, record.status, frame_type=FrameType.REFUSE)
        finally:
            if reserved:
                with self._ingress:
                    self._raw_credits -= _CLIENT_RAW_WINDOW
                    self._reserved_bytes -= charge
                    self._publish_health_locked()

    def _drain_ingress(self) -> None:
        try:
            while not self._stopping.is_set():
                self._restore_worker()
                with self._ingress:
                    if self._stopping.is_set():
                        return
                    if not self._pending:
                        self._ingress.wait(timeout=0.25)
                        continue
                    job = self._pending.popleft()
                    job.started = True
                    self._ingress.notify_all()
                try:
                    self._run_transform(job)
                except Exception:  # noqa: BLE001 - isolate per-attempt failures from the FIFO owner.
                    logging.getLogger(__name__).error("capture transform failed unexpectedly")
                finally:
                    job.finished.set()
        finally:
            self._worker.close()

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
            with self._lock:
                self._generation_hex = replacement.generation.hex()
                self._worker_restart_count += 1
                if not self._stopping.is_set():
                    self._state = CaptureState.READY
                self._publish_health_locked()
            if self._fault_hook is not None:
                self._fault_hook("worker_replaced", {"generation": self.generation})

    def _reply_to_duplicate(
        self, conn: socket.socket, owner: CaptureOwner, record: _AttemptRecord, facts_json: str,
    ) -> None:
        if record.facts_json != facts_json:
            self._send_error(conn, "redacted_conflict", frame_type=FrameType.REFUSE)
            return
        if not record.done.wait(timeout=30.0):
            return  # no terminal result to replay on this socket
        state = owner_liveness(owner, self._home)
        if state != "live":
            self._send_error(conn, state)
        elif record.status == "available" and record.redacted_hash is not None and record.canonical_bytes is not None:
            self._send_complete(conn, record.redacted_hash, record.canonical_bytes)
        else:
            self._send_error(conn, record.status)

    def _run_transform(self, job: _QueuedCapture) -> None:
        record = job.record
        conn, owner = record.connection, record.owner
        attempt_id, facts = job.attempt_id, job.facts
        owner_tag = owner_storage_key(owner)
        terminal_status = "connection_lost"

        def check_base_active() -> None:
            if self._stopping.is_set() or record.cancelling.is_set():
                raise CaptureCancelledError("cancelled")
            state = owner_liveness(owner, self._home)
            if state != "live":
                raise CaptureCancelledError(state)

        def check_commit() -> None:
            # Past the sole-writer admission cut, a later capacity latch cannot revoke this task.
            check_base_active()
            if select.select([conn], [], [], 0)[0]:
                raise CaptureCancelledError("cancelled")

        try:
            check_base_active()
            if not self._worker.alive():
                self._record_worker_death()
                self._send_error(conn, "connection_lost", frame_type=FrameType.REFUSE)
                return
            if job.generation != self.generation:
                self._send_error(conn, "connection_lost", frame_type=FrameType.REFUSE)
                return
            if select.select([conn], [], [], 0)[0]:
                raise CaptureCancelledError("cancelled")
            send_json_frame(conn, FrameType.START, {"chunk_size": MAX_CHUNK_BYTES})
            try:
                result = self._worker.transform(
                    conn, self._ledger, owner_tag, attempt_id, facts,
                    check_base_active, self._fault_hook, self._force_tx_spill,
                )
            except (OSError, BadIPC, EOFError):
                # A broken child cannot keep a named file alive past cleanup.
                self._record_worker_death(restart_delay=0.1)
                return
            if isinstance(result, str):
                terminal_status = result
                if result not in ("connection_lost", "cancelled"):
                    self._send_error(conn, result)
                return
            finalized, validated_wire_bytes = result
            check_commit()
            if self._fault_hook is not None:
                self._fault_hook("after_finalize_before_commit", {
                    "attempt_id": attempt_id, "redacted_hash": finalized.redacted_hash,
                    "canonical_bytes": finalized.canonical_bytes, "compressed_file": finalized.compressed_file,
                    "redacted_file": finalized.redacted_file,
                })
            # Release the redundant uncompressed spool before sole-writer SQLite copy; only compressed_file is pinned.
            self._ledger.purge_file(finalized.redacted_file)
            check_commit()
            obs = content.FinalizedObservation(
                owner=owner, attempt_id=attempt_id, group_id=facts.group_id, kind=facts.kind,
                ordinal=facts.attempt_ordinal, redacted_hash=finalized.redacted_hash,
                canonical_bytes=finalized.canonical_bytes, compressed_bytes=finalized.compressed_bytes,
                compressed_fd=finalized.compressed_file.fd, safe_facts_json=record.facts_json,
                representation_version=REPRESENTATION_VERSION,
                validated_wire_bytes=validated_wire_bytes,
            )
            self._writer.submit_finalized_sync(
                obs, spool=finalized.compressed_file, fault_hook=self._fault_hook, check_active=check_commit,
            )
            self._ledger.purge_attempt(owner_tag, attempt_id)
            record.status = "available"
            record.redacted_hash = obs.redacted_hash
            record.canonical_bytes = obs.canonical_bytes
            record.done.set()
            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": attempt_id})
            self._send_complete(conn, obs.redacted_hash, obs.canonical_bytes)
        except CaptureCancelledError as exc:
            terminal_status = exc.reason
            if exc.reason != "cancelled":
                self._send_error(conn, exc.reason)
        except TransformIntegrityError:
            terminal_status = "transform_integrity_failed"
            self._send_error(conn, terminal_status)
        except CapacityRefused:
            terminal_status = "capacity_refused"
            self._send_error(conn, terminal_status)
        except content.RedactedConflictError:
            terminal_status = "redacted_conflict"
            self._send_error(conn, terminal_status)
        except content.ContentRefused as exc:
            terminal_status = str(exc) or "content_invalid"
            self._send_error(conn, terminal_status)
        except OSError:
            pass
        finally:
            self._ledger.purge_attempt(owner_tag, attempt_id)
            if not record.done.is_set():
                record.status = terminal_status
                record.done.set()

    def close(self) -> None:
        first_close = not self._stopping.is_set()
        self._stopping.set()
        with self._lock:
            self._state = CaptureState.STOPPING
            if first_close:
                self._shutdown_count += 1
            self._publish_health_locked()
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
