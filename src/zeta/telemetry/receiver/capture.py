"""Receiver-side capture-v2 socket acceptor, two-pass transform worker, and sole-writer handoff.

The capture transform never opens ``telemetry.sqlite3`` directly: finalized
canonical v2 output is submitted to ``store.Writer`` (the receiver's sole
SQLite writer thread) after encryption keys and staging ciphertext are destroyed.
"""

from __future__ import annotations

import os
import secrets
import select
import selectors
import socket
import stat
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ...session_incarnation import SessionOwner
from ..capture_client import (
    MAX_CHUNK_BYTES,
    CaptureFacts,
    FrameType,
    ProtocolFrameError,
    decode_json_payload,
    recv_frame,
    send_json_frame,
    unpack_chunk_payload,
)
from ..capture_control import ControlRefused
from ..capture_path import capture_address
from ..encrypted_stage import (
    CaptureCancelledError,
    FaultCallback,
    FinalizedContent,
    TransformIntegrityError,
)
from ..metadata import BodyChangedError
from ..spool import (
    CAPTURE_SOCKET_NAME,
    CapacityRefused,
    SpoolLedger,
    UnsafeSpoolError,
    disable_core_dumps,
)
from ..transform import (
    REPRESENTATION_VERSION,
    ContentInvalidError,
    TwoPassTransformSession,
    is_supported_media_type,
    normalize_media_type,
)
from . import content
from .control_stream import recover
from .paths import MAX_BYTES
from .store import Writer

_MAX_CAPTURE_CONNECTIONS = 32


@dataclass(slots=True)
class _AttemptRecord:
    facts_json: str
    owner: SessionOwner
    connection: socket.socket
    cancelling: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    status: str = "in_flight"
    redacted_hash: str | None = None
    canonical_bytes: int | None = None


class CaptureServer:
    """Local AF_UNIX capture-v2 server backed by ``SpoolLedger`` and sole-writer ``Writer``."""

    def __init__(
        self,
        directory: Path,
        writer: Writer,
        *,
        home: Path | None = None,
        socket_path: Path | None = None,
        max_bytes: int = MAX_BYTES,
        fault_hook: FaultCallback | None = None,
        force_tx_spill: bool = False,
        owner_sweep_interval: float = content.SWEEP_INTERVAL_SECONDS,
    ) -> None:
        self._directory = directory
        self._home = home or directory.parent
        self._writer = writer
        self._socket_path = socket_path or (directory / CAPTURE_SOCKET_NAME)
        self._ledger = SpoolLedger(directory, db_path=directory / "telemetry.sqlite3", max_bytes=max_bytes)
        self._fault_hook = fault_hook
        self._force_tx_spill = force_tx_spill
        self._owner_sweep_interval = owner_sweep_interval

        self._generation_bytes = secrets.token_bytes(16)
        self._generation_hex = self._generation_bytes.hex()
        self._lock = threading.Lock()
        self._idle_cond = threading.Condition(self._lock)
        self._attempts: dict[tuple[str, str, str, str], _AttemptRecord] = {}
        # A connection can submit at most one job and stays registered until
        # that job finishes. The connection limit also bounds the executor queue.
        self._connections: dict[threading.Thread, socket.socket] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zeta-capture-v2-transform")
        self._stopping = threading.Event()
        self._ready = threading.Event()
        self._listener: socket.socket | None = None
        self._wake_r: int = -1
        self._wake_w: int = -1
        self._accept_thread: threading.Thread | None = None

    @property
    def generation(self) -> str:
        return self._generation_hex

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def ledger(self) -> SpoolLedger:
        return self._ledger

    def start(self) -> int:
        """Disable core dumps, purge leftover spools, verify directory/socket safety, and listen."""
        disable_core_dumps()
        removed = self._ledger.open_and_cleanup()
        self._bind_socket()
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="zeta-capture-v2-accept",
            daemon=True,
        )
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
            listener.listen(_MAX_CAPTURE_CONNECTIONS)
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
        self._ready.set()
        next_sweep = time.monotonic() + self._owner_sweep_interval
        try:
            while not self._stopping.is_set():
                now = time.monotonic()
                if now >= next_sweep:
                    self._sweep_active_owners()
                    next_sweep = now + self._owner_sweep_interval
                for key, _ in selector.select(max(0, next_sweep - now)):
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
        with self._lock:
            entries = tuple(self._attempts.values())
        for record in entries:
            if not record.done.is_set() and record.owner.liveness(self._home) != "live":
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
            if len(self._connections) < _MAX_CAPTURE_CONNECTIONS:
                conn.settimeout(30.0)
                handler = threading.Thread(
                    target=self._handle_connection,
                    args=(conn,),
                    name="zeta-capture-v2-connection",
                    daemon=True,
                )
                self._connections[handler] = conn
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

    def _recv_hello(self, conn: socket.socket) -> tuple[SessionOwner, str, CaptureFacts] | None:
        if self._stopping.is_set():
            self._send_error(conn, "stopping", frame_type=FrameType.REFUSE)
            return None
        hello = decode_json_payload(recover(conn, self.generation, self._writer.capture_control, self._fault_hook))
        conn.settimeout(30)
        try:
            owner = SessionOwner(str(hello["source_session_id"]), str(hello["source_incarnation_id"]))
            attempt_id = str(hello["attempt_id"])
            if not attempt_id or len(attempt_id) > 128 or not attempt_id.isascii():
                raise ValueError("invalid attempt_id")
            facts = CaptureFacts.from_safe_dict(hello["facts"])
        except (KeyError, TypeError, ValueError):
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return None
        state = owner.liveness(self._home)
        if state != "live":
            self._send_error(conn, state, frame_type=FrameType.REFUSE)
            return None
        if not is_supported_media_type(normalize_media_type(facts.media_type)):
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return None
        return owner, attempt_id, facts

    def _recv_pass(
        self,
        conn: socket.socket,
        *,
        owner: SessionOwner,
        chunk_type: FrameType,
        end_type: FrameType,
        feed: Callable[[bytes], None],
        expected_wire_bytes: int,
        chunk_hook: str | None = None,
    ) -> int:
        expected_seq = 0
        expected_offset = 0
        while True:
            if self._stopping.is_set():
                raise CaptureCancelledError("cancelled")
            state = owner.liveness(self._home)
            if state != "live":
                raise CaptureCancelledError(state)
            ftype, payload = recv_frame(conn)
            if ftype == FrameType.CANCEL:
                raise CaptureCancelledError("cancelled")
            if ftype == chunk_type:
                seq, offset, data = unpack_chunk_payload(payload)
                if seq != expected_seq or offset != expected_offset or len(data) > MAX_CHUNK_BYTES:
                    raise BodyChangedError()
                state = owner.liveness(self._home)
                if state != "live":
                    raise CaptureCancelledError(state)
                feed(data)
                expected_seq += 1
                expected_offset += len(data)
                if chunk_hook is not None and self._fault_hook is not None:
                    self._fault_hook(chunk_hook, {"seq": seq, "offset": offset})
                continue
            if ftype == end_type:
                declared = int(decode_json_payload(payload).get("total_wire_bytes", -1))
                if declared != expected_offset or declared != expected_wire_bytes:
                    raise BodyChangedError()
                return declared
            raise BodyChangedError()

    def _serve_one(self, conn: socket.socket) -> None:
        admitted = self._recv_hello(conn)
        if admitted is None:
            return
        owner, attempt_id, facts = admitted
        facts_json = facts.to_safe_json()
        key = (owner.source_session_id, owner.source_incarnation_id, attempt_id, self._generation_hex)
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
            with self._lock:
                if self._stopping.is_set():
                    record.status = "cancelled"
                    return
                work = self._executor.submit(self._run_transform, conn, owner, attempt_id, facts, record)
            work.result()
        except CancelledError:
            record.status = "cancelled"
        finally:
            with self._lock:
                if not record.done.is_set():
                    if record.status == "in_flight":
                        record.status = "connection_lost"
                    record.done.set()
                # Retain only active attempts. The writer checks finalized
                # redacted content on a subsequent replay.
                self._attempts.pop(key, None)

    def _reply_to_duplicate(
        self, conn: socket.socket, owner: SessionOwner, record: _AttemptRecord, facts_json: str,
    ) -> None:
        if record.facts_json != facts_json:
            self._send_error(conn, "redacted_conflict", frame_type=FrameType.REFUSE)
            return
        if not record.done.wait(timeout=30.0):
            return  # no terminal result to replay on this socket
        state = owner.liveness(self._home)
        if state != "live":
            self._send_error(conn, state)
        elif record.status == "available" and record.redacted_hash is not None and record.canonical_bytes is not None:
            self._send_complete(conn, record.redacted_hash, record.canonical_bytes)
        else:
            self._send_error(conn, record.status)

    def _run_transform(
        self, conn: socket.socket, owner: SessionOwner, attempt_id: str,
        facts: CaptureFacts, record: _AttemptRecord,
    ) -> None:
        """Own body credits, parser/staging files, and terminal publication on the one executor."""
        owner_tag = (owner.source_session_id, owner.source_incarnation_id)
        session: TwoPassTransformSession | None = None
        finalized: FinalizedContent | None = None
        terminal_status = "connection_lost"
        pass2_complete = False

        def check_active() -> None:
            if self._stopping.is_set() or record.cancelling.is_set():
                raise CaptureCancelledError("cancelled")
            if pass2_complete:
                try:
                    readable, _, _ = select.select([conn], [], [], 0.0)
                except (OSError, ValueError):
                    raise CaptureCancelledError("cancelled") from None
                if readable:
                    raise CaptureCancelledError("cancelled")
            state = owner.liveness(self._home)
            if state != "live":
                raise CaptureCancelledError(state)

        def cleanup_attempt() -> None:
            nonlocal session, finalized
            if session is not None:
                session.abort()
                session = None
            if finalized is not None:
                self._ledger.purge_file(finalized.redacted_file)
                self._ledger.purge_file(finalized.compressed_file)
                finalized = None
            self._ledger.purge_attempt(owner_tag, attempt_id)

        def fail_and_reply(reason: str) -> None:
            nonlocal terminal_status
            terminal_status = reason
            cleanup_attempt()
            self._send_error(conn, reason)
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        try:
            check_active()
            # The client cannot send body data before ADMIT. Readability here
            # means it cancelled or left while waiting, or violated framing.
            if select.select([conn], [], [], 0.0)[0]:
                raise CaptureCancelledError("cancelled")
            send_json_frame(
                conn,
                FrameType.ADMIT,
                {"receiver_generation": self._generation_hex, "chunk_size": MAX_CHUNK_BYTES, "credits": 16},
            )

            session = TwoPassTransformSession(
                ledger=self._ledger,
                owner_tag=owner_tag,
                attempt_id=attempt_id,
                media_type=facts.media_type,
                receiver_generation=self._generation_bytes,
                fault_hook=self._fault_hook,
                check_active=check_active,
                force_tx_spill=self._force_tx_spill,
            )

            ftype, payload = recv_frame(conn)
            if ftype == FrameType.CANCEL:
                raise CaptureCancelledError("cancelled")
            if ftype != FrameType.PASS1_BEGIN:
                raise BodyChangedError()
            p1_gen = decode_json_payload(payload).get("generation")

            session.begin_pass1()
            declared1 = self._recv_pass(
                conn,
                owner=owner,
                chunk_type=FrameType.PASS1_CHUNK,
                end_type=FrameType.PASS1_END,
                feed=session.feed_pass1,
                expected_wire_bytes=facts.wire_bytes,
                chunk_hook="pass1_chunk",
            )
            record_count = session.end_pass1(declared1)
            check_active()
            send_json_frame(conn, FrameType.PASS1_READY, {"total_wire_bytes": declared1, "record_count": record_count})

            if self._fault_hook is not None:
                self._fault_hook("before_pass2_begin", {"attempt_id": attempt_id})

            ftype, payload = recv_frame(conn)
            if ftype == FrameType.CANCEL:
                raise CaptureCancelledError("cancelled")
            if ftype != FrameType.PASS2_BEGIN or decode_json_payload(payload).get("generation") != p1_gen:
                raise BodyChangedError()

            session.begin_pass2()
            declared2 = self._recv_pass(
                conn,
                owner=owner,
                chunk_type=FrameType.PASS2_CHUNK,
                end_type=FrameType.PASS2_END,
                feed=session.feed_pass2,
                expected_wire_bytes=declared1,
            )
            pass2_complete = True
            check_active()
            finalized = session.end_pass2(declared2)
            check_active()

            if self._fault_hook is not None:
                self._fault_hook(
                    "after_finalize_before_commit",
                    {
                        "attempt_id": attempt_id,
                        "redacted_hash": finalized.redacted_hash,
                        "canonical_bytes": finalized.canonical_bytes,
                        "compressed_file": finalized.compressed_file,
                        "redacted_file": finalized.redacted_file,
                    },
                )
            check_active()

            obs = content.FinalizedObservation(
                owner=owner,
                attempt_id=attempt_id,
                group_id=facts.group_id,
                kind=facts.kind,
                ordinal=facts.attempt_ordinal,
                redacted_hash=finalized.redacted_hash,
                canonical_bytes=finalized.canonical_bytes,
                compressed_bytes=finalized.compressed_bytes,
                compressed_fd=finalized.compressed_file.fd,
                safe_facts_json=record.facts_json,
                representation_version=REPRESENTATION_VERSION,
            )
            self._writer.submit_finalized_sync(obs, fault_hook=self._fault_hook, check_active=check_active)
            cleanup_attempt()

            terminal_status = "available"
            record.status = "available"
            record.redacted_hash = obs.redacted_hash
            record.canonical_bytes = obs.canonical_bytes
            record.done.set()

            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": attempt_id})

            self._send_complete(conn, obs.redacted_hash, obs.canonical_bytes)
        except CaptureCancelledError as exc:
            if exc.reason == "cancelled":
                terminal_status = "cancelled"
            else:
                fail_and_reply(exc.reason)
        except ContentInvalidError:
            fail_and_reply("content_invalid")
        except BodyChangedError:
            fail_and_reply("body_changed")
        except CapacityRefused:
            fail_and_reply("capacity_refused")
        except TransformIntegrityError:
            fail_and_reply("transform_integrity_failed")
        except content.RedactedConflictError:
            fail_and_reply("redacted_conflict")
        except content.ContentRefused as exc:
            fail_and_reply(str(exc) or "content_invalid")
        except (EOFError, OSError, ProtocolFrameError):
            terminal_status = "cancelled" if self._stopping.is_set() else "connection_lost"
        finally:
            cleanup_attempt()
            if not record.done.is_set():
                record.status = terminal_status
                record.done.set()

    def close(self) -> None:
        self._stopping.set()
        if self._wake_w >= 0:
            try:
                os.write(self._wake_w, b"x")
            except OSError:
                pass
        with self._lock:
            handlers = list(self._connections)
            for conn in self._connections.values():
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=5.0)
        self._executor.shutdown(cancel_futures=True)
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
        self._ledger.close()
