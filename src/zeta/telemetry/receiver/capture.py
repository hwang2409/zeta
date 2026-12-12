"""Receiver-side capture-v2 socket acceptor, two-pass transform worker, and sole-writer handoff.

The capture transform never opens ``telemetry.sqlite3`` directly: finalized
canonical v2 output is submitted to ``store.Writer`` (the receiver's sole
SQLite writer thread) after encryption keys and staging ciphertext are destroyed.
"""

from __future__ import annotations

import os
import secrets
import selectors
import socket
import stat
import threading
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
from ..encrypted_stage import FaultCallback, FinalizedContent, TransformIntegrityError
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
from .paths import MAX_BYTES
from .store import Writer


@dataclass(slots=True)
class _AttemptRecord:
    facts_json: str
    done: threading.Event = field(default_factory=threading.Event)
    status: str = "in_flight"
    redacted_hash: str | None = None
    canonical_bytes: int | None = None
    cancel_flag: threading.Event = field(default_factory=threading.Event)
    active_sock: socket.socket | None = None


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
    ) -> None:
        self._directory = directory
        self._home = home or directory.parent
        self._writer = writer
        self._socket_path = socket_path or (directory / CAPTURE_SOCKET_NAME)
        self._ledger = SpoolLedger(directory, db_path=directory / "telemetry.sqlite3", max_bytes=max_bytes)
        self._fault_hook = fault_hook
        self._force_tx_spill = force_tx_spill

        self._generation_bytes = secrets.token_bytes(16)
        self._generation_hex = self._generation_bytes.hex()
        self._lock = threading.Lock()
        self._attempts: dict[tuple[str, str, str, str], _AttemptRecord] = {}
        self._workers: set[threading.Thread] = set()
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
        """Disable core dumps, purge leftover spools, verify directory/socket safety, and listen.

        Returns the number of leftover spool files removed during startup cleanup.
        """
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
            listener.bind(str(sock_path))
            os.chmod(sock_path, 0o600)
            after = os.lstat(sock_path)
            if (
                not stat.S_ISSOCK(after.st_mode)
                or after.st_uid != os.getuid()
                or stat.S_IMODE(after.st_mode) != 0o600
            ):
                raise UnsafeSpoolError(f"capture socket {sock_path} mode/owner verification failed")
            listener.listen(32)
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
        try:
            while not self._stopping.is_set():
                for key, _ in selector.select():
                    if key.data == "wake":
                        return
                    try:
                        conn, _ = self._listener.accept()
                    except OSError:
                        continue
                    conn.setblocking(True)
                    conn.settimeout(30.0)
                    worker = threading.Thread(
                        target=self._handle_connection,
                        args=(conn,),
                        name="zeta-capture-v2-worker",
                        daemon=True,
                    )
                    with self._lock:
                        if self._stopping.is_set():
                            conn.close()
                            continue
                        self._workers.add(worker)
                    worker.start()
        finally:
            selector.close()

    def cancel_owner(self, owner: SessionOwner) -> int:
        """Cancel every active capture attempt belonging to ``owner``."""
        cancelled = 0
        with self._lock:
            for (sid, inc, _, _), rec in self._attempts.items():
                if (sid, inc) == (owner.source_session_id, owner.source_incarnation_id) and not rec.done.is_set():
                    rec.cancel_flag.set()
                    if rec.active_sock is not None:
                        try:
                            rec.active_sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    cancelled += 1
        return cancelled

    def _handle_connection(self, conn: socket.socket) -> None:
        try:
            self._serve_one(conn)
        except (EOFError, OSError, ProtocolFrameError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with self._lock:
                self._workers.discard(threading.current_thread())

    def _send_error(self, conn: socket.socket, reason: str, *, frame_type: FrameType = FrameType.ERROR) -> None:
        try:
            send_json_frame(
                conn,
                frame_type,
                {"reason": reason, "receiver_generation": self._generation_hex},
            )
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

    def _serve_one(self, conn: socket.socket) -> None:
        if self._stopping.is_set():
            self._send_error(conn, "stopping", frame_type=FrameType.REFUSE)
            return

        ftype, payload = recv_frame(conn)
        if ftype != FrameType.HELLO:
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return
        hello = decode_json_payload(payload)
        try:
            owner = SessionOwner(
                str(hello["source_session_id"]),
                str(hello["source_incarnation_id"]),
            )
            attempt_id = str(hello["attempt_id"])
            if not attempt_id or len(attempt_id) > 128 or not attempt_id.isascii():
                raise ValueError("invalid attempt_id")
            facts = CaptureFacts.from_safe_dict(hello["facts"])
        except (KeyError, TypeError, ValueError):
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return

        state = owner.liveness(self._home)
        if state != "live":
            self._send_error(conn, state, frame_type=FrameType.REFUSE)
            return
        if not is_supported_media_type(normalize_media_type(facts.media_type)):
            self._send_error(conn, "content_invalid", frame_type=FrameType.REFUSE)
            return

        facts_json = facts.to_safe_json()
        owner_tag = (owner.source_session_id, owner.source_incarnation_id)
        key = (owner.source_session_id, owner.source_incarnation_id, attempt_id, self._generation_hex)

        with self._lock:
            existing = self._attempts.get(key)
            if existing is not None:
                is_owner_worker = False
                record = existing
            else:
                record = _AttemptRecord(facts_json=facts_json, active_sock=conn)
                self._attempts[key] = record
                is_owner_worker = True

        if not is_owner_worker:
            # Coalesce duplicate (owner, attempt_id, receiver_generation) without re-reading raw bytes.
            if record.facts_json != facts_json:
                self._send_error(conn, "redacted_conflict", frame_type=FrameType.REFUSE)
                return
            record.done.wait(timeout=30.0)
            state = owner.liveness(self._home)
            if state != "live":
                self._send_error(conn, state)
                return
            if record.status == "available" and record.redacted_hash is not None and record.canonical_bytes is not None:
                self._send_complete(conn, record.redacted_hash, record.canonical_bytes)
            else:
                self._send_error(conn, record.status)
            return

        session: TwoPassTransformSession | None = None
        finalized: FinalizedContent | None = None
        terminal_status = "connection_lost"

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
            if self._fault_hook is not None:
                self._fault_hook("after_hello", {"attempt_id": attempt_id})
            send_json_frame(
                conn,
                FrameType.ADMIT,
                {
                    "receiver_generation": self._generation_hex,
                    "chunk_size": MAX_CHUNK_BYTES,
                    "credits": 16,
                },
            )

            session = TwoPassTransformSession(
                ledger=self._ledger,
                owner_tag=owner_tag,
                attempt_id=attempt_id,
                media_type=facts.media_type,
                receiver_generation=self._generation_bytes,
                fault_hook=self._fault_hook,
                force_tx_spill=self._force_tx_spill,
            )

            # -- Pass 1 --
            ftype, payload = recv_frame(conn)
            if ftype == FrameType.CANCEL:
                terminal_status = "cancelled"
                return
            if ftype != FrameType.PASS1_BEGIN:
                fail_and_reply("body_changed")
                return
            p1_meta = decode_json_payload(payload)
            p1_gen = p1_meta.get("generation")

            session.begin_pass1()
            expected_seq = 0
            expected_offset = 0
            while True:
                if self._stopping.is_set() or record.cancel_flag.is_set():
                    fail_and_reply("cancelled")
                    return
                state = owner.liveness(self._home)
                if state != "live":
                    fail_and_reply(state)
                    return
                ftype, payload = recv_frame(conn)
                if ftype == FrameType.CANCEL:
                    terminal_status = "cancelled"
                    return
                if ftype == FrameType.PASS1_CHUNK:
                    seq, offset, data = unpack_chunk_payload(payload)
                    if seq != expected_seq or offset != expected_offset or len(data) > MAX_CHUNK_BYTES:
                        raise BodyChangedError()
                    session.feed_pass1(data)
                    expected_seq += 1
                    expected_offset += len(data)
                    if self._fault_hook is not None:
                        self._fault_hook("pass1_chunk", {"seq": seq, "offset": offset})
                    continue
                if ftype == FrameType.PASS1_END:
                    end_msg = decode_json_payload(payload)
                    declared = int(end_msg.get("total_wire_bytes", -1))
                    if declared != expected_offset or declared != facts.wire_bytes:
                        raise BodyChangedError()
                    record_count = session.end_pass1(declared)
                    break
                raise BodyChangedError()

            state = owner.liveness(self._home)
            if state != "live":
                fail_and_reply(state)
                return

            send_json_frame(
                conn,
                FrameType.PASS1_READY,
                {"total_wire_bytes": expected_offset, "record_count": record_count},
            )

            if self._fault_hook is not None:
                self._fault_hook("before_pass2_begin", {"attempt_id": attempt_id})

            # -- Pass 2 --
            ftype, payload = recv_frame(conn)
            if ftype == FrameType.CANCEL:
                terminal_status = "cancelled"
                return
            if ftype != FrameType.PASS2_BEGIN:
                raise BodyChangedError()
            p2_meta = decode_json_payload(payload)
            if p2_meta.get("generation") != p1_gen:
                raise BodyChangedError()

            session.begin_pass2()
            expected_seq2 = 0
            expected_offset2 = 0
            while True:
                if self._stopping.is_set() or record.cancel_flag.is_set():
                    fail_and_reply("cancelled")
                    return
                state = owner.liveness(self._home)
                if state != "live":
                    fail_and_reply(state)
                    return
                ftype, payload = recv_frame(conn)
                if ftype == FrameType.CANCEL:
                    terminal_status = "cancelled"
                    return
                if ftype == FrameType.PASS2_CHUNK:
                    seq, offset, data = unpack_chunk_payload(payload)
                    if seq != expected_seq2 or offset != expected_offset2 or len(data) > MAX_CHUNK_BYTES:
                        raise BodyChangedError()
                    session.feed_pass2(data)
                    expected_seq2 += 1
                    expected_offset2 += len(data)
                    continue
                if ftype == FrameType.PASS2_END:
                    end_msg = decode_json_payload(payload)
                    declared2 = int(end_msg.get("total_wire_bytes", -1))
                    if declared2 != expected_offset2 or declared2 != expected_offset:
                        raise BodyChangedError()
                    finalized = session.end_pass2(declared2)
                    break
                raise BodyChangedError()

            state = owner.liveness(self._home)
            if state != "live":
                fail_and_reply(state)
                return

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
                safe_facts_json=facts_json,
                representation_version=REPRESENTATION_VERSION,
            )
            self._writer.submit_finalized_sync(obs, fault_hook=self._fault_hook)

            # Purge redacted and compressed spools right after durable commit.
            cleanup_attempt()

            terminal_status = "available"
            record.status = "available"
            record.redacted_hash = obs.redacted_hash
            record.canonical_bytes = obs.canonical_bytes
            record.done.set()

            if self._fault_hook is not None:
                self._fault_hook("after_commit_before_ack", {"attempt_id": attempt_id})

            self._send_complete(conn, obs.redacted_hash, obs.canonical_bytes)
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
            terminal_status = "cancelled" if record.cancel_flag.is_set() else "connection_lost"
        finally:
            cleanup_attempt()
            with self._lock:
                record.active_sock = None
                if not record.done.is_set():
                    record.status = terminal_status
                    record.done.set()
                # Keep committed attempts in this generation for idempotent post-commit duplicate replies;
                # remove failed/cancelled attempts so a clean retry can run.
                if record.status != "available":
                    self._attempts.pop(key, None)

    def close(self) -> None:
        self._stopping.set()
        if self._wake_w >= 0:
            try:
                os.write(self._wake_w, b"x")
            except OSError:
                pass
        with self._lock:
            for rec in self._attempts.values():
                rec.cancel_flag.set()
                if rec.active_sock is not None:
                    try:
                        rec.active_sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            workers = list(self._workers)
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=5.0)
        for worker in workers:
            worker.join(timeout=5.0)
        if self._listener is not None:
            try:
                self._listener.close()
            finally:
                self._listener = None
        for fd in (self._wake_r, self._wake_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._wake_r = self._wake_w = -1
        try:
            os.unlink(self._socket_path)
        except FileNotFoundError:
            pass
        self._ledger.close()
