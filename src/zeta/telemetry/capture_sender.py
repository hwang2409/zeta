"""Process-local two-bank control sender. Network work runs on capture feeders."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .capture_control import (
    CONTROL_BANK_SIZE,
    CONTROL_COUNTER_MAX,
    CONTROL_SEQUENCE_MAX,
    COUNTERS,
    Batch,
    ControlRefused,
    Terminal,
    fields,
    identity,
    integer,
)

_ROTATION_MARGIN_NS = 300 * 10**9


@dataclass(slots=True)
class _Bank:
    entries: list[Terminal] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)

    def add(self, reason: str, count: int = 1) -> None:
        self.counters[reason] = min(CONTROL_COUNTER_MAX, self.counters.get(reason, 0) + count)


@dataclass(slots=True)
class _Identity:
    id: str
    token: str | None
    init_expires: int
    retire_at: int = 0
    resume_only: bool = False


class ControlSender:
    """One sealed bank plus one live bank; raw runs only after exact recovery."""

    def __init__(self, clock=time.time_ns) -> None:
        self._clock = clock
        self._lease: _Identity | None = None
        self._pending: _Identity | None = None
        self._generation: str | None = None
        self._sealed: Batch | None = None
        self._live = _Bank()
        self._acked = 0
        self._final_seq: int | None = None
        self._failed: str | None = None
        self._bank_lock = threading.Lock()
        self._network_lock = threading.Lock()
        # Two concurrent body uploads per client; a slot is held only while uploading.
        self.raw_slots = threading.BoundedSemaphore(2)
        self.target: Path | None = None

    def record(self, terminal: Terminal) -> None:
        with self._bank_lock:
            if len(self._live.entries) == CONTROL_BANK_SIZE:
                self._live.add("queue_full")
            else:
                self._live.entries.append(terminal)

    def count(self, reason: str, count: int = 1) -> None:
        if reason not in COUNTERS or count < 0:
            raise ValueError("invalid control counter")
        if count:
            with self._bank_lock:
                self._live.add(reason, count)

    @staticmethod
    def _lease_request(exchange) -> _Identity:
        state = exchange("INIT_LEASE_REQUEST", {}, "INIT_LEASE")
        fields(state, "incarnation", "token", "init_expires_at")
        return _Identity(identity(state["incarnation"]), identity(state["token"]),
                         integer(state["init_expires_at"], CONTROL_COUNTER_MAX, 1))

    def _hello(self, exchange) -> dict:
        lease = self._lease
        body = {"incarnation": lease.id, "observed_generation": self._generation, "history_mode": "resume"}
        if lease.token is not None and not lease.resume_only and self._clock() < lease.init_expires:
            body.update(history_mode="new", token=lease.token)
        state = exchange("CLIENT_HELLO", body, "CLIENT_STATE")
        fields(state, "generation", "history_state", "watermark", "retire_at")
        self._generation = identity(state["generation"])
        integer(state["watermark"], CONTROL_SEQUENCE_MAX)
        if state["history_state"] == "current":
            lease.token = None
            lease.retire_at = integer(state["retire_at"], CONTROL_COUNTER_MAX, 1)
        elif state["history_state"] not in ("control_history_lost", "control_outcome_unknown") or state["retire_at"] is not None:
            raise ControlRefused("control_invalid")
        return state

    def _seal(self, *, final: bool = False) -> None:
        batch = Batch(self._lease.id, self._acked + 1, final, tuple(self._live.entries),
                      tuple(sorted(self._live.counters.items())))
        self._sealed = batch
        self._live = _Bank()
        if final:
            self._final_seq = batch.seq

    def _send_sealed(self, exchange) -> None:
        sealed = self._sealed
        if sealed is not None:
            ack = exchange("CONTROL_BATCH", sealed.wire(), "CONTROL_ACK")
            if ack != {"incarnation": sealed.incarnation, "seq": sealed.seq}:
                raise ControlRefused("control_ack_mismatch")
            self._acked = sealed.seq
            self._sealed = None

    def _drain(self, exchange) -> None:
        expected = {"watermark": self._acked}
        if exchange("CONTROL_DRAIN", expected, "CONTROL_DRAIN_ACK") != expected:
            raise ControlRefused("control_ack_mismatch")

    def _promote(self, reason: str | None) -> None:
        with self._bank_lock:
            if reason is not None:
                self._live.add(reason)
            self._lease, self._pending = self._pending, None
            self._sealed, self._final_seq = None, None
            self._acked = 0

    def _finish_old(self, exchange, reason: str) -> None:
        if reason == "current":
            try:
                self._send_sealed(exchange)
                expected = {"last_seq": self._final_seq}
                if exchange("CLIENT_CLOSE", expected, "CLIENT_CLOSE_ACK") != expected:
                    raise ControlRefused("control_ack_mismatch")
            except ControlRefused as exc:
                if str(exc) not in {"control_history_lost", "control_outcome_unknown"}:
                    raise
                reason = str(exc)
        self._promote(None if reason == "current" else reason)

    def has_pending(self) -> bool:
        with self._bank_lock:
            return bool(self._sealed or self._live.entries or self._live.counters)

    def recover(self, exchange, target: Path) -> bool:
        """Return false if the next phase needs a new connection, never permission to stream raw."""
        self.target = target
        if not self._network_lock.acquire(timeout=1):
            raise ControlRefused("queue_full")
        try:
            if self._failed:
                raise ControlRefused(self._failed)
            if self._lease is None:
                self._lease = self._lease_request(exchange)
            lease = self._lease
            try:
                state = self._hello(exchange)
            except ControlRefused as exc:
                if str(exc) != "control_invalid_lease" or lease.token is None or lease.resume_only:
                    raise
                # Receiver time may have retired the token before the client
                # noticed. Resume once to distinguish established from absent.
                lease.resume_only = True
                return False
            reason = state["history_state"]
            if self._final_seq is not None:
                self._finish_old(exchange, reason)
                return False
            if reason != "current":
                if lease.token is not None and self._acked == 0 and self._sealed is None:
                    # No state response ever arrived and no control could have been submitted.
                    self._lease = None
                    return False
                self._failed = reason
                raise ControlRefused(reason)
            if state["watermark"] < self._acked:
                self._failed = "control_history_lost"
                raise ControlRefused(self._failed)
            if state["watermark"] > (self._sealed.seq if self._sealed else self._acked):
                self._failed = "control_conflict"
                raise ControlRefused(self._failed)
            self._send_sealed(exchange)
            if self._clock() + _ROTATION_MARGIN_NS >= lease.retire_at or self._acked >= CONTROL_SEQUENCE_MAX - 1:
                self._drain(exchange)
                pending = self._lease_request(exchange)
                with self._bank_lock:
                    self._seal(final=True)
                    self._pending = pending
                self._finish_old(exchange, "current")
                return False
            with self._bank_lock:
                if self._live.entries or self._live.counters:
                    self._seal()
            self._send_sealed(exchange)
            self._drain(exchange)
            return True
        finally:
            self._network_lock.release()


_senders: dict[Path, ControlSender] = {}
_senders_lock = threading.Lock()


def all_senders() -> list[ControlSender]:
    with _senders_lock:
        return list(_senders.values())


def sender_for(home: Path) -> ControlSender:
    with _senders_lock:
        sender = _senders.get(home)
        if sender is None:
            sender = _senders[home] = ControlSender()
        return sender


def count_unavailable(home: Path) -> None:
    """Count one capture that found no receiver of this protocol, and let an unsupervised process show why."""
    sender_for(home).count("receiver_unavailable")
    from .receiver.process import note_unavailable

    note_unavailable(home)
