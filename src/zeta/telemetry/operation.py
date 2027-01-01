"""Logical handles on the existing bounded output dispatcher."""

from __future__ import annotations

import os
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from ..locking._lease_release import release_later
from .attempt_output import _FACTS, _QUEUED, _birth, _dispatch, _exchange
from .capture_client import FrameType, encode_frame
from .capture_sender import count_unavailable, sender_for
from .facts import (
    MAX_RECORD_BYTES,
    MAX_RECORDS,
    Anchor,
    Batch,
    DecisionFact,
    FactOwner,
    Kind,
    LinkFact,
    OperationOutcome,
    OperationSpec,
    PhaseFact,
    Record,
    Scalar,
    Uncertain,
    VersionFact,
    encode,
    validate,
    validate_member,
    validate_owner,
)
from .owner import HomeOwner

MAX_OPEN_FACT_HANDLES = 1024
_OPEN = threading.BoundedSemaphore(MAX_OPEN_FACT_HANDLES)


@lru_cache(maxsize=1)
def _anchor(pid: int) -> Anchor:
    from .final_body import process_generation

    wall, monotonic = time.time_ns(), time.monotonic_ns()
    # Birth is resolved only on the worker.
    return Anchor(process_generation(), pid, (), wall, monotonic)


_RECEIVER_COUNTED = {'facts_expired_report', 'facts_expired_record', 'facts_idempotence_conflict'}


class OperationHandle:
    """No output lease between records; only the worker interprets receipts."""

    __slots__ = (
        '__weakref__',
        '_anchor',
        '_closed',
        '_disabled',
        '_home',
        '_kind',
        '_lease',
        '_lock',
        '_next',
        '_on_unavailable',
        '_owner',
        '_pending',
        '_received',
        '_scheduled',
        '_socket',
        '_started',
        'operation_id',
    )

    def __init__(self, home: Path, owner: FactOwner | None, spec: OperationSpec,
                 socket_path: Path | None = None, *, on_unavailable: Callable[[], None] | None = None) -> None:
        self.operation_id = uuid4().hex
        self._home, self._owner, self._socket = home, owner, socket_path
        self._on_unavailable = on_unavailable
        self._lock = threading.Lock()
        self._lease: weakref.finalize | None = None
        self._disabled = self._closed = False
        self._next, self._received = 0, -1
        self._pending: deque[Record | tuple[int, int, Callable[[], VersionFact]]] = deque()
        self._scheduled = False
        try:
            validate(spec)
            self._kind = spec.kind
            if owner is None:
                if self._kind not in {Kind.PUBLICATION, Kind.RESTART}:
                    raise ValueError('operation needs concrete owner')
            else:
                validate_owner(owner, self._kind)
        except (ValueError, TypeError):
            self._disabled = True
            sender_for(home).count('content_invalid')
            return
        if not _OPEN.acquire(blocking=False):
            self._disabled = True
            sender_for(home).count('facts_open_handle_limit')
            return
        self._lease = weakref.finalize(self, release_later, _OPEN.release)
        self._anchor = _anchor(os.getpid())
        self._started = self.offset_ns()
        self._offer(spec)

    def offset_ns(self) -> int:
        """Take a phase boundary in this producer generation's clock."""
        return time.monotonic_ns() - self._anchor.monotonic_ns if self._lease is not None else 0

    def decision(self, fact: DecisionFact) -> None:
        self._offer(fact)

    def phase(self, fact: PhaseFact) -> None:
        self._offer(fact)

    def version(self, fact: VersionFact | Callable[[], VersionFact]) -> None:
        """Offer one version; a builder runs only after admission on the writer."""
        self._offer(fact)

    def link(self, fact: LinkFact) -> None:
        self._offer(fact)

    def finish(self, outcome: OperationOutcome) -> None:
        self._offer(outcome, finish=True)

    def _offer(self, fact: Scalar | Callable[[], VersionFact], *, finish: bool = False) -> None:
        with self._lock:
            if self._disabled or self._closed:
                return
            try:
                if self._next >= MAX_RECORDS - (not finish):
                    sender_for(self._home).count('facts_record_limit')
                    return
                offset = self._started if not self._next else self.offset_ns()
                ordinal = self._next
                if callable(fact):
                    item = (ordinal, offset, fact)
                else:
                    validate(fact)
                    validate_member(self._kind, fact, offset, self._started)
                    item = Record(ordinal, offset, fact)
                admitted = self._enqueue(item)
                self._next += 1
                if not admitted:
                    sender_for(self._home).count('queue_full')
                    if ordinal == 0:
                        self._disabled = True
                        self._release()
            except (ValueError, TypeError):
                sender_for(self._home).count('content_invalid')
            finally:
                if finish:
                    self._closed = True
                    self._release()

    def _enqueue(self, item: Record | tuple[int, int, Callable[[], VersionFact]]) -> bool:
        """Queue behind this operation's one writer task; called with the producer lock.

        Each queued record reserves the record bound in the shared byte budget
        until the writer has sent or dropped it; only a full budget refuses.
        """
        if not _QUEUED.reserve(MAX_RECORD_BYTES):
            return False
        self._pending.append(item)
        if not self._scheduled:
            self._scheduled = _dispatch(_FACTS, self._drain)
            if not self._scheduled:
                self._pending.pop()
                _QUEUED.release(MAX_RECORD_BYTES)
        return self._scheduled

    def _drain(self) -> None:
        # Records leave in ordinal order. Never hold the producer lock during I/O.
        while True:
            with self._lock:
                if not self._pending:
                    self._end_drain()
                    return
                item = self._pending.popleft()
            try:
                if isinstance(item, Record):
                    self._write(item)
                else:
                    self._write_version(*item)
            except BaseException:
                # The record in flight and every record queued behind it are lost and
                # counted. A later offer starts a new drain; the receiver records the gap.
                with self._lock:
                    dropped = 1 + len(self._pending)
                    self._pending.clear()
                    _QUEUED.release(dropped * MAX_RECORD_BYTES)
                    self._end_drain()
                sender_for(self._home).count('content_invalid', dropped)
                raise
            _QUEUED.release(MAX_RECORD_BYTES)

    def _end_drain(self) -> None:
        """Called with the producer lock: no offer can see the flag and the lane hold disagree."""
        self._scheduled = False
        _FACTS.release()

    def _write_version(self, ordinal: int, offset: int, build: Callable[[], VersionFact]) -> None:
        if self._disabled:
            return
        try:
            fact = build()
            validate(fact)
            validate_member(self._kind, fact, offset, self._started)
        except (ValueError, TypeError):
            sender_for(self._home).count('content_invalid')
            return
        self._write(Record(ordinal, offset, fact))

    def _write(self, record: Record) -> None:
        # The dispatcher is serial. Never take the producer lock during I/O.
        if self._disabled:
            return
        try:
            owner = self._owner
            if owner is None:
                from .receiver.process import _read_home_id
                owner = self._owner = HomeOwner(_read_home_id(self._home / 'telemetry' / 'home-id'))
            anchor = replace(self._anchor, birth=_birth(self._anchor.pid))
            uncertain = (Uncertain(self._received + 1, record.ordinal - 1, record.offset_ns)
                         if record.ordinal > self._received + 1 else None)
            batch = Batch(owner, self.operation_id, anchor, self._started, record, uncertain)
            reason = self._send(batch)
            if reason is None:
                self._received = record.ordinal
                return
            if reason in _RECEIVER_COUNTED:
                if reason != 'facts_idempotence_conflict':
                    self._disable()
                return
            if reason != 'receiver_unavailable':
                sender_for(self._home).count(reason)
            elif self._on_unavailable is not None:
                self._on_unavailable()
            else:
                count_unavailable(self._home)
            if reason == 'receiver_unavailable':
                # A second exchange reports uncertainty, never a guessed record. If this
                # receipt is lost too, the next task covers the same range idempotently.
                report = replace(batch, record=None, uncertain=Uncertain(
                    self._received + 1, record.ordinal, record.offset_ns,
                ))
                report_reason = self._send(report)
                if report_reason is None:
                    self._received = record.ordinal
                    return
                if report_reason == 'facts_expired_report':
                    self._disable()
                    return
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            sender_for(self._home).count('content_invalid')
        if not record.ordinal:
            self._disable()

    def _disable(self) -> None:
        with self._lock:
            self._disabled = True
            self._release()

    def _send(self, batch: Batch) -> str | None:
        return _exchange(self._home, self._socket, encode_frame(FrameType.FACT_BATCH, encode(batch)), tries=1)

    def _release(self) -> None:
        if self._lease is not None:
            self._lease.detach()
            self._lease = None
            _OPEN.release()

    def discard(self) -> None:
        with self._lock:
            self._closed = True
            self._release()
