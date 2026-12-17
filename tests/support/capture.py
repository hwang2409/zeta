"""Read a request capture's durable outcome through the public receiver path."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from tests.support.owned import hang_guard
from zeta.telemetry.capture_client import CaptureHandle
from zeta.telemetry.owner import CaptureOwner, owner_storage_key
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.recorder import ObservationRecorder

# After these client outcomes the receiver owns the capture and writes its terminal.
RECEIVER_DECIDES = frozenset({"uploaded", "uploaded_unknown"})


@dataclass(frozen=True)
class Settled:
    status: str
    attempt_id: str
    redacted_hash: str | None = None
    canonical_bytes: int | None = None
    representation_version: int = 2


def durable_terminal(home: Path, owner: CaptureOwner, attempt_id: str) -> str | None:
    with closing(sqlite3.connect(database_path(home))) as db:
        row = db.execute(
            "SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?",
            (*owner_storage_key(owner), attempt_id),
        ).fetchone()
    return None if row is None else row[0]


def settle(home: Path, owner: CaptureOwner, handle: CaptureHandle, timeout: float | None = None) -> Settled:
    """The capture's outcome: the client's own refusal, or the receiver's durable terminal."""
    limit = hang_guard() if timeout is None else timeout
    outcome = handle.wait(timeout=limit)
    if outcome.status not in RECEIVER_DECIDES:
        return Settled(outcome.status, outcome.attempt_id)
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        status = durable_terminal(home, owner, outcome.attempt_id)
        if status == "available":
            with closing(sqlite3.connect(database_path(home))) as db:
                row = db.execute(
                    "SELECT blob_hash, canonical_bytes FROM content_attempts "
                    "WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?",
                    (*owner_storage_key(owner), outcome.attempt_id),
                ).fetchone()
            if row is None:  # committed, then reclaimed by the soft cap
                return Settled(status, outcome.attempt_id)
            return Settled(status, outcome.attempt_id, row[0].removeprefix("v2:"), row[1])
        if status is not None:
            return Settled(status, outcome.attempt_id)
        # test-contract: latency a durable row written by the receiver has no client readiness event, so poll
        time.sleep(0.01)
    raise AssertionError(f"capture {outcome.attempt_id} has no durable terminal")


class SettlingHandle:
    """A capture handle whose ``wait`` returns the durable outcome, not the upload result."""

    def __init__(self, home: Path, owner: CaptureOwner, handle: CaptureHandle) -> None:
        self._home, self._owner, self.handle = home, owner, handle

    @property
    def done(self) -> bool:
        return self.handle.done

    def cancel(self) -> None:
        self.handle.cancel()

    def wait(self, timeout: float | None = None) -> Settled:
        return settle(self._home, self._owner, self.handle, timeout)

    def __getattr__(self, name: str):
        return getattr(self.handle, name)


class SettlingRecorder:
    """Test view of ``ObservationRecorder`` whose request handles settle on the durable terminal."""

    def __init__(self, recorder: ObservationRecorder | None) -> None:
        assert recorder is not None
        self.recorder = recorder

    def __getattr__(self, name: str):
        return getattr(self.recorder, name)

    def begin_final_body(self, owner: CaptureOwner, *args, **kwargs) -> SettlingHandle:
        return SettlingHandle(self.recorder.home, owner, self.recorder.begin_final_body(owner, *args, **kwargs))
