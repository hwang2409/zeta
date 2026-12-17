"""Read a request capture's durable outcome through the public receiver path."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from tests.support.owned import hang_guard
from zeta.telemetry.capture_client import CaptureHandle
from zeta.telemetry.receiver.paths import database_path

# The client records only what it decided before the receiver took ownership.
RECEIVER_DECIDES = frozenset({"uploaded", "uploaded_unknown"})


@dataclass(frozen=True)
class Settled:
    status: str
    attempt_id: str
    redacted_hash: str | None = None
    canonical_bytes: int | None = None


def durable_terminal(home: Path, attempt_id: str) -> str | None:
    with closing(sqlite3.connect(database_path(home))) as db:
        row = db.execute("SELECT status FROM capture_terminals WHERE attempt=?", (attempt_id,)).fetchone()
    return None if row is None else row[0]


def settle(home: Path, handle: CaptureHandle, timeout: float | None = None) -> Settled:
    """The capture's outcome: the client's own refusal, or the receiver's durable terminal."""
    limit = hang_guard() if timeout is None else timeout
    outcome = handle.wait(timeout=limit)
    if outcome.status not in RECEIVER_DECIDES:
        return Settled(outcome.status, outcome.attempt_id)
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        status = durable_terminal(home, outcome.attempt_id)
        if status == "available":
            with closing(sqlite3.connect(database_path(home))) as db:
                blob, size = db.execute(
                    "SELECT blob_hash, canonical_bytes FROM content_attempts WHERE attempt_id=?", (outcome.attempt_id,),
                ).fetchone()
            return Settled(status, outcome.attempt_id, blob.removeprefix("v2:"), size)
        if status is not None:
            return Settled(status, outcome.attempt_id)
        time.sleep(0.01)
    raise AssertionError(f"capture {outcome.attempt_id} has no durable terminal")
