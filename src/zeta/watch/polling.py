"""Cross-process election, fair carry, and durable GitHub poll cadence."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass

from ..core.session_files import atomic_publish_file, read_session_file
from ..locking import domain_authority
from ..storage_format import (
    ACCEPTED_KEY_SETS,
    StorageFeature,
    WriterLease,
    feature_enabled,
)
from .github import _repo

_HOST = re.compile(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", re.ASCII)
_MIN_INTERVAL = 60
_RATE_LIMIT_DELAY = 300
_BATCH_SIZE = 2
_INTERRUPTED_DELAY = 360


@dataclass(frozen=True, slots=True)
class Repository:
    host: str
    name: str

    def __post_init__(self) -> None:
        host = self.host.lower()
        if _HOST.fullmatch(host) is None or ".." in host:
            raise ValueError("invalid GitHub host")
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "name", _repo(self.name))

    @property
    def _key(self) -> str:
        return hashlib.sha256(f"{self.host}/{self.name}".encode()).hexdigest()


class RateLimited(Exception):
    """A rate-limit response, with the latest server reset as epoch seconds."""

    def __init__(self, reset_at: float = 0.0) -> None:
        super().__init__("GitHub rate limit")
        self.reset_at = reset_at if math.isfinite(reset_at) else 0.0


@dataclass(frozen=True, slots=True)
class _Cadence:
    cursor: str
    next_allowed: float
    in_flight: bool

    @classmethod
    def load(cls, fd: int, path: str) -> _Cadence:
        try:
            raw = json.loads(read_session_file(fd, path, limit=4096))
        except FileNotFoundError:
            return cls("", 0, False)
        if type(raw) is not dict or set(raw) != ACCEPTED_KEY_SETS["watch_cadence"] or raw["v"] != 1:
            raise ValueError("unrecognized watch cadence record")
        cursor, due, in_flight = raw["cursor"], raw["next_allowed"], raw["in_flight"]
        if (type(cursor) is not str or len(cursor) > 256 or type(due) not in (int, float)
            or not math.isfinite(due) or due < 0 or type(in_flight) is not bool):
            raise ValueError("invalid watch cadence record")
        return cls(cursor, due, in_flight)

    def save(self, fd: int, path: str) -> None:
        encoded = json.dumps({
            "v": 1, "cursor": self.cursor, "next_allowed": self.next_allowed,
            "in_flight": self.in_flight,
        }, separators=(",", ":"), allow_nan=False).encode("utf-8")
        atomic_publish_file(fd, path, encoded)


def poll_repo[T](
    lease: WriterLease,
    repo: Repository,
    candidates: Mapping[str, T],
    poll_one: Callable[[T], None],
    *,
    clock: Callable[[], float] = time.time,
) -> bool:
    """Run one bounded batch, or return false if no batch was admitted.

    Call off-loop. The selection keys are stable (owner and watch ID) and the
    callback supplies a bounded reader for the *candidate's* verified grant.
    Keep the election until callbacks return. Never enter the election from a
    callback or wait for it with watch-ledger mutation authority held.
    """
    if not candidates or not feature_enabled(lease.observed_epoch, StorageFeature.CHILD_PARK):
        return False
    path = f".watch-poll-{repo._key}.json"
    key = f"watch-poll-{repo._key}"
    with ExitStack() as batch:
        # Nonblocking election is shared between credentials, sockets, and local
        # controllers. Only the winner reads or changes the cadence record.
        try:
            batch.enter_context(domain_authority(
                lease.home, key, "batch", exclusive=True, nonblocking=True, transferable=True,
            ))
        except BlockingIOError:
            return False
        return _poll_admitted(lease.directory_fd, path, candidates, poll_one, clock)


def _poll_admitted[T](
    fd: int, path: str, candidates: Mapping[str, T], poll_one: Callable[[T], None],
    clock: Callable[[], float],
) -> bool:
    state = _Cadence.load(fd, path)
    start = clock()
    if start < state.next_allowed:
        return False
    keys = sorted(candidates)
    if any(not key or len(key) > 256 for key in keys):
        raise ValueError("invalid watch polling key")
    rotation = [key for key in keys if key > state.cursor] + [key for key in keys if key <= state.cursor]
    # Advance the cursor for attempted work only. Publish one conservative
    # deadline before the first request and never shorten it on process death.
    cursor = state.cursor
    next_allowed = start + _MIN_INTERVAL
    for key in rotation[:_BATCH_SIZE]:
        cursor = key
        _Cadence(cursor, clock() + _INTERRUPTED_DELAY, True).save(fd, path)
        try:
            poll_one(candidates[key])
        except RateLimited as exc:
            next_allowed = max(clock() + _RATE_LIMIT_DELAY, exc.reset_at, next_allowed)
            break
    _Cadence(cursor, next_allowed, False).save(fd, path)
    return True
