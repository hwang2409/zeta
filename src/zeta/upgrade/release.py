"""Take one session over from the zeta host that holds it.

A requester (the web app's serve, or `zeta --resume`) asks the holder to let go
of one root through the same home records the upgrade drains use: the holder's
presence says it can be asked, and its watch loop answers a request each poll.
A release is separate from the drain: it never closes admission, and a holder
with work never stops it; it answers `waiting` (or `declined` for `when: now`)
and lets go at its turn end. The requester reports `released` only once the
session lease is free, so an immediate resume succeeds.

    requester                         records/releases/            holder watch
    ---------                         -----------------            ------------
    request(sid, when) ----------->   <sid>.json {when,nonce,until,holder}
                                                          <-----  pending(roots), own holder only
                                      <sid>.reply.json    <-----  answer(released|waiting|declined)
    reply + lease free? -> Outcome
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import _receipt, lifecycle
from ._provenance import birth_of

RELEASES = "releases"
EXPIRY_SECONDS = 600.0  # a `when: idle` request the holder keeps waiting on
WINDOW_SECONDS = 3.0  # one holder poll (1 s) plus its close
_POLL = 0.1
_SESSION = re.compile(r"[0-9A-Za-z_-]{1,128}")

When = Literal["now", "idle"]
State = Literal["released", "waiting", "declined"]
Holder = tuple[str | None, int]  # (surface, pid) from the session lease
Identity = tuple[int, str]  # (pid, birth) of the holder process a request is addressed to
OwnerProbe = Callable[[], Holder | None]


@dataclass(frozen=True, slots=True)
class Answer:
    """The holder's reply to one request."""

    state: State
    work: dict[str, object] | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Ask:
    session_id: str
    when: When
    nonce: str
    by: lifecycle.Surface  # who asks: the web app's serve, or `zeta --resume` in a terminal


@dataclass(frozen=True, slots=True)
class Outcome:
    state: State
    holder: Holder | None
    work: dict[str, object] | None = None
    reason: str | None = None
    let_go: bool = False  # `waiting` only: the holder answered released, its lease is not free yet


class HolderUnreachable(Exception):
    """The session's holder publishes no presence that can answer a release."""

    def __init__(self, holder: Holder) -> None:
        super().__init__(f"session holder {holder[0]} pid {holder[1]} cannot be asked to release it")
        self.holder = holder


def _request_name(session_id: str) -> str:
    if not _SESSION.fullmatch(session_id):
        raise ValueError("invalid session id for a release")
    return f"{session_id}.json"


def _reply_name(session_id: str) -> str:
    return f"{session_id}.reply.json"


@contextmanager
def _releases(home: Path, *, create: bool = False) -> Iterator[int]:
    with _receipt.home_dir(home) as (fd, _), _receipt.records(fd, create=create) as records, \
            _receipt.directory(records, RELEASES, create=create) as directory:
        yield directory


# --- holder side ---------------------------------------------------------------


def pending(home: Path, roots: tuple[str, ...]) -> tuple[Ask, ...]:
    """Live requests addressed to this process for its roots; none when the directory does not exist yet.

    A request names the holder process it was sent to, so one left over for an earlier
    holder of the same session never reaches a later one (a TUI started by the take-back).
    """
    asks = []
    pid, birth = lifecycle.process_identity()
    try:
        with _releases(home) as directory:
            now = time.time()
            for session_id in roots:
                try:
                    raw = _receipt.read(directory, _request_name(session_id))
                except lifecycle._INVALID:
                    continue  # none for this root, or one this build cannot read
                if (raw.get("session_id") != session_id or raw.get("when") not in ("now", "idle")
                        or type(raw.get("nonce")) is not str or raw.get("by") not in ("tui", "serve")
                        or not isinstance(raw.get("until"), int | float) or raw["until"] <= now
                        or raw.get("holder") != {"pid": pid, "birth": birth}):
                    continue
                asks.append(Ask(session_id, raw["when"], raw["nonce"], raw["by"]))
    except FileNotFoundError:
        return ()
    return tuple(asks)


def answer(home: Path, ask: Ask, reply: Answer) -> None:
    pid, birth = lifecycle.process_identity()
    record: dict[str, object] = {"nonce": ask.nonce, "pid": pid, "birth": birth, "state": reply.state}
    if reply.work is not None:
        record["work"] = reply.work
    if reply.reason is not None:
        record["reason"] = reply.reason
    with _releases(home) as directory:
        _receipt.replace(directory, _reply_name(ask.session_id), record)


class Responder:
    """One host's answers, written only when they change (a waiting holder polls each second)."""

    def __init__(self, home: Path, release: Callable[[Ask], Answer]) -> None:
        self._home = home
        self._release = release
        self._sent: dict[str, tuple[str, Answer]] = {}

    async def run(self, roots: tuple[str, ...]) -> None:
        """One poll: decide each live request for `roots` on the host loop, write changed answers off it."""
        self._sent = {key: value for key, value in self._sent.items() if key in roots}
        asks = await asyncio.to_thread(pending, self._home, roots)
        for ask in asks:
            reply = self._release(ask)  # on the loop: no await between check and close
            if self._sent.get(ask.session_id) == (ask.nonce, reply):
                continue
            await asyncio.to_thread(answer, self._home, ask, reply)
            self._sent[ask.session_id] = (ask.nonce, reply)


# --- requester side ------------------------------------------------------------


def lease_owner(sessions_dir: Path, session_id: str) -> Holder | None:
    """The live holder of the session's execution lease (surface hint, pid), or None when it is free."""
    from ..core.session_execution import session_owner
    from ..core.session_files import session_directory

    with session_directory(sessions_dir, session_id) as (_, directory_fd):
        return session_owner(directory_fd)



def holder_presence(home: Path, pid: int, session_id: str) -> tuple[str, str] | None:
    """(surface, birth) of a live, release-capable presence for `pid` that holds `session_id`."""
    from .watch import HOSTS

    try:
        with _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records, \
                _receipt.directory(records, HOSTS) as hosts:
            raw = _receipt.read(hosts, f"{pid}.json")
    except lifecycle._INVALID:
        return None
    try:
        if (raw.get("release") is not True or raw["pid"] != pid or session_id not in raw["roots"]
                or birth_of(pid) != raw["birth"]):
            return None
    except (ProcessLookupError, *lifecycle._INVALID):
        return None
    surface = raw.get("surface")
    return (surface, raw["birth"]) if surface in ("tui", "serve") else None


def _ensure_request(home: Path, session_id: str, when: When, by: lifecycle.Surface, holder: Identity) -> str:
    """Keep a live request with the same `when` to the same holder (idempotent polls); else start a new one.

    An expired request is replaced by a fresh one, so a client that keeps polling keeps asking.
    """
    name = _request_name(session_id)
    addressed = {"pid": holder[0], "birth": holder[1]}
    with _releases(home, create=True) as directory:
        with suppress(FileNotFoundError, *lifecycle._INVALID):
            raw = _receipt.read(directory, name)
            if (raw.get("when") == when and raw.get("by") == by and type(raw.get("nonce")) is str
                    and raw.get("holder") == addressed and raw.get("until", 0) > time.time()):
                return raw["nonce"]
        nonce = secrets.token_hex(8)
        _receipt.remove(directory, _reply_name(session_id))
        _receipt.replace(directory, name, {
            "session_id": session_id, "when": when, "by": by, "nonce": nonce,
            "until": time.time() + EXPIRY_SECONDS, "pid": os.getpid(), "holder": addressed,
        })
        return nonce


def _reply(home: Path, session_id: str, nonce: str, pid: int) -> Answer | None:
    try:
        with _releases(home) as directory:
            raw = _receipt.read(directory, _reply_name(session_id))
    except lifecycle._INVALID:
        return None
    if raw.get("nonce") != nonce or raw.get("pid") != pid or raw.get("state") not in ("released", "waiting", "declined"):
        return None
    work = raw.get("work")
    reason = raw.get("reason")
    return Answer(raw["state"], work if isinstance(work, dict) else None, reason if type(reason) is str else None)


def clear(home: Path, session_id: str) -> None:
    """Forget the request and its reply: the session was released, or the holder declined."""
    with suppress(*lifecycle._INVALID), _releases(home) as directory:
        _receipt.remove(directory, _request_name(session_id))
        _receipt.remove(directory, _reply_name(session_id))


async def take_over(
    home: Path, session_id: str, when: When, owner: OwnerProbe, *, by: lifecycle.Surface,
    window: float = WINDOW_SECONDS,
) -> Outcome:
    """Ask the holder of `session_id` to let go, and wait up to `window` for its answer.

    Call again with the same arguments to poll: a live request is reused. Raises
    `HolderUnreachable` when the lease holder publishes no release-capable presence
    (headless, a child, recovery, or an older zeta).
    """
    held = await asyncio.to_thread(owner)
    if held is None:
        await asyncio.to_thread(clear, home, session_id)
        return Outcome("released", None)
    lease_surface, pid = held
    presence = await asyncio.to_thread(holder_presence, home, pid, session_id)
    if presence is None or lease_surface not in (None, presence[0]):
        raise HolderUnreachable(held)
    surface, birth = presence
    nonce = await asyncio.to_thread(_ensure_request, home, session_id, when, by, (pid, birth))
    return await _await_answer(home, session_id, nonce, (surface, pid), owner, time.monotonic() + window)


async def _await_answer(
    home: Path, session_id: str, nonce: str, holder: Holder, owner: OwnerProbe, deadline: float,
) -> Outcome:
    """Poll until the lease is free, the holder declines or waits, the lease moves, or `deadline`."""
    reply: Answer | None = None
    while True:
        reply = await asyncio.to_thread(_reply, home, session_id, nonce, holder[1]) or reply
        current = await asyncio.to_thread(owner)
        if current is None:
            await asyncio.to_thread(clear, home, session_id)
            return Outcome("released", holder)
        if reply is not None and reply.state == "declined":
            await asyncio.to_thread(clear, home, session_id)
            return Outcome("declined", holder, reply.work, reply.reason)
        if reply is not None and reply.state == "waiting":
            return Outcome("waiting", holder, reply.work, reply.reason)
        if current[1] != holder[1] or time.monotonic() >= deadline:
            # not answered yet, or released and still closing
            return Outcome("waiting", holder, let_go=reply is not None)
        await asyncio.sleep(_POLL)
