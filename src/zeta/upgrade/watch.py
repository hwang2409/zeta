"""Host side of a local upgrade: presence for the coordinator, and request intake.

Each TUI and serve host publishes one presence record (its process identity,
pinned build, resident roots, whether it is idle now, and for a TUI in tmux
its pane and restart command) and polls for an
upgrade request off the loop. A request for this home and build starts the
host's own finish-only drain; a host that cannot drain, or whose user started
new work during it, says so at once with a `declined` record (with that reason),
so the coordinator need not wait out its deadline.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from . import _receipt, drain, lifecycle, pane

POLL_SECONDS = 1.0
HOSTS = "hosts"
REQUEST = ".request.json"


class WatchedFence(drain.HostFence, Protocol):
    def session_ids(self) -> tuple[str, ...]:
        """The roots this host has open now, on the loop."""


@dataclass(frozen=True, slots=True)
class Request:
    attempt: lifecycle.Attempt
    drain_deadline: float  # time.monotonic() in this process
    park_deadline: float


def request_name(attempt_id: str) -> str:
    return f"{attempt_id}{REQUEST}"


def declined_name(attempt_id: str, pid: int) -> str:
    return f"{attempt_id}.{pid}.declined.json"


def _presence(home: Path, surface: lifecycle.Surface, roots: tuple[str, ...], idle: bool) -> None:
    pid, birth = lifecycle.process_identity()
    build = lifecycle._actual_build()
    record = {"pid": pid, "birth": birth, "surface": surface, "build": None if build is None else asdict(build),
              "roots": list(roots), "idle": idle}
    if surface == "tui" and (slot := pane.capture(roots[0] if roots else None)) is not None:
        record["pane"] = slot  # so the coordinator can start it again here if it exits during an upgrade
    with (_receipt.home_dir(home) as (fd, _), _receipt.records(fd, create=True) as records,
          _receipt.directory(records, HOSTS, create=True) as hosts):
        _receipt.replace(hosts, f"{pid}.json", record)


def _withdraw(home: Path) -> None:
    with suppress(*lifecycle._INVALID), _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records, \
            _receipt.directory(records, HOSTS) as hosts:
        _receipt.remove(hosts, f"{os.getpid()}.json")


def _unseen_request(home: Path, seen: set[str]) -> bool:
    """A cheap unchecked look at the request names, so an idle tick skips the checked open and ACL reads.

    A name, not the directory's mtime: a request is renamed into place, so its name is listed from that
    rename on, while a coarse filesystem clock can give two changes the same mtime. What the name holds,
    and whether the directory is safe, the checked read decides.
    """
    try:
        names = os.listdir(home / "run" / "upgrade")
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return any(name.endswith(REQUEST) and name.removesuffix(REQUEST) not in seen for name in names)


def _requests(home: Path, seen: set[str]) -> Request | None:
    if not _unseen_request(home, seen):
        return None
    with _receipt.home_dir(home) as (fd, identity), _receipt.records(fd) as records:
        for name in sorted(os.listdir(records)):
            attempt_id = name.removesuffix(REQUEST)
            if not name.endswith(REQUEST) or attempt_id in seen:
                continue
            seen.add(attempt_id)
            raw = _receipt.read(records, name)
            attempt = lifecycle._decode_attempt(raw["attempt"])
            if attempt.attempt_id != attempt_id or attempt.home != identity:
                continue
            now, wall = time.monotonic(), time.time()
            if raw["drain_until"] <= wall:
                continue  # an old attempt, for example the one this relaunch came from
            return Request(attempt, now + raw["drain_until"] - wall, now + raw["park_until"] - wall)
    return None


def _decline(home: Path, attempt_id: str, reason: str | None) -> None:
    pid, birth = lifecycle.process_identity()
    with _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
        _receipt.publish(records, declined_name(attempt_id, pid), {"pid": pid, "birth": birth, "reason": reason})


Presence = tuple[tuple[str, ...], bool]


async def announce(home: Path, surface: lifecycle.Surface, fence: WatchedFence,
                   published: Presence | None = None) -> Presence | None:
    """Publish presence when it changed. A host awaits the first one before it serves, so its
    home writes happen at startup and on host state changes (busy or idle).

    An idle host whose roots did not change already holds their owners, so it reads them again only
    when its root set changes or it is not idle; a drain reads them itself on each check.
    """
    if published != (fence.session_ids(), True):
        await fence.refresh()
    state = (fence.session_ids(), fence.inventory() is not None)
    if state != published:
        await asyncio.to_thread(_presence, home, surface, *state)
    return state


async def watch(
    *, home: Path, surface: lifecycle.Surface, fence: WatchedFence,
    drain_host: Callable[[Request], Awaitable[bool]], published: Presence | None = None,
) -> None:
    """Run on the host loop from after startup until close.

    Returns when a drain succeeded: the host's ordinary close is under way.
    """
    seen: set[str] = set()
    try:
        if published is not None:
            # The startup announce just ran: the first poll waits its turn, or a request in flight during startup
            # (hello, a read) would rewrite presence at once.
            await asyncio.sleep(POLL_SECONDS)
        while True:
            try:
                published = await announce(home, surface, fence, published)
                request = await asyncio.to_thread(_requests, home, seen)
            except lifecycle._INVALID:
                request = None  # no records yet, or one this build cannot read
            if request is not None:
                if await drain_host(request):
                    return
                with suppress(*lifecycle._INVALID):
                    await asyncio.to_thread(_decline, home, request.attempt.attempt_id, fence.declined())
                published = None  # republish: the drain changed nothing, but say so again
            await asyncio.sleep(POLL_SECONDS)
    finally:
        # Off the loop (unlink + directory fsync); a second cancel still lets the thread finish.
        await asyncio.shield(asyncio.to_thread(_withdraw, home))
