"""Serve keeps every role with live lanes hosted: the role re-host tick.

`zeta serve` is the only surface that hosts a role it was not asked to open.
At start (after the ops startup seam) and on one worker every
`REOPEN_INTERVAL` it reads the roles with a live or queued lead (cached per
project through `RoleDocScan`) and, for each one this serve does not host:

    released here < ROLE_RELEASE_GRACE ago   -> skip (a foreground opener is taking it)
    current root's lease held (any process)  -> skip; the free count restarts
    lease free on 2 consecutive ticks        -> open the root headless (the open takes the claim)
    open raises RoleBusy                     -> skip (lost the race; next tick)

The probe reads only `execution_owner_state`; it takes no claim, so a foreground
opener never sees `role_busy` from a probe. The upgrade fence pauses the worker
(`RoleHost.pause()`): a paused tick opens nothing, an open already in flight is
closed unadmitted when it returns, and `RoleHost.inventory()` reads None until
then. `RoleHost.resume()` wakes the same worker for one scan; there is never a
second worker. A takeover of another role (`role_release`) never stops it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ..project_errors import ProjectRegistryError
from . import RoleBusy, RoleError, read_roles
from .host import ROLE_DOC_SCAN_INTERVAL, RoleDocScan, live_lane_roles, root_owned

if TYPE_CHECKING:
    from ..project_registry import ProjectRegistry

logger = logging.getLogger(__name__)
REOPEN_INTERVAL = ROLE_DOC_SCAN_INTERVAL
# After this serve released a role root (its close finished), leave it to the opener that asked.
ROLE_RELEASE_GRACE = 30.0
FREE_TICKS = 2


class ReopenHost(Protocol):
    def hosted_roots(self) -> frozenset[str]: ...

    async def open_root(self, root_id: str) -> object: ...

    def admit(self, opened: object) -> None: ...

    async def close_unadmitted(self, opened: object) -> None: ...


class RoleReopen:
    def __init__(
        self, host: ReopenHost, registry: ProjectRegistry, sessions_dir: Path, *, paused: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._host = host
        self._registry = registry
        self._sessions = sessions_dir
        self._paused = paused
        self._clock = clock
        self.interval = REOPEN_INTERVAL
        self.in_flight = False
        self._free: dict[str, int] = {}
        self._released: dict[str, float] = {}
        self._scans: dict[str, RoleDocScan] = {}
        self._cache: dict[str, tuple[tuple[str, str], ...]] = {}
        self._notices: dict[str, str] = {}
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        # Test seam: the number of finished ticks.
        self.ticks = 0
        self.ticked = asyncio.Event()

    @property
    def notices(self) -> tuple[str, ...]:
        return tuple(self._notices[role] for role in sorted(self._notices))

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    def wake(self) -> None:
        """Run one scan now on the one worker (`RoleHost.resume()`)."""
        self._wake.set()

    def released(self, root_id: str) -> None:
        """This serve's release of `root_id` finished its close: start the grace now."""
        self._released[root_id] = self._clock()

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            if not self._paused():
                try:
                    await self.tick()
                except (RoleError, OSError):
                    logger.warning("role reopen tick failed", exc_info=True)
            self.ticks += 1
            self.ticked.set()
            try:
                await asyncio.wait_for(self._wake.wait(), self.interval)
            except TimeoutError:
                pass

    def _candidates(self) -> list[tuple[str, str]]:
        """(role_id, current_root) for every role with live lanes; rereads a project only when its document changed.

        Projects come from one directory listing, not a registry read: a tick reads no project records.
        """
        found = []
        for project_path in self._registry.state_project_paths():
            project_id = project_path.name
            scan = self._scans.setdefault(project_id, RoleDocScan(self._registry, project_id))
            try:
                if scan.changed() or project_id not in self._cache:
                    # No role document, no roles: never take its lock (a read-only serve writes nothing).
                    roles = read_roles(self._registry, project_id) if scan.present else {}
                    self._cache[project_id] = tuple((r.role_id, r.current_root) for r in live_lane_roles(roles))
            except (RoleError, ProjectRegistryError, OSError):
                # A directory without a published record, or a broken one: skip it, keep the tick.
                self._cache.pop(project_id, None)
                continue
            found.extend(self._cache[project_id])
        return found

    async def tick(self) -> None:
        candidates = await asyncio.to_thread(self._candidates)
        roles = {role_id for role_id, _ in candidates}
        roots = {root for _, root in candidates}
        self._free = {root: count for root, count in self._free.items() if root in roots}
        self._released = {root: at for root, at in self._released.items() if root in roots}
        self._notices = {role: text for role, text in self._notices.items() if role in roles}
        for role_id, root in candidates:
            released = self._released.get(root)
            if root in self._host.hosted_roots() or (
                released is not None and self._clock() - released < ROLE_RELEASE_GRACE
            ):
                self._free.pop(root, None)
                continue
            if await asyncio.to_thread(root_owned, self._sessions, root):
                self._free[root] = 0
                continue
            self._free[root] = self._free.get(root, 0) + 1
            if self._free[root] < FREE_TICKS:
                continue
            if self._paused():
                return
            self._free.pop(root, None)
            # The probe ran off-loop: a client may have opened the root meanwhile.
            if root not in self._host.hosted_roots():
                await self._open(role_id, root)

    async def _open(self, role_id: str, root: str) -> None:
        # Marked on the loop before the off-loop open, so the fenced inventory reads None from here.
        self.in_flight = True
        try:
            try:
                opened = await self._host.open_root(root)
            except RoleBusy:
                return
            except Exception as exc:  # noqa: BLE001 - any failure is a notice, the next tick retries
                self._notices[role_id] = f"role {role_id} could not reopen: {exc}"
                return
            self._notices.pop(role_id, None)
            if self._paused():
                # The fence closed while the open ran: release it without ever admitting it.
                await self._host.close_unadmitted(opened)
                return
            self._host.admit(opened)
        finally:
            self.in_flight = False


__all__ = ["FREE_TICKS", "REOPEN_INTERVAL", "ROLE_RELEASE_GRACE", "ReopenHost", "RoleReopen"]
