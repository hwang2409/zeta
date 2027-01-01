"""Serve's role fence (`RoleHost`) and its re-host worker (`RoleReopen`) over the session controllers.

A re-hosted role root is a headless resident record: opened on a fresh pair with
no client (the open takes the role claim), then parked ownerless, like a
session a client left running. A client can attach to it later with `resume`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import TYPE_CHECKING

from ..durable_roles.recovery import RoleHost
from ..durable_roles.serve_reopen import RoleReopen

if TYPE_CHECKING:
    from ..runtime.loop import AgentLoop
    from .runtime import ServerRuntime
    from .server import ZetaServer
    from .session_controllers import SessionUse


class ServeRoleHosting:
    def __init__(self, server: ZetaServer, launch: ServerRuntime) -> None:
        self._server = server
        # The launch runtime: every re-hosted pair is its sibling, as a client's new pair is.
        self._launch = launch
        self.host = RoleHost(self._loops)
        self.reopen: RoleReopen | None = None
        if not server._borrowed:
            # Every pair's runtime (siblings copy it) hands the fence to the loops it composes.
            launch.role_host = self.host

    def _loops(self) -> Iterator[AgentLoop]:
        controllers = self._server.controllers
        for record in controllers.records():
            loop = record.runtime.loop
            if loop is not None and not controllers.is_closing(record.control):
                yield loop

    def start(self) -> None:
        """Start the one re-host worker; its first tick runs now and counts as the first of two."""
        server = self._server
        registry = server.manager.project_registry
        if server._borrowed or registry is None or self.reopen is not None:
            return
        self.reopen = RoleReopen(self, registry, server.manager.sessions_dir, paused=lambda: self.host.paused)
        self.host.reopen = self.reopen
        self.reopen.start()

    async def close(self) -> None:
        if self.reopen is not None:
            await self.reopen.close()

    def notices(self) -> tuple[str, ...]:
        return () if self.reopen is None else self.reopen.notices

    def released(self, root_id: str, close: asyncio.Task[None]) -> None:
        """Start the re-host grace when the released close finishes, whatever the requester was told."""
        close.add_done_callback(lambda _done: self.reopen.released(root_id) if self.reopen is not None else None)

    # ReopenHost
    def hosted_roots(self) -> frozenset[str]:
        controllers = self._server.controllers
        opening = {record.runtime.opening_session_id for record in controllers.records()} - {None}
        return controllers.resident_session_ids() | frozenset(controllers.closing_session_ids()) | opening

    async def open_root(self, root_id: str) -> SessionUse:
        server = self._server
        controllers = server.controllers
        use = controllers.register(lambda: server._make_sibling_control(self._launch))
        try:
            # A headless open (no role target): a role held elsewhere raises role_busy, never a takeover.
            await use.runtime.resume_session(root_id)
        except BaseException:
            await self.close_unadmitted(use)
            raise
        return use

    def admit(self, opened: SessionUse) -> None:
        self._server.controllers.park(opened.record)
        opened.release()

    async def close_unadmitted(self, opened: SessionUse) -> None:
        """Close a pair this worker opened and never parked: no client saw it, as a failed swap's incoming pair."""
        closed = self._server.controllers.retire(opened.record)
        opened.release()
        await asyncio.shield(closed)


__all__ = ["ServeRoleHosting"]
