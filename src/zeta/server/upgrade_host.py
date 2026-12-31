"""Serve participation in a verified upgrade drain.

The drain waits for a positive idle snapshot of every resident root, then takes
the ordinary serve close; the CLI's post-close seam parks the process. Reads,
approvals, and aborts pass. A request that could start work declines the drain
at once and runs: the client never waits for an upgrade. An in-flight request,
unsettled record, or running work is not quiet, so the drain waits for it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

from ..upgrade import drain, hooks, host, lifecycle, watch

if TYPE_CHECKING:
    from .server import ZetaServer


class _ServeFence:
    def __init__(self, server: ZetaServer, home: Path, parked_leads: frozenset[str]) -> None:
        self._server = server
        self._home = home
        self._parked_leads = parked_leads
        self._incarnations: dict[str, str | None] = {}

    async def refresh(self) -> None:
        self._incarnations = await asyncio.to_thread(drain.incarnations, self._home, self.session_ids())

    def session_ids(self) -> tuple[str, ...]:
        return tuple(
            record.runtime.opened.metadata.session_id for record in self._server.controllers.records()
            if record.owns_runtime and record.runtime.opened is not None
        )

    def close_admission(self) -> None:
        hooks.close_admission()

    def reopen_admission(self) -> None:
        hooks.reopen_admission()

    def declined(self) -> str | None:
        return hooks.drain_declined()

    def inventory(self) -> tuple[lifecycle.RootDrain, ...] | None:
        server = self._server
        if hooks.admission_held():
            return None
        registry = server.connections
        clients = () if registry is None else registry.clients()
        if any(client._request is not None or client._control for client in clients):
            return None
        records = server.controllers.settled_sessions()
        if records is None:
            return None
        roots: dict[str, lifecycle.RootDrain] = {}
        for record in records:
            session_id = record.runtime.opened.metadata.session_id
            incarnation = self._incarnations.get(session_id)
            if incarnation is None or session_id in roots:
                return None
            kind = "parked_recoverable" if session_id in self._parked_leads else "finished"
            root = lifecycle.Root(session_id, incarnation)
            roots[session_id] = lifecycle.RootDrain(root, hooks.admission_closed(), True, True, (), kind)
        # No resident root is a positive snapshot: every record settled and none owns a session.
        return tuple(roots.values())


async def drain_serve(
    server: ZetaServer, *, attempt: lifecycle.Attempt, drain_deadline: float, park_deadline: float,
    recoverable: lifecycle.RecoverableStateCheck | None = None, parked_leads: Collection[str] = (),
) -> bool:
    """Run on the serve loop, not from a request. True means the ordinary close is under way."""
    home = server.home.resolve()
    return await host.drain_host(
        home=home, surface="serve", attempt=attempt, fence=_ServeFence(server, home, frozenset(parked_leads)),
        close=server.stop_requested.set, drain_deadline=drain_deadline, park_deadline=park_deadline,
        recoverable=recoverable,
    )


async def watch_upgrades(server: ZetaServer) -> asyncio.Task[None]:
    """At start, before clients: announce this host, then take part in upgrades of its home until close."""
    home = server.home.resolve()
    fence = _ServeFence(server, home, frozenset())

    async def drain(request: watch.Request) -> bool:
        return await drain_serve(server, attempt=request.attempt, drain_deadline=request.drain_deadline,
                                 park_deadline=request.park_deadline)

    try:
        published = await watch.announce(home, "serve", fence)
    except lifecycle._INVALID:
        published = None  # not an upgradable home (for example a shared one): the watch retries
    return asyncio.create_task(
        watch.watch(home=home, surface="serve", fence=fence, drain_host=drain, published=published))


async def reopen_root(server: ZetaServer, session_id: str) -> None:
    """Before listeners start: resume one proven root as a pair no client holds yet.

    The ordinary parking policy then keeps it while it holds work and closes it once idle.
    """
    with server.new_pair() as use:
        await use.runtime.resume_session(session_id)
        server.parking.leave(use.record, None)
