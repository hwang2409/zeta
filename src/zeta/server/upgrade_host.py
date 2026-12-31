"""Serve participation in a verified upgrade drain.

The drain holds every request that could start work (reads, approvals, and
aborts still pass), waits for a positive idle snapshot of every resident root,
and then takes the ordinary serve close. The CLI's post-close seam parks the
process. Any in-flight or held request, unsettled record, or running work is
not quiet, so the drain times out and reopens admission instead.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

from ..session_incarnation import current_owner
from ..upgrade import hooks, host, lifecycle

if TYPE_CHECKING:
    from .server import ZetaServer


class _ServeFence:
    def __init__(self, server: ZetaServer, home: Path, parked_leads: frozenset[str]) -> None:
        self._server = server
        self._home = home
        self._parked_leads = parked_leads

    def close_admission(self) -> None:
        hooks.close_admission()

    def reopen_admission(self) -> None:
        hooks.reopen_admission()

    def inventory(self) -> tuple[lifecycle.RootDrain, ...] | None:
        server = self._server
        if hooks.admission_held():
            return None
        registry = server.connections
        clients = () if registry is None else registry.clients()
        if any(client._request is not None or client._control for client in clients):
            return None
        roots: dict[str, lifecycle.RootDrain] = {}
        for record in server.controllers.records():
            if (
                record.closing or record.close_task is not None or record.uses or record.publishers
                or record.setup_by is not None or record.final_release is not None
                or any(claim.kind != "owner" for claim in record.presence.values())
                or record.control.holds_work()
            ):
                return None
            opened = record.runtime.opened
            if opened is None or not record.owns_runtime:
                continue  # the sessionless pair, or a runtime another host owns
            session_id = opened.metadata.session_id
            owner = current_owner(self._home, session_id)
            if owner is None or session_id in roots:
                return None
            kind = "parked_recoverable" if session_id in self._parked_leads else "finished"
            root = lifecycle.Root(session_id, owner.source_incarnation_id)
            roots[session_id] = lifecycle.RootDrain(root, True, True, True, (), kind)
        return tuple(roots.values()) or None


async def drain_serve(
    server: ZetaServer, *, attempt: lifecycle.Attempt, drain_deadline: float, park_deadline: float,
    recoverable: lifecycle.RecoverableStateCheck | None = None, parked_leads: Collection[str] = (),
) -> bool:
    """Run on the serve loop, not from a request. True means the ordinary close is under way."""
    home = server.home
    return await host.drain_host(
        home=home, surface="serve", attempt=attempt, fence=_ServeFence(server, home, frozenset(parked_leads)),
        close=server.request_stop, drain_deadline=drain_deadline, park_deadline=park_deadline,
        recoverable=recoverable,
    )
