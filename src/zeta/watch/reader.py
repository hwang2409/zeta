"""Authorized status reads for an exact durable watch owner, live or detached."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ..session_incarnation import current_owner
from ..storage_format import WriterLease
from .authority import WatchAccessRefused
from .effects import WatchEffects
from .ledger import Record
from .references import WatchOwner
from .service import WatchAccess, WatchService

if TYPE_CHECKING:
    from ..core.store import ConversationStore


async def list_watches(
    store: ConversationStore, session_id: str, run_id: str | None, *, effects: WatchEffects | None = None,
) -> tuple[dict[str, Any], ...]:
    """Read the exact owner without starting a consumer; effects require protected ingress."""
    if not store.child_park_enabled:
        raise WatchAccessRefused("watches are unavailable for this session")

    def read() -> tuple[dict[str, Any], ...]:
        # Keep the lease until the worker finishes, even if its caller is canceled.
        with store._storage_lease.retain() as lease:
            return _project_owner(lease, session_id, run_id, effects=effects)

    return await asyncio.to_thread(read)


def _project_owner(
    lease: WriterLease, session_id: str, run_id: str | None, *, effects: WatchEffects | None = None,
) -> tuple[dict[str, Any], ...]:
    root = current_owner(lease.home, session_id)
    if root is None:
        raise WatchAccessRefused("watch owner is unavailable")
    owner = WatchOwner(root, run_id)
    access = WatchAccess.for_owner(session_id, run_id)
    try:
        service = WatchService(lease, owner, access, effects)
        accepted = owner.accepted_watch_ids(lease) if effects is not None else frozenset()

        def render(row: Record, status: str | None) -> dict[str, Any]:
            if status is not None:
                return {"watch_id": row.watch_id, "state": status, "spec": row.spec}
            value = watch_status(row, accepted=row.watch_id in accepted)
            if effects is not None and row.spec["selector"] != "child" and row.result is not None:
                value["result"] = row.result
            return value

        return service.project(render)
    except FileNotFoundError as exc:
        raise WatchAccessRefused("watch owner is unavailable") from exc


def watch_status(row: Record, *, accepted: bool = False) -> dict[str, Any]:
    value = {"watch_id": row.watch_id, "state": row.state, "spec": row.spec}
    if row.spec["selector"] != "child" and row.state == "settled":
        value["state"] = row.admission or ("accepted" if accepted else "awaiting_admission")
        if accepted:
            value["result_id"] = row.watch_id
    return value
