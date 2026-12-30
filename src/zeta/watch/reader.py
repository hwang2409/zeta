"""Authorized status reads for an exact durable watch owner, live or detached."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ..session_incarnation import current_owner
from ..storage_format import WriterLease
from .authority import WatchAccessRefused
from .ledger import Record
from .references import WatchOwner
from .service import WatchAccess, WatchService

if TYPE_CHECKING:
    from ..core.store import ConversationStore


async def list_watches(
    store: ConversationStore, session_id: str, run_id: str | None,
) -> tuple[dict[str, Any], ...]:
    """List status only. Never start a consumer or expose evidence or grants."""
    if not store.child_park_enabled:
        raise WatchAccessRefused("watches are unavailable for this session")

    def read() -> tuple[dict[str, Any], ...]:
        # Keep the lease until the worker finishes, even if its caller is canceled.
        with store._storage_lease.retain() as lease:
            return _project_owner(lease, session_id, run_id)

    return await asyncio.to_thread(read)


def _project_owner(
    lease: WriterLease, session_id: str, run_id: str | None,
) -> tuple[dict[str, Any], ...]:
    root = current_owner(lease.home, session_id)
    if root is None:
        raise WatchAccessRefused("watch owner is unavailable")
    owner = WatchOwner(root, run_id)
    access = WatchAccess.for_owner(session_id, run_id)
    try:
        rows = WatchService(lease, owner, access).list()
        # Refusals are durable in the ledger; acceptance is committed to the
        # owner's transcript. Read the latter only for evidence awaiting admission.
        accepted = owner.accepted_watch_ids(lease) if any(
            row.state == "settled" and row.spec["selector"] != "child" and row.admission is None
            for row in rows
        ) else frozenset()
    except FileNotFoundError as exc:
        raise WatchAccessRefused("watch owner is unavailable") from exc
    return tuple(watch_status(row, accepted=row.watch_id in accepted) for row in rows)


def watch_status(row: Record, *, accepted: bool = False) -> dict[str, Any]:
    value = {"watch_id": row.watch_id, "state": row.state, "spec": row.spec}
    if row.spec["selector"] != "child" and row.state == "settled":
        value["state"] = row.admission or ("accepted" if accepted else "awaiting_admission")
        if accepted:
            value["result_id"] = row.watch_id
    return value
