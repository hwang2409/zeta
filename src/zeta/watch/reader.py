"""Authorized status reads for an exact durable watch owner, live or detached."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ..core.store._child_runs import child_run_segments, parse_child_run_id
from ..session_incarnation import current_owner
from ..storage_format import WriterLease
from .authority import WatchAccessRefused
from .ledger import Record
from .references import ResidentAcceptedSnapshot, TranscriptRevision, WatchOwner
from .service import WatchAccess, WatchService

if TYPE_CHECKING:
    from ..agent.background_owner import BackgroundAgentOwner
    from ..core.store import ConversationStore


def _store_matches_owner(
    candidate: ConversationStore | None, session_id: str, segments: tuple[int, ...],
) -> bool:
    if candidate is None or getattr(candidate, "_closed", False):
        return False
    session_dir = getattr(candidate, "session_dir", None)
    if session_dir is None:
        return False
    expected_tail = (session_id, *(part for segment in segments for part in ("agents", str(segment))))
    return session_dir.parts[-len(expected_tail):] == expected_tail


def _resident_store(
    store: ConversationStore,
    session_id: str,
    run_id: str | None,
    owner: BackgroundAgentOwner | None,
) -> ConversationStore | None:
    """Locate the exact in-memory resident store for ``(session_id, run_id)`` without I/O."""
    segments = child_run_segments(session_id, run_id)
    candidates: list[ConversationStore | None] = []
    if owner is not None:
        if run_id is None:
            candidates.append(getattr(owner, "notification_store", None))
        else:
            child_loop = owner.loop_for_run(run_id)
            if child_loop is not None:
                candidates.append(getattr(child_loop, "store", None))
            store_for_run = getattr(owner, "store_for_run", None)
            if store_for_run is not None:
                candidates.append(store_for_run(run_id))
    candidates.append(store)
    for candidate in candidates:
        if _store_matches_owner(candidate, session_id, segments):
            return candidate
    return None


def _resident_snapshot(store: ConversationStore | None) -> ResidentAcceptedSnapshot | None:
    """Capture an immutable fold snapshot and its exact synchronized log revision."""
    if store is None or getattr(store, "_closed", False):
        return None
    directory_identity = getattr(store, "directory_identity", None)
    log_identity = getattr(store, "_log_identity", None)
    log_offset = getattr(store, "_log_offset", None)
    log_mtime_ns = getattr(store, "_log_mtime_ns", None)
    prefix_fingerprint = getattr(store, "_log_prefix_fingerprint", None)
    if (
        directory_identity is None
        or log_identity is None
        or log_offset is None
        or log_mtime_ns is None
        or prefix_fingerprint is None
    ):
        return None
    revision = TranscriptRevision(
        directory_identity=directory_identity,
        log_identity=log_identity,
        log_offset=log_offset,
        log_mtime_ns=log_mtime_ns,
        prefix_fingerprint=prefix_fingerprint,
    )
    return ResidentAcceptedSnapshot(
        revision=revision,
        accepted=frozenset(store.delivery_fold.watch_results),
    )


async def list_watches(
    store: ConversationStore,
    session_id: str,
    run_id: str | None,
    *,
    caller_run_id: str | None = None,
    owner: BackgroundAgentOwner | None = None,
) -> tuple[dict[str, Any], ...]:
    """List status only. Never start a consumer or expose evidence or grants."""
    if not store.child_park_enabled:
        raise WatchAccessRefused("watches are unavailable for this session")
    if run_id is not None:
        parse_child_run_id(session_id, run_id)
    if (
        caller_run_id is not None
        and run_id != caller_run_id
        and (run_id is None or not WatchAccess.for_owner(session_id, caller_run_id).can_read_child(run_id))
    ):
        raise WatchAccessRefused("watch owner is unavailable")
    resident = _resident_snapshot(_resident_store(store, session_id, run_id, owner))

    def read() -> tuple[dict[str, Any], ...]:
        # Keep the lease until the worker finishes, even if its caller is canceled.
        with store._storage_lease.retain() as lease:
            return _project_owner(lease, session_id, run_id, resident=resident)

    return await asyncio.to_thread(read)


def _project_owner(
    lease: WriterLease,
    session_id: str,
    run_id: str | None,
    *,
    resident: ResidentAcceptedSnapshot | None = None,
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
        accepted = owner.accepted_watch_ids(lease, resident=resident) if any(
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
