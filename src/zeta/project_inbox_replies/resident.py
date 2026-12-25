"""Durable inbox transitions for resident terminal replies."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from ..core.session_files import reference_publication
from ..project_inbox import (
    DONE_HISTORY_LIMIT,
    RELAY_ORIGIN,
    InboxError,
    ProjectInbox,
    _id,
    _now,
)


def claim_resident_replies(
    inbox: ProjectInbox, project_id: str, session_id: str, outcomes: Mapping[str, str],
) -> frozenset[str]:
    """Claim durable terminal intents; return IDs with an exact existing done record."""
    session_id = _id(session_id, "session id")
    with reference_publication(
        inbox.registry.root.parent,
        inbox.registry._storage_lease,
        referenced_ids=(session_id,),
    ), inbox._action_rows(project_id) as (dirs, proof):
        records = _resident_reply_records(inbox, dirs, proof, session_id, outcomes)
        pending = {
            name: dict(record, claimer_session=session_id, claimed_at=_now())
            for name, (status, record) in records.items() if status == "new"
        }
        if pending:
            inbox.generation.advance(dirs[5])
            _publish_and_move(inbox, dirs[0], dirs[1], pending)
        return frozenset(name[:-5] for name, (status, _) in records.items() if status == "done")


def complete_resident_replies(
    inbox: ProjectInbox, project_id: str, session_id: str, outcomes: Mapping[str, str],
) -> None:
    """Make a bounded batch of accepted relay replies durable before ledger retirement."""
    session_id = _id(session_id, "session id")
    with inbox._action_rows(project_id) as (dirs, proof):
        records = _resident_reply_records(inbox, dirs, proof, session_id, outcomes)
        if any(status == "new" for status, _ in records.values()):
            raise InboxError("accepted resident reply has no claimed or done record")
        pending = {
            name: dict(record, outcome=outcomes[name[:-5]], reply=None, reply_id=None, done_at=_now())
            for name, (status, record) in records.items() if status == "claimed"
        }
        _, claimed_fd, done_fd, bodies_fd = dirs[:4]
        if pending:
            inbox.generation.advance(dirs[5])
            _publish_and_move(inbox, claimed_fd, done_fd, pending)
        else:
            # An earlier batch might have stopped between rename and fsync.
            os.fsync(done_fd)
            os.fsync(claimed_fd)
        # This chunk can restart with every member still in the ledger.
        # Never prune its proof, even if a clock change aged a done row.
        inbox._prune_done(done_fd, bodies_fd, keep=set(records), proof=proof, dirs=dirs)


def _resident_reply_records(
    inbox: ProjectInbox, dirs: tuple[int, int, int, int, int, int], proof, session_id: str, outcomes: Mapping[str, str],
) -> dict[str, tuple[str, dict[str, Any]]]:
    if not 0 < len(outcomes) <= DONE_HISTORY_LIMIT:
        raise ValueError("resident reply batch exceeds inbox history capacity")
    records = {}
    for aid, outcome in outcomes.items():
        name = f"{_id(aid)}.json"
        for fd, status in zip(dirs[:3], ("new", "claimed", "done"), strict=True):
            try:
                record = inbox._read_record(fd, name, dirs[3], resolve_body=False)
            except FileNotFoundError:
                continue
            if (record["origin"] != RELAY_ORIGIN and not proof.reserved(record)
                    or not proof.allows(inbox, dirs, record) or record.get("to_session") != session_id):
                raise InboxError("resident reply has conflicting origin or target")
            if status != "new" and record.get("claimer_session") != session_id:
                raise InboxError("resident reply has conflicting claimer")
            if status == "done" and (
                record.get("outcome") != outcome
                or record.get("reply") is not None
                or record.get("reply_id") is not None
            ):
                raise InboxError("resident reply has conflicting completed result")
            records[name] = (status, record)
            break
        else:
            raise InboxError("resident reply is missing from inbox")
    return records


def _publish_and_move(
    inbox: ProjectInbox, src_fd: int, dst_fd: int, records: Mapping[str, dict[str, Any]],
) -> None:
    for name, record in records.items():
        inbox._publish_record(src_fd, name, record, sync_directory=False)
    # Each replacement fsyncs its file. Make all source entries durable
    # before moving them, and persist the destination before the removals.
    os.fsync(src_fd)
    for name in records:
        os.rename(name, name, src_dir_fd=src_fd, dst_dir_fd=dst_fd)
    os.fsync(dst_fd)
    os.fsync(src_fd)
