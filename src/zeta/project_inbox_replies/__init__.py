"""Inbox reply-candidate snapshots and cached candidate extraction."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..project_inbox import RELAY_ORIGIN, InboxError, _id
from ..project_inbox_provenance import decorate
from ..project_inbox_retirement import disposition
from ..relay.message import is_timestamp
from ..state_snapshot import timestamp_ns

if TYPE_CHECKING:
    from ..project_inbox import InboxMessageSender, ProjectInbox


@dataclass(frozen=True, slots=True)
class ReplyCandidate:
    """Metadata of one inbox message that names an attention item; no body."""

    message_id: str
    in_reply_to: str
    created_at: str
    status: str
    author: str | None
    origin: str
    from_project: str
    from_session: str
    to_session: str | None

    @property
    def is_user(self) -> bool:
        """Only a local user send closes an item; relay and every agent send do not."""
        return self.author == "user"

    @property
    def via(self) -> str:
        return "relay" if self.origin == RELAY_ORIGIN else "inbox"


@dataclass(frozen=True, slots=True)
class InboxSnapshot:
    messages: tuple[InboxMessageSender, ...]
    candidates: tuple[ReplyCandidate, ...]


def poll_snapshot(
    inbox: ProjectInbox,
    project: str,
    *,
    session_id: str | None = None,
    known: dict[tuple[str, str], ReplyCandidate | None] | None = None,
) -> InboxSnapshot:
    """New-message senders for a session plus every reply candidate, without bodies.

    Candidates come from new (any recipient), claimed, and done. `known` caches
    claimed and done records by name: they never change while they stay there.
    """
    target = inbox._resolve_project(project)
    inbox._ensure_directories(target.project_id)
    invalid: list[dict[str, str]] = []
    known = {} if known is None else known
    with inbox._directories(target.project_id, create=True) as dirs:
        inbox._recover_stale(
            *dirs[:3], bodies_fd=dirs[3], inbox_fd=dirs[5], invalid=invalid
        )
        records = [
            record
            for record in inbox._read_directory(
                dirs[0], dirs[3], status="new", invalid=invalid, resolve_body=False
            )
            if disposition(record) is None  # retired: never delivered or routed
        ]
        delegations = functools.cache(lambda: inbox._delegations(target.project_id))
        candidates = [
            _reply_candidate(inbox, target.project_id, "new", record, delegations)
            for record in records
        ]
        candidates += _cached_reply_candidates(inbox, dirs, known, target.project_id, delegations)
    if session_id is not None:
        session_id = _id(session_id, "session id")
        records = [
            record
            for record in records
            if record.get("to_session") in {None, session_id}
        ]
    return InboxSnapshot(
        tuple(
            {"message_id": record["id"], "sender": {
                "project": record["from"]["project"], "session": record["from"]["session"],
            }}
            for record in records
        ),
        # Route in arrival order: the first user reply wins, the newest is kept.
        tuple(sorted(
            (candidate for candidate in candidates if candidate is not None),
            key=lambda candidate: (timestamp_ns(candidate.created_at), candidate.message_id),
        )),
    )


def _cached_reply_candidates(
    inbox: ProjectInbox,
    dirs: tuple[int, ...],
    known: dict[tuple[str, str], ReplyCandidate | None],
    project_id: str,
    delegations: Callable[[], set[tuple[str, str]]],
) -> list[ReplyCandidate | None]:
    """Claimed and done candidates; read each record once, while it stays there."""
    candidates: list[ReplyCandidate | None] = []
    listed = set()
    for index, status in ((1, "claimed"), (2, "done")):
        for name in sorted(os.listdir(dirs[index])):
            listed.add((status, name))
            if (status, name) not in known:
                try:
                    record = inbox._read_record(dirs[index], name, dirs[3], resolve_body=False)
                except FileNotFoundError:
                    continue
                except InboxError:
                    record = None
                known[(status, name)] = record and _reply_candidate(
                    inbox, project_id, status, record, delegations
                )
            candidates.append(known[(status, name)])
    for key in set(known) - listed:
        del known[key]
    return candidates


def _reply_candidate(
    inbox: ProjectInbox,
    project_id: str,
    status: str,
    record: dict[str, Any],
    delegations: Callable[[], set[tuple[str, str]]],
) -> ReplyCandidate | None:
    in_reply_to = record.get("in_reply_to")
    # Without a valid time the reply has no place in arrival order. A retired reply
    # was never delivered, so it closes nothing.
    if in_reply_to is None or disposition(record) is not None or not is_timestamp(record["created_at"]):
        return None
    decorated = decorate(inbox.registry, project_id, record, delegations(), inbox.sessions_root)
    return ReplyCandidate(
        message_id=record["id"],
        in_reply_to=in_reply_to,
        created_at=record["created_at"],
        status=status,
        author=decorated.get("author"),
        origin=record["origin"],
        from_project=record["from"]["project"],
        from_session=record["from"]["session"],
        to_session=record.get("to_session"),
    )


__all__ = ["InboxSnapshot", "ReplyCandidate", "poll_snapshot"]
