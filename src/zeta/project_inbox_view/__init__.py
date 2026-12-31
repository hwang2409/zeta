"""A consistent read of one project inbox that creates and changes nothing.

``zeta inbox``, bare ``/inbox``, and serve ``project_inbox`` use it. No lock, inbox
directory, or session metadata lock is created, and no claim is recovered. The
read retries while the inbox changes, like the serve state readers, and reports
busy instead of a torn view.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from ..project_inbox import (
    InboxBusyError,
    InboxError,
    _id,
    _InboxNotFound,
    _storage_errors,
)
from ..project_inbox_provenance import decorate
from ..project_inbox_retirement import logical_buckets
from ..state_snapshot import stamps

if TYPE_CHECKING:
    from ..project_inbox import ProjectInbox

_ATTEMPTS = 3


def snapshot(
    inbox: ProjectInbox, project_id: str, *, bodies: bool = True
) -> dict[str, list[dict[str, Any]]]:
    """``list()``'s decorated buckets for one canonical project id. ``bodies=False``
    keeps spilled bodies unresolved (metadata only)."""
    with _storage_errors():
        for _ in range(_ATTEMPTS):
            before = _stamp(inbox, project_id)
            try:
                result = _read_once(inbox, project_id, bodies=bodies)
            except (InboxError, OSError):
                if _stamp(inbox, project_id) == before:
                    raise
                continue
            if _stamp(inbox, project_id) == before:
                return result
        raise InboxBusyError("inbox changed during read; retry")


def visible_in_order(
    result: dict[str, list[dict[str, Any]]], session_id: str | None
) -> None:
    """``list()``'s session filter and per-status order, in place. Only messages to
    every session or to ``session_id`` stay. The order is deterministic, so tool
    pages are stable between calls."""
    if session_id is not None:
        session_id = _id(session_id, "session id")
        for status in ("new", "claimed", "done"):
            result[status] = [
                record
                for record in result[status]
                if record.get("to_session") in {None, session_id}
            ]
    for status, key in (("new", "created_at"), ("claimed", "claimed_at"), ("done", "done_at")):
        result[status].sort(key=lambda item, key=key: (item.get(key, ""), item.get("id", "")), reverse=status == "done")


def _stamp(inbox: ProjectInbox, project_id: str) -> object:
    """What the read depends on. Unlike ``state_generation`` it ignores the project
    directory's own mtime, which other domains' lock and link files change all the
    time while a session runs."""
    project = inbox.registry.root / project_id
    directory = project / "inbox"
    try:
        identity = os.stat(project, follow_symlinks=False).st_ino
    except FileNotFoundError:
        identity = None
    return (
        inbox.generation.project_generation(project_id),
        identity,
        stamps([project / "project.json", directory, directory / "delegations.json",
                *(directory / status for status in ("new", "claimed", "done", "bodies"))]),
    )


def _read_once(
    inbox: ProjectInbox, project_id: str, *, bodies: bool
) -> dict[str, list[dict[str, Any]]]:
    invalid: list[dict[str, str]] = []
    with inbox.registry.state_project_fd(project_id) as project_fd:
        try:
            with inbox._directory_handles(project_fd, create=False) as dirs:
                result = {
                    status: inbox._read_directory(
                        dirs[index], dirs[3], status=status, invalid=invalid,
                        resolve_body=bodies,
                    )
                    for index, status in enumerate(("new", "claimed", "done"))
                }
        except _InboxNotFound:
            return {"new": [], "claimed": [], "done": [], "invalid": []}
    logical_buckets(result)
    result["done"].sort(key=lambda item: item.get("done_at", ""), reverse=True)
    delegations = inbox._delegations(project_id)
    for status in ("new", "claimed", "done"):
        result[status] = [
            decorate(inbox.registry, project_id, item, delegations, inbox.sessions_root, snapshot=True)
            for item in result[status]
        ]
    result["invalid"] = invalid
    return result


__all__ = ["snapshot", "visible_in_order"]
