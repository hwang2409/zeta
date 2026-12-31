"""Operator maintenance of a project inbox: preview rows, then retire named ones.

Retirement is explicit and exact. A preview shows each ``new`` row with the one
action it allows and an opaque token bound to the project, the action, and the
row's immutable content. Apply names rows with their tokens and records a typed
disposition on the same row, then moves it to ``done``. The retired row stays
there for the life of the project as the replay fence for its id: count pruning
and session retention never remove it, and a send that repeats it is reported as
not delivered instead of being published again.

No row is retargeted or resent. A new instruction is a new message.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from ..project_inbox import (
    AGENT_ORIGIN,
    LEGACY_LOCAL_ORIGIN,
    RELAY_ORIGIN,
    USER_ORIGIN,
    InboxError,
    _id,
    _now,
    _text,
)
from ..project_inbox_provenance import decorate, is_trusted
from ..state_snapshot import timestamp_ns
from ..storage_format import FEATURE_EPOCHS, StorageFeature, feature_enabled
from . import disposition

if TYPE_CHECKING:
    from ..project_inbox import ProjectInbox

PREVIEW_PAGE = 50
APPLY_LIMIT = 20
REASON_LIMIT = 500
ACTIONS: Mapping[str, str] = {"retire-exact": "undeliverable", "discard-info": "discarded"}
_IMMUTABLE = (
    "schema_version", "id", "origin", "from", "to_project", "to_session", "kind",
    "title", "body", "in_reply_to", "created_at",
)


def row_token(project_id: str, action: str, record: Mapping[str, Any]) -> str:
    """Bind one apply to the project, the action, and the row it previewed."""
    payload = json.dumps(
        [project_id, action, {field: record.get(field) for field in _IMMUTABLE}],
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def _recipient(inbox: ProjectInbox, session_id: str) -> str:
    """``absent`` only when the session directory positively does not exist."""
    try:
        os.lstat(inbox.sessions_root / session_id)
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unknown"
    return "present"


def eligibility(
    inbox: ProjectInbox, project_id: str, record: Mapping[str, Any]
) -> tuple[str | None, str | None, str | None]:
    """Return ``(action, refusal, recipient)`` for one decorated ``new`` row."""
    origin = record.get("origin")
    target = record.get("to_session")
    if origin == RELAY_ORIGIN:
        return None, "relay messages keep relay authority; they are not retired here", None
    if target is not None:
        if origin not in {AGENT_ORIGIN, USER_ORIGIN, LEGACY_LOCAL_ORIGIN}:
            return None, "unknown message origin", None
        recipient = _recipient(inbox, target)
        if recipient == "present":
            return None, "the recipient session exists (it may be parked); it still receives this message", recipient
        if recipient == "unknown":
            return None, "the recipient session could not be checked", recipient
        return "retire-exact", None, recipient
    if (
        origin == AGENT_ORIGIN
        and record.get("kind") == "info"
        and record.get("in_reply_to") is None
        and record.get("author") == "agent"
        and not is_trusted(dict(record))
    ):
        return "discard-info", None, None
    return None, "project work addressed to every session stays deliverable", None


def preview(inbox: ProjectInbox, project_id: str, *, offset: int = 0) -> dict[str, Any]:
    """One page of ``new`` rows with their allowed action; no body is read."""
    if type(offset) is not int or offset < 0:
        raise InboxError("offset must be a nonnegative integer")
    rows = sorted(
        inbox.snapshot(project_id, bodies=False)["new"],
        key=lambda record: (str(record.get("created_at")), record["id"]),
    )
    now_ns = time.time_ns()
    page = []
    for record in rows[offset : offset + PREVIEW_PAGE]:
        action, refusal, recipient = eligibility(inbox, project_id, record)
        try:
            age = max(0, (now_ns - timestamp_ns(record["created_at"])) // 1_000_000_000)
        except (TypeError, ValueError):
            age = None
        page.append({
            "id": record["id"],
            "created_at": record["created_at"],
            "age_seconds": age,
            "kind": record["kind"],
            "origin": record.get("origin"),
            "authority": record.get("authority"),
            "from": {"project": record["from"]["project"], "session": record["from"]["session"]},
            "to_session": record.get("to_session"),
            "in_reply_to": record.get("in_reply_to"),
            "title": record["title"][:200],
            "recipient": recipient,
            "action": action,
            "refusal": refusal,
            "token": row_token(project_id, action, record) if action is not None else None,
        })
    next_offset = offset + len(page)
    return {
        "project_id": project_id,
        "rows": page,
        "offset": offset,
        "next_offset": next_offset if next_offset < len(rows) else None,
        "total": len(rows),
    }


def _validated(
    action: str, items: Iterable[tuple[str, str]], reason: str, retired_session: str | None,
) -> tuple[list[tuple[str, str]], str, str | None]:
    if action not in ACTIONS:
        raise InboxError(f"action must be one of: {', '.join(ACTIONS)}")
    named = [(_id(message_id), token) for message_id, token in items]
    if not 1 <= len(named) <= APPLY_LIMIT:
        raise InboxError(f"name 1 to {APPLY_LIMIT} rows")
    if len({message_id for message_id, _ in named}) != len(named):
        raise InboxError("each row may be named once")
    reason = _text(reason.strip(), "reason")
    if len(reason) > REASON_LIMIT:
        raise InboxError(f"reason is longer than {REASON_LIMIT} characters")
    if action == "retire-exact":
        if retired_session is None:
            raise InboxError("retire-exact needs --retired-session: the full id of the session that is gone")
        retired_session = _id(retired_session, "retired session id")
    elif retired_session is not None:
        raise InboxError("--retired-session applies only to retire-exact")
    return named, reason, retired_session


def apply(
    inbox: ProjectInbox,
    project_id: str,
    *,
    action: str,
    items: Iterable[tuple[str, str]],
    reason: str,
    retired_session: str | None = None,
) -> list[dict[str, str]]:
    """Retire each named ``new`` row whose token still matches; one result per id."""
    named, reason, retired_session = _validated(action, items, reason, retired_session)
    if not feature_enabled(inbox.observed_epoch, StorageFeature.INBOX_RETIREMENT):
        raise InboxError(
            "inbox maintenance requires stored-format epoch "
            f"{FEATURE_EPOCHS[StorageFeature.INBOX_RETIREMENT]}; run zeta storage-format advance"
        )
    wanted = ACTIONS[action]
    results: list[dict[str, str]] = []
    with inbox._directories(project_id, create=True) as dirs:
        new_fd, claimed_fd, done_fd, bodies_fd = dirs[:4]
        delegations = inbox._delegations(project_id)
        for message_id, token in named:
            name = f"{message_id}.json"
            found = None
            for status, fd in (("new", new_fd), ("claimed", claimed_fd), ("done", done_fd)):
                try:
                    found = status, inbox._read_record(fd, name, bodies_fd, resolve_body=False)
                except FileNotFoundError:
                    continue
                break
            if found is None:
                results.append({"id": message_id, "result": "refused", "detail": "not found"})
                continue
            status, record = found
            current = disposition(record)
            if current is not None:
                if current != wanted:
                    results.append({"id": message_id, "result": "conflict", "detail": f"already {current}"})
                elif status == "new":
                    # A retirement committed at the source; finish its move.
                    inbox._publish_and_move(new_fd, done_fd, {name: record})
                    results.append({"id": message_id, "result": "applied", "detail": wanted})
                else:
                    results.append({"id": message_id, "result": "already_applied", "detail": wanted})
                continue
            if status != "new":
                results.append({"id": message_id, "result": "refused", "detail": f"message is {status}"})
                continue
            # A snapshot decoration takes no session lock while the inbox lock is held.
            decorated = decorate(
                inbox.registry, project_id, record, delegations, inbox.sessions_root, snapshot=True
            )
            allowed, refusal, _ = eligibility(inbox, project_id, decorated)
            if allowed != action:
                results.append({
                    "id": message_id, "result": "refused",
                    "detail": refusal or f"this row allows {allowed}, not {action}",
                })
                continue
            if action == "retire-exact" and record.get("to_session") != retired_session:
                results.append({
                    "id": message_id, "result": "refused",
                    "detail": "the row is addressed to another session than --retired-session",
                })
                continue
            if token != row_token(project_id, action, decorated):
                results.append({"id": message_id, "result": "conflict", "detail": "the row changed since preview"})
                continue
            retired = dict(record, disposition=wanted, retire_reason=reason, done_at=_now())
            inbox.generation.advance(dirs[5])
            # The source write commits the retirement; the move only files it, and a
            # repeated apply finishes an interrupted move.
            inbox._publish_and_move(new_fd, done_fd, {name: retired})
            results.append({"id": message_id, "result": "applied", "detail": wanted})
    return results


__all__ = ["ACTIONS", "APPLY_LIMIT", "PREVIEW_PAGE", "apply", "eligibility", "preview", "row_token"]
