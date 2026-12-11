"""Render and select durable notifications for one admitted request."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from heapq import nsmallest
from typing import TYPE_CHECKING

from ..core.checkpoints import ConversationEntry
from ..project_inbox_sent.notifications import project_inbox_notification
from ..protocol.terminal_error import read_terminal_error
from ..protocol.types import (
    Message,
    MessageRole,
    TextContent,
    harness_notice,
    is_passive_harness_message,
)
from .receipt import agent_output_pointer

if TYPE_CHECKING:
    from ..core.store import ConversationStore
    from ..core.store._delivery_fold import DeliveryFold

type JSONValue = (
    None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
)

def notification_batch_id(
    notifications: Sequence[Mapping[str, JSONValue]], notification_ids: Sequence[str]
) -> str:
    """Return the stable identity for one represented notification batch."""

    payload = {
        "version": 1,
        "notification_ids": list(notification_ids),
        "notifications": list(notifications),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

def _message_notification_ids(message: Message) -> frozenset[str]:
    identity = message.metadata.get("zeta.step_delivery")
    if not isinstance(identity, Mapping):
        return frozenset()
    ids = identity.get("notification_ids")
    if not isinstance(ids, list) or any(type(item) is not str for item in ids):
        return frozenset()
    return frozenset(ids)

UPDATE_DIGEST_INTERVAL = timedelta(minutes=10)
_UPDATE_DIGEST_HEADER = "Ordinary child updates"
_PREPARED_HEADER = re.compile(
    rf"{_UPDATE_DIGEST_HEADER} \(prepared (\d{{4}}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{{3}}Z)\):",
    re.ASCII,
)
_NOTIFICATION_PREAMBLE = (
    "Background updates only. One line per new child completion or failure: "
    "acknowledge or act before the user request unless no reply is needed. "
    "Other updates only if relevant."
)


@dataclass(slots=True)
class _UpdateGroup:
    oldest_seq: int
    newest: ConversationEntry
    entries: list[ConversationEntry]


def _update_groups(
    fold: DeliveryFold, handles: set[str] | None = None,
) -> tuple[list[_UpdateGroup], list[ConversationEntry]]:
    groups: dict[str, _UpdateGroup] = {}
    for entry in fold.active_ordinary_updates.values():
        handle = entry.data["child_instance_id"]
        if handles is not None and handle not in handles:
            continue
        group = groups.get(handle)
        if group is None:
            groups[handle] = _UpdateGroup(entry.seq, entry, [entry])
        else:
            # Fold insertion order is row order, including for acknowledgement.
            group.entries.append(entry)
            group.newest = entry
    changed = []
    cleanup = []
    for handle, group in groups.items():
        if group.newest.data["text"] == fold.last_digested_update_by_child.get(handle):
            cleanup.extend(group.entries)
        else:
            changed.append((handle, group))
    oldest = nsmallest(3, changed, key=lambda item: (item[1].oldest_seq, item[0]))
    return [group for _, group in oldest], cleanup


def _one_line(value: str, limit: int) -> str:
    line = " ".join(value.split())
    return line if len(line) <= limit else line[:limit - 1] + "…"


def _update_line(group: _UpdateGroup) -> str:
    from .conversation_channel import child_note_prefix, child_stalled_prefix

    data = group.newest.data
    handle = data["child_instance_id"]
    prefix = f"{_one_line(handle, 48)} · {_one_line(data['description'], 48)}: "
    text = data["text"].removeprefix(child_note_prefix(handle, "note"))
    text = text.removeprefix(child_stalled_prefix(handle))
    return prefix + _one_line(text, 200 - len(prefix))


def status_update_digest(fold: DeliveryFold, handles: set[str]) -> str:
    groups, _ = _update_groups(fold, handles)
    if not groups:
        return ""
    return "\n" + "\n".join([f"{_UPDATE_DIGEST_HEADER}:", *map(_update_line, groups)])


def _digest_marker(message: Message) -> tuple[datetime, str, TextContent] | None:
    if (
        message.role is not MessageRole.SYSTEM
        or not is_passive_harness_message(message)
        or message.metadata.get("zeta_event") != "agent_notifications"
        or message.metadata.get("zeta.notice_visible") is not False
        or not _message_notification_ids(message)
    ):
        return None
    # The header must directly follow the one-line priority JSON, not occur
    # inside a child note, another event, or the attached turn context.
    for block in message.content:
        if not isinstance(block, TextContent):
            continue
        prefix, sep, tail = block.text.partition(
            f"[zeta] background update: {_NOTIFICATION_PREAMBLE}\n"
        )
        payload, newline, body = tail.partition("\n")
        header, _, lines = body.partition("\n")
        match = _PREPARED_HEADER.fullmatch(header)
        if sep and payload.startswith("[") and payload.endswith("]") and newline and lines and match:
            try:
                return datetime.fromisoformat(match[1]), prefix + sep + payload, block
            except ValueError:
                return None
    return None


def update_digest_prepared_at(message: Message) -> datetime | None:
    marker = _digest_marker(message)
    return marker[0] if marker else None


def without_delivered_update_digest(message: Message) -> Message | None:
    """Keep historical priority content, but send digest lines only when staged."""
    marker = _digest_marker(message)
    if marker is None:
        return message
    _, text, block = marker
    if not message.metadata.get("notifications") and message.metadata.get("turn_context") is not True:
        return None
    return replace(message, content=[TextContent(text) if item is block else item for item in message.content])


def _update_digest_now() -> datetime:
    return datetime.now(UTC)


def _bounded_text(value: object, limit: int) -> str:
    return str(value or "")[:limit]

def _notification_digest(entry: ConversationEntry) -> dict[str, JSONValue]:
    data = project_inbox_notification(entry.data)
    report = data.get("report")
    report_data = report if isinstance(report, Mapping) else {}
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    child_id = _bounded_text(data.get("child_instance_id"), 80)
    child_path = _bounded_text(data.get("child_session_path"), 200)
    result: dict[str, JSONValue] = {
        "notification_id": entry.id[:64],
        "seq": str(entry.seq)[:64],
        "kind": _bounded_text(data.get("kind", "agent_completion"), 32),
        "child_instance_id": child_id,
        "description": _bounded_text(data.get("description"), 120),
        "status": _bounded_text(data.get("status"), 32),
        "report_status": _bounded_text(report_data.get("status"), 32),
        "verdict": _bounded_text(report_data.get("verdict"), 32),
        "head_sha": _bounded_text(report_data.get("head_sha"), 40),
        "summary": _bounded_text(report_data.get("summary", data.get("text", "")), 256),
        "error": data.get("error") is True,
        "canceled": data.get("canceled") is True,
        "source_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    if child_id:
        result["full_output"] = agent_output_pointer(child_id)
    if child_path:
        result["child_transcript"] = child_path
    pr_number = report_data.get("pr_number", data.get("pr_number"))
    if pr_number is not None:
        result["pr_number"] = _bounded_text(pr_number, 10)
    return result


def _notification_payload(
    entry: ConversationEntry, *, digest: bool
) -> dict[str, JSONValue]:
    data = entry.data
    kind = data.get("kind", "agent_completion")
    if kind == "agent_completion":
        # Project only the model delivery. The notification row still feeds the
        # TUI and serve, and the child transcript owns the full report.
        handle = data["child_instance_id"]
        error = read_terminal_error(data.get("terminal_error"))
        summary = error["message"] if error else data.get("summary", data["text"])
        return {
            "notification_id": entry.id,
            "kind": kind,
            "child_instance_id": handle,
            "description": _bounded_text(data.get("description"), 120),
            "status": data["status"],
            "report_status": data.get("report_status"),
            "verdict": data.get("verdict"),
            "head_sha": data.get("head_sha"),
            "summary": " ".join(summary.split())[:300],
            "full_output": f"agent_output {handle}",
        }
    if digest:
        return _notification_digest(entry)
    return {
        "notification_id": entry.id,
        "kind": kind,
        **project_inbox_notification(data),
    }


def _notification_message(
    entries: Sequence[ConversationEntry],
    *,
    digest: bool = False,
) -> Message:
    payload = [_notification_payload(entry, digest=digest) for entry in entries]
    ids = [entry.id for entry in entries]
    identity = {
        "version": 1,
        "batch_id": notification_batch_id(payload, ids),
        "notification_ids": ids,
    }
    text = _NOTIFICATION_PREAMBLE + "\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return harness_notice(
        "background update",
        text,
        event="agent_notifications",
        metadata={
            "notifications": payload,
            "zeta.step_delivery": identity,
        },
        visible=False,
    )

def _select_notification_delivery(
    store: ConversationStore,
    pending: Sequence[ConversationEntry],
    notification_budget: int | None,
    token_counter: Callable[[Sequence[Message]], int] | None,
    include_update_digest: bool,
) -> tuple[list[ConversationEntry], Message | None, bool]:
    fold = store.delivery_fold
    if notification_budget != 0:
        persisted = _reuse_persisted_notification_delivery(
            fold, pending, notification_budget, token_counter, include_update_digest,
        )
        if persisted is not None:
            return persisted
    selected, message = _largest_fitting_notification_delivery(
        pending, notification_budget, token_counter,
    )
    if not include_update_digest or not fold.active_ordinary_updates:
        return selected, message, False
    updates, cleanup = _update_groups(fold)
    if notification_budget != 0 and updates and len(selected) == len(pending):
        now = _update_digest_now()
        if fold.last_digest_at is None or now >= fold.last_digest_at + UPDATE_DIGEST_INTERVAL:
            represented = [*selected, *(entry for group in updates for entry in group.entries), *cleanup]
            combined = _append_update_digest(message or _notification_message(()), represented, updates, now)
            if _notification_fits(combined, notification_budget, token_counter):
                return represented, combined, False
    # Duplicate cleanup spends no context, including when no notice fits.
    return [*selected, *cleanup], message, False


def _append_update_digest(
    message: Message,
    represented: Sequence[ConversationEntry],
    updates: Sequence[_UpdateGroup],
    now: datetime,
) -> Message:
    ids = [entry.id for entry in represented]
    payload = message.metadata["notifications"]
    timestamp = now.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    section = "\n".join([f"{_UPDATE_DIGEST_HEADER} (prepared {timestamp}):", *map(_update_line, updates)])
    return replace(
        message,
        content=[TextContent(f"{message.content[0].text}\n{section}")],
        metadata={
            **message.metadata,
            "zeta.step_delivery": {
                "version": 1,
                "batch_id": notification_batch_id(payload, ids),
                "notification_ids": ids,
            },
        },
    )


def _reuse_persisted_notification_delivery(
    fold: DeliveryFold,
    pending: Sequence[ConversationEntry],
    notification_budget: int | None,
    token_counter: Callable[[Sequence[Message]], int] | None,
    include_update_digest: bool,
) -> tuple[list[ConversationEntry], Message, bool] | None:
    persisted = fold.delivery_message
    if persisted is None:
        return None
    represented = _message_notification_ids(persisted)
    active = fold.active_notifications
    if not represented or not represented.issubset(active):
        return None
    if any(entry_id in fold.active_ordinary_updates for entry_id in represented):
        if not include_update_digest or update_digest_prepared_at(persisted) is None:
            return None
        # Preserve the ordered receipt and exact text, even if newer rows arrived.
        ids = persisted.metadata["zeta.step_delivery"]["notification_ids"]
        selected = [active[entry_id] for entry_id in ids]
        projected = persisted
    else:
        selected = [entry for entry in pending if entry.id in represented]
        if len(selected) != len(represented):
            return None
        projected = _restore_persisted_delivery_context(_notification_message(selected), persisted)
        # At a user boundary a persisted priority-only notice may share its
        # budget with a digest; use the same selector below to consider both.
        if include_update_digest and fold.active_ordinary_updates:
            return None
    if not _notification_fits(projected, notification_budget, token_counter):
        return None
    return selected, projected, True


def _restore_persisted_delivery_context(
    projected: Message, persisted: Message
) -> Message:
    persisted_text = "\n".join(
        block.text for block in persisted.content if isinstance(block, TextContent)
    )
    marker = "Background updates only."
    prefix = persisted_text[: persisted_text.find(marker)] if marker in persisted_text else ""
    if prefix:
        projected = replace(
            projected,
            content=[
                TextContent(
                    prefix
                    + next(
                        block.text
                        for block in projected.content
                        if isinstance(block, TextContent)
                    )
                )
            ],
        )
    return replace(
        projected,
        metadata={**persisted.metadata, **projected.metadata},
        tool_result=persisted.tool_result,
    )


def _largest_fitting_notification_delivery(
    pending: Sequence[ConversationEntry],
    notification_budget: int | None,
    token_counter: Callable[[Sequence[Message]], int] | None,
) -> tuple[list[ConversationEntry], Message | None]:
    if not pending or notification_budget == 0:
        return [], None
    for selected, message in _ordered_notification_candidates(pending):
        if _notification_fits(message, notification_budget, token_counter):
            return selected, message
    return [], None


def _ordered_notification_candidates(
    pending: Sequence[ConversationEntry],
) -> Iterator[tuple[list[ConversationEntry], Message]]:
    yield list(pending), _notification_message(pending)
    for count in range(len(pending), 0, -1):
        selected = list(pending[:count])
        yield selected, _notification_message(selected, digest=True)


def _notification_fits(
    message: Message,
    notification_budget: int | None,
    token_counter: Callable[[Sequence[Message]], int] | None,
) -> bool:
    if len(json.dumps(message.to_dict()).encode()) > 64 * 1024:
        return False
    return (
        notification_budget is None
        or token_counter is None
        or token_counter((message,)) <= notification_budget
    )
