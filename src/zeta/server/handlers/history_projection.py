"""Serve history projection: row building, grouping, and the per-store cache."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ...agent.turn_limit import project_notification_data, project_tool_result_data
from ...core.context_parts.code_audit import nested_approval_anchors, nested_call_data
from ...core.store._client_delivery import CLIENT_DELIVERY_METADATA
from ...core.store._row_history import (
    NOTIFICATION_MARKERS,
    settling_marker_ids,
    starts_next_group,
    wake_turn_start_data,
)
from ...core.store.completion_mirror import is_compact_mirror, unavailable_mirror
from ...core.store.notification_context import (
    CLAIMED_EVENT,
    STAGED_CONTEXT,
    claimed_event,
)
from ...core.store.notification_context.history import (
    history_row as association_history_row,
)
from ...protocol.host_context import HOST_CONTEXT_METADATA
from ...protocol.host_context import wire as host_context_wire
from ...protocol.types import (
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    ErrorInfo,
    Message,
)
from .. import event_contract
from ..event_contract import notification_payload
from ..model_selection import entitlement_error
from ..protocol import MAX_FRAME_BYTES, MAX_REQUEST_ID_BYTES, FrameCodec, bounded
from . import child_run_lifecycle

if TYPE_CHECKING:
    from ...core.store import ConversationStore


def _failed_turn_history(message: Mapping[str, object]) -> dict[str, object] | None:
    metadata = message.get("metadata")
    if not isinstance(metadata, dict) or metadata.get(FAILED_TURN_MARKER) is not True:
        return None
    error = metadata.get(FAILED_TURN_ERROR)
    if not isinstance(error, dict):
        return {"code": "backend_error", "message": "turn failed"}
    code = error.get("code")
    text = error.get("message")
    if not isinstance(code, str) or not code or not isinstance(text, str) or not text:
        return {"code": "backend_error", "message": "turn failed"}
    provider_error = error.get("provider_error") is True
    status_code = error.get("status_code")
    entitlement_failure = code != "auth_error" and entitlement_error(
        ErrorInfo(code, text, status_code if type(status_code) is int else None, provider_error)
    )
    return {
        "code": "model_access_error" if entitlement_failure else bounded(code, 100),
        "message": bounded(text, 1000),
        "provider_error": provider_error,
    }


Generation = tuple[int, bytes]
MirrorPayload = Callable[[Mapping[str, Any]], Mapping[str, Any]]
HISTORY_GROUP_TRUNCATED = "[history group too large; truncated]"


@dataclass(frozen=True, slots=True)
class HistoryProjection:
    entry_groups: tuple[tuple[Any, ...], ...]
    approval_calls: Mapping[str, object]
    entry_index: Mapping[str, Any] = MappingProxyType({})
    groups: tuple[tuple[dict[str, object], ...], ...] = ()
    body_sizes: tuple[int, ...] = ()
    # seq and stable id of the newest active-branch row this projection includes
    frontier: int = 0
    frontier_row_id: str | None = None
    approval_origins: Mapping[str, object] = MappingProxyType({})
    nested_anchors: frozenset[str] = frozenset()
    association_owners: Mapping[str, dict] = MappingProxyType({})
    # reads a compact root mirror's receipt (the session store's completion_mirror_payload)
    mirror_payload: MirrorPayload | None = None


@dataclass
class _CachedProjection:
    generation: Generation
    projection: HistoryProjection
    closed: bool


_cache_creation_lock = threading.Lock()
_MAX_CACHED_TRANSCRIPT_BYTES = 32 * 1024 * 1024
_HISTORY_ROW_FEATURES = (
    "include_delivery_id",
    "fidelity",
    "content_read",
    "served_turn_end",
    "child_runs",
    "approval_origin",
    "delivery_policy",
    "window_budget",
    "notification_context",
)


def _history_feature_key(
    *,
    include_delivery_id: bool,
    fidelity: bool,
    content_read: bool,
    served_turn_end: bool,
    child_runs: bool,
    approval_origin: bool = False,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
) -> tuple[bool, ...]:
    values = locals()
    return tuple(values[name] for name in _HISTORY_ROW_FEATURES)


def _generation(store: ConversationStore) -> Generation:
    return (
        getattr(store, "_log_offset", 0),
        getattr(store, "_entry_prefix_digest", b""),
    )


def _closed(store: ConversationStore) -> bool:
    """Whether the store's own lifecycle has finished. Closing writes
    ``agent_lifecycle.json`` with no log row, so the generation does not change;
    the cache must gate on this so a projection built while the child was live is
    rebuilt (and its orphan child_ended derived) after the child closes."""
    lifecycle = getattr(store, "_agent_lifecycle", None)
    return isinstance(lifecycle, dict) and lifecycle.get("finished_at") is not None


def _cache(
    store: ConversationStore,
    *,
    include_delivery_id: bool,
    fidelity: bool,
    content_read: bool,
    served_turn_end: bool,
    child_runs: bool = False,
    approval_origin: bool = False,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
) -> _CachedProjection | None:
    cache = getattr(store, "_serve_history_projections", {})
    return cache.get(
        _history_feature_key(
            include_delivery_id=include_delivery_id,
            fidelity=fidelity,
            content_read=content_read,
            served_turn_end=served_turn_end,
            child_runs=child_runs,
            approval_origin=approval_origin,
            delivery_policy=delivery_policy,
            window_budget=window_budget,
            notification_context=notification_context,
        )
    )


def _publish_cache(
    store: ConversationStore,
    *,
    include_delivery_id: bool,
    fidelity: bool,
    content_read: bool,
    served_turn_end: bool,
    cached: _CachedProjection,
    child_runs: bool = False,
    approval_origin: bool = False,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
) -> None:
    cache = getattr(store, "_serve_history_projections", None)
    if cache is None:
        cache = {}
        store._serve_history_projections = cache
    cache[
        _history_feature_key(
            include_delivery_id=include_delivery_id,
            fidelity=fidelity,
            content_read=content_read,
            served_turn_end=served_turn_end,
            child_runs=child_runs,
            approval_origin=approval_origin,
            delivery_policy=delivery_policy,
            window_budget=window_budget,
            notification_context=notification_context,
        )
    ] = cached


def _bounded_history_value(value: object) -> object:
    if isinstance(value, str):
        return bounded(value)
    if isinstance(value, dict):
        return {key: _bounded_history_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_bounded_history_value(item) for item in value]
    return value


def _cursor_size_delta(cursor: int | None) -> int:
    return 0 if cursor is None else len(str(cursor)) - len("null")


def _empty_history_page_size(
    codec: FrameCodec,
    request_id: str,
    *,
    next_offset: int | None = None,
    next_before: int | None = None,
    history_validator: dict[str, object] | None = None,
) -> int:
    reply = {"messages": [], "next_offset": next_offset}
    if next_before is not None or history_validator is not None:
        reply = {
            "messages": [],
            "next_before": next_before,
            "history_validator": history_validator,
        }
    return codec.response_size(request_id, reply)


def _history_frame_size(
    codec: FrameCodec,
    request_id: str,
    *,
    messages_body_size: int,
    next_offset: int | None = None,
    next_before: int | None = None,
    history_validator: dict[str, object] | None = None,
) -> int:
    empty_page_size = _empty_history_page_size(
        codec,
        request_id,
        next_offset=next_offset,
        next_before=next_before,
        history_validator=history_validator,
    )
    return empty_page_size + messages_body_size


def _history_group_body_size(
    codec: FrameCodec, group: tuple[dict[str, object], ...]
) -> int:
    return codec.serialized_size(group) - len(b"[]\n")


def _project_history_group(
    rows: list[dict[str, object]] | tuple[dict[str, object], ...],
    envelope: dict[str, object],
    *,
    codec: FrameCodec | None = None,
    request_id: str | None = None,
    raw_group: tuple[dict[str, object], ...] | None = None,
    raw_body_size: int | None = None,
    empty_page_size: int | None = None,
) -> tuple[tuple[dict[str, object], ...], int]:
    """Return the group raw, bounded, or as a marker, whichever fits alone in a
    page with this cursor envelope and the largest legal request id."""
    if codec is None:
        codec = FrameCodec()
    if request_id is None:
        request_id = "\x00" * MAX_REQUEST_ID_BYTES
    if empty_page_size is None:
        empty_page_size = _empty_history_page_size(codec, request_id, **envelope)
    if raw_group is None:
        raw_group = tuple(rows)
    if raw_body_size is None:
        raw_body_size = _history_group_body_size(codec, raw_group)
    if empty_page_size + raw_body_size <= MAX_FRAME_BYTES:
        return raw_group, raw_body_size

    group = tuple(
        _bounded_history_value(row)
        if row.get("event") in {"approval_request", "approval_end"}
        or row.get("notification") is not None
        else row
        for row in rows
    )
    body_size = _history_group_body_size(codec, group)
    if empty_page_size + body_size <= MAX_FRAME_BYTES:
        return group, body_size
    row_id = rows[0].get("id", "history") if rows else "history"
    group = (
        {
            "id": row_id,
            "role": "system",
            "content": [{"type": "text", "text": HISTORY_GROUP_TRUNCATED}],
            "tool_result": None,
        },
    )
    return group, _history_group_body_size(codec, group)


def _approval_origins(entries: Iterable[object]) -> dict[str, object]:
    origins: dict[str, object] = {}
    for entry in entries:
        if getattr(entry, "type", None) != "message":
            continue
        message = entry.data.get("message", {})
        result = message.get("tool_result")
        origin = message.get("metadata", {}).get("zeta.approval_origin")
        if isinstance(result, dict) and origin in {"automatic", "user"}:
            origins[result["tool_call_id"]] = origin
    return origins


def history_projection_from_groups(
    groups: tuple[tuple[Any, ...], ...],
    approval_calls: Mapping[str, object],
    *,
    served_turn_end: bool,
    nested_anchors: frozenset[str],
    association_owners: Mapping[str, dict] = MappingProxyType({}),
    mirror_payload: MirrorPayload | None = None,
) -> HistoryProjection:
    groups = tuple(
        tuple(
            entry for entry in group
            if served_turn_end or getattr(entry, "type", None) != "turn_end"
        )
        for group in groups
    )
    entry_index = {
        entry.id: entry for group in groups for entry in group if hasattr(entry, "id")
    }
    return HistoryProjection(
        (*groups, ()),
        MappingProxyType(dict(approval_calls)),
        MappingProxyType(entry_index),
        approval_origins=MappingProxyType(_approval_origins(entry_index.values())),
        nested_anchors=nested_anchors,
        association_owners=association_owners,
        mirror_payload=mirror_payload,
    )


def history_projection(
    store: ConversationStore,
    *,
    include_delivery_id: bool = False,
    fidelity: bool = False,
    content_read: bool = False,
    served_turn_end: bool = False,
    child_runs: bool = False,
    approval_origin: bool = False,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
) -> HistoryProjection:
    """Return one immutable wire projection for the store's generation."""
    cached = _cache(
        store,
        include_delivery_id=include_delivery_id,
        fidelity=fidelity,
        content_read=content_read,
        served_turn_end=served_turn_end,
        child_runs=child_runs,
        approval_origin=approval_origin,
        delivery_policy=delivery_policy,
        window_budget=window_budget,
        notification_context=notification_context,
    )
    generation = _generation(store)
    closed = _closed(store)
    if cached is not None and cached.generation == generation and cached.closed == closed:
        return cached.projection

    # The store is loop-owned; the serve worker reads its validated snapshot.
    generation = _generation(store)
    branch_refs = tuple(store.branch_refs())
    branch = tuple(store.entry(ref) for ref in branch_refs)
    stable_generation = generation if generation == _generation(store) else None

    approval_calls: dict[str, object] = {}
    approval_origins = _approval_origins(branch)
    accepted_messages: dict[str, dict[str, object]] = {}
    entries: list[list[Any]] = [[]]
    runs: set[str] = set()
    started_entries: list[Any] = []
    ended_run_ids: set[str] = set()
    # A settled card shows at its settling marker, where the TUI shows it.
    settling = settling_marker_ids(
        (entry.type, entry.data["notification_id"], entry.id)
        for entry in branch
        if entry.type in NOTIFICATION_MARKERS
    )
    shown_at = {marker_id: notification_id for notification_id, marker_id in settling.items()}
    notifications: dict[str, object] = {}
    for entry in branch:
        if entry.type == "notification":
            notifications[entry.id] = entry.data
            if entry.id in settling:
                entry = replace(entry, data={**entry.data, "_settled": True})
        elif (notification_id := shown_at.get(entry.id)) is not None:
            notification = notifications.get(notification_id)
            if notification is None and (
                fleet := store.fleet_notification_dependency(notification_id, entry.seq)
            ) is not None:
                notification = fleet.data
            if notification is not None:
                entry = replace(entry, data={**entry.data, "_notification": notification})
        if entry.type == "child_run_started":
            if child_runs:
                started = child_run_lifecycle.started_entry(store, entry, runs)
                entries[-1].append(started)
                started_entries.append(started)
            continue
        if entry.type == "client_delivery" and isinstance(
            entry.data.get("accepted_message"), dict
        ):
            accepted_messages[entry.data["delivery_id"]] = entry.data[
                "accepted_message"
            ]
        elif entry.type == "client_delivery" and entry.data.get("status") in {
            "delivered",
            "dropped",
        }:
            accepted = accepted_messages.get(entry.data["delivery_id"])
            if accepted is not None:
                entry = replace(
                    entry, data={**entry.data, "_accepted_message": accepted}
                )
        if entry.type == "message":
            approval_calls.update(
                {
                    request["request_id"]: request["tool_call"]
                    for request in entry.data.get("approval_requests", [])
                }
            )
        if starts_next_group(entry.type, entry.data):
            entries[-1].append(entry)
            if child_runs and (
                ended := child_run_lifecycle.ended_entry(store, entry, runs)
            ) is not None:
                entries[-1].append(ended)
                ended_run_ids.add(ended.data["run_id"])
            entries.append([])
        elif entry.type in {
            "client_delivery",
            "approval_resolution",
            "approval_history",
            "session_tree_budget_window_event",
            *NOTIFICATION_MARKERS,
        } or (entry.type == "turn_end" and served_turn_end):
            entries[-1].append(entry)

    skip_cache = (
        sum(getattr(ref, "length", 0) for ref in branch_refs)
        > _MAX_CACHED_TRANSCRIPT_BYTES
    )
    if child_runs and started_entries:
        orphan_ended, has_unended = child_run_lifecycle.orphan_ended_entries(
            store, started_entries, ended_run_ids, branch[-1].seq if branch else 0
        )
        entries[-1].extend(orphan_ended)
        skip_cache = skip_cache or has_unended

    entry_index = {
        entry.id: entry for group in entries for entry in group if hasattr(entry, "id")
    }
    built = HistoryProjection(
        tuple(tuple(group) for group in entries),
        MappingProxyType(approval_calls),
        MappingProxyType(entry_index),
        frontier=branch[-1].seq if branch else 0,
        frontier_row_id=branch[-1].id if branch else None,
        approval_origins=MappingProxyType(approval_origins),
        nested_anchors=frozenset(nested_approval_anchors(branch)),
        mirror_payload=getattr(store, "completion_mirror_payload", None),
    )
    if stable_generation is None or skip_cache:
        return built
    generation = stable_generation
    with _cache_creation_lock:
        cached = _cache(
            store,
            include_delivery_id=include_delivery_id,
            fidelity=fidelity,
            content_read=content_read,
            served_turn_end=served_turn_end,
            child_runs=child_runs,
            approval_origin=approval_origin,
            delivery_policy=delivery_policy,
            window_budget=window_budget,
            notification_context=notification_context,
        )
        if cached is None or cached.generation != generation or cached.closed != closed:
            _publish_cache(
                store,
                include_delivery_id=include_delivery_id,
                fidelity=fidelity,
                content_read=content_read,
                served_turn_end=served_turn_end,
                child_runs=child_runs,
                approval_origin=approval_origin,
                delivery_policy=delivery_policy,
                window_budget=window_budget,
                notification_context=notification_context,
                cached=_CachedProjection(generation, built, closed),
            )
            return built
        return cached.projection


def _attach_row_handle(
    block: dict[str, object],
    entry_id: str,
    field: str,
    index: int,
    *,
    fidelity: bool,
    content_read: bool,
) -> dict[str, object]:
    if fidelity and content_read:
        from ..content import row_handle

        block["handle"] = row_handle(entry_id, field, index)
    return block


def message_image_attachment(
    path: str, size: int, entry_id: str, index: int, *, fidelity: bool, content_read: bool
) -> dict[str, object]:
    return _attach_row_handle(
        {"type": "attachment", "name": Path(path or "image").name, "size": size},
        entry_id,
        "message.content",
        index,
        fidelity=fidelity,
        content_read=content_read,
    )


def _project_tool_call_arguments(
    call: dict[str, object], *, fidelity: bool
) -> dict[str, object]:
    arguments = call.get("arguments", {})
    if not fidelity:
        return {"arguments": {}}
    projected, truncated = event_contract.project_tool_value(arguments)
    return {"arguments": projected, "arguments_truncated": truncated}


def _transcript_recovery_history_row(entry: object) -> dict[str, object]:
    data = entry.data
    recovery_keys = (
        "quarantine_id",
        "source_digest",
        "first_bad_row",
        "retained_last_sequence",
        "session_id",
        "child_run_id",
    )
    return {
        "id": entry.id,
        "role": "system",
        "content": [{"type": "text", "text": bounded(data["message"], 8000)}],
        "tool_result": None,
        "transcript_recovery": {
            key: data[key] for key in recovery_keys if key in data
        },
    }


def _notification_row(
    notification_id: str, stored: Mapping[str, Any], mirror_payload: MirrorPayload | None = None,
) -> dict[str, object]:
    if is_compact_mirror(stored):
        stored = mirror_payload(stored) if mirror_payload is not None else unavailable_mirror(stored, "no session")
    data = project_notification_data(stored)
    kind = data.get("kind", "agent_completion")
    if kind == "fleet_message":
        text = data["fleet"]["text"]
    elif kind == "task_exited":
        code = data.get("exit_code")
        timeout = data.get("background_phase") == "task_timeout"
        status = "timed out" if timeout else "exited"
        outcome = f"{status} ({code})" if code is not None or not timeout else status
        text = f"background task {data.get('task_id', '?')} {outcome}; {data.get('headline', '')}"
        note = data.get("note")
        if isinstance(note, str) and note:
            text += f"; {note}"
    else:
        text = data.get("text", "background agent notification")
    return {
        "id": notification_id,
        "role": "system",
        "content": [{"type": "text", "text": bounded(text, 8000)}],
        "tool_result": None,
        "notification": notification_payload(data),
    }


def _history_entry_rows(
    entry: object,
    approval_calls: Mapping[str, object],
    approval_origins: Mapping[str, object] = MappingProxyType({}),
    *,
    include_delivery_id: bool = False,
    fidelity: bool = False,
    content_read: bool = False,
    approval_origin: bool = False,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
    mirror_payload: MirrorPayload | None = None,
) -> list[dict[str, object]]:
    """Project one durable entry to one atomic group of history rows."""

    entry_type = entry.type
    if entry_type in {"child_run_started", "child_ended"}:
        return child_run_lifecycle.history_rows(entry)
    if entry_type == "client_delivery":
        if delivery_policy and (row := event_contract.delivery_policy_history_row(entry)) is not None:
            return [row]
        if not fidelity:
            return []
        data = entry.data
        if (
            data.get("status") not in {"delivered", "dropped"}
            or data.get("method") != "steer"
        ):
            return []
        accepted = data.get("_accepted_message")
        message = Message.from_dict(accepted) if isinstance(accepted, dict) else None
        return [event_contract.delivery_status_row(entry, message)]
    if entry_type == "session_tree_budget_window_event":
        return [event_contract.budget_window_history_row(entry)] if window_budget else []
    if entry_type == "turn_end":
        return [event_contract.served_turn_end_row(entry)]
    if entry_type == "approval_history":
        return [{"id": entry.id, "role": "system", **entry.data}]
    if entry_type == "approval_resolution":
        data = {
            "decision": entry.data["decision"],
            **({"reason": entry.data["reason"]} if "reason" in entry.data else {}),
        }
        payload = event_contract.approval_end(
            {
                "request_id": entry.data["request_id"],
                "tool_call": approval_calls.get(entry.data["request_id"]),
                "data": data,
                **({"reason": entry.data["reason"]} if "reason" in entry.data else {}),
            }
        )
        return [{"id": entry.id, "role": "system", "event": "approval_end", **payload}]
    if entry_type == "warning":
        if (data := wake_turn_start_data(entry)) is not None:
            return [{"id": entry.id, "role": "system", "event": "turn_start", "data": data}]
        return [_transcript_recovery_history_row(entry)]
    if entry_type == "notification":
        return [] if entry.data.get("_settled") else [_notification_row(entry.id, entry.data, mirror_payload)]
    if entry_type in NOTIFICATION_MARKERS:
        stored = entry.data.get("_notification")
        return [] if stored is None else [
            _notification_row(entry.data["notification_id"], stored, mirror_payload)
        ]

    if entry_type == "notification_context_registered":
        return []  # Only the derived public owner fact appears in history.

    message = entry.data["message"]
    content = []
    for index, block in enumerate(message.get("content", [])):
        if block.get("type") == "image":
            content.append(
                message_image_attachment(
                    block.get("path") or "",
                    block.get("size") or 0,
                    entry.id,
                    index,
                    fidelity=fidelity,
                    content_read=content_read,
                )
            )
        elif block.get("type") == "text":
            content.append({"type": "text", "text": bounded(block["text"], 8000)})
        elif block.get("type") == "tool_use":
            call = block["tool_call"]
            content.append(
                {
                    "type": "tool_use",
                    "tool_call": {
                        "id": call["id"],
                        "name": call["name"],
                        **_project_tool_call_arguments(call, fidelity=fidelity),
                        **(
                            {"approval_origin": approval_origins[call["id"]]}
                            if approval_origin and call["id"] in approval_origins
                            else {}
                        ),
                    },
                }
            )
        elif block.get("type") == "thinking":
            body = block.get("body")
            if type(body) is str and body:
                body = bounded(body, 8000)
                content.append({"type": "thinking", "text": body, "body": body})
            else:
                content.append({"type": "thinking", "text": ""})
    result = message.get("tool_result")
    if result:
        result = project_tool_result_data(result)
        result = event_contract.project_tool_result_metadata_for_serve(
            result, include_memory_exclusion=fidelity
        )
        blocks = []
        if fidelity:
            for index, block in enumerate(result.get("content_blocks") or []):
                if isinstance(block, dict) and block.get("type") == "image":
                    stub = event_contract.image_stub(block)
                    blocks.append(
                        _attach_row_handle(
                            stub,
                            entry.id,
                            "message.tool_result.content_blocks",
                            index,
                            fidelity=fidelity,
                            content_read=content_read,
                        )
                    )
        result = {
            **result,
            "content": bounded(result.get("content", ""), 8000),
            "content_blocks": blocks,
        }
        structured = result.get("structured_content")
        if fidelity and structured is not None:
            projected, wire_truncated = event_contract.project_tool_value(structured)
            result["structured_content"] = projected
            result["structured_content_truncated"] = (
                event_contract.structured_content_truncated(
                    structured, wire_truncated=wire_truncated
                )
            )
        else:
            result["structured_content"] = None
    row = {
        "id": entry.id,
        "role": message["role"],
        "content": content,
        "tool_result": result,
    }
    failed_turn = _failed_turn_history(message)
    if failed_turn is not None:
        row["failed_turn"] = failed_turn
    metadata = message.get("metadata")
    if (
        include_delivery_id
        and message["role"] == "user"
        and isinstance(metadata, dict)
        and isinstance(metadata.get(CLIENT_DELIVERY_METADATA), str)
    ):
        row["delivery_id"] = metadata[CLIENT_DELIVERY_METADATA]
    if (
        message["role"] == "user"
        and isinstance(metadata, dict)
        and isinstance(context := metadata.get(HOST_CONTEXT_METADATA), dict)
    ):
        row["host_context"] = host_context_wire(context)
    rows = [row]
    if (
        notification_context and isinstance(metadata, dict) and STAGED_CONTEXT in metadata
        and (claim := claimed_event(Message.from_dict(message))) is not None
    ):
        rows.append({"id": f"{entry.id}:{CLAIMED_EVENT}", "role": "system", "event": CLAIMED_EVENT, "data": claim})
    for approval in entry.data.get("approval_requests", []):
        payload = {
            "request_id": approval["request_id"],
            "tool_call": approval["tool_call"],
            "delegated": False,
        }
        approval_facts = approval.get("approval_facts", {})
        if approval_facts.get("action") is not None:
            payload["approval_action"] = approval_facts["action"]
        if approval.get("approval_display"):
            payload["approval_display"] = approval["approval_display"]
        rows.append(
            {
                "id": entry.id,
                "role": "system",
                "event": "approval_request",
                **event_contract.approval_request(payload),
            }
        )
    return rows


def _history_endpoint(projection: HistoryProjection, end: int) -> str | None:
    if end == 0:
        return None
    for entry in reversed(projection.entry_groups[end - 1]):
        if entry.type in {"message", "notification", "warning"}:
            return entry.id
    return None


def forward_next_offset(projection: HistoryProjection, cursor: int) -> int | None:
    """Return the wire ``next_offset`` once every group before ``cursor`` is served.

    The trailing open group (index ``end``) is a real page while it holds
    entries, so null means only that nothing is left.
    """
    end = len(projection.entry_groups) - 1
    if cursor < end or (cursor == end and projection.entry_groups[end]):
        return cursor
    return None


def _annotate_nested_history(row: dict[str, object], projection: HistoryProjection) -> dict[str, object]:
    result = row.get("tool_result")
    call_id = result.get("tool_call_id") if isinstance(result, dict) else row.get("request_id")
    if isinstance(call_id, str) and call_id in projection.nested_anchors:
        parent, _, _ = call_id.rpartition(":code:")
        return {**row, **nested_call_data(call_id, parent)}
    return row


RawHistoryGroup = tuple[tuple[dict[str, object], ...], int]


def _history_raw_group(
    projection: HistoryProjection,
    index: int,
    *,
    include_delivery_id: bool,
    fidelity: bool,
    content_read: bool,
    approval_origin: bool,
    delivery_policy: bool,
    window_budget: bool,
    notification_context: bool,
) -> tuple[dict[str, object], ...]:
    return tuple(
        _annotate_nested_history(row, projection)
        for entry in projection.entry_groups[index]
        for row in (*_history_entry_rows(
            entry,
            projection.approval_calls,
            projection.approval_origins,
            include_delivery_id=include_delivery_id,
            fidelity=fidelity,
            content_read=content_read,
            approval_origin=approval_origin,
            delivery_policy=delivery_policy,
            window_budget=window_budget,
            notification_context=notification_context,
            mirror_payload=projection.mirror_payload,
        ), *([association_history_row(entry.id, projection.association_owners[entry.id])]
              if entry.id in projection.association_owners else []))
    )


def _history_group(
    projection: HistoryProjection,
    index: int,
    *,
    end: int,
    include_delivery_id: bool,
    fidelity: bool,
    content_read: bool,
    approval_origin: bool,
    backward: bool,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
    validator: dict[str, object] | None,
    codec: FrameCodec | None = None,
    request_id: str | None = None,
    forward_empty_size: int | None = None,
    backward_empty_size: int | None = None,
    sized_raw: RawHistoryGroup | None = None,
) -> tuple[tuple[dict[str, object], ...], int, tuple[dict[str, object], ...], int]:
    if sized_raw is None:
        raw_group = _history_raw_group(
            projection, index, include_delivery_id=include_delivery_id,
            fidelity=fidelity, content_read=content_read, approval_origin=approval_origin,
            delivery_policy=delivery_policy, window_budget=window_budget,
            notification_context=notification_context,
        )
    else:
        raw_group, raw_body_size = sized_raw
    if codec is None:
        codec = FrameCodec()
    if request_id is None:
        request_id = "\x00" * MAX_REQUEST_ID_BYTES
    if sized_raw is None:
        raw_body_size = _history_group_body_size(codec, raw_group)
    forward, forward_size = _project_history_group(
        raw_group,
        {"next_offset": end},
        codec=codec,
        request_id=request_id,
        raw_group=raw_group,
        raw_body_size=raw_body_size,
        empty_page_size=forward_empty_size,
    )
    if not backward:
        return forward, forward_size, forward, forward_size
    response, response_size = _project_history_group(
        raw_group,
        {"next_before": end, "history_validator": validator},
        codec=codec,
        request_id=request_id,
        raw_group=raw_group,
        raw_body_size=raw_body_size,
        empty_page_size=backward_empty_size,
    )
    return response, response_size, forward, forward_size


def _history_group_fits(
    codec: FrameCodec,
    request_id: str,
    group: tuple[dict[str, object], ...],
    size: int,
    *,
    body_size: int,
    rows: list[dict[str, object]],
    cursor: int,
    backward: bool,
    validator: dict[str, object] | None,
    raw_group: tuple[object, ...],
    projection: HistoryProjection,
    include_delivery_id: bool = False,
    fidelity: bool = False,
    content_read: bool = False,
    approval_origin: bool = False,
    delivery_policy: bool = False,
    window_budget: bool = False,
    notification_context: bool = False,
    empty_page_size: int | None = None,
    sized_raw: RawHistoryGroup | None = None,
) -> tuple[bool, tuple[dict[str, object], ...], int]:
    candidate = body_size + int(bool(rows and group)) + size
    kwargs = (
        {"next_before": cursor or None, "history_validator": validator}
        if backward
        else {"next_offset": forward_next_offset(projection, cursor)}
    )
    if empty_page_size is None:
        empty_page_size = _empty_history_page_size(codec, request_id, **kwargs)
    if empty_page_size + candidate <= MAX_FRAME_BYTES:
        return True, group, size
    if rows:
        return False, group, size
    # Alone on its page, the group must still fit this page's real envelope.
    if sized_raw is None:
        raw = [
            _annotate_nested_history(row, projection)
            for entry in raw_group
            for row in _history_entry_rows(
                entry,
                projection.approval_calls,
                projection.approval_origins,
                include_delivery_id=include_delivery_id,
                fidelity=fidelity,
                content_read=content_read,
                approval_origin=approval_origin,
                delivery_policy=delivery_policy,
                window_budget=window_budget,
                notification_context=notification_context,
            )
        ]
        raw, raw_size = tuple(raw), None
    else:
        raw, raw_size = sized_raw
    group, size = _project_history_group(
        raw, kwargs, codec=codec, request_id=request_id,
        raw_group=raw, raw_body_size=raw_size, empty_page_size=empty_page_size,
    )
    candidate = body_size + int(bool(rows and group)) + size
    return (
        empty_page_size + candidate <= MAX_FRAME_BYTES,
        group,
        size,
    )
