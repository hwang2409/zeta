"""Exhaustive runtime-to-wire event ownership for zeta serve."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from enum import Enum, auto
from typing import Any

from ..agent.turn_limit import project_notification_data
from ..core.checkpoints import ConversationEntry
from ..core.child_lifecycle import resolve_recorded_child_model
from ..core.delivery_tool_policy import (
    PolicyError,
    PolicyRevision,
)
from ..core.session_tree_budget import (
    BudgetError,
    BudgetSnapshot,
    BudgetWindowSnapshot,
    parse_config_changed,
    parse_crossing,
    parse_window_event,
)
from ..protocol.types import (
    Message,
    StreamEvent,
    StreamEventType,
    memory_exclusion_summary,
    without_tool_timing,
)
from . import resident_budget_wire
from .handlers.resources.account_list import FEATURE as ACCOUNT_FEATURE
from .protocol import TOOL_OUTPUT_MAX_BYTES, EventDescriptor, bounded


def delivery_policy_history_row(entry: ConversationEntry) -> dict[str, object] | None:
    """An acceptance row is the only history owner of a policy change."""
    data = entry.data
    outcome = data.get("outcome")
    if "delivery_tool_policy" not in data or not isinstance(outcome, dict):
        return None
    try:
        revision = PolicyRevision.from_stored(data["delivery_tool_policy"])
    except PolicyError:
        return None
    # An ordinary steer may persist an inherited snapshot without publishing a change.
    if data.get("policy_request_digest") != revision.policy_request_digest:
        return None
    if outcome.get("delivery_tool_policy") != revision.overlay.stored_outcome_summary():
        return None
    return {"id": entry.id, "role": "system", "event": EventDescriptor.DELIVERY_TOOL_POLICY_CHANGED, "data": revision.summary()}


def budget_window_history_row(entry: ConversationEntry) -> dict[str, object]:
    return {"id": entry.id, "role": "system", "event": EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED,
            "data": dict(entry.data)}


async def publish_owned_event(event: StreamEvent, session_id: str | None, root: str | None, control: Any) -> bool:
    """Publish the frames this module owns: the operator notice sideband and budget frames."""
    if event.type is StreamEventType.OPERATOR_NOTIFICATION:
        # never on the event stream: no seq, no replay row, no queue charge
        control.server.publish_operator_notice({"kind": event.data["kind"]}, control.event_source(session_id))
        return True
    return await publish_budget_event(event, session_id, root, control._notify)


async def publish_budget_event(
    event: StreamEvent, session_id: str | None, root: str | None, notify: Callable[..., Awaitable[bool]],
) -> bool:
    """Handle budget frames here, including invalid frames that must not fall through."""
    if event.type is StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED:
        try:
            snapshot = parse_window_event(event.data)
        except BudgetError:
            return True
        if root == session_id == snapshot.root_session_id and event.row_seq is not None:
            from .session_replay.rows import RowFacts

            await notify(EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED, session_id,
                         data=dict(event.data), replay_row=RowFacts(seq=event.row_seq))
        return True
    if event.type is StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED:
        try:
            _state, snapshot = parse_config_changed(event.data)
        except BudgetError:
            return True
        if root == session_id and (snapshot is None or snapshot.root_session_id == root):
            feature = resident_budget_wire.FEATURE
            await notify(
                EventDescriptor.SESSION_TREE_BUDGET_CONFIG_CHANGED, session_id,
                data=resident_budget_wire.committed(event.data, ()),
                feature_fields={feature: {"data": resident_budget_wire.committed(event.data, (feature,))}},
            )
        return True
    if event.type is StreamEventType.SESSION_TREE_BUDGET_CHANGED:
        try:
            _, snapshot = parse_crossing(event.data)
        except BudgetError:
            return True
        if root == session_id == snapshot.root_session_id:
            await notify(EventDescriptor.SESSION_TREE_BUDGET_CHANGED, session_id, data=dict(event.data))
        return True
    if (
        event.type is not StreamEventType.ERROR
        or event.error is None
        or event.error.code not in {"session_tree_budget_exhausted", "session_tree_budget_capacity_reserved"}
    ):
        return False
    try:
        if "session_tree_budget_window" in event.data:
            field, feature = "session_tree_budget_window", "session_tree_budget_windows_v1"
            snapshot = BudgetWindowSnapshot.from_wire(event.data[field])
        else:
            field, feature = "session_tree_budget", "session_tree_budget_v1"
            snapshot = BudgetSnapshot.from_wire(event.data.get(field))
    except BudgetError:
        return True
    message = (
        "session tree budget capacity reserved"
        if event.error.code == "session_tree_budget_capacity_reserved"
        else "session tree usage budget exhausted"
    )
    if snapshot.root_session_id == root:
        details = {"data": {field: snapshot.to_wire()}}
        if event.error.code == "session_tree_budget_exhausted":
            details["error"] = {"code": event.error.code, "message": event.error.message}
        await notify(
            EventDescriptor.ERROR, session_id,
            error={"code": event.error.code, "message": message},
            feature_fields={feature: details},
        )
    return True


def delivery_status_row(
    entry: ConversationEntry, accepted_message: Message | None = None
) -> dict[str, object]:
    """Project one committed steer terminal transition."""
    data = entry.data
    status = data["status"]
    text = f"steer {status}"
    row: dict[str, object] = {
        "id": entry.id,
        "role": "system",
        "event": EventDescriptor.DELIVERY_STATUS,
        "delivery_id": data["delivery_id"],
        "method": "steer",
        "status": status,
        "content": [{"type": "text", "text": text}],
    }
    if "reason" in data:
        row["reason"] = data["reason"]
        row["content"] = [{"type": "text", "text": f"{text}: {data['reason']}"}]
    if accepted_message is not None:
        row["content"] = accepted_message.to_dict()["content"]
    return row


def served_turn_end_row(entry: ConversationEntry) -> dict[str, object]:
    """Project one durable served-turn completion fact."""
    return {
        "id": entry.id,
        "role": "system",
        "event": EventDescriptor.SERVED_TURN_END,
        "data": {
            "turn_id": entry.data["turn_id"],
            "reason": entry.data["reason"],
        },
    }


def image_stub(block: Mapping[str, object]) -> dict[str, object]:
    """Project stored image metadata without sending image bytes or paths."""
    stub = {
        key: block[key]
        for key in ("type", "mimeType", "caption", "width", "height", "size")
        if key in block
    }
    data = block.get("data")
    if "size" not in stub and isinstance(data, str):
        padding = len(data) - len(data.rstrip("="))
        stub["size"] = len(data) * 3 // 4 - padding
    stub["data_omitted"] = True
    return stub


FeatureFields = Mapping[str, Mapping[str, object]]


def auth_error_feature_fields(
    event: StreamEvent, login_hint: Mapping[str, str],
) -> FeatureFields:
    """Replace legacy provider details only for clients that opted in."""
    if event.auth_account is None:
        return {}
    public_data = {**login_hint, "auth_account": event.auth_account}
    if "agent_instance_id" in event.data:
        public_data["agent_instance_id"] = event.data["agent_instance_id"]
    return {ACCOUNT_FEATURE: {
        "error": {"code": "auth_error", "message": "Account sign-in required."},
        "data": public_data,
    }}


def config_changed_wire_fields(event: StreamEvent) -> dict[str, object]:
    """Return the prepared live-config payload without rebuilding it."""

    return {"data": event.data}


def config_changed_for_features(
    fields: Mapping[str, object], *, include_home_instruction: bool
) -> dict[str, object]:
    """Strip ``data.changes.home_instruction`` unless the connection negotiated ``home_instruction_v1``."""
    if include_home_instruction:
        return dict(fields)
    data = fields.get("data")
    if not isinstance(data, dict):
        return dict(fields)
    changes = data.get("changes")
    if not isinstance(changes, dict) or "home_instruction" not in changes:
        return dict(fields)
    reduced = {key: value for key, value in changes.items() if key != "home_instruction"}
    return {**fields, "data": {**data, "changes": reduced}}


def project_tool_value(value: object) -> tuple[object, bool]:
    """Bound string leaves in tool wire data."""
    if isinstance(value, str):
        projected = bounded(value, TOOL_OUTPUT_MAX_BYTES)
        return projected, projected != value
    if isinstance(value, dict):
        result: dict[object, object] = {}
        truncated = False
        for key, item in value.items():
            projected, item_truncated = project_tool_value(item)
            result[key] = projected
            truncated |= item_truncated
        return result, truncated
    if isinstance(value, (list, tuple)):
        result = []
        truncated = False
        for item in value:
            projected, item_truncated = project_tool_value(item)
            result.append(projected)
            truncated |= item_truncated
        return result, truncated
    return value, False


LEGACY_NOTIFICATION_WIRE_EVENT = EventDescriptor.SUB_AGENT_RECEIPT
NOTIFICATION_WIRE_EVENTS = {
    "agent_completion": LEGACY_NOTIFICATION_WIRE_EVENT,
    "child_idle": EventDescriptor.CHILD_IDLE,
    "child_recovered": EventDescriptor.CHILD_RECOVERED,
    "child_suspended": EventDescriptor.CHILD_SUSPENDED,
    "child_hold": EventDescriptor.CHILD_HOLD,
    "child_stall": EventDescriptor.CHILD_STALL,
    "task_exited": EventDescriptor.TASK_EXIT_NOTIFICATION,
    "watch_result": EventDescriptor.WATCH_RESULT,
    "fleet_message": EventDescriptor.FLEET_MESSAGE,
    "project_inbox": EventDescriptor.PROJECT_INBOX_NOTIFICATION,
    "project_inbox_health": EventDescriptor.PROJECT_INBOX_HEALTH,
    "child_question": EventDescriptor.CHILD_QUESTION,
    "child_question_withdrawn": EventDescriptor.CHILD_QUESTION_WITHDRAWN,
}

# Notification kinds that ride the notification wire but are never persisted,
# so they have no store validator and are absent from NOTIFICATION_KINDS.
LIVE_NOTIFICATION_KINDS = frozenset({"project_inbox_health"})


def notification_wire_event(kind: object, protocol_version: str) -> EventDescriptor:
    """Preserve the legacy notification event until protocol 1.2."""

    if kind == "watch_result":
        return EventDescriptor.WATCH_RESULT
    if kind == "child_suspended":
        return EventDescriptor.CHILD_SUSPENDED
    if protocol_version != "1.2":
        return LEGACY_NOTIFICATION_WIRE_EVENT
    return NOTIFICATION_WIRE_EVENTS.get(kind, LEGACY_NOTIFICATION_WIRE_EVENT)


def notification_payload(notification: Mapping[str, object]) -> dict[str, object]:
    """Project watch receipts; preserve additive fields on other serve notifications."""

    if notification.get("kind") == "watch_result":
        return project_notification_data(notification)
    data = dict(notification)
    if data.get("kind", "agent_completion") == "agent_completion":
        data["model"] = resolve_recorded_child_model(data).model
    return data


class AuxiliaryEvent(Enum):
    DELIVERY_STATUS = auto()
    MEMORY_UPDATED = auto()
    TURN_ABORTED = auto()
    USAGE = auto()
    USER_MESSAGE = auto()
    SESSION_GRANTS_CHANGED = auto()


AUXILIARY_WIRE_EVENTS = {
    AuxiliaryEvent.DELIVERY_STATUS: EventDescriptor.DELIVERY_STATUS,
    AuxiliaryEvent.MEMORY_UPDATED: EventDescriptor.MEMORY_UPDATED,
    AuxiliaryEvent.TURN_ABORTED: EventDescriptor.TURN_ABORTED,
    AuxiliaryEvent.USAGE: EventDescriptor.USAGE,
    AuxiliaryEvent.USER_MESSAGE: EventDescriptor.USER_MESSAGE,
    AuxiliaryEvent.SESSION_GRANTS_CHANGED: EventDescriptor.SESSION_GRANTS_CHANGED,
}


# Custom projections in server.py use this exhaustive contract.
def _tool_call(event: StreamEvent) -> dict[str, object] | None:
    return event.tool_call.to_dict() if event.tool_call is not None else None


def _data_text(data: Mapping[str, object]) -> str:
    value = data.get("output", data.get("text", ""))
    return value if isinstance(value, str) else ""


def assistant_message(event: StreamEvent) -> dict[str, object]:
    if event.message is None:
        return {}
    message = event.message.to_dict()
    message.pop("metadata", None)
    fields: dict[str, object] = {"message": message}
    # a stream that ended early: the reply is cut and incomplete tool calls were dropped
    if event.data.get("truncated") is True:
        fields["data"] = {
            key: event.data[key] for key in ("truncated", "dropped_tool_calls") if key in event.data
        }
    return fields


def _project_tool_call(tool_call: dict[str, object] | None) -> dict[str, object] | None:
    if tool_call is None:
        return None
    arguments, truncated = project_tool_value(tool_call.get("arguments", {}))
    return {**tool_call, "arguments": arguments, "arguments_truncated": truncated}


def structured_content_truncated(
    structured_content: object, *, wire_truncated: bool
) -> bool | None:
    if not isinstance(structured_content, dict):
        return True if wire_truncated else None
    stdout = structured_content.get("stdout_truncated")
    stderr = structured_content.get("stderr_truncated")
    if stdout is True or stderr is True or wire_truncated:
        return True
    if type(stdout) is bool and type(stderr) is bool:
        return False
    return None


def tool_start(
    event: StreamEvent,
    *,
    fidelity: bool = False,
    approval_origin: bool = False,
) -> dict[str, object]:
    tool_call = _tool_call(event)
    data = dict(event.data)
    origin = data.pop("approval_origin", None)
    started_at = data.pop("started_at", None)
    if approval_origin and tool_call is not None and origin in {"automatic", "user"}:
        tool_call = {**tool_call, "approval_origin": origin}
    if fidelity:
        tool_call = _project_tool_call(tool_call)
    fields: dict[str, object] = {"tool_call": tool_call, "data": data}
    if type(started_at) is str:
        fields["started_at"] = started_at
    return fields


def tool_output(event: StreamEvent, *, fidelity: bool = False) -> dict[str, object]:
    data = dict(event.data)
    step = data.pop("step", None)
    if isinstance(step, str):
        data["step"] = bounded(step)
    if fidelity:
        data, _ = project_tool_value(data)
    tool_call = _tool_call(event)
    if fidelity:
        tool_call = _project_tool_call(tool_call)
    return {
        "tool_call": tool_call,
        "output": bounded(event.delta or _data_text(event.data)),
        "data": data,
    }


def approval_request(payload: Mapping[str, object]) -> dict[str, object]:
    return dict(payload)


def approval_end(payload: Mapping[str, object]) -> dict[str, object]:
    return dict(payload)


def approval_end_for_features(
    fields: Mapping[str, object], *, include_restart_reason: bool
) -> dict[str, object]:
    """Shape one ``approval_end`` payload for a connection's negotiated features.

    A client that did not negotiate ``approval_restart_reason`` still learns the
    request is terminal, but the unknown ``server_restarted`` reason is removed
    from both the top-level ``reason`` and ``data.reason``. Every other reason,
    and the terminal end itself, is preserved. One shaper for live, history,
    replay, and child-run history output.
    """
    if include_restart_reason:
        return dict(fields)
    data = fields.get("data")
    if not (isinstance(data, dict) and data.get("reason") == "server_restarted"):
        return dict(fields)
    shaped = dict(fields)
    shaped.pop("reason", None)
    reduced = dict(data)
    reduced.pop("reason", None)
    shaped["data"] = reduced
    return shaped


def shape_history_rows(
    rows: list[dict[str, object]], *, include_restart_reason: bool, tool_timing: bool,
    budget_set: bool = True,
) -> list[dict[str, object]]:
    """Strip ``server_restarted`` from projected ``approval_end`` history rows,
    tool timing from ``tool_result`` rows, and ``generation_id`` from window budget
    rows for a connection without those features. Only removes bytes, so cached page
    sizes stay safe."""
    if include_restart_reason and tool_timing and budget_set:
        return rows
    shaped: list[dict[str, object]] = []
    for row in rows:
        if not include_restart_reason and row.get("event") == "approval_end":
            row = approval_end_for_features(row, include_restart_reason=False)
        if not tool_timing and isinstance(result := row.get("tool_result"), dict) and "started_at" in result:
            row = {**row, "tool_result": without_tool_timing(result)}
        if (
            not budget_set
            and row.get("event") == EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED
            and isinstance(data := row.get("data"), dict)
            and "generation_id" in data
        ):
            row = {**row, "data": {key: value for key, value in data.items() if key != "generation_id"}}
        shaped.append(row)
    return shaped


def project_tool_result_metadata_for_serve(
    result: Mapping[str, object],
    *,
    include_memory_exclusion: bool,
) -> dict[str, object]:
    """Strip internal zeta block metadata and optionally attach the bounded exclusion summary.

    Operates on one complete normalized tool-result mapping before live or history
    wire transforms. Never mutates input, bounds content, projects structured_content,
    creates image stubs or handles, or removes or reorders content blocks.
    """
    projected = dict(result)
    raw_blocks = result.get("content_blocks")
    summary = None
    if isinstance(raw_blocks, list):
        summary = memory_exclusion_summary(
            raw_blocks,
            has_structured_content=result.get("structured_content") is not None,
        )
        cleaned_blocks: list[object] = []
        for block in raw_blocks:
            if isinstance(block, Mapping):
                cleaned_blocks.append(
                    {key: value for key, value in block.items() if key != "_meta"}
                )
            else:
                cleaned_blocks.append(block)
        projected["content_blocks"] = cleaned_blocks
    if include_memory_exclusion and summary is not None:
        projected["memory_exclusion"] = summary
    else:
        projected.pop("memory_exclusion", None)
    projected.pop("visible_response", None)
    return projected


def tool_end(event: StreamEvent, *, fidelity: bool = False) -> dict[str, object]:
    tool_call = _tool_call(event)
    result = event.tool_result.to_dict() if event.tool_result else None
    if result is not None:
        result = project_tool_result_metadata_for_serve(
            result, include_memory_exclusion=fidelity
        )
    if fidelity:
        tool_call = _project_tool_call(tool_call)
        if result is not None:
            structured = result.get("structured_content")
            projected, _ = project_tool_value(result)
            if structured is not None:
                projected_structured, wire_truncated = project_tool_value(structured)
                projected["structured_content"] = projected_structured
                projected["structured_content_truncated"] = (
                    structured_content_truncated(
                        structured, wire_truncated=wire_truncated
                    )
                )
            if (
                event.tool_result is not None
                and event.tool_result.visible_response
                and not event.tool_result.is_error
                and not event.tool_result.is_canceled
            ):
                projected["visible_response"] = True
            result = projected
    return {
        "tool_call": tool_call,
        "tool_result": result,
        "data": dict(event.data),
    }


STREAM_EVENT_WIRE_EVENTS = {
    StreamEventType.AGENT_START: EventDescriptor.AGENT_START,
    StreamEventType.TURN_START: EventDescriptor.TURN_START,
    StreamEventType.COMPACTION_START: EventDescriptor.COMPACTION_START,
    StreamEventType.COMPACTION_END: EventDescriptor.COMPACTION_END,
    StreamEventType.MESSAGE_START: EventDescriptor.MESSAGE_START,
    StreamEventType.MESSAGE_UPDATE: EventDescriptor.ASSISTANT_DELTA,
    StreamEventType.MESSAGE_END: EventDescriptor.ASSISTANT_MESSAGE,
    StreamEventType.RETRY: EventDescriptor.RETRY,
    StreamEventType.ASSISTANT_RESET: EventDescriptor.ASSISTANT_RESET,
    StreamEventType.TOOL_APPROVAL_START: EventDescriptor.APPROVAL_REQUEST,
    StreamEventType.TOOL_APPROVAL_END: EventDescriptor.APPROVAL_END,
    StreamEventType.TOOL_EXECUTION_START: EventDescriptor.TOOL_START,
    StreamEventType.TOOL_EXECUTION_UPDATE: EventDescriptor.TOOL_OUTPUT,
    StreamEventType.TOOL_EXECUTION_END: EventDescriptor.TOOL_END,
    StreamEventType.AGENT_NOTIFICATION: EventDescriptor.SUB_AGENT_RECEIPT,
    StreamEventType.CONFIG_CHANGED: EventDescriptor.CONFIG_CHANGED,
    StreamEventType.SESSION_SETTINGS_CHANGED: EventDescriptor.SESSION_SETTINGS_CHANGED,
    StreamEventType.CHILD_MESSAGE_DELIVERED: EventDescriptor.CHILD_MESSAGE_DELIVERED,
    StreamEventType.ACCOUNT_LIMIT: EventDescriptor.ACCOUNT_LIMIT,
    StreamEventType.ACCOUNT_STATE_UNKNOWN: EventDescriptor.ACCOUNT_STATE_UNKNOWN,
    StreamEventType.MODEL_SUCCESSOR: EventDescriptor.MODEL_SUCCESSOR,
    StreamEventType.ACCOUNT_FAILOVER: EventDescriptor.ACCOUNT_FAILOVER,
    StreamEventType.TURN_END: EventDescriptor.TURN_END,
    StreamEventType.AGENT_END: EventDescriptor.AGENT_END,
    StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED: EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED,
    StreamEventType.DELIVERY_TOOL_POLICY_CHANGED: EventDescriptor.DELIVERY_TOOL_POLICY_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED: EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_CHANGED: EventDescriptor.SESSION_TREE_BUDGET_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED: EventDescriptor.SESSION_TREE_BUDGET_CONFIG_CHANGED,
    StreamEventType.ERROR: EventDescriptor.ERROR,
    StreamEventType.OPERATOR_NOTIFICATION: EventDescriptor.OPERATOR_NOTIFICATION,
}

WIRE_EVENT_NAMES = frozenset(event.value for event in EventDescriptor)
