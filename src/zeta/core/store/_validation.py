"""Shared append/load validation for durable store payloads."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...agent.receipt import valid_killed_task_fields
from ...core.child_lifecycle import resolve_recorded_child_model, valid_provider_switch
from ...protocol.terminal_error import read_terminal_error
from ...protocol.types import (
    Message,
    MessageRole,
    _validate_json_value,
    bounded_child_harness,
)
from ...storage_format import (
    ACCEPTED_KEY_SETS,
    CLOSED_VARIANTS,
    reject_unknown_keys,
    require_closed_variant,
)
from ...watch.ledger import encode_watch_result, encode_watch_scope
from ..child_notice import validate_child_notice
from ..delivery_tool_policy import (
    DELIVERY_POLICY_BOUNDS,
    public_notification_fields,
    read_policy_bounds,
)
from .eviction_view import MAX_VIEW_ZLIB_BYTES

FLEET_NOTIFICATION_KIND = "fleet_message"

MAX_AGENT_NOTIFICATION_TEXT = 10_000
_MAX_ORPHANED_FROM_LENGTH = 512
AGENT_COMPLETION_NOTIFICATION_KIND = "agent_completion"
CHILD_IDLE_NOTIFICATION_KIND = "child_idle"
CHILD_HOLD_NOTIFICATION_KIND = "child_hold"
# login_required and model_unavailable: a failover child waiting with no target (ACCOUNT_FAILOVER)
CHILD_HOLD_REASONS = CLOSED_VARIANTS["child_hold.reason"]
CHILD_STALL_NOTIFICATION_KIND = "child_stall"
TASK_EXITED_NOTIFICATION_KIND = "task_exited"
PROJECT_INBOX_NOTIFICATION_KIND = "project_inbox"
CHILD_QUESTION_NOTIFICATION_KIND = "child_question"
CHILD_QUESTION_WITHDRAWN_NOTIFICATION_KIND = "child_question_withdrawn"


def valid_agent_stats(value: object) -> bool:
    if type(value) is not dict:
        return False
    return (
        type(value.get("turns_used")) is int
        and value["turns_used"] >= 0
        and type(value.get("elapsed")) in {int, float}
        and math.isfinite(value["elapsed"])
        and value["elapsed"] >= 0
        and type(value.get("tool_calls")) is int
        and value["tool_calls"] >= 0
        and type(value.get("error")) is bool
        and type(value.get("canceled")) is bool
    )


def _valid_explicit_finish_fields(data: Mapping[str, Any]) -> bool:
    fields = {"report_status", "summary", "head_sha", "verdict"} & data.keys()
    if not fields:
        return True
    head_sha = data.get("head_sha")
    return (
        data.get("report_status") in {"done", "blocked", "failed"}
        and type(data.get("summary")) is str
        and bool(data["summary"])
        and len(data["summary"]) <= 8_000
        and (
            head_sha is None
            or type(head_sha) is str
            and re.fullmatch(r"[0-9a-f]{7,64}", head_sha) is not None
        )
        and data.get("verdict") in {None, "pass", "fail", "inconclusive"}
    )


def validate_terminal_transition_data(data: Mapping[str, Any]) -> None:
    """Validate one durable finish-or-cancel fence winner."""
    action = data.get("action")
    report = data.get("report")
    if "report" in data:
        reject_unknown_keys(data, "response_action_report")
    elif "reason" in data:
        reject_unknown_keys(data, "response_action_reason")
    else:
        reject_unknown_keys(data, "response_action")
    if isinstance(report, dict):
        reject_unknown_keys(report, "response_report")
    if action not in {"finish", "cancel"}:
        raise ValueError("invalid terminal transition")
    if action == "cancel":
        if set(data) - {"action", "reason"}:
            raise ValueError("cancel transition cannot contain a report")
        if "reason" in data:
            require_closed_variant("child_cancel.reason", data["reason"])
        return
    if (
        set(data) != {"action", "report"}
        or type(report) is not dict
        or set(report) - {"status", "summary", "head_sha", "verdict"}
        or report.get("status") not in {"done", "blocked", "failed"}
        or type(report.get("summary")) is not str
        or not report["summary"]
        or len(report["summary"]) > 8_000
        or "head_sha" in report
        and (
            type(report["head_sha"]) is not str
            or not report["head_sha"]
            or len(report["head_sha"]) > 128
        )
        or "verdict" in report
        and report["verdict"] not in {"pass", "fail", "inconclusive"}
    ):
        raise ValueError("invalid explicit finish report")


def _validate_notice_harness(data: Mapping[str, Any]) -> None:
    if "harness" in data and bounded_child_harness(data["harness"]) is None:
        raise ValueError("invalid child notification harness")


def _validate_orphaned_from(data: Mapping[str, Any]) -> None:
    if "orphaned_from" in data:
        handle = data["orphaned_from"]
        if type(handle) is not str or not 0 < len(handle) <= _MAX_ORPHANED_FROM_LENGTH:
            raise ValueError("invalid orphaned_from handle")


def validate_child_idle_notification_data(data: Mapping[str, Any]) -> None:
    """Apply the bounded schema for a nonterminal child-idle notice."""

    if "orphaned_from" in data:
        # Optional routing metadata is validated outside the epoch-tracked shape.
        _validate_orphaned_from(data)
        data = {key: value for key, value in data.items() if key != "orphaned_from"}
    reject_unknown_keys(data, "child_idle_notification")
    _validate_notice_harness(data)
    question_id = data.get("ask_parent_question_id")
    if (
        data.get("origin") != "notification"
        or data.get("kind") != CHILD_IDLE_NOTIFICATION_KIND
        or data.get("status") != CHILD_IDLE_NOTIFICATION_KIND
        or type(data.get("child_instance_id")) is not str
        or not data["child_instance_id"]
        or len(data["child_instance_id"]) > 512
        or type(data.get("child_session_path")) is not str
        or not data["child_session_path"]
        or len(data["child_session_path"]) > 4_096
        or type(data.get("description")) is not str
        or not data["description"]
        or len(data["description"]) > 1_000
        or type(data.get("text")) is not str
        or not data["text"]
        or len(data["text"]) > MAX_AGENT_NOTIFICATION_TEXT
        or question_id is not None
        and (type(question_id) is not str or not question_id or len(question_id) > 512)
        or ("display_only" in data and data["display_only"] is not True)
    ):
        raise ValueError("invalid child idle notification")


def validate_child_hold_notification_data(data: Mapping[str, Any]) -> None:
    """Check a child's long provider hold; the shape stays open like child_question."""
    _validate_notice_harness(data)
    _validate_orphaned_from(data)

    if (
        data.get("origin") != "notification"
        or data.get("kind") != CHILD_HOLD_NOTIFICATION_KIND
        or data.get("status") != "held"
        or data.get("reason") not in CHILD_HOLD_REASONS
        or any(
            type(data.get(key)) is not str or not data[key]
            for key in (
                "child_instance_id",
                "child_session_path",
                "description",
                "until",
                "provider",
                "text",
            )
        )
        or len(data["text"]) > MAX_AGENT_NOTIFICATION_TEXT
        or type(data.get("account")) not in {str, type(None)}
        or type(data.get("retry_after")) not in {int, float}
        or ("provider_switch" in data and not valid_provider_switch(data["provider_switch"]))
    ):
        raise ValueError("invalid child hold notification")


def validate_child_stall_notification_data(data: Mapping[str, Any]) -> None:
    """Check a running child's no-progress notice; the shape stays open like child_hold."""
    _validate_notice_harness(data)
    _validate_orphaned_from(data)

    if (
        data.get("origin") != "notification"
        or data.get("kind") != CHILD_STALL_NOTIFICATION_KIND
        or data.get("status") != "stalled"
        or any(
            type(data.get(key)) is not str or not data[key]
            for key in (
                "child_instance_id",
                "child_session_path",
                "description",
                "last_progress_at",
                "text",
            )
        )
        or len(data["text"]) > MAX_AGENT_NOTIFICATION_TEXT
        or type(data.get("stalled_seconds")) is not int
        or data["stalled_seconds"] < 0
        or type(data.get("current_step")) not in {str, type(None)}
    ):
        raise ValueError("invalid child stall notification")



def validate_project_inbox_notification_data(data: Mapping[str, Any]) -> None:
    if (
        data.get("origin") != "notification"
        or data.get("kind") != PROJECT_INBOX_NOTIFICATION_KIND
        or data.get("status") != "new"
        or type(data.get("project_id")) is not str
        or not data["project_id"]
        or type(data.get("message_ids")) is not list
        or not data["message_ids"]
        or any(type(item) is not str or not item for item in data["message_ids"])
        or type(data.get("text")) is not str
        or not data["text"]
    ):
        raise ValueError("invalid project inbox notification")


def validate_child_question_notification_data(data: Mapping[str, Any]) -> None:
    _validate_notice_harness(data)
    if data.get("kind") == CHILD_QUESTION_NOTIFICATION_KIND:
        _validate_orphaned_from(data)
    if (
        data.get("origin") != "notification"
        or data.get("kind")
        not in {
            CHILD_QUESTION_NOTIFICATION_KIND,
            CHILD_QUESTION_WITHDRAWN_NOTIFICATION_KIND,
        }
        or type(data.get("child_instance_id")) is not str
        or not data["child_instance_id"]
        or type(data.get("question_id")) is not str
        or not data["question_id"]
        or type(data.get("description")) is not str
        or not data["description"]
        or type(data.get("text")) is not str
        or not data["text"]
    ):
        raise ValueError("invalid child question notification")
    if data["kind"] == CHILD_QUESTION_NOTIFICATION_KIND:
        if data.get("status") != "pending" or type(data.get("question")) is not str:
            raise ValueError("invalid child question notification")
    elif data.get("status") != "withdrawn":
        raise ValueError("invalid withdrawn child question notification")


def validate_task_exited_notification_data(data: Mapping[str, Any]) -> None:
    if (
        data.get("origin") != "notification"
        or data.get("kind") != TASK_EXITED_NOTIFICATION_KIND
        or type(data.get("task_id")) is not str
        or not data["task_id"]
        or type(data.get("headline")) is not str
        or not data["headline"]
        or type(data.get("exit_code")) not in {int, type(None)}
        or type(data.get("output_tail", "")) is not str
    ):
        raise ValueError("invalid task notification")


def validate_compact_completion_mirror(data: Mapping[str, Any]) -> None:
    """A root display mirror that keeps folded facts and points at its receipt.

    Load checks only the folded facts. The pointer is checked where it is read,
    so a bad pointer shows "child report unavailable" instead of failing the load;
    writers check it with ``valid_receipt_pointer``.
    """
    reject_unknown_keys(data, "agent_completion_mirror")
    if (
        data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND) != AGENT_COMPLETION_NOTIFICATION_KIND
        or data.get("display_only") is not True
        or any(
            type(data.get(key)) is not str or not data[key]
            for key in ("child_instance_id", "child_session_path", "description")
        )
        or data.get("status") not in {"completed", "error", "canceled"}
        or data.get("report_status", "done") not in {"done", "blocked", "failed"}
    ):
        raise ValueError("invalid agent completion mirror")


def validate_agent_notification_data(data: Mapping[str, Any]) -> None:
    """Apply the shared append/load contract for an agent notification."""
    if "mirror_of" in data:
        validate_compact_completion_mirror(data)
        return
    resolve_recorded_child_model(data)
    _validate_orphaned_from(data)

    if (
        data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
        != AGENT_COMPLETION_NOTIFICATION_KIND
        or type(data.get("child_instance_id")) is not str
        or not data["child_instance_id"]
        or type(data.get("child_session_path")) is not str
        or not data["child_session_path"]
        or type(data.get("description")) is not str
        or not data["description"]
        or data.get("status") not in {"completed", "error", "canceled"}
        or type(data.get("text")) is not str
        or not data["text"]
        or len(data["text"]) > MAX_AGENT_NOTIFICATION_TEXT
        or ("stats" in data and not valid_agent_stats(data["stats"]))
        or ("display_only" in data and data["display_only"] is not True)
        or not valid_killed_task_fields(data)
        or not _valid_explicit_finish_fields(data)
        or ("terminal_error" in data and (
            data["status"] != "error" or read_terminal_error(data["terminal_error"]) is None
        ))
    ):
        raise ValueError("invalid agent notification")


@dataclass(frozen=True, slots=True, init=False)
class _ValidatedAgentNotification:
    """A completion payload that can cross to the durable writer unchanged."""

    child_instance_id: str
    payload: bytes

    def __init__(self, data: dict[str, Any]) -> None:
        snapshot = copy.deepcopy(data)
        if type(snapshot) is not dict:
            raise ValueError("agent notification must be a JSON object")
        _validate_json_value(snapshot)
        validate_notification_data(snapshot)
        object.__setattr__(self, "child_instance_id", snapshot["child_instance_id"])
        object.__setattr__(self, "payload", json.dumps(
            snapshot, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True,
        ).encode("utf-8"))


def validate_child_recovered(data: Mapping[str, Any]) -> None:
    from ...storage_format import reject_unknown_keys

    _validate_notice_harness(data)
    kind = data.get("kind")
    suspended = kind == "child_suspended"
    if suspended:
        reject_unknown_keys(data, "child_suspended_notification")
    else:
        reject_unknown_keys(data, "child_recovered_notification")
    if (
        data.get("origin") != "notification" or kind not in ("child_recovered", "child_suspended")
        or data.get("display_only") is not True
        or any(type(data.get(key)) is not str or not 0 < len(data[key]) <= 4096 for key in (
            "child_instance_id", "child_session_path", "description", "text",
        ))
        or type(data.get("episode")) is not int or not 0 < data["episode"] < 2**63
        or data.get("logical_id") != f"{kind.replace('_', '-')}:{data['child_instance_id']}:{data['episode']}"
        or len(data["logical_id"]) > 512
    ):
        raise ValueError("invalid child recovery notice")


def validate_watch_result_data(data: Mapping[str, Any]) -> None:
    """Validate the accepted, owner-scoped result in the existing input log."""
    if set(data) != ACCEPTED_KEY_SETS["watch_result"]:
        raise ValueError("invalid watch result input fields")
    if data["kind"] != "watch_result" or data["origin"] != "notification":
        raise ValueError("invalid watch result input origin")
    if type(data["result_id"]) is not str or re.fullmatch(r"[a-f0-9]{32}", data["result_id"]) is None:
        raise ValueError("invalid watch result ID")
    owner = data["owner"]
    if (type(owner) is not dict or set(owner) != ACCEPTED_KEY_SETS["watch_result.owner"]
        or type(owner["session_id"]) is not str or not 0 < len(owner["session_id"]) <= 256
        or type(owner["incarnation_id"]) is not str or re.fullmatch(r"[a-f0-9]{32}", owner["incarnation_id"]) is None
        or owner["run_id"] is not None and (type(owner["run_id"]) is not str or not 0 < len(owner["run_id"]) <= 256)):
        raise ValueError("invalid watch result owner")
    encode_watch_scope(data["scope"])
    encode_watch_result(data["result"])


def _validate_fleet_notification(data: Mapping[str, Any]) -> None:
    # Fleet also uses session publication helpers; defer that import until decode.
    from ...fleet.provenance import validate_fleet_notification

    validate_fleet_notification(data)


NOTIFICATION_VALIDATORS = {
    FLEET_NOTIFICATION_KIND: _validate_fleet_notification,
    "child_recovered": validate_child_recovered,
    "child_suspended": validate_child_recovered,
    AGENT_COMPLETION_NOTIFICATION_KIND: validate_agent_notification_data,
    CHILD_IDLE_NOTIFICATION_KIND: validate_child_idle_notification_data,
    CHILD_HOLD_NOTIFICATION_KIND: validate_child_hold_notification_data,
    CHILD_STALL_NOTIFICATION_KIND: validate_child_stall_notification_data,
    TASK_EXITED_NOTIFICATION_KIND: validate_task_exited_notification_data,
    "watch_result": validate_watch_result_data,
    PROJECT_INBOX_NOTIFICATION_KIND: validate_project_inbox_notification_data,
    CHILD_QUESTION_NOTIFICATION_KIND: validate_child_question_notification_data,
    CHILD_QUESTION_WITHDRAWN_NOTIFICATION_KIND: validate_child_question_notification_data,
}
NOTIFICATION_KINDS = tuple(NOTIFICATION_VALIDATORS)


def validate_notification_data(data: Mapping[str, Any]) -> None:
    """Validate one persisted notification with a known durable kind.

    Rows written before notifications recorded ``origin`` omit the field.
    They are read as ``origin="notification"``, which is the only value
    writers use; writers still validate the full payload themselves.
    """

    kind = data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
    try:
        validator = NOTIFICATION_VALIDATORS[kind]
    except (KeyError, TypeError):
        raise ValueError("unknown notification kind") from None
    if kind == FLEET_NOTIFICATION_KIND:
        validate_child_notice(data)
        validator(data)
        return
    if DELIVERY_POLICY_BOUNDS in data:
        read_policy_bounds(data)
        data = public_notification_fields(data)
    if "origin" not in data:
        data = {**data, "origin": "notification"}
    validate_child_notice(data)
    validator(data)


def validate_compaction_data(data: Mapping[str, Any]) -> None:
    summary = data.get("summary")
    source_start = data.get("source_seq_start")
    source_end = data.get("source_seq_end")
    replaces = data.get("replaces", [])
    pinned_message = data.get("pinned_message")
    kind = data.get("kind", "summary")
    view = data.get("view")
    telemetry = data.get("telemetry")
    fact_floor = data.get("fact_floor")
    if type(summary) is not str or not summary.strip():
        raise ValueError("compaction summary must be a nonempty string")
    if (
        type(source_start) is not int
        or type(source_end) is not int
        or source_start <= 0
        or source_end < source_start
    ):
        raise ValueError("compaction source sequence must be integers")
    if (
        type(replaces) is not list
        or any(type(entry_id) is not str or not entry_id for entry_id in replaces)
        or len(replaces) != len(set(replaces))
    ):
        raise ValueError("compaction replaces must be unique string IDs")
    if pinned_message is not None:
        if type(pinned_message) is not dict:
            raise ValueError("compaction pinned message must be an object")
        pinned = Message.from_dict(pinned_message)
        if pinned.role is not MessageRole.USER:
            raise ValueError("compaction pinned message must be a user message")
    if kind not in {"summary", "evict"}:
        raise ValueError("unknown compaction kind")
    if kind == "evict":
        if "view_zlib" in data:
            # Items are checked when the view is resolved; a bad blob is an invalid view.
            _validate_view_zlib(data, replaces)
        elif "view_base" in data:
            raise ValueError("eviction view base requires a zlib view")
        elif type(view) is not list or not view:
            raise ValueError("eviction view must be a nonempty array")
        else:
            for item in view:
                if type(item) is not dict or type(item.get("seq")) is not int:
                    raise ValueError("invalid eviction view item")
                message = item.get("message")
                if type(message) is not dict:
                    raise ValueError("invalid eviction view message")
                Message.from_dict(message)
        if telemetry is not None and type(telemetry) is not dict:
            raise ValueError("eviction telemetry must be an object")
    elif (
        view is not None
        or "view_zlib" in data
        or "view_base" in data
        or telemetry is not None
        or fact_floor is not None
    ):
        raise ValueError("summary compaction cannot contain eviction data")


def _validate_view_zlib(data: Mapping[str, Any], replaces: list[str]) -> None:
    blob = data["view_zlib"]
    base = data.get("view_base")
    if "view" in data:
        raise ValueError("eviction marker stores one view form")
    if type(blob) is not str or not blob or not blob.isascii() or len(blob) > MAX_VIEW_ZLIB_BYTES:
        raise ValueError("invalid zlib eviction view")
    if "view_base" in data and (type(base) is not str or not base or base not in replaces):
        raise ValueError("eviction view base must be a replaced marker")
