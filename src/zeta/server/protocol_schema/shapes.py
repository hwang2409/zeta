"""JSON Schema fragments for serve wire shapes.

Pure data with no server imports; ``protocol_schema.bundle()`` joins them with
the protocol descriptors. Schemas describe what the server sends today and
stay open (no ``additionalProperties: false``) so additive fields stay valid.
``$ref`` targets resolve against the bundle root, ``#/$defs/<name>``.
"""

from __future__ import annotations

STRING = {"type": "string"}
INTEGER = {"type": "integer"}
BOOLEAN = {"type": "boolean"}
OBJECT = {"type": "object"}
STRINGS = {"type": "array", "items": STRING}


def _ref(name: str) -> dict[str, str]:
    return {"$ref": f"#/$defs/{name}"}


def _nullable(schema: dict[str, object]) -> dict[str, object]:
    return {"anyOf": [schema, {"type": "null"}]}


def _enum(*values: str | int) -> dict[str, object]:
    return {"enum": list(values)}


def _object(required: dict[str, object] | None = None, optional: dict[str, object] | None = None, *, closed: bool = False) -> dict[str, object]:
    schema: dict[str, object] = {"type": "object"}
    if required:
        schema["required"] = sorted(required)
    if required or optional:
        schema["properties"] = {**(required or {}), **(optional or {})}
    if closed:
        schema["additionalProperties"] = False
    return schema


_CONTENT_PATH = {"path": STRING, "size": INTEGER}
RELAY_AUTHORITY = {
    "const": "information",
    "description": 'generic wire compatibility projection; always "information"',
}
RELAY_ASSIGNMENT_SENDERS = {
    "type": "array",
    "items": STRING,
    "maxItems": 64,
    "uniqueItems": True,
    "description": "canonical ascending exact relay sender addresses (`<slug>/<project_id>/<name>`) authorized for trusted_assignment",
}

_NONNEGATIVE = {"type": "integer", "minimum": 0}
# the work a busy session holds (`session_close` refusals, `session_takeover` waits)
SESSION_WORK = _object(
    {"turn": BOOLEAN, "approvals": _NONNEGATIVE, "children": _NONNEGATIVE, "tasks": _NONNEGATIVE}, closed=True,
)
# the zeta host that holds a session's lease (`session_takeover`)
SESSION_HOLDER = _object({"surface": _nullable(_enum("tui", "serve", "headless", "child", "recovery")), "pid": INTEGER},
                         closed=True)
_NO_CEILING = "null means no ceiling, only with resident_budget_ceiling_v1"
_BUDGET_LIMIT = {"type": "integer", "minimum": 1, "maximum": 2**63 - 1}
_REQUEST_BUDGET_LIMIT = {
    **_nullable(_BUDGET_LIMIT),
    "description": "null means no ceiling, only in a resident body (window assignment_limit) "
                   "with resident_budget_ceiling_v1",
}
_BUDGET_METRICS = ("requests", "tokens", "provider_turns")
_BUDGET_SOURCE = {"type": "string", "pattern": "^[A-Za-z0-9_:-]{1,128}$"}

_WINDOW_ID = {"type": "string", "format": "date", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
_UTC = {"type": "string", "format": "date-time", "pattern": "Z$"}
_PERCENT = {"type": "integer", "minimum": 1, "maximum": 99}
_WINDOW_POLICY = {
    "kind": {"const": "utc_day"},
    "warning_percents": {"type": "array", "items": _PERCENT, "minItems": 1, "maxItems": 8, "uniqueItems": True,
                         "description": "Strictly increasing."},
}
_WINDOW_EVENT = {
    "event_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "window_id": _WINDOW_ID, "session_tree_budget_window": _ref("SessionTreeBudgetWindow"),
}
_WINDOW_SOURCE = {
    "metric": _enum(*_BUDGET_METRICS), "source_session_id": _BUDGET_SOURCE,
    "source_kind": _enum("foreground", "background", "notification", "compaction", "memory"),
}

DEFS: dict[str, dict[str, object]] = {
    "DeliveryToolPolicySummary": {
        **_object({
            "tools": _enum("base", "restricted"),
            "approval_mode": _enum("base", "ask", "deny"),
            "revision": {"type": "integer", "minimum": 1, "maximum": 2**63 - 1},
        }, {"tool_count": {"type": "integer", "minimum": 0, "maximum": 256}}, closed=True),
        "if": {"properties": {"tools": {"const": "restricted"}}},
        "then": {"required": ["tool_count"]},
        "else": {"not": {"required": ["tool_count"]}},
        "not": {"properties": {"tools": {"const": "base"}, "approval_mode": {"const": "base"}}},
    },
    "SessionTreeBudgetLimits": _object(dict.fromkeys(
        ("request_limit", "token_limit", "provider_turn_limit"), _REQUEST_BUDGET_LIMIT,
    ), closed=True),
    "SessionTreeBudget": _object({
        "root_session_id": _BUDGET_SOURCE, "state": _enum("active", "warning", "exhausted"),
        "warning_percent": {"const": 80}, "limits": _object(dict.fromkeys(_BUDGET_METRICS, _BUDGET_LIMIT), closed=True),
        "used": _object(dict.fromkeys(_BUDGET_METRICS, _NONNEGATIVE), closed=True),
        "remaining": _object(dict.fromkeys(_BUDGET_METRICS, _NONNEGATIVE), closed=True),
        "in_flight": _NONNEGATIVE, "exhausted": {"type": "array", "items": _enum(*_BUDGET_METRICS), "uniqueItems": True},
        "updated_at": {"type": "string", "format": "date-time"},
    }, closed=True),
    "ResidentAssignmentBudget": _object({
        "window_id": _WINDOW_ID, "starts_at": _UTC, "ends_at": _UTC,
        "limit": {**_nullable({"const": 200}), "description": _NO_CEILING},
        "used": {"type": "integer", "minimum": 0, "description": "at most 200 when limit is 200"},
        "remaining": {**_nullable({"type": "integer", "minimum": 0, "maximum": 200}), "description": _NO_CEILING},
        "reconciling": {"type": "integer", "minimum": 0, "maximum": 512},
    }, closed=True),
    "ResidentHealth": _object({
        "schema": {"const": "zeta.resident_health_v1"},
        "session_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
        "project_id": {"type": "string", "pattern": "^p_[0-9a-f]{32}$"},
        "process": _object({
            "state": _enum("starting", "ready", "degraded", "stopping", "stopped", "failed", "stale"),
            "pid": {"type": "integer", "minimum": 1},
            "started_at": _UTC,
            "updated_at": _UTC,
            "exit_code": _nullable(_NONNEGATIVE),
        }, closed=True),
        "relay": _object({
            "state": _enum("off", "joining", "live", "reconnecting", "degraded", "closed"),
            "address": _nullable({"type": "string", "maxLength": 194}),
            "reason": _nullable(_enum(
                "assignment_budget_missing",
                "assignment_budget_unreadable",
                "relay_offline",
                "relay_credentials_unavailable",
                "relay_credentials_invalid",
                "project_inbox_error",
                "provider_credentials_unavailable",
                "provider_auth_failed",
                "provider_offline",
                "budget_exhausted",
                "runtime_error",
            )),
        }, closed=True),
        "inbox": _object({
            "state": _enum("healthy", "degraded", "closed"),
            "reason": _nullable(_enum(
                "assignment_budget_missing",
                "assignment_budget_unreadable",
                "relay_offline",
                "relay_credentials_unavailable",
                "relay_credentials_invalid",
                "project_inbox_error",
                "provider_credentials_unavailable",
                "provider_auth_failed",
                "provider_offline",
                "budget_exhausted",
                "runtime_error",
            )),
            "turn": _enum("idle", "scheduled", "running", "stopping"),
        }, closed=True),
        "provider": _object({
            "state": _enum("ready", "degraded", "unknown"),
            "reason": _nullable(_enum(
                "assignment_budget_missing",
                "assignment_budget_unreadable",
                "relay_offline",
                "relay_credentials_unavailable",
                "relay_credentials_invalid",
                "project_inbox_error",
                "provider_credentials_unavailable",
                "provider_auth_failed",
                "provider_offline",
                "budget_exhausted",
                "runtime_error",
            )),
        }, closed=True),
        "memory": _object({"automatic": {"const": False}}, closed=True),
        "assignments": _ref("ResidentAssignmentBudget"),
        "tokens": _object({
            "window_id": _WINDOW_ID,
            "starts_at": _UTC,
            "ends_at": _UTC,
            "limit": {**_nullable({"const": 5_000_000}), "description": _NO_CEILING},
            "used": _NONNEGATIVE,
            "remaining": {**_nullable(_NONNEGATIVE), "description": _NO_CEILING},
            "in_flight": _NONNEGATIVE,
            "state": _enum("active", "warning", "exhausted"),
        }, closed=True),
        "last_turn": _object({
            "started_at": _nullable(_UTC),
            "ended_at": _nullable(_UTC),
            "outcome": _nullable(_enum("completed", "refused", "canceled", "interrupted", "failed")),
            "error_code": _nullable({"type": "string", "pattern": "^[a-z0-9_]{1,64}$"}),
        }, closed=True),
    }, {"deferred_assignments": {
        **_NONNEGATIVE,
        "description": "trusted assignments the last admission deferred for ledger capacity; "
                       "only with resident_budget_ceiling_v1",
    }}, closed=True),
    "SessionTreeBudgetWindowPolicy": _object(
        _WINDOW_POLICY, {"assignment_limit": {**_nullable({"const": 200}), "description": _NO_CEILING}}, closed=True,
    ),
    "SessionTreeBudgetWindow": _object({
        **_WINDOW_POLICY, "root_session_id": _BUDGET_SOURCE, "state": _enum("active", "warning", "exhausted"),
        "window_id": _WINDOW_ID, "starts_at": _UTC, "ends_at": _UTC, "updated_at": _UTC,
        "limits": _object(dict.fromkeys(_BUDGET_METRICS, _BUDGET_LIMIT), closed=True),
        "used": _object(dict.fromkeys(_BUDGET_METRICS, _NONNEGATIVE), closed=True),
        "remaining": _object(dict.fromkeys(_BUDGET_METRICS, _NONNEGATIVE), closed=True),
        "in_flight": _NONNEGATIVE, "exhausted": {"type": "array", "items": _enum(*_BUDGET_METRICS), "uniqueItems": True},
        "next_warning_percent": _nullable(_PERCENT),
    }, {"assignments": _ref("ResidentAssignmentBudget")}, closed=True),
    "SessionTreeBudgetWindowEvent": {"oneOf": [
        _object({**_WINDOW_EVENT, **_WINDOW_SOURCE, "transition": {"const": "warning"},
                 "threshold_percent": _PERCENT}, {"generation_id": _BUDGET_LIMIT}, closed=True),
        _object({**_WINDOW_EVENT, **_WINDOW_SOURCE, "transition": {"const": "exhausted"}},
                {"generation_id": _BUDGET_LIMIT}, closed=True),
        _object({**_WINDOW_EVENT, "transition": {"const": "renewal"}, "previous_window_id": _WINDOW_ID,
                 "skipped_windows": _NONNEGATIVE}, {"generation_id": _BUDGET_LIMIT}, closed=True),
    ]},
    "ToolCall": _object(
        {"id": STRING, "name": STRING, "arguments": OBJECT},
        # arguments_truncated with session_history_fidelity; approval_origin with tool_approval_origin
        {"arguments_truncated": BOOLEAN, "approval_origin": _enum("automatic", "user")},
    ),
    "ContentBlock": {"oneOf": [
        _object({"type": {"const": "text"}, "text": STRING}, _CONTENT_PATH),
        _object({"type": {"const": "image"}, "data": STRING, "mimeType": STRING}, _CONTENT_PATH),
        _object({"type": {"const": "thinking"}, "text": STRING}, {"body": STRING, "signature": STRING}),
        _object({"type": {"const": "redacted_thinking"}, "data": STRING}),
        _object({"type": {"const": "tool_use"}, "tool_call": _ref("ToolCall")}),
    ]},
    "ToolMemoryExclusion": _object(
        {
            "excluded_items": {"type": "integer", "minimum": 1},
            "types": {
                **_object(
                    optional={
                        "text": {"type": "integer", "minimum": 1},
                        "image": {"type": "integer", "minimum": 1},
                        "resource": {"type": "integer", "minimum": 1},
                    },
                    closed=True,
                ),
                "minProperties": 1,
            },
            "structured_content_omitted": BOOLEAN,
        },
        closed=True,
    ),
    "ToolResult": _object(
        {"tool_call_id": STRING, "content": STRING, "is_error": BOOLEAN},
        {
            "is_canceled": BOOLEAN,
            "content_blocks": {"type": "array"},
            "structured_content": True,
            "structured_content_truncated": _nullable(BOOLEAN),
            # with session_history_fidelity: bounded summary when MCP excluded spans exist
            "memory_exclusion": _ref("ToolMemoryExclusion"),
            # with session_history_fidelity: live-only receipt when a successful MCP result marked visible_response
            "visible_response": {"const": True},
            # with tool_timing_v1: UTC ISO-8601 dispatch and result times, both or neither
            "started_at": STRING,
            "ended_at": STRING,
        },
    ),
    "Message": _object(
        {"role": STRING, "content": {"type": "array", "items": _ref("ContentBlock")}},
        {"tool_result": _ref("ToolResult"), "metadata": OBJECT},
    ),
    "Approval": _object(
        {"request_id": STRING, "tool_call": _ref("ToolCall"), "delegated": BOOLEAN},
        {
            "agent_instance_id": STRING,
            "label": STRING,
            "warning": STRING,
            "harness": STRING,
            "approval_action": STRING,
            "approval_display": True,
        },
    ),
    # a status pending_approvals item has the live approval_request shape
    "StatusPendingApproval": _ref("Approval"),
    "Usage": {"type": "object", "description": "provider-defined JSON values"},
    # a content_read handle row (connections.py, history_projection.py) has no mime_type
    "Attachment": _object(
        {"name": STRING, "size": _nullable(INTEGER)},
        {"mime_type": STRING, "type": {"const": "attachment"}, "handle": STRING},
    ),
    # send host data; its canonical compact JSON is at most 16,384 UTF-8 bytes
    "HostContext": {
        **_object({"data": True}, {"label": {"type": "string", "minLength": 1, "maxLength": 80}}),
        "additionalProperties": False,
    },
    # the stored host data of a user message, with its canonical size
    "HostContextRow": _object({"data": True, "bytes": INTEGER}, {"label": STRING}),
    "SessionMetadata": _object(
        {
            "version": INTEGER, "session_id": STRING, "created_at": STRING, "updated_at": STRING,
            "provider": STRING, "model": STRING, "cwd": STRING, "retained_tail": INTEGER,
            "compaction_budget": INTEGER, "override_audit": {"type": "array", "items": OBJECT},
            "system_prompt": STRING, "context_files": STRINGS,
            "skill_catalog": _nullable({"type": "array", "items": OBJECT}),
            "agent_catalog": _nullable({"type": "array", "items": OBJECT}),
            "vim_mode": BOOLEAN, "budget_pinned": BOOLEAN, "plan_mode": BOOLEAN, "name": STRING,
            "approval_mode": _nullable(STRING), "project_id": _nullable(STRING),
            "project_role": _nullable(STRING), "parent_session_id": _nullable(STRING),
            "relay_authority": RELAY_AUTHORITY,
            "project_memory_offset": _nullable(INTEGER), "project_memory_length": _nullable(INTEGER),
            "project_memory_digest": _nullable(STRING), "prompt_recipe": _nullable(STRING),
            "prompt_components": OBJECT, "tool_allow": _nullable(STRINGS), "tool_deny": STRINGS,
            "selected_accounts": OBJECT, "account_switch_sequences": OBJECT,
            "native_context_boundaries": OBJECT,
        },
        {
            "profile": STRING,
            "model_class": STRING,
            "relay_address": {**STRING, "description": "relay address `<slug>/<project_id>/<name>`"},
            "tool_allow_layers": {"type": "array", "items": STRINGS},
            # list_sessions rows only; in_scope only with session_in_scope
            "first_message_preview": STRING, "in_use": BOOLEAN, "owner_pid": INTEGER,
            "resident": BOOLEAN, "in_scope": _nullable(BOOLEAN),
        },
    ),
    "EventParams": _object(
        {"event": STRING},
        # stream_id and seq appear on replay streams (session_replay_seq)
        {"session_id": _nullable(STRING), "stream_id": STRING, "seq": INTEGER},
    ),
}

_DATA = {"data": OBJECT}


_ORPHANED_FROM = {"orphaned_from": {"type": "string", "minLength": 1, "maxLength": 512}}


def _notice(kind: str, required: dict[str, object], optional: dict[str, object] | None = None) -> dict[str, object]:
    """One notification payload as the store validator for ``kind`` accepts it."""
    routed = _ORPHANED_FROM if kind in {"child_idle", "child_hold", "child_stall", "child_question"} else {}
    # rows stored before origin existed omit it
    return {"data": _object(
        {"kind": {"const": kind}, **required},
        {"origin": {"const": "notification"}, "harness": STRING, **routed, **(optional or {})},
    )}


_TEXT = {"type": "string", "minLength": 1}
_CHILD_NOTICE = {"child_instance_id": _TEXT, "child_session_path": _TEXT, "description": _TEXT, "text": _TEXT}
# agent_completion may omit origin and kind; serve adds the resolved model
_AGENT_COMPLETION = {"data": _object(
    {**_CHILD_NOTICE, "status": _enum("completed", "error", "canceled", "turn_limit")},
    {
        "origin": {"const": "notification"}, "kind": {"const": "agent_completion"}, "harness": STRING,
        # a live turn_limit completion names the child's handoff file; it is never stored
        "handoff_path": STRING,
        "model": _nullable(STRING), "stats": OBJECT, "display_only": {"const": True},
        "killed_task_ids": STRINGS, "killed_task_count": INTEGER, "killed_task_ids_truncated": BOOLEAN,
        "report_status": _enum("done", "blocked", "failed"), "summary": STRING,
        "head_sha": _nullable(STRING), "verdict": _nullable(_enum("pass", "fail", "inconclusive")),
        "terminal_error": OBJECT,
        **_ORPHANED_FROM,
    },
)}
_RECOVERY = {**_CHILD_NOTICE, "display_only": {"const": True}, "episode": INTEGER, "logical_id": STRING}
_QUESTION = {"child_instance_id": _TEXT, "question_id": _TEXT, "description": _TEXT, "text": _TEXT}
NOTICES: dict[str, dict[str, object]] = {
    "child_idle": _notice(
        "child_idle", {**_CHILD_NOTICE, "status": {"const": "child_idle"}},
        {"ask_parent_question_id": _TEXT, "display_only": {"const": True}},
    ),
    "child_recovered": _notice("child_recovered", _RECOVERY),
    "child_suspended": _notice("child_suspended", _RECOVERY),
    "child_hold": _notice("child_hold", {
        **_CHILD_NOTICE, "status": {"const": "held"}, "reason": _enum(
            "rate_limit", "subscription_limit", "login_required", "model_unavailable",
        ),
        "until": _TEXT, "provider": _TEXT, "account": _nullable(STRING), "retry_after": {"type": "number"},
    }, {"provider_switch": OBJECT}),
    "child_stall": _notice("child_stall", {
        **_CHILD_NOTICE, "status": {"const": "stalled"}, "last_progress_at": _TEXT,
        "stalled_seconds": INTEGER, "current_step": _nullable(STRING),
    }),
    "task_exit_notification": _notice(
        "task_exited", {"task_id": _TEXT, "headline": _TEXT, "exit_code": _nullable(INTEGER)},
        {"output_tail": STRING, "background_phase": STRING, "note": STRING},
    ),
    "watch_result": {"data": _object(
        {"kind": {"const": "watch_result"}, "result_id": _TEXT, "status": {"const": "accepted"}},
        {"origin": {"const": "notification"}, "notification_id": STRING, "tui_presented": BOOLEAN},
        closed=True,
    )},
    "fleet_message": _notice("fleet_message", {
        "event_id": {"type": "string", "pattern": "^fleet:[0-9a-f]{32}$"},
        "operation_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"},
        "fleet": _object({
            "origin": {"const": "fleet"}, "author": {"const": "external"},
            "authority": {"const": "information"}, "from": _enum("fleet_controller", "local_tui"),
            "text": {"type": "string", "minLength": 1, "maxLength": 8192},
        }, {"on_behalf_of": _object({"label": {"type": "string", "minLength": 1, "maxLength": 192}}, closed=True)},
            closed=True),
    }),
    "project_inbox_notification": _notice("project_inbox", {
        "status": {"const": "new"}, "project_id": _TEXT, "message_ids": {"type": "array", "items": _TEXT, "minItems": 1},
        "text": _TEXT,
    }),
    # a live health change; never stored, so it has no origin
    "attention_forms_changed": {"data": _object({"count": INTEGER})},
    "project_inbox_health": {"data": _object(
        {"kind": {"const": "project_inbox_health"}, "state": _enum("healthy", "degraded"), "session_id": STRING},
        {"reason": STRING},
    )},
    "child_question": _notice("child_question", {**_QUESTION, "status": {"const": "pending"}, "question": STRING}),
    "child_question_withdrawn": _notice("child_question_withdrawn", {**_QUESTION, "status": {"const": "withdrawn"}}),
}
_COMPACTION_CAUSE = _enum("idle", "request")
_CHILD_STREAM = {"agent_instance_id": STRING}  # child-run stream events name the child
_CHILD_ROW = {"run_id": STRING, "child": OBJECT}

# event params beyond EventParams, keyed by wire name: (required, optional)
_EVENT_FIELDS: dict[str, tuple[dict[str, object], dict[str, object]]] = {
    "agent_start": (_DATA, {}),
    "turn_start": ({"data": _object(optional={"cause": _nullable({"type": "array"})})}, {}),
    # turn 0: an idle-time run between turns; cause, outcome, request_tokens need session_compact_v1
    "compaction_start": ({"data": _object({"turn": INTEGER}, {"cause": _COMPACTION_CAUSE})}, {}),
    "compaction_end": ({"data": _object({"turn": INTEGER, "token_count": INTEGER}, {
        "cause": _COMPACTION_CAUSE,
        "outcome": _enum("committed", "floor_above_target", "cancelled", "stale"),
        "request_tokens": INTEGER,
    })}, {}),
    "message_start": (_DATA, {}),
    "assistant_delta": ({"delta": STRING, "kind": STRING}, _CHILD_STREAM),
    # data only when the provider stream ended early
    "assistant_message": ({"message": _ref("Message")}, {**_CHILD_STREAM, "data": _object(
        {"truncated": {"const": True}}, {"dropped_tool_calls": INTEGER},
    )}),
    # every retry builder sends display text; the rest depends on the retry kind
    "retry": ({"data": _object({"text": STRING})}, {}),
    "assistant_reset": ({}, {**_DATA, **_CHILD_STREAM}),
    "approval_request": ({}, {}),
    "approval_end": (
        {"request_id": STRING, "tool_call": _ref("ToolCall"), "data": OBJECT},
        {"reason": STRING},
    ),
    "tool_start": ({"tool_call": _nullable(_ref("ToolCall")), "data": OBJECT}, {"started_at": STRING}),
    "tool_output": ({"tool_call": _nullable(_ref("ToolCall")), "output": STRING, "data": OBJECT}, {}),
    "tool_end": (
        {"tool_call": _nullable(_ref("ToolCall")), "tool_result": _nullable(_ref("ToolResult")), "data": OBJECT},
        {},
    ),
    # before protocol 1.2 every notification kind arrives as sub_agent_receipt
    "sub_agent_receipt": ({"data": {"anyOf": [
        _AGENT_COMPLETION["data"], *(notice["data"] for notice in NOTICES.values()),
        # relay status notice (runtime/loop/relay.py)
        _object({"kind": {"const": "harness_notice"}, "notification_id": STRING, "text": STRING}),
        # unmapped kinds also ride this event (event_contract.notification_wire_event), so the set stays open
        _object({"kind": STRING}),
    ]}}, {}),
    **{name: (notice, {}) for name, notice in NOTICES.items()},
    "child_message_delivered": ({"data": _object({
        "agent_instance_id": STRING, "child_session_id": STRING, "prompt_id": STRING, "child_label": STRING,
        "preview": STRING,
    })}, {}),
    "account_limit": ({"data": _object({
        "account": STRING, "resets_at": STRING, "window_minutes": INTEGER, "reset_local": STRING,
    }, {"reset_known": BOOLEAN, "detail": STRING})}, {}),
    "account_state_unknown": (_DATA, {}),
    "model_successor": ({"data": _object({
        "configured_model": STRING, "successor_model": STRING, "provider": STRING,
        "source": _enum("profile", "settings", "default"), "account": STRING,
    })}, {}),
    # a child names itself with ``agent_instance_id``; a root session's own switch has none
    "account_failover": ({"data": _object({
        "cause": _enum("usage_limit", "account_limit", "login_required", "model_unavailable"),
        "class": _nullable(STRING), "from_account": _nullable(STRING), "to_account": STRING,
        "from_model": STRING, "to_model": STRING,
    }, {"agent_instance_id": STRING}, closed=True)}, {}),
    # every builder sends tool_calls; the agent loop also sends turn and sometimes completion
    "turn_end": ({"data": _object({"tool_calls": INTEGER}, {"turn": INTEGER, "completion": True})}, {}),
    # a session_history row only; never sent live
    "served_turn_end": (
        {"data": _object({
            "turn_id": STRING, "reason": _enum("completed", "user_stop", "error", "disconnect"),
        })},
        {"id": STRING, "role": STRING},
    ),
    "agent_end": (_DATA, {}),
    # live only, never in session_history; one per root turn end or new approval wait
    "operator_notification": ({"data": _object({"kind": _enum("completion", "approval", "error")}, closed=True)}, {}),
    # the frame-size fallback drops data
    "error": ({"error": _object({"code": STRING, "message": STRING})}, {
        "data": _object(optional={"session_tree_budget": _ref("SessionTreeBudget"),
                                  "session_tree_budget_window": _ref("SessionTreeBudgetWindow")}),
    }),
    "notification_context_associated": ({"data": _ref("NotificationContextAssociation")}, {}),
    "notification_context_claimed": ({"data": _ref("NotificationContextClaim")}, {}),
    "delivery_tool_policy_changed": ({"data": _ref("DeliveryToolPolicySummary")}, {}),
    "session_tree_budget_window_changed": ({"data": _ref("SessionTreeBudgetWindowEvent")}, {}),
    "session_tree_budget_changed": ({"data": _object({
        "transition": _enum("warning", "exhausted"), "metric": _enum(*_BUDGET_METRICS),
        "source_session_id": _BUDGET_SOURCE,
        "source_kind": _enum("foreground", "background", "notification", "compaction", "memory"),
        "session_tree_budget": _ref("SessionTreeBudget"),
    }, closed=True)}, {}),
    "session_tree_budget_config_changed": ({"data": _object({
        "change_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "state": _enum("active", "cleared"),
        "session_tree_budget": _nullable(_ref("SessionTreeBudget")),
    }, {"session_tree_budget_window": _nullable(_ref("SessionTreeBudgetWindow"))}, closed=True)}, {}),
    "delivery_status": (
        {
            "id": STRING, "role": {"const": "system"}, "delivery_id": STRING, "method": {"const": "steer"},
            "status": {"const": "dropped"}, "content": {"type": "array", "items": _ref("ContentBlock")},
        },
        {"reason": _enum("restart", "abort", "clear", "disconnect", "turn_end", "failed")},
    ),
    "memory_updated": ({"session_id": STRING, "message": STRING}, {}),
    "turn_aborted": ({}, {}),
    "usage": ({"usage": _ref("Usage")}, {}),
    "user_message": (
        {"text": STRING, "mode": STRING, "attachments": {"type": "array", "items": _ref("Attachment")}},
        {"delivery_id": STRING, "host_context": _ref("HostContextRow")},
    ),
    "session_grants_changed": (
        {"data": _object({
            "change": _enum("grant", "revoke", "clear", "reset"), "changed": STRINGS, "grants": OBJECT,
        })},
        {},
    ),
    "session_settings_changed": (
        {"data": _object(
            {"model": STRING, "approval_mode": STRING},
            {"relay_assignment_senders": RELAY_ASSIGNMENT_SENDERS, "warning": STRING},
        )},
        {},
    ),
    "replay_stream_ended": (
        {"session_id": STRING, "stream_id": STRING, "reason": _enum("session_replaced", "evicted", "rejoined")},
        {},
    ),
    "config_changed": ({"data": _object({
        "changes": _object(
            {"skills": OBJECT, "agents": OBJECT},
            {"home_instruction": _object({"active_revision": {"type": "string", "pattern": "^[0-9a-f]{64}$"}}, closed=True)},
        ),
        "diagnostics": STRINGS,
        "message": STRING,
    })}, {}),
    "child_started": ({**_CHILD_ROW, "sequence": INTEGER}, {}),
    # sequence is null until the child_started row's sequence is known
    "child_progress": ({**_CHILD_ROW, "sequence": _nullable(INTEGER), "revision": INTEGER}, {}),
    "child_ended": ({**_CHILD_ROW, "sequence": INTEGER}, {}),
    "background_task_updated": ({"session_id": STRING, "task": OBJECT}, {}),
    "session_retention": (
        {"data": _object({
            "timestamp": STRING, "mode": STRING, "days": INTEGER,
            "armed_by_zeta_version": _nullable(STRING), "preview_id": _nullable(STRING),
            "cutoff": _nullable(STRING), "root_ids": STRINGS, "count": INTEGER,
            "descendant_count": INTEGER, "bytes": INTEGER, "skip_counts": OBJECT,
            "progress_counts": OBJECT, "errors": STRINGS, "disable_pending": BOOLEAN,
        })},
        {},
    ),
    "todo_updated": ({"session_id": STRING, "todo": {"type": "array", "items": OBJECT}}, {}),
    "zeta_updated": (
        {"session_id": {"type": "null"}, "data": _object({"old_revision": STRING, "new_revision": STRING})},
        {},
    ),
    "server_closing": ({"data": _object({"reason": {"const": "shutdown"}, "instance_id": STRING})}, {}),
    "parked_session_changed": (
        {
            "session_id": STRING,
            "data": _object({
                "session_id": STRING,
                "state": _enum("running", "tool", "idle", "closed"),
                "pending_approvals": INTEGER,
                "last_turn_outcome": _nullable(_object({"turn_id": STRING, "reason": STRING})),
            }),
        },
        {},
    ),
}

# events whose params also match a shared type
_EVENT_BASES = {"approval_request": "Approval"}

EVENT_PARAMS: dict[str, dict[str, object]] = {
    name: {
        "allOf": [_ref("EventParams"), *([_ref(_EVENT_BASES[name])] if name in _EVENT_BASES else [])],
        **_object({"event": {"const": name}, **required}, optional),
    }
    for name, (required, optional) in _EVENT_FIELDS.items()
}

# error data fields beyond ``code``, keyed by ErrorDescriptor name: (always sent, sometimes sent)
_RETRYABLE: tuple[dict[str, object], dict[str, object]] = ({}, {"retryable": BOOLEAN})
_COMMAND = {"type": "string", "maxLength": 512}
_SETUP_COMMON = {
    "provider": _nullable(_enum("claude", "codex", "ollama")),
    "accounts": {"type": "array", "maxItems": 20, "items": _object({
        "account": {"type": "string", "maxLength": 74},
        "label": {"type": "string", "maxLength": 64},
        "provider": _enum("claude", "codex"), "available": BOOLEAN,
    })},
    "accounts_truncated": BOOLEAN,
    "recoveries": {"type": "array", "maxItems": 20, "items": {
        "type": "array", "maxItems": 3,
        "items": _object({"surface": _enum("cli", "serve"), "command": _COMMAND}),
    }},
    "recoveries_truncated": BOOLEAN, "retryable": {"const": False},
}
ERROR_DATA_FIELDS: dict[str, tuple[dict[str, object], dict[str, object]]] = {
    "SETUP_REQUIRED": ({**_SETUP_COMMON, "reason": _enum(
        "provider_missing", "login_required", "account_default_missing", "account_unavailable",
        "account_registry_conflict", "account_registry_corrupt",
    )}, {
        "registry_state": _enum("missing_with_account_dirs", "corrupt_or_conflicting"),
        "evidence": {"type": "array", "maxItems": 5, "items": {"type": "string", "maxLength": 74}},
        "evidence_truncated": BOOLEAN, "action": _COMMAND,
    }),
    "HOME_UNSAFE": ({**_SETUP_COMMON, "reason": {"const": "home_unsafe"},
        "kind": _enum("symlink", "not_directory", "wrong_owner", "unsafe_mode", "darwin_acl", "missing_parent", "parent_unsafe"),
        "evidence": _object({"home_role": _enum("zeta", "account"), "component_index": _NONNEGATIVE, "reason": STRING}),
        "action": _COMMAND, "recovery_commands": {"type": "array", "maxItems": 1, "items": _COMMAND},
    }, {}),
    "SETTINGS_MALFORMED": ({}, {**_SETUP_COMMON, "reason": {"const": "settings_malformed"}, "action": _COMMAND}),
    "SETTINGS_UNSAFE": ({}, {**_SETUP_COMMON, "reason": {"const": "settings_unsafe"}, "action": _COMMAND}),
    "HOME_INSTRUCTION_UNSAFE": ({"reason": {"const": "unsafe_path"}}, {}),
    "HOME_INSTRUCTION_REFRESH_BUSY": ({"reason": {"const": "home_instruction_refresh_busy"}}, {}),
    "HOME_INSTRUCTION_NOT_APPLICABLE": ({"reason": {"const": "home_instruction_not_applicable"}}, {}),
    "NEW_SESSION_OPERATION_IN_PROGRESS": ({"retryable": {"const": True}}, {}),
    "NOTIFICATION_CONTEXT_INVALID": ({"reason": _enum("keys", "work", "correlation_key", "context", "depth", "count", "ttl")}, {}),
    "NOTIFICATION_CONTEXT_TOO_LARGE": ({"limit_bytes": {"const": 16_384}, "bytes": INTEGER}, {}),
    "NOTIFICATION_CONTEXT_WORK_NOT_FOUND": ({"work": _object({"kind": _enum("child_run", "background_task"), "id": STRING})}, {}),
    "NOTIFICATION_CONTEXT_CAPACITY": ({"limit": {"const": 256}}, {}),
    "SESSION_TREE_BUDGET_CONFLICT": ({}, dict.fromkeys(
        ("request_limit", "token_limit", "provider_turn_limit"), _BUDGET_LIMIT,
    )),
    "SESSION_TREE_BUDGET_WINDOW_CONFLICT": ({
        "session_tree_budget": _nullable(_ref("SessionTreeBudgetLimits")),
        "session_tree_budget_window": _nullable(_ref("SessionTreeBudgetWindowPolicy")),
    }, {}),
    "PROTOCOL_MISMATCH": ({}, {"requested": True, "supported": STRINGS}),
    "OPERATION_BUSY": ({}, {
        "reason": STRING, "parked": STRINGS, "session_id": STRING,
        "owner": _object(optional={"surface": STRING, "pid": INTEGER}),
    }),
    "SESSION_CONTROLLED": (
        {"session_id": STRING},
        {"holder": _object(optional={"client_version": STRING, "connected_for_ms": INTEGER})},
    ),
    "CORRUPT_TRANSCRIPT": ({
        "kind": STRING, "row": _nullable(INTEGER), "repairable": BOOLEAN, "session_id": STRING,
        "actions": {"type": "array", "items": _object(
            {"method": {"const": "repair_transcript"}, "session_id": STRING, "requires_confirmation": BOOLEAN},
            {"child_run_id": STRING},
        )},
    }, {}),
    "TRANSCRIPT_REPAIR_REQUIRES_UPGRADE": ({"home_epoch": INTEGER, "required_epoch": INTEGER}, {}),
    "HOST_CONTEXT_INVALID": ({"reason": _enum("keys", "label", "data")}, {}),
    "HOST_CONTEXT_TOO_LARGE": ({"limit_bytes": INTEGER, "bytes": INTEGER}, {}),
    "ACCOUNT_LOCK_TIMEOUT": _RETRYABLE,
    "PROJECT_REGISTRY_BUSY": _RETRYABLE,
    "STATE_READ_UNAVAILABLE": _RETRYABLE,
    "STALE_STATE_SNAPSHOT": _RETRYABLE,
    "TELEMETRY_OFF": _RETRYABLE,
    "SETTINGS_BUSY": _RETRYABLE,
    "OBSERVER_READ_ONLY": ({"method": STRING}, {"reason": {"const": "observer_read_only"}}),
    "PROJECT_NOT_FOUND": ({"project_id": STRING}, {}),
    "PROFILE_NOT_FOUND": ({"reason": {"const": "profile_not_found"}}, {}),
    "INVALID_PROFILE": ({"reason": {"const": "invalid_profile"}}, {}),
    "MODEL_CLASS_NOT_FOUND": ({"reason": {"const": "model_class_not_found"}}, {}),
    "SESSION_GRANT_NOT_FOUND": ({"grant": STRING}, {}),
    "SESSION_ID_AMBIGUOUS": ({"session_id": STRING, "candidates": STRINGS}, {}),
    "SESSION_MISMATCH": ({}, {"attached_session_id": _nullable(STRING), "session_id": STRING}),
    # session_id from resume and session visibility, id from the state_session selector
    "SESSION_NOT_FOUND": ({}, {"session_id": STRING, "id": STRING}),
    "SESSION_NOT_OWNED": ({}, {"session_id": STRING}),
    "SESSION_BUSY": ({"work": SESSION_WORK}, {}),
    "HOLDER_UNREACHABLE": ({"holder": SESSION_HOLDER}, {}),
    "SESSION_OUT_OF_SCOPE": ({"reason": STRING, "session_id": STRING, "scope_project_id": _nullable(STRING)}, {}),
    "MCP_TOOL_REFRESH_FAILED": ({"session_id": STRING, "reason": STRING}, {"server": STRING}),
    "CORRUPT_STATE": ({"resource": STRING}, {}),
    "MODEL_UNAVAILABLE": ({
        "reason": {"const": "model_not_in_accessible_catalog"}, "model": STRING, "account": STRING,
        "available_models": {"type": "array", "maxItems": 12, "items": STRING},
        "available_count": _NONNEGATIVE,
        "available_on": {"type": "array", "maxItems": 12, "items": STRING},
        "checked_at": STRING,
    }, {}),
    "TRACE_NOT_FOUND": ({"id": STRING}, {}),
    "TELEMETRY_OPERATION_NOT_FOUND": ({"operation_id": STRING}, {}),
    "TELEMETRY_EVIDENCE_NOT_FOUND": ({"operation_id": STRING, "relation": STRING, "series_id": STRING}, {}),
    "STALE_REVISION": ({}, {"current_revision": STRING}),
    "TELEMETRY_UNAVAILABLE": ({}, {"detail": STRING}),
    # no declared data code: code and reason are both stale_<family>_revision
    "STALE_RESOURCE_REVISION": (
        {"code": {"type": "string", "pattern": "^stale_[a-z_]+_revision$"},
         "reason": {"type": "string", "pattern": "^stale_[a-z_]+_revision$"}},
        {},
    ),
}

# protocol_version values are the bundle's protocol_versions
HELLO_PARAMS = _object(
    {"protocol_version": STRING},
    {
        "client_version": STRING,
        "features": STRINGS,
        "role": _enum("controller", "observer", "fleet_controller"),
        "session_id": STRING,
        "mcp_bindings": {"type": "array", "items": OBJECT},
        "token": STRING,
    },
)

HELLO_RESULT = _object(
    {
        "protocol_version": STRING,
        "server": {"const": "zeta"},
        "capabilities": _object(
            {"requests": STRINGS, "notifications": {"type": "array", "items": {"const": "event"}}},
            {"features": STRINGS, "read_scope": _enum("home", "launch")},
        ),
        "instance_id": STRING,
        "enforce_approvals": BOOLEAN,
        "default_approval_mode": STRING,
        "persistent_approval_grants_allowed": BOOLEAN,
    },
    {
        "notices": STRINGS,
        # web_identity_v1: how the hosted web app's socket was admitted
        "web_identity": _object({"kind": _enum("tailnet", "local")}, {"login": STRING}),
        # the home is below this server's storage epoch, so these features stay off
        "storage_upgrade": _object({
            "home_epoch": INTEGER,
            "target_epoch": INTEGER,
            "unavailable_features": STRINGS,
            "command": STRING,
        }),
    },
)
