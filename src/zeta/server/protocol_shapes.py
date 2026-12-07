"""JSON Schema fragments for serve wire shapes; the protocol descriptors carry them.

Pure data with no server imports, so ``protocol.py`` can attach each fragment
to its descriptor at import. Schemas describe what the server sends today and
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


def _enum(*values: str) -> dict[str, object]:
    return {"enum": list(values)}


def _object(required: dict[str, object] | None = None, optional: dict[str, object] | None = None) -> dict[str, object]:
    schema: dict[str, object] = {"type": "object"}
    if required:
        schema["required"] = sorted(required)
    if required or optional:
        schema["properties"] = {**(required or {}), **(optional or {})}
    return schema


_CONTENT_PATH = {"path": STRING, "size": INTEGER}

DEFS: dict[str, dict[str, object]] = {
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
    "ToolResult": _object(
        {"tool_call_id": STRING, "content": STRING, "is_error": BOOLEAN},
        {
            "is_canceled": BOOLEAN,
            "content_blocks": {"type": "array"},
            "structured_content": True,
            "structured_content_truncated": _nullable(BOOLEAN),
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
            "harness": STRING,
            "approval_action": STRING,
            "approval_display": True,
        },
    ),
    # a status pending_approvals item has the live approval_request shape
    "StatusPendingApproval": _ref("Approval"),
    "Usage": {"type": "object", "description": "provider-defined JSON values"},
    "Attachment": _object({"name": STRING, "mime_type": STRING, "size": _nullable(INTEGER)}),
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
            "relay_authority": _enum("information", "trusted_assignment"),
            "project_memory_offset": _nullable(INTEGER), "project_memory_length": _nullable(INTEGER),
            "project_memory_digest": _nullable(STRING), "prompt_recipe": _nullable(STRING),
            "prompt_components": OBJECT, "tool_allow": _nullable(STRINGS), "tool_deny": STRINGS,
            "selected_accounts": OBJECT, "account_switch_sequences": OBJECT,
            "native_context_boundaries": OBJECT,
        },
        {
            "relay_address": STRING,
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
_CHILD_STREAM = {"agent_instance_id": STRING}  # child-run stream events name the child
_CHILD_ROW = {"run_id": STRING, "child": OBJECT}

# event params beyond EventParams, keyed by wire name: (required, optional)
_EVENT_FIELDS: dict[str, tuple[dict[str, object], dict[str, object]]] = {
    "agent_start": ({}, _DATA),
    "turn_start": ({"data": _object(optional={"cause": _nullable({"type": "array"})})}, {}),
    "compaction_start": ({}, _DATA),
    "compaction_end": ({}, _DATA),
    "message_start": ({}, _DATA),
    "assistant_delta": ({"delta": STRING, "kind": STRING}, _CHILD_STREAM),
    "assistant_message": ({"message": _ref("Message")}, _CHILD_STREAM),
    "retry": (_DATA, {}),
    "assistant_reset": ({}, {**_DATA, **_CHILD_STREAM}),
    "approval_request": ({}, {}),
    "approval_end": (
        {"request_id": STRING, "tool_call": _ref("ToolCall"), "data": OBJECT},
        {"reason": STRING},
    ),
    "tool_start": ({"tool_call": _nullable(_ref("ToolCall")), "data": OBJECT}, {}),
    "tool_output": ({"tool_call": _nullable(_ref("ToolCall")), "output": STRING, "data": OBJECT}, {}),
    "tool_end": (
        {"tool_call": _nullable(_ref("ToolCall")), "tool_result": _nullable(_ref("ToolResult")), "data": OBJECT},
        {},
    ),
    "sub_agent_receipt": (_DATA, {}),
    "child_idle": (_DATA, {}),
    "child_recovered": (_DATA, {}),
    "child_suspended": (_DATA, {}),
    "child_hold": (_DATA, {}),
    "task_exit_notification": (_DATA, {}),
    "project_inbox_notification": (_DATA, {}),
    "project_inbox_health": (_DATA, {}),
    "child_question": (_DATA, {}),
    "child_question_withdrawn": (_DATA, {}),
    "child_message_delivered": (_DATA, {}),
    "account_limit": (_DATA, {}),
    "account_state_unknown": (_DATA, {}),
    "turn_end": ({}, _DATA),
    # a session_history row only; never sent live
    "served_turn_end": (
        {"data": _object({
            "turn_id": STRING, "reason": _enum("completed", "user_stop", "error", "disconnect"),
        })},
        {"id": STRING, "role": STRING},
    ),
    "agent_end": ({}, _DATA),
    # the frame-size fallback drops data
    "error": ({"error": _object({"code": STRING, "message": STRING})}, _DATA),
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
        {"delivery_id": STRING},
    ),
    "session_grants_changed": (
        {"data": _object({
            "change": _enum("grant", "revoke", "clear", "reset"), "changed": STRINGS, "grants": OBJECT,
        })},
        {},
    ),
    "session_settings_changed": ({"data": _object({"model": STRING, "approval_mode": STRING})}, {}),
    "replay_stream_ended": (
        {"session_id": STRING, "stream_id": STRING, "reason": _enum("session_replaced", "evicted", "rejoined")},
        {},
    ),
    "config_changed": (_DATA, {}),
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

# error data fields beyond ``code``, keyed by ErrorDescriptor name; every field is optional
ERROR_DATA_FIELDS: dict[str, dict[str, object]] = {
    "PROTOCOL_MISMATCH": {"requested": True, "supported": STRINGS},
    "OPERATION_BUSY": {"reason": STRING, "parked": STRINGS},
    "SESSION_CONTROLLED": {
        "session_id": STRING, "holder": _object(optional={"client_version": STRING, "connected_for_ms": INTEGER}),
    },
    "CORRUPT_TRANSCRIPT": {
        "kind": STRING, "row": INTEGER, "repairable": BOOLEAN, "session_id": STRING, "actions": {"type": "array"},
    },
    "TRANSCRIPT_REPAIR_REQUIRES_UPGRADE": {"home_epoch": INTEGER, "required_epoch": INTEGER},
    "ACCOUNT_LOCK_TIMEOUT": {"retryable": BOOLEAN},
    "PROJECT_REGISTRY_BUSY": {"retryable": BOOLEAN},
    "STATE_READ_UNAVAILABLE": {"retryable": BOOLEAN},
    "STALE_STATE_SNAPSHOT": {"retryable": BOOLEAN},
    "TELEMETRY_OFF": {"retryable": BOOLEAN},
    "SETTINGS_BUSY": {"retryable": BOOLEAN},
    "OBSERVER_READ_ONLY": {"method": STRING},
    "PROJECT_NOT_FOUND": {"project_id": STRING},
    "SESSION_GRANT_NOT_FOUND": {"grant": STRING},
    "SESSION_ID_AMBIGUOUS": {"session_id": STRING, "candidates": STRINGS},
    "SESSION_MISMATCH": {"attached_session_id": _nullable(STRING), "session_id": STRING},
    "SESSION_NOT_FOUND": {"session_id": STRING},
    "SESSION_OUT_OF_SCOPE": {"reason": STRING, "session_id": STRING, "scope_project_id": _nullable(STRING)},
    "MCP_TOOL_REFRESH_FAILED": {"session_id": STRING, "server": STRING, "reason": STRING},
    "CORRUPT_STATE": {"resource": STRING},
    "TRACE_NOT_FOUND": {"id": STRING},
    "STALE_REVISION": {"current_revision": STRING},
    "TELEMETRY_UNAVAILABLE": {"detail": STRING},
}

# protocol_version values are the bundle's protocol_versions
HELLO_PARAMS = _object(
    {"protocol_version": STRING},
    {
        "client_version": STRING,
        "features": STRINGS,
        "role": _enum("controller", "observer"),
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
            {"features": STRINGS},
        ),
        "instance_id": STRING,
        "enforce_approvals": BOOLEAN,
        "default_approval_mode": STRING,
        "persistent_approval_grants_allowed": BOOLEAN,
    },
    {"notices": STRINGS},
)
