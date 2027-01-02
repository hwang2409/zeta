"""JSON Schemas for request params and results, keyed by method wire name.

Params schemas state what the handler accepts: resource methods bound their params
with ``require_params``, so their schemas are closed. Results stay open so additive
fields stay valid. Legacy methods read only the params they know, so their params schemas are open.
"""

from __future__ import annotations

from ...cli import usage
from ...core.child_runs import NONTERMINAL_AGENT_STATES, TERMINAL_AGENT_STATES
from ...core.store.notification_context import DEFAULT_TTL, MAX_TTL, MIN_TTL
from ...project_inbox import KINDS
from ...storage_format import CHILD_CANCEL_REASONS
from ...telemetry.health import (
    CAPTURE_NUMBERS,
    STORAGE_NUMBERS,
    VOLUME_CONTENT_FIELDS,
    VOLUME_RETAINED_COMPONENTS,
    CapacityState,
    CapacityWarning,
    CapState,
    CaptureMode,
    CaptureState,
    Kind,
    Outcome,
    Reason,
    VolumeState,
)
from ...telemetry.receiver import reader as telemetry
from ...telemetry.receiver.process import MAX_STALE_PRODUCERS, PRODUCER_KINDS
from ...telemetry.viewer import evidence as telemetry_evidence
from ..handlers import project_state
from ..handlers.history import HISTORY_FIRST_PAGE_ENTRIES
from ..protocol import MAX_FRAME_BYTES
from ..read_catalog import _DIRECTORIES as CATALOG_KINDS
from ..read_sessions import _AGENT_STATES, _COLLECTIONS, _SESSION_STATES, _TASK_STATES
from .shapes import (
    BOOLEAN,
    INTEGER,
    OBJECT,
    RELAY_ASSIGNMENT_SENDERS,
    SESSION_HOLDER,
    SESSION_WORK,
    STRING,
    STRINGS,
    _enum,
    _nullable,
    _object,
    _ref,
)
from .shapes import DEFS as SHARED_DEFS

_TEXT = {"type": "string", "minLength": 1}
_SHA = {"type": "string", "pattern": "^[0-9a-f]{40}$"}
_UPGRADE_HOSTS = {"type": "array", "items": _object({
    "pid": INTEGER, "surface": _enum("tui", "serve"), "roots": STRINGS, "idle": BOOLEAN, "sha": _nullable(_SHA),
}, closed=True)}
_UPGRADE_PLAN = _object({
    "home": STRING, "checkout": STRING, "from_sha": _nullable(_SHA), "to_sha": _nullable(_SHA),
    "from_epoch": _nullable(INTEGER), "to_epoch": _nullable(INTEGER), "dependencies_changed": BOOLEAN,
    "hosts": _UPGRADE_HOSTS, "backup_bytes": INTEGER, "free_bytes": INTEGER, "free_floor_bytes": INTEGER,
    "blockers": STRINGS, "notes": STRINGS, "up_to_date": BOOLEAN,
}, closed=True)
_UPGRADE_STATUS = _object({
    "state": _enum("none", "draining", "committing", "done", "aborted", "recovery_required", "interrupted"),
    "running": BOOLEAN, "steps": STRINGS,
    "attempt": _nullable(_object({
        "attempt_id": STRING, "step": STRING, "from_sha": _SHA, "to_sha": _SHA, "from_epoch": INTEGER,
        "to_epoch": INTEGER, "backup": _nullable(STRING), "error": _nullable(STRING), "hosts": _UPGRADE_HOSTS,
        "reopened": {"type": "array", "items": INTEGER}, "parked": {"type": "array", "items": INTEGER},
        "recreated": {"type": "array", "items": INTEGER}, "failed": STRINGS,
        "log": _nullable(STRING), "updated": {"type": "number"},
    }, closed=True)),
}, closed=True)
_REVISION = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 100}
_OFFSET = {"type": "integer", "minimum": 0}


_WEB_PUSH_KIND = _enum("attention", "fyi", "completion", "error", "approval")


def _params(required: dict[str, object] | None = None, optional: dict[str, object] | None = None) -> dict[str, object]:
    """A closed params object: ``require_params`` rejects every undeclared field."""
    return {**_object(required, optional), "additionalProperties": False}


_NOTIFICATION_WORK = {"oneOf": [
    _params({"kind": {"const": "child_run"}, "id": {"type": "string", "maxLength": 256,
             "pattern": "^[^:]+(?::[1-9][0-9]*){1,64}$"}}),
    _params({"kind": {"const": "background_task"}, "id": {"type": "string", "pattern": "^task-[0-9a-f]{12}$"}}),
]}
_NOTIFICATION_CORRELATION = {"type": "string", "minLength": 1, "maxLength": 256}


def _array(items: dict[str, object]) -> dict[str, object]:
    return {"type": "array", "items": items}


def _data(required: dict[str, object], optional: dict[str, object] | None = None) -> dict[str, object]:
    return _object({"data": _object(required, optional)})


def _revisioned(data: dict[str, object], **extra: object) -> dict[str, object]:
    return _object({"revision": STRING, "data": data, **extra})


_CAPABILITY_TOKEN = r"[A-Za-z0-9_][A-Za-z0-9_.:-]*"
_DELIVERY_POLICY = {
    **_params(optional={
        "tools": {
            "type": "array", "maxItems": 256,
            "items": {"type": "string", "maxLength": 128,
                      "pattern": rf"^{_CAPABILITY_TOKEN}(\({_CAPABILITY_TOKEN}\))?$"},
        },
        "approval_mode": _enum("ask", "deny"),
    }),
    "minProperties": 1,
}


_RESTART = _ref("RestartReport")
_LIBRARY_SCOPE = _enum("effective", "home", "project")
_LIBRARY_CATALOG = _params(optional={"scope": _LIBRARY_SCOPE, "offset": _OFFSET, "limit": _LIMIT})
_LIBRARY_PAGE = _revisioned(_object(
    {"items": _array(_ref("LibraryItem")), "diagnostics": _array(_ref("LibraryDiagnostic"))},
    {"next_offset": INTEGER},
))
_LIBRARY_DETAIL = _revisioned(_object(
    {"name": STRING, "frontmatter": OBJECT, "source": STRING, "editable": BOOLEAN, "redacted": BOOLEAN, "body": STRING},
    {"truncated": {"const": True}, "document": STRING},
))
_LIBRARY_WRITE = _params(
    {"name": STRING, "scope": _enum("home", "project"), "mutation": _params({"document": STRING})},
    {"revision": _REVISION, "refuse_secrets": {"const": True}},
)
_LIBRARY_DELETE = _params({"name": STRING, "scope": _enum("home", "project"), "revision": _REVISION})
_MCP_SERVERS = _object({"items": _array(_ref("McpServer"))})
_MCP_SCOPE = _enum("user", "project")
_MCP_STRING_MAP = {"type": "object", "additionalProperties": STRING, "maxProperties": 128}
_MCP_ADD = _params({"name": _TEXT, "scope": _MCP_SCOPE}, {
    "command": _TEXT, "args": {**STRINGS, "maxItems": 128}, "url": _TEXT, "env": _MCP_STRING_MAP,
    "headers": _MCP_STRING_MAP, "oauth": BOOLEAN, "enabled": BOOLEAN, "client_id": _TEXT, "client_secret": _TEXT,
})
_MCP_WRITE_RESULT = _revisioned(_MCP_SERVERS, restart=_RESTART)
_MCP_TARGET = _params({"name": _TEXT}, {"scope": _enum("user", "project", "effective"), "revision": _REVISION})
_MCP_AUTH_STATE = _enum("idle", "pending", "succeeded", "failed", "cancelled")
_MCP_AUTH_START = _params(
    {"name": _TEXT}, {"scope": _enum("user", "project", "effective"), "revision": _REVISION, "remote": BOOLEAN},
)


def _mcp_write(mutation: dict[str, object]) -> dict[str, object]:
    return {"params": _params({"revision": _REVISION, "mutation": mutation}), "result": _MCP_WRITE_RESULT}


_MEMORY_MUTATION = _params(
    {"format": _enum(1, 2), "op": _enum("set", "accept", "undo", "resolve", "add", "update")},
    {
        "file": STRING, "kind": STRING, "content": STRING, "target": STRING,
        "entry_ids": {**STRINGS, "minItems": 1, "maxItems": 64},
    },
)

_NOTIFICATION_SOURCE = _params({"notification_id": _TEXT})
_NOTIFICATION_RESULT = {
    "accepted": {"const": True}, "duplicate": BOOLEAN, "session_id": STRING,
    "work": _NOTIFICATION_WORK, "correlation_key": _NOTIFICATION_CORRELATION,
    "expires_at": {"type": "string", "format": "date-time"},
}

DEFS: dict[str, dict[str, object]] = {
    "NotificationContextAssociation": _params({"items": {
        "type": "array", "minItems": 1, "maxItems": 256,
        "items": _params({"work": _NOTIFICATION_WORK, "correlation_key": _NOTIFICATION_CORRELATION,
                          "source": _NOTIFICATION_SOURCE}),
    }}),
    "HomeSettings": _object({
        "telemetry": _object({"source": STRING, "editable": BOOLEAN}, {"enabled": BOOLEAN}),
        "approval": _object(
            {"default": _enum("ask", "allow", "unknown")},
            {
                "effective_default": STRING,
                "rules": _object({"allow": STRINGS, "ask": STRINGS, "deny": STRINGS}),
            },
        ),
    }, {
        "model": _object({
            "default": _nullable(STRING),
            "class": _nullable(STRING),
            "classes": STRINGS,
        }),
    }),
    "NotificationContextClaim": _params({"items": {
        "type": "array", "minItems": 1, "maxItems": 256,
        "items": _params({"work": _NOTIFICATION_WORK, "correlation_key": _NOTIFICATION_CORRELATION}),
    }}),
    "HistoryRow": {"anyOf": [
        _object({
            "id": STRING, "role": STRING,
            # history shows a stored image as an attachment block
            "content": _array({"anyOf": [_ref("ContentBlock"), _object(
                {"type": {"const": "attachment"}, "name": STRING, "size": _nullable(INTEGER)},
            )]}),
            "tool_result": _nullable(_ref("ToolResult")),
        }, {"host_context": _ref("HostContextRow")}),
        _object({"id": STRING, "role": {"const": "system"},
                 "event": {"const": "delivery_tool_policy_changed"},
                 "data": _ref("DeliveryToolPolicySummary")}, closed=True),
        _params({"id": STRING, "role": {"const": "system"},
                 "event": {"const": "notification_context_claimed"},
                 "data": _ref("NotificationContextClaim")}),
        _params({"id": STRING, "role": {"const": "system"},
                 "event": {"const": "notification_context_associated"},
                 "data": _ref("NotificationContextAssociation")}),
        _object({"id": STRING, "role": {"const": "system"},
                 "event": {"const": "session_tree_budget_window_changed"},
                 "data": _ref("SessionTreeBudgetWindowEvent")}, closed=True),
        # a durable event row: approval, turn, delivery, served_turn_end, or a child lifecycle row
        _object({"id": STRING, "role": {"const": "system"}, "event": {**STRING, "not": {"const": "session_tree_budget_window_changed"}}}),
        # a child lifecycle row interleaved by the child-run feeds; it has no message id
        _object({"event": STRING, "session_id": STRING, "run_id": STRING, "sequence": INTEGER, "child": _ref("ChildRun")}),
    ]},
    # the atomic history page and live subscription of a replay join
    "HistoryJoin": _object(
        {
            "messages": _array(_ref("HistoryRow")),
            "status": _object({"state": STRING, "pending_approvals": _array(OBJECT)}),
            "replay": _object({"stream_id": STRING, "history_seq": INTEGER}),
        },
        {"next_before": _nullable(INTEGER), "history_validator": OBJECT},
    ),
    "RestartReport": _object({"serve": BOOLEAN, "sessions": STRINGS, "complete": BOOLEAN}),
    "ChildRunWorktree": _object(
        {"path": STRING, "branch": STRING},
        {"base": STRING, "base_sha": STRING, "state": STRING, "head": STRING, "dirty": BOOLEAN},
    ),
    "ChildRun": _object(
        {
            "run_id": STRING, "execution_kind": _enum("native", "external"), "harness": _nullable(STRING),
            "model": _nullable(STRING), "session_id": STRING, "parent_run_id": _nullable(STRING),
            "description": STRING, "agent_type": STRING,
            "status": _enum(*sorted(NONTERMINAL_AGENT_STATES | TERMINAL_AGENT_STATES)),
            "accepts_follow_ups": BOOLEAN, "turns_used": INTEGER, "tool_count": INTEGER,
            "current_step": STRING, "started_at": STRING, "finished_at": _nullable(STRING),
            "elapsed_seconds": {"type": "number"},
        },
        {"account_status": OBJECT, "terminal_error": True, "cancel_reason": _enum(*sorted(CHILD_CANCEL_REASONS)),
         "final_result": STRING, "latest_update": STRING,
         "delivery_tool_policy": _ref("DeliveryToolPolicySummary"), "worktree": _ref("ChildRunWorktree"),
         "child_count": INTEGER},
    ),
    "McpServer": _object({
        "name": STRING, "scope": _MCP_SCOPE, "enabled": BOOLEAN, "trusted": BOOLEAN, "status": STRING,
        "auth": _enum("none", "unauthorized"), "tool_count": INTEGER, "config": OBJECT,
    }),
    "LibraryDiagnostic": _object({"source": STRING, "file": STRING, "reason": STRING}),
    "LibraryItem": _object(
        {
            "name": STRING, "description": STRING, "source": STRING, "editable": BOOLEAN,
            "scope": _LIBRARY_SCOPE, "filename": _nullable(STRING),
            "diagnostics": _array(_ref("LibraryDiagnostic")),
        },
        # skills add keywords; agent profiles add their preset fields
        {
            "keywords": STRINGS, "tools": _nullable(STRINGS), "model": _nullable(STRING),
            "model_class": _nullable(STRING),
            "allow_delegation": BOOLEAN, "accepts_follow_ups": BOOLEAN, "explicit_finish": BOOLEAN,
            "max_turns": _nullable(INTEGER),
        },
    ),
}


_PAGE = {"type": "integer", "minimum": 1, "maximum": 200}
_CURSOR = _nullable(STRING)
_USAGE_HANDLE = "^[A-Za-z0-9][A-Za-z0-9_-]{0,127}(:[1-9][0-9]{0,17}){0,16}$"
_USAGE_STATS = {
    name: INTEGER if name in ("requests", "missing_input", "missing_output") else _nullable(INTEGER)
    for name in usage.STAT_FIELDS
}
_ROWS = _array(OBJECT)


def _page(items: dict[str, object] = _ROWS, **extra: object) -> dict[str, object]:
    """One keyset page; every state and telemetry list cuts its items to the frame."""
    return _object({"items": items, "next_cursor": _CURSOR, **extra})


def _state_list(
    states: object, selector: str, extra: dict[str, object] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    return (
        _params(optional={
            selector: _nullable(_TEXT), "status": _nullable(_enum(*sorted(states))),
            "limit": _PAGE, "cursor": _CURSOR, **(extra or {}),
        }),
        _page(as_of_ns=INTEGER),
    )


_PROJECT_ID = {"type": "string", "pattern": "^p_[0-9a-f]{32}$"}


def _project_list(collection: str, extra: dict[str, object] | None = None) -> tuple[dict[str, object], dict[str, object]]:
    field, variants = project_state._FILTERS[collection]
    return (
        _params({"project_id": _PROJECT_ID}, {
            field: _nullable(_enum(*variants)), "limit": _PAGE, "cursor": _CURSOR, **(extra or {}),
        }),
        _page(as_of_ns=INTEGER),
    )


def _project_detail(field: str, row: str) -> tuple[dict[str, object], dict[str, object]]:
    ident = {"type": "string", "minLength": 1, "maxLength": 128}
    return (
        _params({"project_id": _PROJECT_ID, field: ident}),
        _object({row: OBJECT, "body": STRING, "truncated": BOOLEAN}),
    )


def _home_page(*collections: str) -> tuple[dict[str, object], dict[str, object]]:
    if not collections:
        return _params(optional={"limit": _PAGE, "cursor": _CURSOR}), _object({"warnings": STRINGS, "next_cursor": _CURSOR})
    # warning and redacted-key collections are text rows
    return (
        _params({"collection": _enum(*collections)}, {"limit": _PAGE, "cursor": _CURSOR}),
        _page(_array({"type": ["object", "string"]}), collection=_enum(*collections)),
    )


_STATE = {
    "state_sessions": _state_list(_SESSION_STATES, "project_id", {
        "query": _nullable({"type": "string", "minLength": 1, "maxLength": 200}),
    }),
    "state_agents": _state_list(_AGENT_STATES, "session_id"),
    "state_background_tasks": _state_list(_TASK_STATES, "session_id"),
    "state_session": (
        _params({"session_id": _TEXT, "collection": _enum(*sorted(_COLLECTIONS))}, {"limit": _PAGE, "cursor": _CURSOR}),
        _page(session=OBJECT, collection=_enum(*sorted(_COLLECTIONS))),
    ),
    "state_catalog": (
        _params({"kind": _enum(*sorted(CATALOG_KINDS))}, {"limit": _PAGE, "cursor": _CURSOR}),
        _page(_array(_object({"name": STRING, "description": STRING, "source": STRING})), kind=STRING),
    ),
    "state_projects": (_params(optional={"limit": _PAGE, "cursor": _CURSOR}), _page(as_of_ns=INTEGER)),
    "state_memory": _project_list("memory"),
    "state_inbox": _project_list("inbox"),
    # project_id is optional for the cross-project attention queue
    "state_attention": (
        {**_project_list("attention", {"list": _nullable(_enum("action", "fyi"))})[0], "required": []},
        _page(as_of_ns=INTEGER),
    ),
    "state_memory_detail": _project_detail("memory_id", "memory"),
    "state_inbox_detail": _project_detail("message_id", "message"),
    "state_settings": _home_page("mcp", "redacted_keys"),
    "state_accounts": _home_page("accounts", "warnings"),
    "state_storage": _home_page(),
    "state_retention": (_params(), _object({
        "session_days": _nullable(INTEGER), "telemetry_raw_days": INTEGER, "telemetry_rollup_days": INTEGER,
        "telemetry_max_bytes": INTEGER, "last_telemetry_prune_ns": _nullable(INTEGER),
    })),
}

_NS = _nullable({"type": "integer", "minimum": 0})
_HEX_ID = {"type": "string", "pattern": "^[0-9a-f]{32}$"}
# A role to open: its name or its 32-hex id (`durable_roles.resolve_role`).
_ROLE = {"type": "string", "pattern": "^([0-9a-f]{32}|[a-z][a-z0-9-]{0,63})$"}
_ROLE_NAME = {"type": ["string", "null"], "pattern": "^[a-z][a-z0-9-]{0,63}$"}
_NULLABLE_STRING = {"type": ["string", "null"]}
_LANE_ROW = _object({
    "lane_id": _HEX_ID, "name": STRING, "role_id": _HEX_ID, "revision": INTEGER, "queue": STRINGS,
    "omitted_tickets": INTEGER, "current_ticket": _NULLABLE_STRING,
    "status": _enum("idle", "ready", "reserved", "confirmed", "held"), "blocker": _NULLABLE_STRING,
    "lead_run": _NULLABLE_STRING, "attempt": INTEGER,
}, closed=True)
_RANGE = {"start_ns": _NS, "end_ns": _NS, "cursor": _CURSOR}
_PROCESS_HEALTH = _object({
    "build_sha": _nullable({"type": "string", "pattern": "^(?:[0-9a-f]{40}|[0-9a-f]{64})$"}),
    "version": {"type": "string", "maxLength": 128},
    "process_generation": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
    **dict.fromkeys(("uptime_ns", "queue_depth", "queue_byte_high_water", "last_ingest_ns"), _NS),
    "observations": {
        "type": "array", "maxItems": len(Kind) * len(Outcome) * len(Reason),
        "items": _object({"kind": _enum(*Kind), "outcome": _enum(*Outcome),
                          "reason": _enum(*Reason), "count": _OFFSET}),
    },
})
_CAPTURE_COUNT = _nullable({"type": "integer", "minimum": 0, "maximum": (1 << 63) - 1})
_CAPTURE_HEALTH = _object({
    "mode": _nullable(_enum(*CaptureMode)),
    "state": _nullable(_enum(*CaptureState)),
    "receiver_generation": _nullable({"type": "string", "pattern": "^[0-9a-f]{8}$"}),
    **dict.fromkeys(CAPTURE_NUMBERS, _CAPTURE_COUNT),
    "outcomes_not_durable_while_receiver_down": _nullable(BOOLEAN),
    "selected_mode": _nullable(_enum(*CaptureMode)),
    "qualification_evidence_version": _nullable({"type": "string", "pattern": "^[A-Za-z0-9.+!_-]{1,128}$", "maxLength": 128}),
})
_SIGNED_INT = _nullable({"type": "integer", "minimum": -((1 << 63) - 1), "maximum": (1 << 63) - 1})
_VOLUME_COUNT = {"type": "integer", "minimum": 0, "maximum": (1 << 63) - 1}
_VOLUME_CONTENT = _object(dict.fromkeys(VOLUME_CONTENT_FIELDS, _VOLUME_COUNT))
_VOLUME_RETAINED_COMPONENT = _object({
    "start": _CAPTURE_COUNT,
    "end": _CAPTURE_COUNT,
    "peak": _CAPTURE_COUNT,
    "net_change": _SIGNED_INT,
    "peak_excursion": _CAPTURE_COUNT,
})
_VOLUME_RETAINED = _object(dict.fromkeys(VOLUME_RETAINED_COMPONENTS, _VOLUME_RETAINED_COMPONENT))
_VOLUME_DAY = _object({
    "day_start_ns": _VOLUME_COUNT,
    "covered": BOOLEAN,
    "covered_hours": {"type": "integer", "minimum": 0, "maximum": 24},
    "uncovered_hours": {"type": "integer", "minimum": 0, "maximum": 24},
    "content": _nullable(_VOLUME_CONTENT),
    "retained": _nullable(_VOLUME_RETAINED),
})
_VOLUME_COUNT_SUMMARY = _object({
    "available": BOOLEAN,
    "total": _VOLUME_COUNT,
    "low": _CAPTURE_COUNT,
    "p50": _CAPTURE_COUNT,
    "p95": _CAPTURE_COUNT,
})
_VOLUME_BYTE_SUMMARY = _object({
    "available": BOOLEAN,
    "known_bytes": _VOLUME_COUNT,
    "known_observations": _VOLUME_COUNT,
    "unknown_observations": _VOLUME_COUNT,
    "low": _CAPTURE_COUNT,
    "p50": _CAPTURE_COUNT,
    "p95": _CAPTURE_COUNT,
})
_VOLUME_CURRENT_PARTIAL = _object({
    "day_start_ns": _VOLUME_COUNT,
    "covered_through_ns": _VOLUME_COUNT,
    "covered_ns": {"type": "integer", "minimum": 0, "maximum": 86_400 * 10**9},
    "covered_hours": {"type": "integer", "minimum": 0, "maximum": 24},
    "content": _VOLUME_CONTENT,
    "retained": _VOLUME_RETAINED,
})
DEFS["telemetry_volume_7d"] = _object({
    "state": _enum(*VolumeState),
    "window_start_ns": _VOLUME_COUNT,
    "window_end_ns": _VOLUME_COUNT,
    "segment_started_ns": _VOLUME_COUNT,
    "last_sample_ns": _VOLUME_COUNT,
    "first_fully_covered_hour_ns": _CAPTURE_COUNT,
    "covered_days": {"type": "integer", "minimum": 0, "maximum": 7},
    "uncovered_days": {"type": "integer", "minimum": 0, "maximum": 7},
    "covered_hours": {"type": "integer", "minimum": 0, "maximum": 168},
    "uncovered_hours": {"type": "integer", "minimum": 0, "maximum": 168},
    "days": {"type": "array", "maxItems": 7, "items": _VOLUME_DAY},
    "summary": _object({
        "accepted_observations": _VOLUME_COUNT_SUMMARY,
        "new_unique_blob_bytes": _VOLUME_COUNT_SUMMARY,
        "canonical_bytes": _VOLUME_BYTE_SUMMARY,
        "logical_compressed_bytes": _VOLUME_BYTE_SUMMARY,
        "wire_bytes": _VOLUME_BYTE_SUMMARY,
    }),
    "retained": _VOLUME_RETAINED,
    "current_partial": {**_VOLUME_CURRENT_PARTIAL, "type": ["object", "null"]},
})
DEFS["telemetry_health"] = _object({
    "receiver": _nullable(_PROCESS_HEALTH), "exporter": _nullable(_PROCESS_HEALTH),
    "storage": _nullable(_object({
        **dict.fromkeys(STORAGE_NUMBERS, _NS),
        "cap_state": _nullable(_enum(*CapState)),
        "capacity_state": _nullable(_enum(*CapacityState)),
        "capacity_warning": _nullable(_enum(*CapacityWarning)),
        "volume_7d": _nullable(_ref("telemetry_volume_7d")),
    })),
    "capture": _nullable(_CAPTURE_HEALTH),
})
_UNSIGNED = {"type": "integer", "minimum": 0}
_STALE_PRODUCER = _object({
    "pid": _UNSIGNED, "kind": _enum(*PRODUCER_KINDS), "producer_protocol": _UNSIGNED,
    "first_seen_ns": _UNSIGNED, "unsent": _UNSIGNED,
}, closed=True)
DEFS["telemetry_receiver_version"] = _object({
    "state": _enum("compatible", "replacing", "receiver_version_mismatch"),
    "producer_protocol": _UNSIGNED, "receiver_protocol": _UNSIGNED,
    "action": _nullable(_enum("wait_idle", "stop_receiver", "restart_session")),
    "relaunched": BOOLEAN,
    "stale_producers": {**_array(_STALE_PRODUCER), "maxItems": MAX_STALE_PRODUCERS},
    "stale_producers_omitted": _UNSIGNED,
}, closed=True)
_TELEMETRY_LIVE = {
    "receiver": _nullable(_enum("starting", "ready", "stopped", "error")),
    "receiver_version": _nullable(_ref("telemetry_receiver_version")),
    "last_export": _nullable(_enum("ok", "error")), "last_export_ns": _NS,
    "health": _ref("telemetry_health"),
}
_TELEMETRY_STATUS = _object({
    **_TELEMETRY_LIVE, "enabled": BOOLEAN, "endpoint": _nullable(STRING), "raw_days": INTEGER,
    "rollup_days": INTEGER, "max_bytes": INTEGER, "used_bytes": _nullable(INTEGER),
    "oldest_raw_ns": _nullable(INTEGER), "oldest_rollup_ns": _nullable(INTEGER), "over_cap": BOOLEAN,
    "volume_7d": _nullable(_ref("telemetry_volume_7d")),
})
_DETAIL_TOKEN = {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,128}$", "minLength": 1, "maxLength": 128}
_DETAIL_FACT = _object({
    "ordinal": INTEGER, "kind": STRING, "subtype": STRING, "offset_ns": INTEGER, "value": OBJECT,
})
_DETAIL_OPERATION = _object({
    "operation_id": _HEX_ID, "operation_sequence": INTEGER, "operation_kind": STRING,
    "parent_operation_id": _nullable(STRING), "turn_id": _nullable(STRING),
    "turn_number": _nullable(INTEGER), "started_ns": INTEGER, "terminal_kind": _nullable(STRING),
    "fact_completeness": _enum("open", "complete", "telemetry_loss", "process_loss"),
    "order_state": STRING, "facts": _array(_DETAIL_FACT),
})
_EVIDENCE_ITEM = _object({
    "relation": _enum(*telemetry_evidence.RELATIONS), "series_id": STRING, "child_run_id": _nullable(STRING),
    "state": _enum(*telemetry_evidence.STATES), "terminal": _nullable(STRING), "reason": _nullable(STRING),
    "units": INTEGER, "opened_ns": _nullable(INTEGER), "reclaim_may_affect": BOOLEAN,
})
_SQLITE_COUNT = {"type": "integer", "minimum": 0, "maximum": (1 << 63) - 1}
_FAMILY = (_params(optional={**_RANGE, "limit": _PAGE}), _page(as_of_ns=INTEGER))
_TELEMETRY = {
    "telemetry_status": (_params(), _TELEMETRY_STATUS),
    "telemetry_sessions": (
        _params(optional={
            **_RANGE, "limit": _PAGE, "status": _nullable(_enum("all", "error")), "profile": _nullable(STRING),
            "model": _nullable(STRING), "session_id": _HEX_ID,
        }),
        _page(as_of_ns=INTEGER),
    ),
    "telemetry_trace": (
        _params({"trace_id": _HEX_ID}, {"cursor": _CURSOR, "limit": {**_PAGE, "maximum": 500}}),
        _object({"trace": OBJECT, "spans": _ROWS, "next_cursor": _CURSOR}),
    ),
    "telemetry_overview": (
        _params(optional={**_RANGE, "bucket": _enum(*telemetry._BUCKETS), "limit": _PAGE}),
        _object({
            "status": _TELEMETRY_STATUS, "totals": OBJECT, "series": _ROWS, "active_models": INTEGER,
            "active_tools": INTEGER, "next_cursor": _CURSOR,
        }),
    ),
    "telemetry_models": _FAMILY,
    "telemetry_tools": _FAMILY,
    "telemetry_errors": (
        _params(optional={**_RANGE, "limit": _PAGE, "operation": _nullable(_enum(*telemetry._OPERATIONS))}),
        _page(as_of_ns=INTEGER, classes=_array(_object({"error_type": _nullable(STRING), "count": INTEGER}))),
    ),
    "telemetry_series": (
        _params(
            {
                "metric": _enum(*telemetry._METRICS), "bucket": _enum(*telemetry._BUCKETS),
                "group_by": _enum(*telemetry._GROUPS), "start_ns": {"type": "integer", "minimum": 0},
                "end_ns": {"type": "integer", "minimum": 0},
            },
            {"limit": _PAGE, "cursor": _CURSOR},
        ),
        _object({"points": _array(_object({"key": _nullable(STRING), "point": OBJECT})), "next_cursor": _CURSOR}),
    ),
    "telemetry_agent_tree": (
        _params(
            {"session_id": _HEX_ID, "collection": _enum("traces", "agents", "span_ids")},
            {"trace_id": _nullable(_HEX_ID), "agent_session_id": _nullable(STRING), "limit": _PAGE, "cursor": _CURSOR},
        ),
        _object({
            "session_id": STRING, "trace_id": _nullable(STRING), "agent_session_id": _nullable(STRING),
            "items": _array(True), "next_cursor": _CURSOR,
        }),
    ),
    "telemetry_session_detail": (
        {"oneOf": [
            _params({"session_id": _HEX_ID, "operation_id": _HEX_ID}),
            {
                **_params(
                    {"session_id": _HEX_ID},
                    {"turn_id": _DETAIL_TOKEN, "parent_operation_id": _DETAIL_TOKEN, "cursor": STRING, "limit": _LIMIT},
                ),
                "not": {"required": ["turn_id", "parent_operation_id"]},
            },
        ]},
        _object({
            "schema": {"const": "telemetry_session_detail.v1"},
            "session_id": _HEX_ID,
            "owner_state": _enum("live", "deleted"),
            "as_of_sequence": _nullable(INTEGER),
            "items": _array(_DETAIL_OPERATION),
            "next_cursor": _CURSOR,
        }),
    ),
    "usage_query": (
        _params(optional={
            "since": _nullable({"type": "string", "pattern": "^(all|[1-9][0-9]{0,4}[mhdw])$"}),
            "by": _enum("session", "model", "project"),
            "session_id": {"type": "string", "pattern": _USAGE_HANDLE},
            "limit": _PAGE, "cursor": _CURSOR,
        }),
        _object({
            "scope": _enum("session", "project"), "since": STRING, "start": _nullable(STRING), "as_of": STRING,
            "by": _enum("session", "model", "project"),
            "rows": _array(_object({"key": OBJECT, **_USAGE_STATS})), "total": _object(_USAGE_STATS),
            "coverage": _object({"partial": BOOLEAN, **{name: INTEGER for name in usage.COVERAGE_FIELDS}}),
            "account_attribution": {"const": "unavailable"}, "next_cursor": _CURSOR,
        }),
    ),
    "telemetry_operation_evidence": (
        _params({"session_id": _HEX_ID, "operation_id": _HEX_ID}, {"cursor": STRING, "limit": _LIMIT}),
        _object({
            "schema": {"const": telemetry_evidence.EVIDENCE_SCHEMA},
            "session_id": _HEX_ID,
            "owner_state": _enum("live", "deleted"),
            "operation_id": _HEX_ID,
            "operation_kind": _nullable(STRING),
            "join_coverage": _nullable(_enum("linked", "before_join_identity")),
            "reclaim_may_affect": BOOLEAN,
            "primary": _array(_EVIDENCE_ITEM),
            "items": _array(_EVIDENCE_ITEM),
            "next_cursor": _CURSOR,
        }),
    ),
    "telemetry_content": (
        _params(
            {"session_id": _HEX_ID, "operation_id": _HEX_ID, "relation": _enum(*telemetry_evidence.RELATIONS),
             "series_id": {"type": "string", "pattern": f"^{telemetry_evidence.SERIES_ID.pattern}$"}},
            {"unit": _SQLITE_COUNT, "offset": _SQLITE_COUNT, "limit": {
                "type": "integer", "minimum": telemetry_evidence.CONTENT_LIMIT_MIN,
                "maximum": telemetry_evidence.CONTENT_LIMIT_MAX}},
        ),
        _object({
            "schema": {"const": telemetry_evidence.CONTENT_SCHEMA},
            "session_id": _HEX_ID,
            "owner_state": _enum("live", "deleted"),
            "operation_id": _HEX_ID,
            "relation": _enum(*telemetry_evidence.RELATIONS),
            "series_id": STRING,
            "unit": INTEGER,
            "units": _nullable(INTEGER),
            "state": _enum("available", "missing", "corrupt", "deleted"),
            "representation": _nullable(_enum("canonical_v2")),
            "total_bytes": _nullable(INTEGER),
            "offset": INTEGER,
            "text": _nullable(STRING),
            "next_offset": _nullable(INTEGER),
        }),
    ),
}


_SESSION_ID = {"session_id": _TEXT}
_UNNAMED_SESSION = {
    **SHARED_DEFS["SessionMetadata"],
    "required": [name for name in SHARED_DEFS["SessionMetadata"]["required"] if name != "name"],
    "not": {"required": ["name"]},
}
_NONNEGATIVE = {"type": "integer", "minimum": 0}
_BEFORE = {"before": _nullable(_NONNEGATIVE), "history_validator": OBJECT}
_HISTORY_PAGE = _object(
    {"messages": _array(_ref("HistoryRow"))},
    {"next_offset": _nullable(INTEGER), "next_before": _nullable(INTEGER), "history_validator": OBJECT},
)
_USAGE_WINDOW = _object(
    {"kind": STRING, "used_percent": {"type": "number"}, "window_minutes": INTEGER, "resets_at": STRING},
    {"reset_known": {"const": False, "description": "only false: resets_at is the next check, not a reset"}},
)
_ACCOUNT_USAGE = _object({
    "freshness": STRING, "error": _nullable(STRING),
    "snapshot": _nullable(_object({
        "version": INTEGER, "captured_at": STRING, "source": STRING,
        "windows": _array(_USAGE_WINDOW), "model_windows": _array(_USAGE_WINDOW),
    })),
})
_ACCOUNT = _object({
    "account": STRING, "label": STRING, "available": BOOLEAN, "current": BOOLEAN, "default": BOOLEAN,
    "detail": _nullable(STRING), "usage": _ACCOUNT_USAGE,
})
_ACCOUNTS = _object({"accounts": _array(_ACCOUNT)})
_SESSION_RESULT = _object({"session": _ref("SessionMetadata")}, {"attached": {"const": "live_turn"}})
_BUDGET_RESULT = _object({"session": _ref("SessionMetadata")}, {
    "attached": {"const": "live_turn"}, "session_tree_budget": _ref("SessionTreeBudget"),
    "session_tree_budget_window": _ref("SessionTreeBudgetWindow"),
})
_OPERATION_RESULT = {
    **_BUDGET_RESULT,
    "required": [*_BUDGET_RESULT["required"], "duplicate"],
    "properties": {**_BUDGET_RESULT["properties"], "duplicate": BOOLEAN},
    "additionalProperties": False,
}
_OPERATION_ID = {**_TEXT, "maxLength": 128, "description": "At most 128 strict UTF-8 bytes."}
_SESSION_START = {
    **_object(optional={
        "session_tree_budget": _ref("SessionTreeBudgetLimits"),
        "session_tree_budget_window": _ref("SessionTreeBudgetWindowPolicy"),
        "mcp_bindings": _array(OBJECT), "host_commands": _array(OBJECT),
    }),
    "dependentRequired": {"session_tree_budget_window": ["session_tree_budget"]},
}
_DECISION = {"accepted": BOOLEAN, "request_id": STRING}
_TASK = _object(
    {"id": STRING, "status": STRING, "command": STRING, "elapsed_seconds": {"type": "number"}, "cancelable": BOOLEAN},
    {"exit_code": _nullable(INTEGER)},
)
_BRANCHES = _object({"branches": _array(OBJECT)})
_LOGIN = _object(
    {"state": STRING},
    {"authorization_url": STRING, "warning": STRING, "error": _object({"code": STRING, "message": STRING})},
)
_SETTINGS = _object(
    {"model": _nullable(STRING), "approval_mode": _enum("ask", "allow", "deny")},
    {
        "relay_assignment_senders": RELAY_ASSIGNMENT_SENDERS,
        "plan_mode": BOOLEAN, "telemetry": OBJECT, "warning": STRING,
        "model_metadata": OBJECT,
    },
)
_GRANTS = _object({
    "session_id": STRING, "default": STRING, "precedence": STRINGS,
    "rules": _object({"deny": STRINGS, "ask": STRINGS, "allow": STRINGS}), "session_grants": STRINGS,
})
_SESSION = {
    "list_sessions": (
        _object(optional={"offset": _NONNEGATIVE, "limit": {"type": "integer", "minimum": 1}, "project_id": STRING}),
        # a protocol 1.0 row has no name
        _object({"sessions": _array({"anyOf": [_ref("SessionMetadata"), _UNNAMED_SESSION]})}, {"next_offset": _nullable(INTEGER)}),
    ),
    "new_session": (
        {**_SESSION_START, "properties": {
            **_SESSION_START["properties"], "provider": _nullable(_TEXT), "model": _nullable(_TEXT), "cwd": _TEXT,
            "approval_mode": _nullable(_TEXT), "profile": _nullable(_TEXT), "model_class": _nullable(_TEXT),
            "operation_id": _OPERATION_ID,
        }},
        {"oneOf": [{**_BUDGET_RESULT, "not": {"required": ["duplicate"]}}, _OPERATION_RESULT]},
    ),
    "resume": ({**_SESSION_START, "required": ["session_id"], "properties": {
        **_SESSION_START["properties"], **_SESSION_ID,
    }}, _BUDGET_RESULT),
    "rename_session": (_object({**_SESSION_ID, "name": STRING}), _SESSION_RESULT),
    "delete_session": (_object(_SESSION_ID), _object({"session_id": STRING, "index_repair": _nullable(STRING)})),
    "repair_transcript": (
        _object({**_SESSION_ID, "confirm": {"const": True}}, {"child_run_id": _nullable(STRING)}),
        _object({
            "session_id": STRING, "child_run_id": _nullable(STRING), "quarantine_id": STRING,
            "retained_last_sequence": INTEGER, "memory_review_required": BOOLEAN,
            "overlapping_memory_versions": _array(True),
        }),
    ),
    "status": (
        _object(optional={"session_id": STRING, "include_connection_setup_counts": BOOLEAN}),
        _object(
            {
                "session": _nullable(_ref("SessionMetadata")), "state": STRING, "explicit_finish": BOOLEAN,
                "pending_approvals": _array(_ref("StatusPendingApproval")), "usage": OBJECT,
                "compaction_markers": INTEGER,
            },
            {"max_agent_depth": INTEGER, "pending_approvals_truncated": BOOLEAN, "parked_sessions": _array(OBJECT),
             "telemetry": _object(_TELEMETRY_LIVE), "session_tree_budget": _ref("SessionTreeBudget"),
             "session_tree_budget_window": _ref("SessionTreeBudgetWindow"),
             "delivery_tool_policy": _ref("DeliveryToolPolicySummary")},
        ),
    ),
    "send": (
        {**_object(optional={
            "session_id": STRING, "text": STRING, "input_id": _TEXT, "delivery_id": STRING,
            "host_context": _ref("HostContext"), "delivery_tool_policy": _DELIVERY_POLICY,
        }), "oneOf": [{"required": ["text"]}, {"required": ["input_id"]}]},
        # a duplicate delivery returns the stored outcome, which may lack session_id
        _object({"accepted": BOOLEAN}, {"session_id": STRING, "duplicate": BOOLEAN, "status": STRING,
                                        "delivery_tool_policy": _ref("DeliveryToolPolicySummary")}),
    ),
    "steer": (
        _object({"text": STRING}, {"session_id": STRING, "delivery_id": STRING,
                                   "delivery_tool_policy": _DELIVERY_POLICY}),
        _object({"accepted": BOOLEAN}, {"duplicate": BOOLEAN, "status": STRING,
                                        "delivery_tool_policy": _ref("DeliveryToolPolicySummary")}),
    ),
    "send_images": (
        _object({**_SESSION_ID, "images": {"type": "array", "minItems": 1, "maxItems": 4, "items": _object(
            {"name": {"type": "string", "minLength": 1, "maxLength": 128}, "mime_type": STRING, "data": STRING},
        )}}, {"text": STRING, "delivery_id": STRING}),
        _object({"accepted": BOOLEAN}, {"session_id": STRING, "duplicate": BOOLEAN, "status": STRING}),
    ),
    "approve": (
        _object({"request_id": STRING}, {"scope": STRING}),
        _object({**_DECISION, "decision": {"const": "approve"}}, {"scope": STRING}),
    ),
    "deny": (_object({"request_id": STRING}), _object({**_DECISION, "decision": {"const": "deny"}})),
    "abort": (
        _object(optional={
            "scope": _enum("session", "foreground"),
            "expected_delivery_id": {"type": "string", "pattern": "^[A-Za-z0-9_.:-]{1,128}$"},
        }),
        _object({"aborted": BOOLEAN}, {"skipped": _enum("no_turn", "other_turn")}),
    ),
    "clear_steering": (OBJECT, _object({"cleared": INTEGER})),
    "delivery_status": (
        _object({"delivery_id": {"type": "string", "pattern": "^[A-Za-z0-9_.:-]{1,128}$"}}),
        _object({"delivery_id": STRING, "status": STRING}, {"outcome": STRING}),
    ),
    "notification_context_register": (
        _params({
            "session_id": _TEXT, "work": _NOTIFICATION_WORK,
            "correlation_key": _NOTIFICATION_CORRELATION,
            "context": _params({"data": {}}, {"label": {"type": "string", "minLength": 1, "maxLength": 80}}),
        }, {"ttl_seconds": {"type": "integer", "minimum": MIN_TTL, "maximum": MAX_TTL, "default": DEFAULT_TTL}}),
        {"oneOf": [
            _params(_NOTIFICATION_RESULT),
            _params({**_NOTIFICATION_RESULT, "status": {"const": "registered"}}),
            _params({**_NOTIFICATION_RESULT, "status": {"const": "terminal_associated"},
                     "source": _NOTIFICATION_SOURCE}),
        ]},
    ),
    "session_tree": (_object(_SESSION_ID), _BRANCHES),
    "switch_branch": (_object({**_SESSION_ID, "head_id": _TEXT}), _BRANCHES),
    "fork_message": (_object({**_SESSION_ID, "message_id": _TEXT}), _BRANCHES),
    "session_history": (_object(_SESSION_ID, {"offset": _NONNEGATIVE, **_BEFORE}), _HISTORY_PAGE),
    "session_history_and_subscribe": (_object(_SESSION_ID, _BEFORE), _ref("HistoryJoin")),
    "child_run_history": (
        _params({"session_id": STRING, "run_id": STRING}, _BEFORE), _HISTORY_PAGE,
    ),
    "child_run_events": (
        _params({"session_id": STRING, "run_id": STRING}),
        {"allOf": [_ref("HistoryJoin")], **_object({"child": _ref("ChildRun"), "revision": INTEGER})},
    ),
    "child_run_list": (
        _object(_SESSION_ID, {"parent_run_id": STRING, "offset": _NONNEGATIVE, "limit": _LIMIT}),
        _object({"runs": _array(_ref("ChildRun"))}, {"next_offset": _NONNEGATIVE}),
    ),
    "watch": (
        _object({"action": {"enum": ["register", "list", "cancel", "retry"]}}, {
            "session_id": STRING, "child_run_id": STRING, "spec": OBJECT,
            "operation_id": STRING, "watch_id": STRING,
        }),
        _object({"watches": _array(OBJECT)}),
    ),
    "child_run_send": (
        _object({"run_id": STRING, "text": STRING}, {"session_id": STRING}),
        _object({"accepted": BOOLEAN, "run_id": STRING}),
    ),
    "content_read": (
        _params({"handle": STRING}, {"offset": INTEGER, "limit": INTEGER}),
        _object({
            "handle": STRING, "media_type": STRING, "title": _nullable(STRING), "size": INTEGER, "offset": INTEGER,
            "data": STRING, "next_offset": INTEGER, "eof": BOOLEAN,
        }),
    ),
    "model_catalog": (
        _object(optional={"session_id": STRING}),
        _object(
            {"models": STRINGS, "providers": {"type": "object", "additionalProperties": STRING}},
            {"model_metadata": {"type": "object", "additionalProperties": OBJECT}},
        ),
    ),
    "session_settings": (_object(_SESSION_ID), _SETTINGS),
    "set_settings": (
        {"oneOf": [
            {**_object(_SESSION_ID, {"approval_mode": STRING, "model": STRING}, closed=True),
             "anyOf": [{"required": ["approval_mode"]}, {"required": ["model"]}]},
            _object({**_SESSION_ID, "relay_assignment_senders": RELAY_ASSIGNMENT_SENDERS}, closed=True),
        ]},
        _SETTINGS,
    ),
    # every request is rejected: eviction is the only compaction mode
    "set_compaction": (_object({**_SESSION_ID, "mode": _TEXT}), False),
    "path_complete": (
        _object({**_SESSION_ID, "text_before_cursor": STRING}),
        _object({"entries": _array(_object({
            "text": STRING, "start_position": INTEGER, "display": STRING, "kind": STRING,
        })), "truncated": BOOLEAN}),
    ),
    "slash_list": (
        _object(_SESSION_ID, {"include_unavailable": BOOLEAN}),
        _object({"commands": _array(_object({"name": STRING, "description": STRING, "kind": STRING})), "notices": STRINGS}),
    ),
    "attention_form": (
        {"oneOf": [
            _params({**_SESSION_ID, "operation": {"const": "detail"}, "id": STRING}),
            _params({**_SESSION_ID, "operation": {"const": "submit"}, "id": STRING,
                     "action": {"const": "accept"}, "content": OBJECT}),
            _params({**_SESSION_ID, "operation": {"const": "submit"}, "id": STRING,
                     "action": {"enum": ["decline", "cancel"]}}),
        ]},
        {"oneOf": [
            _params({"state": {"const": "claimed"}}),
            _params({"form": _object({
                "id": STRING, "kind": {"const": "server_form"}, "server": STRING,
                "tool": STRING, "tool_call_id": STRING, "expires_at": {"type": "number"},
                "message": STRING, "requested_schema": OBJECT, "warning": STRING,
            }, {"code_parent_id": STRING})}),
        ]},
    ),
    "slash_run": (_object({**_SESSION_ID, "text": STRING}), _object({"kind": STRING})),
    # the resource variant (account_list_idle_v1) needs no session and wraps the rows
    "account_list": (
        _object(optional={"session_id": STRING}),
        {"anyOf": [_ACCOUNTS, _revisioned(_ACCOUNTS)]},
    ),
    "account_logout": (_object({**_SESSION_ID, "account": STRING}), _object({"account": STRING, "message": STRING})),
    "account_refresh": (_object(_SESSION_ID, {"account": STRING}), _ACCOUNTS),
    "account_switch": (
        _object({**_SESSION_ID, "account": STRING}),
        _object({"account": STRING, "replay": BOOLEAN, "account_state": STRING}),
    ),
    "login_start": (
        _object(optional={
            "provider": STRING, "account": STRING, "profile": STRING,
            "remote": {"const": True}, "new": {"const": True},
        }),
        {"anyOf": [_LOGIN, _object(
            {"login_id": STRING, "authorize_url": STRING, "expires_at": INTEGER}, {"user_code": STRING},
        )]},
    ),
    "login_status": (_object(optional={"provider": STRING, "login_id": STRING}), _LOGIN),
    "login_cancel": (_object(optional={"provider": STRING, "login_id": STRING}), _LOGIN),
    "login_complete": (
        {"oneOf": [
            _object({"provider": STRING, "callback_url": {"type": "string", "maxLength": 4096}}),
            _object({"login_id": STRING, "callback_url": {"type": "string", "maxLength": 4096}}),
        ]},
        _object({"state": {"const": "pending"}}),
    ),
    "login_providers": (OBJECT, _object({"providers": _array(_object({"provider": STRING, "credentials_present": BOOLEAN}))})),
    "ping": (OBJECT, _object({"pong": {"const": True}})),
    "list_projects": (
        _object(optional={"offset": _NONNEGATIVE, "limit": {"type": "integer", "minimum": 1, "maximum": 1000}}),
        _object({"projects": _array(_object({
            "id": STRING, "name": STRING, "scope": STRING, "roots": STRINGS, "session_count": INTEGER,
            "last_activity": _nullable(STRING),
        })), "next_offset": _nullable(INTEGER)}),
    ),
    "project_show": (_object({"project_id": STRING}), _object({"project": OBJECT, "memory": OBJECT})),
    "project_memory_log": (
        _object({"project_id": STRING}, {"version_id": STRING, "file": STRING, "limit": INTEGER, "offset": INTEGER}),
        {"anyOf": [
            _object({"versions": _array(OBJECT), "next_offset": _nullable(INTEGER)}), _object({"version": OBJECT}),
        ]},
    ),
    "project_inbox": (
        _object({"project_id": STRING}, {"status": STRING, "limit": INTEGER, "offset": INTEGER}),
        _object({
            "status": STRING, "untrusted": BOOLEAN, "invalid": _array(OBJECT), "messages": _array(OBJECT),
            "next_offset": _nullable(INTEGER),
        }),
    ),
    "session_grants": (OBJECT, _GRANTS),
    "revoke_session_grants": (
        {"oneOf": [_params({"grant": _TEXT}), _params({"clear": {"const": True}})]},
        _object({"removed": STRINGS, "grants": _GRANTS}),
    ),
    "run_work_list": (_object(_SESSION_ID), _object({"tasks": _array(_TASK), "todo": _array(OBJECT)})),
    "background_task_cancel": (_object({**_SESSION_ID, "task_id": STRING}), _object({"task": _TASK})),
    "mcp_refresh_tools": (_params(_SESSION_ID, {"server": _TEXT}), _object({"session_id": STRING, "servers": STRINGS})),
}

METHODS: dict[str, dict[str, dict[str, object]]] = {
    "home_settings_get": {
        "params": _params(),
        "result": _object({"revision": STRING, "settings": _ref("HomeSettings"), "settings_malformed": BOOLEAN}),
    },
    "home_settings_update": {
        "params": _params({
            "expected_revision": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
            "changes": {"type": "array", "minItems": 1, "maxItems": 1, "items": {"oneOf": [
                _params({"key": {"const": "telemetry.enabled"}, "value": BOOLEAN}),
                _params({"key": {"const": "approval.default"}, "value": _enum("ask", "allow")}),
                _params({"key": {"const": "model.default"}, "value": _nullable(STRING)}),
                _params({"key": {"const": "model.class"}, "value": _nullable(STRING)}),
                _params({
                    "key": _enum("approval.rules.allow", "approval.rules.ask", "approval.rules.deny"),
                    "value": {"type": "array", "maxItems": 200, "items": {"type": "string", "maxLength": 512}},
                }),
            ]}},
        }),
        "result": _object({"revision": STRING, "settings": _ref("HomeSettings"), "restart": _RESTART}),
    },
    "agent_run_catalog": {
        "params": _params(optional={
            "cursor": STRING, "limit": _LIMIT, "root_session_id": STRING,
            "state": _enum(*sorted(NONTERMINAL_AGENT_STATES | TERMINAL_AGENT_STATES)),
        }),
        "result": _revisioned(_object({"items": _array(_ref("ChildRun"))}, {"next_cursor": STRING})),
    },
    "child_run_spawn": {
        "params": {
            **_params(
                {"session_id": _TEXT, "agent_type": _TEXT, "task": _TEXT},
                {
                    "cwd": _TEXT,
                    "worktree": _params({"name": _TEXT, "base": _TEXT}, {"branch": _TEXT, "repository": _TEXT}),
                    "background": {"const": True},
                    "model": _TEXT,
                    "operation_id": {"type": "string", "minLength": 1, "maxLength": 128},
                },
            ),
            "not": {"required": ["cwd", "worktree"]},
        },
        "result": _data(
            {"accepted": {"const": True}, "run_id": STRING},
            {
                "duplicate": BOOLEAN,
                "worktree": _object(
                    {"path": STRING, "branch": STRING, "base": STRING, "base_sha": STRING}
                ),
            },
        ),
    },
    "child_run_cancel": {
        "params": _params({"session_id": _TEXT, "run_id": _TEXT}, {"reason": {"const": "user_cancelled"}}),
        "result": _data({"accepted": {"const": True}, "run_id": STRING, "state": STRING}),
    },
    "session_tree_budget_set": {
        "params": _params({
            "session_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
            "operation_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "budget": _nullable(_params({
                "limits": _ref("SessionTreeBudgetLimits"),
                "window": _nullable(_ref("SessionTreeBudgetWindowPolicy")),
            })),
        }),
        "result": _object({
            "session_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
            "duplicate": BOOLEAN,
            "change_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "state": _enum("active", "cleared"),
            "session_tree_budget": _nullable(_ref("SessionTreeBudget")),
            "session_tree_budget_window": _nullable(_ref("SessionTreeBudgetWindow")),
        }, closed=True),
    },
    "mcp_server_list": {
        "params": _params(optional={"scope": _enum("user", "project", "effective")}),
        "result": _revisioned(_MCP_SERVERS),
    },
    "mcp_server_add": _mcp_write(_MCP_ADD),
    "mcp_server_remove": _mcp_write(_params({"name": _TEXT, "scope": _MCP_SCOPE})),
    "mcp_server_set_enabled": _mcp_write(_params({"name": _TEXT, "scope": _MCP_SCOPE, "enabled": BOOLEAN})),
    # set_trusted always writes the project scope
    "mcp_server_set_trusted": _mcp_write(_params({"name": _TEXT, "trusted": BOOLEAN})),
    "mcp_server_test": {"params": _MCP_TARGET, "result": _data({"status": STRING, "tool_count": INTEGER})},
    "mcp_auth_start": {
        "params": _MCP_AUTH_START, "result": _data({"state": _MCP_AUTH_STATE}, {"authorization_url": STRING}),
    },
    "mcp_auth_status": {"params": _params({"name": _TEXT}), "result": _data({"state": _MCP_AUTH_STATE})},
    "mcp_auth_cancel": {"params": _params({"name": _TEXT}), "result": _data({"state": _MCP_AUTH_STATE})},
    "mcp_auth_logout": {"params": _MCP_TARGET, "result": _data({"state": {"const": "unauthorized"}})},
    "account_import_key": {
        "params": _params(
            {"provider": {"const": "openai"}, "account": STRING, "key": STRING},
            {"profile": STRING, "replace": BOOLEAN},
        ),
        "result": _object({"account": STRING, "state": {"const": "succeeded"}}),
    },
    "mcp_auth_complete": {
        "params": _params({"name": _TEXT, "callback_url": {"type": "string", "maxLength": 4096}}),
        "result": _data({"state": {"const": "pending"}}),
    },
    "skill_catalog": {"params": _LIBRARY_CATALOG, "result": _LIBRARY_PAGE},
    "agent_profile_catalog": {"params": _LIBRARY_CATALOG, "result": _LIBRARY_PAGE},
    "skill_read": {"params": _params({"name": STRING, "scope": _LIBRARY_SCOPE}), "result": _LIBRARY_DETAIL},
    "agent_profile_read": {"params": _params({"name": STRING, "scope": _LIBRARY_SCOPE}), "result": _LIBRARY_DETAIL},
    "skill_write": {"params": _LIBRARY_WRITE, "result": _revisioned(_object(
        {"name": STRING, "scope": _enum("home", "project"), "redacted": BOOLEAN},
    ))},
    "agent_profile_write": {"params": _LIBRARY_WRITE, "result": _revisioned(_object(
        {"name": STRING, "scope": _enum("home", "project"), "redacted": BOOLEAN},
    ))},
    "skill_delete": {"params": _LIBRARY_DELETE, "result": _data({"name": STRING, "scope": _enum("home", "project")})},
    "agent_profile_delete": {
        "params": _LIBRARY_DELETE, "result": _data({"name": STRING, "scope": _enum("home", "project")}),
    },
    "home_instruction_read": {
        "params": _params(),
        "result": _object(
            {"revision": _REVISION, "redacted": BOOLEAN},
            {"document": STRING, "active_revision": _REVISION},
        ),
    },
    "home_instruction_write": {
        "params": _params(
            {"mutation": _params({"document": STRING})},
            {"revision": _REVISION, "refuse_secrets": {"const": True}},
        ),
        "result": _object({"revision": _REVISION, "redacted": BOOLEAN}),
    },
    "home_instruction_delete": {
        "params": _params({"revision": _REVISION}),
        "result": _object(),
    },
    "home_instruction_refresh": {
        "params": _params({"session_id": _TEXT}),
        "result": _object({"active_revision": _REVISION}),
    },
    "session_history_read": {
        "params": _params({"session_id": _TEXT}, {
            "cursor": _CURSOR, "direction": _enum("backward", "forward"),
            "limit": {"type": "integer", "minimum": 1, "maximum": HISTORY_FIRST_PAGE_ENTRIES},
            "max_bytes": {"type": "integer", "minimum": 1, "maximum": MAX_FRAME_BYTES},
        }),
        "result": _object({"messages": _array(_ref("HistoryRow")), "next_cursor": _nullable(STRING)}),
    },
    "project_memory_update": {
        "params": _params({"project_id": _TEXT, "revision": _REVISION, "mutation": _MEMORY_MUTATION}),
        "result": _revisioned({"oneOf": [
            _object({"format": {"const": 1}}),
            _object({"format": {"const": 2}, "version_id": STRING}),
        ]}),
    },
    "project_inbox_send": {
        "params": _params({"project_id": _TEXT, "mutation": _params(
            {"kind": _enum(*sorted(KINDS)), "title": _TEXT, "body": STRING, "delivery_id": STRING},
            {"to_session": STRING, "in_reply_to": STRING},
        )}),
        "result": _data(
            {"message_id": STRING, "pending": BOOLEAN},
            {"close_status": _enum("pending", "failed")},
        ),
    },
    "project_init": {
        "params": _params({"directory": _TEXT}, {"name": _nullable(STRING)}),
        "result": _data({"project_id": STRING, "name": STRING, "root": STRING, "created": BOOLEAN}),
    },
    "session_interaction_join": {"params": _params({"session_id": STRING}), "result": {
        "allOf": [_ref("HistoryJoin")],
        **_object({"interaction": _object({"session_id": STRING, "role": {"const": "participant"}})}),
    }},
    "process_status": {
        "params": _params(),
        "result": _object({"scope": STRING, "label": STRING, "items": _array(_object({
            "kind": STRING, "text": STRING, "remaining_seconds": INTEGER, "owner_pid": INTEGER,
            "owner_start_nonce": True,
        }))}),
    },
    "account_pool_status": {
        "params": _params(),
        "result": _object({
            "accounts": _array(_object({
                "account": STRING, "label": STRING, "headroom": _nullable({"type": "number"}),
                "picks": INTEGER, "extra_usage": BOOLEAN, "login_since": _nullable({"type": "number"}),
                "mark": _nullable(_object({
                    "cause": _enum("rate_limit", "usage_limit"), "until": {"type": "number"},
                }, closed=True)),
            }, closed=True)),
            "alert": _nullable(_object({
                "episode": STRING, "accounts": _array(STRING), "classes": _array(STRING),
                "refs": OBJECT, "opened_at": {"type": "number"},
            }, closed=True)),
            "classes": _array(_object({"name": STRING, "models": _array(STRING)}, closed=True)),
        }, closed=True),
    },
    "account_set_default": {
        "params": _params({"account": STRING}),
        "result": _object({"account": STRING, "revision": STRING}),
    },
    "resume_candidates": {
        "params": _params(),
        "result": _object({"sessions": _array(_object({
            "session_id": STRING, "name": STRING, "updated_at": STRING,
            "unfinished_children": INTEGER, "latest_child": STRING,
        }, closed=True)), "complete": BOOLEAN}, closed=True),
    },
    "folder_complete": {
        "params": _params({"text": STRING}),
        "result": _object({
            "entries": _array(_object({"text": STRING, "display": STRING}, closed=True)),
            "truncated": BOOLEAN,
        }, closed=True),
    },
    "session_compact": {
        "params": _params({"session_id": STRING}),
        "result": {"oneOf": [
            _object({"state": {"const": "disabled"}}, closed=True),
            _object({
                "state": _enum("started", "queued", "running", "not_needed"),
                "token_count": INTEGER, "target_tokens": INTEGER,
            }, closed=True),
        ]},
    },
    "role_open": {
        "params": _params({"role_id": _ROLE}, {"new": BOOLEAN, "switch_id": _HEX_ID}),
        "result": _object({
            "session": _ref("SessionMetadata"), "role_id": _HEX_ID, "name": _ROLE_NAME,
            "took_over": {"oneOf": [{"type": "null"}, _object({"surface": STRING, "pid": INTEGER}, closed=True)]},
        }, {
            "attached": {"const": "live_turn"}, "session_tree_budget": _ref("SessionTreeBudget"),
            "session_tree_budget_window": _ref("SessionTreeBudgetWindow"),
        }),
    },
    "state_roles": {
        "params": _params(),
        "result": _object({"roles": _array(_object({
            "role_id": _HEX_ID, "name": _ROLE_NAME, "current_root": _HEX_ID, "generation": INTEGER,
            "brief": {"type": ["string", "null"]}, "hosted_by": {"type": ["string", "null"]},
        }, closed=True))}, closed=True),
    },
    "role_release": {
        "params": _params({"role_id": _HEX_ID, "root_id": _HEX_ID}),
        "result": _object({"released": BOOLEAN}, closed=True),
    },
    "state_lanes": {
        "params": _params(),
        "result": _object({"lanes": _array(_LANE_ROW)}, closed=True),
    },
    "lane_mutate": {
        "params": _params({"action": _enum("create", "queue", "hold", "release", "retry", "skip")}, {
            "lane_id": _HEX_ID, "role_id": _HEX_ID, "name": STRING, "worktree": STRING,
            "tickets": _array(STRING), "ticket": STRING, "profile": STRING, "model": STRING,
        }),
        "result": _object({"lane": _LANE_ROW}, closed=True),
    },
    "device_list": {"params": _params(), "result": _object({"devices": _array(_object({
        "device_id": STRING, "label": STRING, "login": _nullable(STRING), "first_seen_at": _nullable(STRING),
        "last_seen_at": _nullable(STRING), "blocked": BOOLEAN, "current": BOOLEAN,
    }, closed=True))}, closed=True)},
    "device_revoke": {"params": _params({"device_id": STRING}), "result": _object({"revoked": BOOLEAN}, closed=True)},
    "device_allow": {"params": _params({"device_id": STRING}), "result": _object({"allowed": BOOLEAN}, closed=True)},
    "web_push_config": {"params": _params(), "result": _object({
        "public_key": STRING,
        "subscriptions": _array(_object({
            "subscription_id": STRING, "device_id": STRING, "push_host": STRING, "kinds": _array(_WEB_PUSH_KIND),
            "created_at": STRING, "last_ok_at": _nullable(STRING),
        }, closed=True)),
    }, closed=True)},
    "web_push_subscribe": {
        "params": _params({
            "endpoint": STRING, "keys": _object({"p256dh": STRING, "auth": STRING}, closed=True),
            "kinds": _array(_WEB_PUSH_KIND),
        }),
        "result": _object({"subscription_id": STRING}, closed=True),
    },
    "web_push_unsubscribe": {
        "params": _params({"subscription_id": STRING}), "result": _object({"removed": BOOLEAN}, closed=True),
    },
    "web_push_test": {
        "params": _params({"subscription_id": STRING}),
        "result": _object({"sent": BOOLEAN, "status": INTEGER}, closed=True),
    },
    "web_presence": {"params": _params({"visible": BOOLEAN}), "result": _object({}, closed=True)},
    "upgrade_plan": {"params": _params(), "result": _UPGRADE_PLAN},
    "upgrade_status": {"params": _params(), "result": _UPGRADE_STATUS},
    "upgrade_apply": {
        "params": _params({"target": _SHA}),
        "result": {"oneOf": [
            _object({"state": {"const": "started"}}, closed=True),
            _object({"state": {"const": "refused"}, "reason": STRING}, closed=True),
        ]},
    },
    "resident_health": {
        "params": _params({"session_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"}}),
        "result": _ref("ResidentHealth"),
    },
    "fleet.list": {
        "params": _params(optional={
            "limit": _PAGE,
            "cursor": _CURSOR,
            "project_id": _nullable(_TEXT),
            "role": _nullable(_TEXT),
        }),
        "result": _object({
            "machine_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
            "hostname": _nullable(STRING),
            "items": _array(_object({
                "machine_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                "hostname": _nullable(STRING),
                "session_id": _TEXT,
                "project_id": _nullable(STRING),
                "role": _TEXT,
                "surface": _enum("tui", "serve", "headless"),
                "name": _nullable(STRING),
                "cwd": STRING,
                "activation_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                "execution_epoch": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                "activated_at": STRING,
                "address": _object({
                    "machine_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                    "session_id": _TEXT,
                    "activation_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                    "execution_epoch": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                }),
            })),
            "next_cursor": _CURSOR,
        }),
    },
    "fleet.brief": {
        "params": _params(
            {"root": _params({
                "machine_id": _HEX_ID,
                "session_id": {"type": "string", "minLength": 1, "maxLength": 240},
                "activation_id": _HEX_ID,
                "execution_epoch": _HEX_ID,
            })},
            {"limit": {"type": "integer", "minimum": 1, "maximum": 32}, "cursor": _CURSOR},
        ),
        "result": _object({
            "machine_id": _HEX_ID,
            "root": _object({
                "machine_id": _HEX_ID, "session_id": _TEXT, "activation_id": _HEX_ID, "execution_epoch": _HEX_ID,
            }, closed=True),
            "current_address": _nullable(_object({
                "machine_id": _HEX_ID, "session_id": _TEXT, "activation_id": _HEX_ID, "execution_epoch": _HEX_ID,
            }, closed=True)),
            "stale_address": BOOLEAN,
            "board_status": _enum("current", "partial", "unavailable"),
            "incomplete": BOOLEAN,
            "watermark": _nullable(_object({"sequence": INTEGER, "row_id": _nullable(STRING)}, closed=True)),
            "attention": _object({"action": INTEGER, "fyi": INTEGER, "broken": INTEGER, "elsewhere": INTEGER}, closed=True),
            "children": _array(_object({
                "child_instance_id": _TEXT,
                "depth": {"type": "integer", "minimum": 1},
                "state": _TEXT,
                "live": BOOLEAN,
                "report_status": _nullable(STRING),
                "recovery_unknown": BOOLEAN,
                "agent_type": STRING,
                "description": STRING,
                "last_progress_at": _nullable(STRING),
                "finished_at": _nullable(STRING),
                "detail_kind": _nullable(_enum("update", "reason", "result", "step")),
                "detail": _nullable(STRING),
                "questions": _array(_object({
                    "question_id": _TEXT, "pending": _nullable({"const": True}),
                }, closed=True)),
                "questions_truncated": BOOLEAN,
                "hold": _nullable(_object({
                    "kind": _enum("rate_limit", "subscription_limit", "provider_retry", "provider_hold"),
                    "active": _nullable(BOOLEAN),
                    "until": _nullable(STRING),
                    "automatic_recovery": _nullable(BOOLEAN),
                }, closed=True)),
                "issue": _nullable(_enum(
                    "blocked", "blocker", "decision", "stall", "scheduler_stall", "repository_stall",
                )),
                "ci": _nullable(_object({
                    "repository": _TEXT,
                    "pr_number": {"type": "integer", "minimum": 1},
                    "expected_head": STRING,
                    "observed_head": STRING,
                    "state": _enum("superseded", "unknown", "failed", "pending", "passed"),
                    "checks": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}},
                }, closed=True)),
                "incomplete": _array(_enum("lifecycle", "questions", "hold", "ci")),
            }, closed=True)),
            "next_cursor": _CURSOR,
        }, closed=True),
    },
    "fleet.send": {
        "params": _params(
            {
                "target": _params({
                    "machine_id": _HEX_ID,
                    "session_id": {"type": "string", "minLength": 1, "maxLength": 240},
                    "activation_id": _HEX_ID,
                    "execution_epoch": _HEX_ID,
                }),
                "operation_id": {
                    "type": "string",
                    "pattern": "^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
                },
                "text": {"type": "string", "minLength": 1, "maxLength": 8192},
            },
            {
                "on_behalf_of": _nullable(_params({
                    "label": {"type": "string", "minLength": 1, "maxLength": 192},
                })),
            },
        ),
        "result": _object(
            {
                "state": {"const": "accepted"},
                "target": _object({
                    "machine_id": _HEX_ID,
                    "session_id": _TEXT,
                    "activation_id": _HEX_ID,
                    "execution_epoch": _HEX_ID,
                }),
                "operation_id": STRING,
                "event_id": {"type": "string", "pattern": "^fleet:[0-9a-f]{32}$"},
            },
            closed=True,
        ),
    },
    "session_close": {
        "params": _params({"session_id": _TEXT}, {"stop_work": BOOLEAN}),
        "result": _object({
            "session_id": STRING,
            "stopped": _object(
                {
                    "children": {"type": "integer", "minimum": 0},
                    "tasks": {"type": "integer", "minimum": 0},
                },
                closed=True,
            ),
        }),
    },
    "session_takeover": {
        "params": _params({"session_id": _TEXT, "when": _enum("now", "idle")}),
        "result": _object(
            {"state": _enum("released", "waiting", "declined"), "holder": _nullable(SESSION_HOLDER)},
            {"work": SESSION_WORK, "reason": _enum("attached", "busy")},
        ),
    },
    **{name: {"params": params, "result": result} for name, (params, result) in {
        **_STATE, **_TELEMETRY, **_SESSION,
    }.items()},
}
