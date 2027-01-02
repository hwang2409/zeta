"""Bounded JSON-RPC framing for the zeta frontend protocol."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, Self

from ..protocol import MAX_FRAME_BYTES, TOOL_OUTPUT_MAX_BYTES
from ..protocol.framing import encode_json_line, result_fits, result_response
from ..storage_format import StorageFeature, StorageUpgrade, feature_enabled
from .resource_protocol import Access, ResourceDescriptor, collect_families

logger = logging.getLogger(__name__)


class _Frame(bytes):
    """A complete wire frame constructed by FrameCodec."""


class ErrorDescriptor(Enum):
    """One documented JSON-RPC error variant."""

    PARSE_ERROR = (-32700, None, "invalid JSON or invalid UTF-8 frame")
    INVALID_REQUEST = (-32600, None, "invalid JSON-RPC request or duplicate handshake")
    METHOD_NOT_FOUND = (-32601, None, "method or negotiated feature is not supported")
    INVALID_PARAMS = (
        -32602,
        None,
        "params have the wrong shape, value, or negotiated capability",
    )
    DELIVERY_TOOL_POLICY_INVALID = (
        -32602, None, "invalid delivery_tool_policy",
    )
    NEW_SESSION_OPERATION_CONFLICT = (-32005, "new_session_operation_conflict", "session operation request differs")
    NEW_SESSION_OPERATION_COLLISION = (-32005, "new_session_operation_collision", "session ID belongs to another generation")
    NEW_SESSION_OPERATION_IN_PROGRESS = (-32004, "new_session_operation_in_progress", "session operation in progress; retry")
    NEW_SESSION_OPERATION_SETTINGS_TOO_LARGE = (-32602, "new_session_operation_settings_too_large", "initial session settings exceed the artifact limit")
    SESSION_TREE_BUDGET_CONFLICT = (-32005, "session_tree_budget_conflict", "session tree budget limits are immutable")
    SESSION_TREE_BUDGET_WINDOW_CONFLICT = (
        -32005, "session_tree_budget_window_conflict", "session tree budget configuration is immutable",
    )
    SESSION_TREE_BUDGET_EXTERNAL_HARNESS = (
        -32004, "session_tree_budget_external_harness",
        "external harness child refused: session tree usage budget is configured",
    )
    SESSION_TREE_BUDGET_ENABLE_BUSY = (-32004, "session_tree_budget_enable_busy", "session tree is not idle")
    SESSION_TREE_BUDGET_NOT_CONFIGURED = (-32005, "session_tree_budget_not_configured", "session tree budget is not configured")
    SESSION_TREE_BUDGET_SET_OPERATION_CONFLICT = (
        -32005, "session_tree_budget_set_operation_conflict", "session tree budget operation request differs",
    )
    SESSION_TREE_BUDGET_SET_OPERATION_LIMIT = (
        -32005, "session_tree_budget_set_operation_limit", "session tree budget operation limit reached",
    )
    SESSION_TREE_BUDGET_STORAGE_ERROR = (-32603, "session_tree_budget_storage_error", "session tree budget storage failure")
    WATCH_ACCESS_REFUSED = (-32012, "watch_access_refused", "watch is unavailable to this caller")
    ROLE_BUSY = (-32004, "role_busy", "another process hosts the role and cannot be taken over now")
    ROLE_CONFLICT = (-32005, "role_conflict", "the role changed; reread it and decide again")
    ROLE_ROOT_SUPERSEDED = (-32005, "role_root_superseded", "this root handed its role to a newer root")
    NOTIFICATION_CONTEXT_INVALID = (-32602, "notification_context_invalid", "invalid notification context registration")
    NOTIFICATION_CONTEXT_TOO_LARGE = (-32602, "notification_context_too_large", "notification context is too large")
    NOTIFICATION_CONTEXT_WORK_NOT_FOUND = (-32012, "notification_context_work_not_found", "notification context work was not found")
    NOTIFICATION_CONTEXT_CONFLICT = (-32005, "notification_context_conflict", "work already has a different registration")
    NOTIFICATION_CONTEXT_WORK_RETIRED = (-32005, "notification_context_work_retired", "notification context work is retired")
    NOTIFICATION_CONTEXT_CAPACITY = (-32005, "notification_context_capacity", "notification context capacity reached")
    INTERNAL_ERROR = (-32000, None, "unexpected server or storage failure")
    CONNECTION_CAPACITY = (
        -32001,
        None,
        "the server connection limit or the requested controller or observer role is at capacity",
    )
    UNATTACHED_IDLE_TIMEOUT = (
        -32001,
        "unattached_idle_timeout",
        "the connection never claimed a session, role, or subscription and was idle past the deadline",
    )
    SESSION_CONTROLLED = (
        -32014,
        "session_controlled",
        "the requested session is controlled by another client; the connection stays open",
    )
    PROTOCOL_MISMATCH = (
        -32002,
        None,
        "handshake is missing or the protocol version does not match",
    )
    AUTHENTICATION_REQUIRED = (-32015, None, "TCP serve token is missing or invalid")
    NO_ACTIVE_SESSION = (
        -32003,
        None,
        "no active session, or the active session requires a host binding",
    )
    OPERATION_BUSY = (
        -32004,
        None,
        "operation is blocked by active turn, tool, or background-agent work",
    )
    STATE_UNAVAILABLE = (-32005, None, "requested turn or account state is unavailable")
    APPROVAL_MODE_ENFORCED = (-32602, "approval_mode_enforced", "approval_mode is fixed by enforce_approvals")
    APPROVAL_UNAVAILABLE = (
        -32006,
        None,
        "approval request is missing, resolved, or reserved",
    )
    FRAME_TOO_LARGE = (-32007, None, "outbound frame exceeds the size limit")
    HISTORY_SNAPSHOT_STALE = (
        -32009,
        "stale_history_snapshot",
        "session history snapshot is stale",
    )
    STALE_EVENT_SEQUENCE = (
        -32009,
        "stale_event_sequence",
        "replay continuity was invalidated",
    )
    DELIVERY_ID_EVICTED = (-32010, None, "delivery ID details were evicted")
    CONTROLLER_OUTPUT_OVERFLOW = (-32011, None, "controller output overflow")
    OBSERVER_OUTPUT_OVERFLOW = (-32011, None, "observer output overflow")
    CONTENT_NOT_FOUND = (-32012, "content_not_found", "content handle was not found")
    CHILD_RUN_NOT_FOUND = (-32012, "child_run_not_found", "child run was not found")
    CHILD_RUN_SPAWN_OPERATION_CONFLICT = (
        -32005,
        "child_run_spawn_operation_conflict",
        "child spawn operation request differs",
    )
    CHILD_RUN_SPAWN_OPERATION_CAPACITY = (
        -32005,
        "child_run_spawn_operation_capacity",
        "child spawn operation capacity reached",
    )
    TRANSCRIPT_REPAIR_REQUIRES_UPGRADE = (
        -32013,
        "transcript_repair_requires_upgrade",
        "transcript repair requires the stored-format upgrade",
    )
    CORRUPT_TRANSCRIPT = (
        -32000,
        "corrupt_transcript",
        "transcript is corrupt or uses an unsupported format",
    )
    ACTIVE_SESSION = (
        -32005,
        "active_session",
        "a session that is active or held by another controller cannot be deleted",
    )
    ACCOUNT_LOCK_TIMEOUT = (
        -32008,
        "account_lock_timeout",
        "another process holds the selected account lock",
    )
    APPROVAL_PERSISTENCE_FAILED = (
        -32000,
        "approval_persistence_failed",
        "approval state could not be persisted",
    )
    HOST_BINDING_REQUIRED = (
        -32003,
        "host_binding_required",
        "the session requires a host binding",
    )
    HOST_CONTEXT_INVALID = (
        -32602,
        "host_context_invalid",
        "send host_context has the wrong keys, label, or data",
    )
    HOST_CONTEXT_TOO_LARGE = (
        -32602,
        "host_context_too_large",
        "send host_context is larger than the server limit",
    )
    INVALID_CONTENT_READ = (
        -32602,
        "invalid_content_read",
        "content_read parameters are invalid",
    )
    INVALID_SESSION_GRANTS_PARAMS = (
        -32602,
        "invalid_session_grants_params",
        "session_grants parameters are invalid",
    )
    INVALID_SESSION_GRANTS_REVOKE = (
        -32602,
        "invalid_session_grants_revoke",
        "revoke_session_grants parameters are invalid",
    )
    LOGIN_IN_PROGRESS = (-32005, "login_in_progress", "a login is already pending")
    LOGIN_NOT_PENDING = (-32005, "login_not_pending", "no pending login for this provider on this connection")
    LOGIN_CALLBACK_ALREADY_SUBMITTED = (
        -32005,
        "login_callback_already_submitted",
        "a callback was already accepted for this login",
    )
    MCP_AUTH_NOT_PENDING = (
        -32005,
        "mcp_auth_not_pending",
        "no pending MCP authorization for this server on this connection",
    )
    MCP_AUTH_EXPIRED = (-32005, "mcp_auth_expired", "the MCP authorization attempt expired")
    MCP_AUTH_CALLBACK_ALREADY_SUBMITTED = (
        -32005,
        "mcp_auth_callback_already_submitted",
        "a callback was already accepted for this MCP authorization",
    )
    OBSERVER_READ_ONLY = (
        -32008,
        "observer_read_only",
        "a read-only observer requested a write method",
    )
    PROJECT_NOT_FOUND = (
        -32602,
        "project_not_found",
        "the requested project does not exist",
    )
    PROJECT_REGISTRY_BUSY = (
        -32000,
        "project_registry_busy",
        "another process holds the project registry lock",
    )
    SESSION_GRANT_NOT_FOUND = (
        -32602,
        "session_grant_not_found",
        "the requested session grant does not exist",
    )
    SESSION_NOT_FOUND = (
        -32602,
        "session_not_found",
        "the requested session does not exist",
    )
    SESSION_OUT_OF_SCOPE = (
        -32602,
        "session_out_of_scope",
        "the session belongs to a project outside this connection's read scope",
    )
    SESSION_ID_AMBIGUOUS = (
        -32602,
        "session_id_ambiguous",
        "the session id prefix matches more than one session",
    )
    SESSION_MISMATCH = (-32003, "session_mismatch", "the requested session is not the attached session")
    MCP_TOOL_REFRESH_FAILED = (-32005, "mcp_tool_refresh_failed", "an MCP tools/list refresh failed")
    PROFILE_NOT_FOUND = (-32602, "profile_not_found", "the requested agent profile does not exist")
    INVALID_PROFILE = (-32602, "invalid_profile", "the requested agent profile cannot be used for a root session")
    MODEL_CLASS_NOT_FOUND = (-32602, "model_class_not_found", "the requested model class does not exist")
    INVALID_TELEMETRY_PARAMS = (-32602, "invalid_params", "telemetry read parameters or cursor are invalid")
    INVALID_STATE_PARAMS = (-32602, "invalid_params", "state read parameters or cursor are invalid")
    STATE_READ_UNAVAILABLE = (-32005, "state_unavailable", "stored state is not available to read")
    CORRUPT_STATE = (-32000, "corrupt_state", "stored state is invalid or unsupported")
    STALE_STATE_SNAPSHOT = (-32009, "stale_state_snapshot", "the stored state changed during the read")
    TRACE_NOT_FOUND = (-32602, "trace_not_found", "the requested trace does not exist")
    TELEMETRY_OPERATION_NOT_FOUND = (
        -32602,
        "telemetry_operation_not_found",
        "the requested operation does not exist for the live session owner",
    )
    TELEMETRY_EVIDENCE_NOT_FOUND = (
        -32602,
        "telemetry_evidence_not_found",
        "the requested content is not readable evidence of the operation",
    )
    TELEMETRY_OFF = (-32005, "telemetry_off", "no telemetry database exists")
    TELEMETRY_SCHEMA_MISMATCH = (
        -32000,
        "telemetry_schema_mismatch",
        "the telemetry database schema is not the one this zeta reads",
    )
    RESULT_TOO_LARGE = (-32007, "result_too_large", "not even one item fits one frame")
    CUSTOM_HOME_SETTING = (-32602, "custom_home_setting", "the setting has a custom value that serve does not change")
    STALE_REVISION = (-32009, "stale_revision", "settings.toml changed since the given revision")
    SETTINGS_BUSY = (-32009, "settings_busy", "another zeta process is writing settings.toml")
    STALE_RESOURCE_REVISION = (-32009, None, "resource revision is stale")
    RESOURCE_BUSY = (-32004, "operation_busy", "another process is writing this resource")
    SETUP_REQUIRED = (-32005, "setup_required", "session setup is required before a session can be created")
    HOME_UNSAFE = (-32000, "home_unsafe", "the zeta or account home is unsafe")
    SETTINGS_MALFORMED = (-32000, "settings_malformed", "settings.toml does not parse or validate")
    SETTINGS_UNSAFE = (-32000, "settings_unsafe", "settings.toml is a link or not a regular, unshared file")
    HOME_INSTRUCTION_UNSAFE = (-32000, "unsafe_path", "home instruction file is unsafe or invalid")
    HOME_INSTRUCTION_REFRESH_BUSY = (
        -32004, "home_instruction_refresh_busy", "session is busy and cannot refresh home instructions",
    )
    HOME_INSTRUCTION_NOT_APPLICABLE = (
        -32005, "home_instruction_not_applicable", "session prompt recipe is not eligible for home instruction refresh",
    )
    TELEMETRY_UNAVAILABLE = (-32602, "telemetry_unavailable", "telemetry cannot start in this zeta install or environment")
    SECRET_DETECTED = (-32602, "secret_detected", "document looks like it contains a secret")
    FLEET_TARGET_OFFLINE = (-32005, "fleet_target_offline", "exact fleet activation is offline or unavailable")
    FLEET_OPERATION_CONFLICT = (
        -32005,
        "fleet_operation_conflict",
        "fleet send operation already has a different target or payload",
    )
    FLEET_SPOOL_FULL = (-32005, "fleet_spool_full", "fleet send spool capacity reached")
    FLEET_REMOTE_ROOT = (
        -32602, "fleet_remote_root", "the fleet root is on another machine; read it through that machine's serve",
    )
    MODEL_UNAVAILABLE = (
        -32005, "model_unavailable", "the serving account's current model list does not include the requested model",
    )
    # web_devices_v1
    UNAUTHORIZED = (-32001, "unauthorized", "the method is not allowed for this connection's role")
    DEVICE_CANNOT_PAIR = (-32001, "device_cannot_pair", "a device-authenticated connection cannot mint pairing codes")
    PAIRING_CODE_CONSUMED = (-32005, "pairing_code_consumed", "the pairing code was already used or expired")
    DEVICE_LIMIT = (-32005, "device_limit", "32 devices are already paired")
    DEVICE_NOT_FOUND = (-32004, "device_not_found", "no paired device has this id")
    WEB_DEVICES_UNAVAILABLE = (
        -32005, "web_devices_unavailable", "the home is below the web-devices storage epoch, or its devices file is refused",
    )
    SESSION_BUSY = (-32004, "session_busy", "session has active work; pass stop_work: true to close it")
    SESSION_NOT_OWNED = (-32003, "session_not_owned", "the session is not attached to or parked by this connection")
    HOLDER_UNREACHABLE = (-32004, "holder_unreachable", "the session's holder cannot be asked to release it")

    def __init__(self, code: int, data_code: str | None, meaning: str) -> None:
        self.code = code
        self.data_code = data_code
        self.meaning = meaning

    def data(self, fields: dict[str, object] | None = None) -> dict[str, object] | None:
        if self.data_code is None:
            return fields
        data = {"code": self.data_code}
        if fields is not None:
            data.update(fields)
            data["code"] = self.data_code
        return data


class SlashResultKindDescriptor(StrEnum):
    """One documented slash_run result kind."""

    OUTPUT = "output"
    MODEL_INPUT = "model_input"
    CLIENT_ONLY = "client_only"
    UNKNOWN = "unknown"
    ERROR = "error"


class SlashErrorCodeDescriptor(StrEnum):
    """One documented structured slash_run error code."""

    MCP_CREDENTIAL_STORE = "mcp_credential_store"


class ApprovalDecision(StrEnum):
    APPROVE = "approve"
    DENY = "deny"


APPROVAL_SCOPES = frozenset({"once", "always_tool"})


class FeatureDescriptor(StrEnum):
    """One optional feature a client requests in ``hello.features``, in echo order.

    ``requires`` names features hello drops this one without; ``implies`` names
    features whose history reads and live filters this one also turns on.
    """

    MCP_ACTION_REVISION_V1 = "mcp_action_revision_v1"
    OTEL = "otel"
    OPENAI_MODEL_METADATA = "openai_model_metadata"
    SESSION_CWD = "session_cwd"
    IDEMPOTENT_NEW_SESSION_V1 = "idempotent_new_session_v1"
    SESSION_TREE_BUDGET_V1 = "session_tree_budget_v1"
    SESSION_TREE_BUDGET_WINDOWS_V1 = "session_tree_budget_windows_v1", ("session_tree_budget_v1",)
    SESSION_TREE_BUDGET_SET_V1 = "session_tree_budget_set_v1", ("session_tree_budget_v1",)
    NEW_SESSION_SETTINGS = "new_session_settings"
    NEW_SESSION_PROFILE_V1 = "new_session_profile_v1"
    USER_MESSAGE_EVENT = "user_message_event"
    USER_MESSAGE_DELIVERY_ID = "user_message_delivery_id"
    SEND_IMAGES_DELIVERY_ID = "send_images_delivery_id"
    LIST_SESSIONS_PAGING = "list_sessions_paging"
    MEMORY_UPDATED = "memory_updated"
    LIVE_CONFIG_CHANGED = "live_config_changed"
    PING = "ping"
    ASSISTANT_RESET = "assistant_reset"
    MODEL_INPUT_IDS = "model_input_ids"
    PROJECTS = "projects"
    PROJECTS_MEMORY_V2 = "projects-memory-v2", ("projects",)
    ABORT_SCOPE = "abort_scope"
    NOTIFICATION_CONTEXT_V1 = "notification_context_v1"
    NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION_V1 = (
        "notification_context_terminal_association_v1", ("notification_context_v1",),
    )
    SEND_HOST_CONTEXT = "send_host_context"
    DELIVERY_TOOL_POLICY_V1 = "delivery_tool_policy_v1"
    DELIVERY_ID = "delivery_id"
    ABORT_EXPECTED_DELIVERY = "abort_expected_delivery", ("delivery_id",)
    SERVE_OBSERVERS = "serve_observers"
    APPROVAL_HISTORY = "approval_history"
    APPROVAL_RECONNECT = "approval_reconnect"
    SESSION_HISTORY_BACKWARD = "session_history_backward"
    SESSION_HOST_COMMANDS = "session_host_commands"
    SESSION_MCP_BINDINGS = "session_mcp_bindings"
    SESSION_HISTORY_FIDELITY = "session_history_fidelity"
    SESSION_REPLAY_SEQ = (
        "session_replay_seq", (), ("session_history_fidelity", "session_history_backward", "user_message_event"),
    )
    CHILD_RUN_HISTORY = "child_run_history"
    CHILD_RUN_EVENTS = "child_run_events", ("session_replay_seq", "child_run_history", "child_runs")
    SERVED_TURN_END = "served_turn_end"
    CONTENT_READ = "content_read"
    SESSION_GRANTS = "session_grants"
    PATH_COMPLETION = "path_completion"
    CHILD_RUNS = "child_runs"
    WATCH_V1 = "watch_v1", ("child_runs",)
    CHILD_RECOVERY = "child_recovery", ("child_runs",)
    DELIVERY_SESSION_GUARD = "delivery_session_guard"
    RUN_WORK = "run_work"
    ZETA_UPDATED = "zeta_updated"
    APPROVAL_RESTART_REASON = "approval_restart_reason"
    SESSION_RETENTION = "session_retention"
    MCP_REFRESH_TOOLS = "mcp_refresh_tools"
    RESUME_ATTACH = "resume_attach"
    TURN_RECONNECT = "turn_reconnect", ("approval_reconnect",)
    IN_FLIGHT_REPLAY = "in_flight_replay", ("session_replay_seq",)
    SESSION_PARK = "session_park", ("resume_attach",)
    TOOL_APPROVAL_ORIGIN = "tool_approval_origin"
    TOOL_TIMING_V1 = "tool_timing_v1"
    TELEMETRY_READ_V1 = "telemetry_read_v1"
    STATE_READ_V1 = "state_read_v1"
    MEMORY_PROFILE_KINDS = "memory_profile_kinds", ("state_read_v1",)
    INBOX_REPLY_CAUSE_V1 = "inbox_reply_cause_v1", ("state_read_v1",)
    PROJECT_MEMORY_ENTRY_OPS_V1 = "project_memory_entry_ops_v1", ("project_writes_v1",)
    INBOX_REPLY_TO_V1 = "inbox_reply_to_v1", ("project_writes_v1",)
    # resource family features, in handlers.resources.FAMILIES order
    HOME_SETTINGS_V1 = "home_settings_v1"
    AGENT_RUN_CATALOG_V1 = "agent_run_catalog_v1"
    CHILD_RUN_CONTROL_V1 = "child_run_control_v1"
    IDEMPOTENT_CHILD_RUN_SPAWN_V1 = "idempotent_child_run_spawn_v1", ("child_run_control_v1",)
    CHILD_RUN_SPAWN_WORKTREE_REPOSITORY_V1 = (
        "child_run_spawn_worktree_repository_v1", ("idempotent_child_run_spawn_v1",)
    )
    MCP_MANAGEMENT_V1 = "mcp_management_v1"
    ATTENTION_FORM_V1 = "attention_form_v1"
    MCP_AUTH_COMPLETE_V1 = "mcp_auth_complete_v1", ("mcp_management_v1",)
    ACCOUNT_LIST_IDLE_V1 = "account_list_idle_v1"
    OPENAI_ACCOUNT_IMPORT_V1 = "openai_account_import_v1"
    LIBRARY_READ_V1 = "library_read_v1"
    LIBRARY_WRITE_V1 = "library_write_v1"
    HOME_INSTRUCTION_V1 = "home_instruction_v1", ("live_config_changed",)
    SESSION_HISTORY_READ_V1 = "session_history_read_v1"
    PROJECT_WRITES_V1 = "project_writes_v1"
    PROJECT_INIT_V1 = "project_init_v1"
    SHARED_SESSION_INTERACTION = "shared_session_interaction", ("multi_controller", "session_replay_seq")
    PROCESS_STATUS_V1 = "process_status_v1"
    LOGIN_CALLBACK_SUBMIT_V1 = "login_callback_submit_v1"
    TELEMETRY_CONTENT_V1 = "telemetry_content_v1", ("telemetry_read_v1",)
    MULTI_CONTROLLER = "multi_controller"
    SESSION_IN_SCOPE = "session_in_scope"
    RELAY_ASSIGNMENT_SENDERS_V1 = "relay_assignment_senders_v1"
    RESIDENT_HEALTH_V1 = "resident_health_v1"
    RESIDENT_BUDGET_CEILING_V1 = (
        "resident_budget_ceiling_v1",
        ("resident_health_v1", "session_tree_budget_windows_v1", "session_tree_budget_set_v1"),
    )
    REFUSE_SECRETS_V1 = "refuse_secrets_v1"
    SESSION_COMPACT_V1 = "session_compact_v1"
    MODEL_AVAILABILITY_V1 = "model_availability_v1"
    MODEL_SUCCESSOR_V1 = "model_successor_v1"
    OPERATOR_NOTIFICATION_V1 = "operator_notification_v1"
    ATTENTION_CARD_V1 = "attention_card_v1", ("state_read_v1",)
    ATTENTION_FYI_NOTED_V1 = "attention_fyi_noted_v1", ("state_read_v1",)
    RESUME_CANDIDATES_V1 = "resume_candidates_v1"
    FLEET_READ_V1 = "fleet_read_v1"
    FLEET_SEND_V1 = "fleet_send_v1"
    USAGE_READ_V1 = "usage_read_v1"
    DURABLE_ROLES_V1 = "durable_roles_v1"
    ACCOUNT_POOL_V1 = "account_pool_v1"
    ACCOUNT_FAILOVER_V1 = "account_failover_v1"
    ACCOUNT_LOGIN_REMOTE_V1 = "account_login_remote_v1", ("account_list_idle_v1", "login_callback_submit_v1")
    WEB_DEVICES_V1 = "web_devices_v1"
    WEB_IDENTITY_V1 = "web_identity_v1"
    UPGRADE_V1 = "upgrade_v1"
    HOME_READ_SCOPE_V1 = "home_read_scope_v1"
    STATE_SESSIONS_QUERY_V1 = "state_sessions_query_v1", ("state_read_v1",)
    SESSION_CLOSE_V1 = "session_close_v1"
    ACCOUNT_ADD_V1 = "account_add_v1", ("account_list_idle_v1",)
    ACCOUNT_DEFAULT_V1 = "account_default_v1"
    HOME_SETTINGS_MODEL_V1 = "home_settings_model_v1", ("home_settings_v1",)
    HOME_SETTINGS_RULES_V1 = "home_settings_rules_v1", ("home_settings_v1",)
    SESSION_TAKEOVER_V1 = "session_takeover_v1"
    FOLDER_COMPLETE_V1 = "folder_complete_v1"

    def __new__(cls, wire: str, requires: tuple[str, ...] = (), implies: tuple[str, ...] = ()) -> Self:
        member = str.__new__(cls, wire)
        member._value_ = wire
        member.requires = frozenset(requires)
        member.implies = frozenset(implies)
        return member


FEATURES = tuple(item.value for item in FeatureDescriptor)
FLEET_FEATURES = frozenset({
    FeatureDescriptor.FLEET_READ_V1.value,
    FeatureDescriptor.FLEET_SEND_V1.value,
})
FLEET_CONTROLLER_FEATURES = FLEET_FEATURES | frozenset({FeatureDescriptor.PING.value})
if any(not item.requires | item.implies <= set(FEATURES) for item in FeatureDescriptor):
    raise RuntimeError("feature requirements and implications must name declared features")


def validate_hello_role(
    requested_role: object,
    protocol_version: str,
    features: frozenset[str],
) -> str:
    """Validate hello ``role`` against negotiated protocol version and features."""
    if not isinstance(requested_role, str) or requested_role not in {"controller", "observer", "fleet_controller"}:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "role must be 'controller', 'observer', or 'fleet_controller'",
        )
    role = str(requested_role)
    if role == "observer" and (
        protocol_version == "1.0" or "serve_observers" not in features
    ):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "observer requires protocol 1.1 and serve_observers",
        )
    if role == "fleet_controller" and (
        protocol_version == "1.0" or not (features & FLEET_FEATURES)
    ):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "fleet_controller requires protocol 1.1 and a negotiated fleet feature",
        )
    return role


# hello offers each of these only on a home whose epoch has the stored feature it needs
STORAGE_GATED_FEATURES: Mapping[FeatureDescriptor, StorageFeature] = MappingProxyType({
    FeatureDescriptor.WATCH_V1: StorageFeature.CHILD_PARK,
    FeatureDescriptor.DURABLE_ROLES_V1: StorageFeature.PROJECT_LOCKS,
    FeatureDescriptor.DELIVERY_TOOL_POLICY_V1: StorageFeature.DELIVERY_TOOL_POLICY_ACCEPTANCE,
    FeatureDescriptor.NOTIFICATION_CONTEXT_V1: StorageFeature.NOTIFICATION_CONTEXT,
    FeatureDescriptor.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION_V1: (
        StorageFeature.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION
    ),
    FeatureDescriptor.IDEMPOTENT_NEW_SESSION_V1: StorageFeature.IDEMPOTENT_NEW_SESSION,
    FeatureDescriptor.SESSION_TREE_BUDGET_WINDOWS_V1: StorageFeature.SESSION_TREE_BUDGET_WINDOWS,
    FeatureDescriptor.SESSION_TREE_BUDGET_SET_V1: StorageFeature.SESSION_TREE_BUDGET_MUTATION,
    FeatureDescriptor.TOOL_TIMING_V1: StorageFeature.TOOL_TIMING,
    FeatureDescriptor.RELAY_ASSIGNMENT_SENDERS_V1: StorageFeature.RELAY_ASSIGNMENT_SENDERS,
    FeatureDescriptor.IDEMPOTENT_CHILD_RUN_SPAWN_V1: StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN,
    FeatureDescriptor.RESIDENT_HEALTH_V1: StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1,
    FeatureDescriptor.RESIDENT_BUDGET_CEILING_V1: StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS,
    FeatureDescriptor.OPENAI_ACCOUNT_IMPORT_V1: StorageFeature.OPENAI_ACCOUNTS,
    FeatureDescriptor.FLEET_SEND_V1: StorageFeature.FLEET_DELIVERY,
    FeatureDescriptor.ACCOUNT_POOL_V1: StorageFeature.ACCOUNT_POOL,
    FeatureDescriptor.ACCOUNT_FAILOVER_V1: StorageFeature.ACCOUNT_POOL,
    FeatureDescriptor.ACCOUNT_LOGIN_REMOTE_V1: StorageFeature.ACCOUNT_POOL,
    FeatureDescriptor.WEB_DEVICES_V1: StorageFeature.WEB_DEVICES,
})


def storage_gated_off(home_epoch: int) -> set[str]:
    """The features hello cannot offer on a home at ``home_epoch``."""
    return {
        str(name) for name, feature in STORAGE_GATED_FEATURES.items()
        if not feature_enabled(home_epoch, feature)
    }


def storage_upgrade_signal(upgrade: StorageUpgrade) -> dict[str, object]:
    """The hello ``storage_upgrade`` value for a home below this server's epoch."""
    return {
        "home_epoch": upgrade.home_epoch,
        "target_epoch": upgrade.target_epoch,
        "unavailable_features": sorted(
            str(name)
            for name, feature in STORAGE_GATED_FEATURES.items()
            if feature in upgrade.features
        ),
        "command": upgrade.command,
    }


def negotiated_features(offered: Iterable[str]) -> list[str]:
    """Accept offered features in echo order, dropping any whose requirements are missing."""
    offered = set(offered)
    accepted = [item for item in FeatureDescriptor if item in offered]
    while (kept := [item for item in accepted if item.requires <= set(accepted)]) != accepted:
        accepted = kept
    return [item.value for item in accepted]


@dataclass(frozen=True)
class _EventRoute:
    features: tuple[str, ...] = ()
    access: Access = Access.READ
    destination: Literal["session", "connection", "global"] = "session"
    legacy_observers: bool = False
    excluded_features: tuple[str, ...] = ()
    # an optional field dropped unless the connection negotiated every named feature
    field_features: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


class EventDescriptor(StrEnum):
    """One documented JSON-RPC event and the one owner of its routing.

    A connection receives the event only with every feature in ``features``;
    non-``read`` events skip read-only replay subscribers; ``destination`` is
    where it is published; ``legacy_observers`` also copies it to legacy observers.
    """

    AGENT_START = "agent_start"
    TURN_START = "turn_start"
    COMPACTION_START = "compaction_start", _EventRoute(field_features={"cause": ("session_compact_v1",)})
    COMPACTION_END = "compaction_end", _EventRoute(
        field_features={
            "cause": ("session_compact_v1",), "outcome": ("session_compact_v1",),
            "request_tokens": ("session_compact_v1",),
        },
    )
    MESSAGE_START = "message_start"
    ASSISTANT_DELTA = "assistant_delta"
    ASSISTANT_MESSAGE = "assistant_message"
    RETRY = "retry"
    ASSISTANT_RESET = "assistant_reset", _EventRoute(("assistant_reset",))
    APPROVAL_REQUEST = "approval_request"
    ATTENTION_FORMS_CHANGED = "attention_forms_changed", _EventRoute(
        ("attention_form_v1",), Access.CONTROLLER_READ,
    )
    APPROVAL_END = "approval_end"
    TOOL_START = "tool_start", _EventRoute(field_features={"started_at": ("tool_timing_v1",)})
    TOOL_OUTPUT = "tool_output"
    TOOL_END = "tool_end"
    SUB_AGENT_RECEIPT = "sub_agent_receipt"
    CHILD_IDLE = "child_idle"
    CHILD_RECOVERED = "child_recovered", _EventRoute(("child_recovery",))
    CHILD_SUSPENDED = "child_suspended", _EventRoute(("child_recovery",))
    CHILD_HOLD = "child_hold"
    CHILD_STALL = "child_stall"
    TASK_EXIT_NOTIFICATION = "task_exit_notification"
    WATCH_RESULT = "watch_result", _EventRoute(("watch_v1",))
    FLEET_MESSAGE = "fleet_message"
    PROJECT_INBOX_NOTIFICATION = "project_inbox_notification"
    PROJECT_INBOX_HEALTH = "project_inbox_health"
    CHILD_QUESTION = "child_question"
    CHILD_QUESTION_WITHDRAWN = "child_question_withdrawn"
    CHILD_MESSAGE_DELIVERED = "child_message_delivered"
    ACCOUNT_LIMIT = "account_limit"
    ACCOUNT_STATE_UNKNOWN = "account_state_unknown"
    MODEL_SUCCESSOR = "model_successor", _EventRoute(("model_successor_v1",))
    ACCOUNT_FAILOVER = "account_failover", _EventRoute(("account_failover_v1",))
    TURN_END = "turn_end"
    SERVED_TURN_END = "served_turn_end"
    AGENT_END = "agent_end"
    NOTIFICATION_CONTEXT_CLAIMED = "notification_context_claimed", _EventRoute(
        ("notification_context_v1",), excluded_features=("notification_context_terminal_association_v1",),
    )
    NOTIFICATION_CONTEXT_ASSOCIATED = "notification_context_associated", _EventRoute(
        ("notification_context_terminal_association_v1",),
    )
    DELIVERY_TOOL_POLICY_CHANGED = "delivery_tool_policy_changed", _EventRoute(("delivery_tool_policy_v1",))
    SESSION_TREE_BUDGET_WINDOW_CHANGED = (
        "session_tree_budget_window_changed",
        _EventRoute(
            ("session_tree_budget_windows_v1",),
            field_features={"generation_id": ("session_tree_budget_set_v1",)},
        ),
    )
    SESSION_TREE_BUDGET_CHANGED = "session_tree_budget_changed", _EventRoute(("session_tree_budget_v1",))
    SESSION_TREE_BUDGET_CONFIG_CHANGED = (
        "session_tree_budget_config_changed",
        _EventRoute(
            ("session_tree_budget_set_v1",),
            field_features={"session_tree_budget_window": ("session_tree_budget_windows_v1",)},
        ),
    )
    ERROR = "error"
    # live only: a root turn ended or an approval waits; data is one closed kind
    OPERATOR_NOTIFICATION = "operator_notification", _EventRoute(("operator_notification_v1",))
    DELIVERY_STATUS = "delivery_status", _EventRoute(("session_history_fidelity", "delivery_id"))
    MEMORY_UPDATED = "memory_updated", _EventRoute(("memory_updated",))
    TURN_ABORTED = "turn_aborted"
    USAGE = "usage"
    USER_MESSAGE = "user_message", _EventRoute(
        ("user_message_event",), field_features={"delivery_id": ("delivery_id", "user_message_delivery_id")},
    )
    SESSION_GRANTS_CHANGED = "session_grants_changed", _EventRoute(("session_grants",), legacy_observers=True)
    SESSION_SETTINGS_CHANGED = "session_settings_changed", _EventRoute(legacy_observers=True)
    REPLAY_STREAM_ENDED = "replay_stream_ended", _EventRoute(destination="connection")
    CONFIG_CHANGED = "config_changed", _EventRoute(("live_config_changed",))
    CHILD_STARTED = "child_started", _EventRoute(("child_run_events",))
    CHILD_PROGRESS = "child_progress", _EventRoute(("child_run_events",))
    CHILD_ENDED = "child_ended", _EventRoute(("child_run_events",))
    BACKGROUND_TASK_UPDATED = "background_task_updated", _EventRoute(("run_work",), Access.CONTROLLER_READ)
    SESSION_RETENTION = "session_retention", _EventRoute(
        ("session_retention",), Access.CONTROLLER_READ, legacy_observers=True,
    )
    TODO_UPDATED = "todo_updated", _EventRoute(("run_work",), Access.CONTROLLER_READ)
    ZETA_UPDATED = "zeta_updated", _EventRoute(("zeta_updated",), destination="global")
    SERVER_CLOSING = "server_closing", _EventRoute(destination="global")
    PARKED_SESSION_CHANGED = "parked_session_changed", _EventRoute(
        ("session_park",), Access.CONTROLLER_READ, "connection",
    )

    def __new__(cls, wire: str, route: _EventRoute | None = None) -> Self:
        route = route or _EventRoute()
        member = str.__new__(cls, wire)
        member._value_ = wire
        member.features = frozenset(route.features)
        member.excluded_features = frozenset(route.excluded_features)
        member.access = route.access
        member.destination = route.destination
        member.legacy_observers = route.legacy_observers
        member.field_features = MappingProxyType(
            {name: frozenset(names) for name, names in route.field_features.items()}
        )
        return member


if any(
    not item.features.union(item.excluded_features, *item.field_features.values()) <= set(FEATURES)
    for item in EventDescriptor
):
    raise RuntimeError("event gates must name declared features")


PROTOCOL_VERSION = "1.2"
SUPPORTED_PROTOCOL_VERSIONS = ("1.0", "1.1", PROTOCOL_VERSION)


class _Method(NamedTuple):
    wire: str
    since: str | None
    feature: str | None
    access: Access
    unavailable: str | None = None
    control_lane: bool = False


# the version error of the feature-less 1.1 methods names no method
_V11_REQUEST = "request requires protocol 1.1"


class MethodDescriptor(Enum):
    """Frozen legacy capabilities; new requests belong to resource families.

    ``unavailable`` replaces the default version and feature error message;
    ``control_lane`` methods start while an ordinary request on the same
    connection runs.
    """

    LIST_SESSIONS = ("list_sessions", None, None, Access.READ)
    NEW_SESSION = ("new_session", None, None, Access.CONTROLLER_WRITE)
    RESUME = ("resume", None, None, Access.CONTROLLER_WRITE)
    SEND = ("send", None, None, Access.DELIVERY)
    STEER = ("steer", None, None, Access.DELIVERY)
    APPROVE = _Method("approve", None, None, Access.SESSION_MUTATION, control_lane=True)
    DENY = _Method("deny", None, None, Access.SESSION_MUTATION, control_lane=True)
    ABORT = _Method("abort", None, None, Access.SESSION_MUTATION, control_lane=True)
    STATUS = ("status", None, None, Access.READ)
    RENAME_SESSION = ("rename_session", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    DELETE_SESSION = ("delete_session", "1.1", None, Access.CONTROLLER_WRITE, _V11_REQUEST)
    REPAIR_TRANSCRIPT = ("repair_transcript", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    SESSION_TREE = ("session_tree", "1.1", None, Access.READ, _V11_REQUEST)
    SESSION_HISTORY = ("session_history", "1.1", None, Access.READ, _V11_REQUEST)
    SESSION_HISTORY_AND_SUBSCRIBE = (
        "session_history_and_subscribe",
        "1.1",
        "session_replay_seq",
        Access.READ,
    )
    CHILD_RUN_HISTORY = ("child_run_history", "1.1", "child_run_history", Access.READ)
    CHILD_RUN_EVENTS = ("child_run_events", "1.1", "child_run_events", Access.READ)
    CONTENT_READ = (
        "content_read", "1.1", "content_read", Access.READ,
        "content_read requires the negotiated content_read feature",
    )
    SWITCH_BRANCH = ("switch_branch", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    FORK_MESSAGE = ("fork_message", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    MODEL_CATALOG = ("model_catalog", "1.1", None, Access.READ, _V11_REQUEST)
    SESSION_SETTINGS = ("session_settings", "1.1", None, Access.READ, _V11_REQUEST)
    SET_SETTINGS = ("set_settings", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    SET_COMPACTION = ("set_compaction", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    SEND_IMAGES = ("send_images", "1.1", None, Access.DELIVERY, _V11_REQUEST)
    PATH_COMPLETE = (
        "path_complete",
        None,
        "path_completion",
        Access.CONTROLLER_READ,
    )
    SLASH_LIST = ("slash_list", "1.1", None, Access.CONTROLLER_READ, _V11_REQUEST)
    SLASH_RUN = ("slash_run", "1.1", None, Access.SESSION_MUTATION, _V11_REQUEST)
    ACCOUNT_LIST = ("account_list", "1.1", None, Access.CONTROLLER_READ, _V11_REQUEST)
    ACCOUNT_LOGOUT = ("account_logout", "1.1", None, Access.CONTROLLER_WRITE, _V11_REQUEST)
    ACCOUNT_REFRESH = ("account_refresh", "1.1", None, Access.CONTROLLER_WRITE, _V11_REQUEST)
    ACCOUNT_SWITCH = ("account_switch", "1.1", None, Access.CONTROLLER_WRITE, _V11_REQUEST)
    LOGIN_START = ("login_start", "1.1", None, Access.CONTROLLER_WRITE, "login is unavailable on this server")
    LOGIN_STATUS = ("login_status", "1.1", None, Access.CONTROLLER_READ, "login is unavailable on this server")
    LOGIN_CANCEL = ("login_cancel", "1.1", None, Access.CONTROLLER_WRITE, "login is unavailable on this server")
    LOGIN_PROVIDERS = ("login_providers", "1.1", None, Access.CONTROLLER_READ, "login is unavailable on this server")
    PING = _Method("ping", "1.1", "ping", Access.READ, "ping requires the negotiated ping feature", control_lane=True)
    LIST_PROJECTS = (
        "list_projects", "1.1", "projects", Access.CONTROLLER_READ,
        "list_projects requires the negotiated projects feature",
    )
    PROJECT_SHOW = (
        "project_show", "1.1", "projects", Access.CONTROLLER_READ,
        "project_show requires the negotiated projects feature",
    )
    PROJECT_MEMORY_LOG = (
        "project_memory_log", "1.1", "projects", Access.CONTROLLER_READ,
        "project_memory_log requires the negotiated projects feature",
    )
    PROJECT_INBOX = (
        "project_inbox", "1.1", "projects", Access.CONTROLLER_READ,
        "project_inbox requires the negotiated projects feature",
    )
    CLEAR_STEERING = ("clear_steering", None, "abort_scope", Access.SESSION_MUTATION)
    DELIVERY_STATUS = (
        "delivery_status", None, "delivery_id", Access.READ,
        "delivery_status requires negotiated feature 'delivery_id'",
    )
    SESSION_GRANTS = (
        "session_grants", "1.1", "session_grants", Access.READ,
        "session grants require the negotiated session_grants feature",
    )
    REVOKE_SESSION_GRANTS = (
        "revoke_session_grants", "1.1", "session_grants", Access.SESSION_MUTATION,
        "session grants require the negotiated session_grants feature",
    )
    RUN_WORK_LIST = ("run_work_list", None, "run_work", Access.CONTROLLER_READ)
    BACKGROUND_TASK_CANCEL = (
        "background_task_cancel",
        None,
        "run_work",
        Access.SESSION_MUTATION,
    )
    CHILD_RUN_LIST = ("child_run_list", None, "child_runs", Access.READ)
    CHILD_RUN_SEND = ("child_run_send", None, "child_runs", Access.CONTROLLER_WRITE)
    MCP_REFRESH_TOOLS = (
        "mcp_refresh_tools",
        None,
        "mcp_refresh_tools",
        Access.SESSION_MUTATION,
    )
    STATE_SESSIONS = ("state_sessions", None, "state_read_v1", Access.READ)
    STATE_SESSION = ("state_session", None, "state_read_v1", Access.READ)
    STATE_AGENTS = ("state_agents", None, "state_read_v1", Access.READ)
    STATE_BACKGROUND_TASKS = ("state_background_tasks", None, "state_read_v1", Access.READ)
    STATE_CATALOG = ("state_catalog", None, "state_read_v1", Access.READ)
    STATE_PROJECTS = ("state_projects", None, "state_read_v1", Access.READ)
    STATE_MEMORY = ("state_memory", None, "state_read_v1", Access.READ)
    STATE_MEMORY_DETAIL = ("state_memory_detail", None, "state_read_v1", Access.CONTROLLER_READ)
    STATE_INBOX = ("state_inbox", None, "state_read_v1", Access.READ)
    STATE_INBOX_DETAIL = ("state_inbox_detail", None, "state_read_v1", Access.CONTROLLER_READ)
    STATE_ATTENTION = ("state_attention", None, "state_read_v1", Access.READ)
    STATE_SETTINGS = ("state_settings", None, "state_read_v1", Access.READ)
    STATE_ACCOUNTS = ("state_accounts", None, "state_read_v1", Access.READ)
    STATE_STORAGE = ("state_storage", None, "state_read_v1", Access.READ)
    STATE_RETENTION = ("state_retention", None, "state_read_v1", Access.READ)
    TELEMETRY_STATUS = ("telemetry_status", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_SESSIONS = ("telemetry_sessions", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_TRACE = ("telemetry_trace", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_OVERVIEW = ("telemetry_overview", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_MODELS = ("telemetry_models", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_TOOLS = ("telemetry_tools", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_ERRORS = ("telemetry_errors", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_SERIES = ("telemetry_series", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_AGENT_TREE = ("telemetry_agent_tree", None, "telemetry_read_v1", Access.READ)
    TELEMETRY_SESSION_DETAIL = ("telemetry_session_detail", None, "telemetry_read_v1", Access.READ)

    def __init__(
        self, wire: str, since: str | None, feature: str | None, access: Access,
        unavailable: str | None = None, control_lane: bool = False,
    ) -> None:
        if feature is not None and feature not in FEATURES:
            raise ValueError(f"unknown method feature: {feature}")
        self.wire, self.since, self.feature, self.access = wire, since, feature, access
        self.unavailable, self.control_lane = unavailable, control_lane

    @classmethod
    def for_wire(
        cls, wire: str, features: frozenset[str] = frozenset(),
    ) -> MethodDescriptor | ResourceDescriptor | None:
        extension = _METHOD_EXTENSIONS.get(wire)
        if extension is not None and extension.feature in features:
            return extension
        return _METHODS_BY_WIRE.get(wire)

    @classmethod
    def advertised(cls, version: str, features: frozenset[str], role: str) -> list[str]:
        negotiated = tuple(int(part) for part in version.split("."))
        methods = [
            item.wire
            for item in served_methods()
            if (
                item.since is None
                or negotiated >= tuple(int(part) for part in item.since.split("."))
            )
            and (item.feature is None or item.feature in features)
            and (role != "observer" or item.access is Access.READ)
            and (role != "fleet_controller" or item.feature in FLEET_CONTROLLER_FEATURES)
            and (item.access is not Access.FLEET_WRITE or role == "fleet_controller")
        ]
        return sorted(methods) if role in {"observer", "fleet_controller"} else methods


def settles_admitted_work(wire: str, features: frozenset[str]) -> bool:
    """A request an upgrade drain still admits: a read, or an approval or abort
    that settles work admitted before the fence. Unknown methods start work."""
    descriptor = MethodDescriptor.for_wire(wire, features)
    return descriptor is not None and (
        descriptor.control_lane or descriptor.access in (Access.READ, Access.CONTROLLER_READ)
    )


def served_methods() -> tuple[MethodDescriptor | ResourceDescriptor, ...]:
    """One ordered descriptor view for serve negotiation, dispatch, and telemetry."""
    return _SERVED_METHODS


RESOURCE_METHODS = collect_families()
_SERVED_METHODS = (*MethodDescriptor, *(item for item in RESOURCE_METHODS if not item.extends_legacy))
_METHODS_BY_WIRE = {item.wire: item for item in served_methods()}
_METHOD_EXTENSIONS: dict[str, ResourceDescriptor] = {}
if len(_METHODS_BY_WIRE) != len(served_methods()):
    raise RuntimeError("serve resource methods must have unique names and may not replace legacy methods")
for _extension in RESOURCE_METHODS:
    if not _extension.extends_legacy:
        continue
    _legacy = _METHODS_BY_WIRE.get(_extension.wire)
    if (
        not isinstance(_legacy, MethodDescriptor)
        or _legacy.feature is not None
        or (_legacy.since, _legacy.access) != (_extension.since, _extension.access)
        or _extension.wire in _METHOD_EXTENSIONS
    ):
        raise RuntimeError("serve method extensions must preserve the legacy version and access")
    _METHOD_EXTENSIONS[_extension.wire] = _extension
if not {item.feature for item in RESOURCE_METHODS} <= set(FEATURES):
    raise RuntimeError("serve resource families must use a declared FeatureDescriptor")


MAX_REQUEST_ID_BYTES = 128
MAX_NUMERIC_ID_DIGITS = 128
# A reconnecting client is given at most this many pending-approval rows.
RECONNECT_APPROVAL_LIMIT = 64


def hello_result(
    protocol_version: str, capabilities: dict[str, object], warning: str | None
) -> dict[str, object]:
    result: dict[str, object] = {
        "protocol_version": protocol_version,
        "server": "zeta",
        "capabilities": capabilities,
    }
    if warning is not None:
        result["notices"] = [warning]
    return result


class _OversizedInteger:
    def __init__(self, digits: int) -> None:
        self.digits = digits


class FrameWriteCancelled(asyncio.CancelledError):
    """Cancellation that arrived after a frame write started.

    ``written`` is false if the bounded write did not finish, including after
    transport abort when a cancellation-resistant drain had to be detached.
    """

    def __init__(self, written: bool) -> None:
        super().__init__()
        self.written = written


# Deadline for a canceled caller's started frame write before its transport is
# aborted. A stalled client must not hang abort or shutdown.
FRAME_CANCEL_GRACE = 1.0


class FrameWriteOwner:
    def __init__(self) -> None:
        self._active: set[asyncio.Task[Any]] = set()
        self._orphaned: set[asyncio.Future[bool]] = set()

    async def write(
        self,
        codec: FrameCodec,
        writer: Any,
        payload: _Frame,
        lock: asyncio.Lock,
    ) -> bool:
        task = asyncio.current_task()
        assert task is not None
        self._active.add(task)
        try:
            async with lock:
                return await finish_frame_write(codec, writer, payload, owner=self)
        finally:
            self._active.discard(task)

    def register(self, task: asyncio.Future[bool]) -> None:
        self._orphaned.add(task)
        task.add_done_callback(self._forget)

    def _forget(self, task: asyncio.Future[bool]) -> None:
        self._orphaned.discard(task)
        _observe_write(task)

    async def aclose(self) -> None:
        deadline = asyncio.get_running_loop().time() + 2 * FRAME_CANCEL_GRACE
        while self._active or self._orphaned:
            for write in tuple(self._active):
                write.cancel()
            # Let canceled writers reach their handler and register the inner
            # write here, so this pass cancels it instead of the next one.
            await asyncio.sleep(0)
            pending = set(self._active) | self._orphaned
            if not pending:
                return
            for write in pending:
                write.cancel()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            await asyncio.wait(pending, timeout=min(remaining, FRAME_CANCEL_GRACE))


async def finish_frame_write(
    codec: FrameCodec,
    writer: Any,
    payload: _Frame,
    *,
    owner: FrameWriteOwner | None = None,
) -> bool:
    """Write one frame; through cancellation, report whether it was written.

    Cancellation before this call writes nothing. Cancellation during the
    write waits at most ``FRAME_CANCEL_GRACE`` for it to finish, then aborts
    the transport; either way it raises ``FrameWriteCancelled``.
    """

    # eager: a write the transport accepts at once finishes here, without a loop turn
    task = asyncio.Task(
        codec.write(writer, payload), loop=asyncio.get_running_loop(), eager_start=True
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        pass
    if owner is not None:
        owner.register(task)
    raise FrameWriteCancelled(await _settle_canceled_write(task, writer, owner=owner))


async def _settle_canceled_write(
    task: asyncio.Future[bool],
    writer: Any,
    *,
    owner: FrameWriteOwner | None = None,
) -> bool:
    """Wait for the deadline, abort the transport, then finish cleanup."""

    loop = asyncio.get_running_loop()
    deadline = loop.time() + FRAME_CANCEL_GRACE
    aborted = False
    while not task.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            if aborted:
                # Supported transports settle after abort. Keep observing an
                # abnormal transport without retaining it in process-global
                # state or coupling it to another connection.
                if owner is None:
                    task.add_done_callback(_observe_write)
                return False
            aborted = True
            deadline = loop.time() + FRAME_CANCEL_GRACE
            transport = getattr(writer, "transport", None)
            if transport is not None:
                try:
                    transport.abort()
                except Exception:  # noqa: BLE001, S110 - abort must not block cleanup
                    pass
            task.cancel()
            continue
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            continue
    if task.cancelled():
        return False
    error = task.exception()
    if error is not None:
        raise error
    return not aborted and task.result()


def _observe_write(task: asyncio.Future[bool]) -> None:
    if not task.cancelled():
        task.exception()


class ProtocolError(Exception):
    """A JSON-RPC error that can be returned to the client."""

    def __init__(
        self,
        descriptor: ErrorDescriptor,
        message: str,
        data: dict[str, object] | None = None,
        *,
        request_id: str | int | None = None,
    ) -> None:
        super().__init__(message)
        self.descriptor = descriptor
        self.code = descriptor.code
        self.message = message
        self.data = descriptor.data(data)
        self.request_id = _safe_request_id(request_id)


def closed_error(descriptor: ErrorDescriptor) -> ProtocolError:
    """Use only the descriptor's public text and no owner-supplied detail."""
    return ProtocolError(descriptor, descriptor.meaning)


def resource_error(descriptor: ErrorDescriptor) -> ProtocolError:
    """Opt in to a code and reason without changing the legacy descriptor's data."""
    reason = descriptor.data_code or descriptor.name.lower()
    return ProtocolError(descriptor, descriptor.meaning, {"code": reason, "reason": reason})


def invalid_resource_params(*, reason: str | None = None, detail: str | None = None, **extra: object) -> ProtocolError:
    """``detail`` is public owner text the adapter already made safe (relative paths, redacted)."""
    data: dict[str, object] = {"code": "invalid_params", **extra}
    if reason is not None:
        data["reason"] = reason
    if detail is not None:
        data["detail"] = detail
    return ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid params", data)


def stale_resource_revision(family: str) -> ProtocolError:
    reason = f"stale_{family}_revision"
    return ProtocolError(ErrorDescriptor.STALE_RESOURCE_REVISION, "resource revision is stale", {
        "code": reason, "reason": reason,
    })


def negotiate_protocol_version(requested: object, advertised: object) -> str:
    """Select one supported version from a hello request."""

    if requested not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ProtocolError(
            ErrorDescriptor.PROTOCOL_MISMATCH,
            "unsupported protocol version",
            {"requested": requested, "supported": list(SUPPORTED_PROTOCOL_VERSIONS)},
        )
    if requested == "1.0" and advertised in SUPPORTED_PROTOCOL_VERSIONS[1:]:
        return advertised
    return requested


def protocol_error(descriptor: MethodDescriptor | ResourceDescriptor) -> ProtocolError:
    """The negotiated protocol version is older than the method's ``since``."""
    message = descriptor.unavailable or f"{descriptor.wire} requires protocol {descriptor.since}"
    return ProtocolError(ErrorDescriptor.METHOD_NOT_FOUND, message)


def feature_error(descriptor: MethodDescriptor | ResourceDescriptor) -> ProtocolError:
    message = descriptor.unavailable or f"{descriptor.wire} requires the negotiated {descriptor.feature} feature"
    return ProtocolError(ErrorDescriptor.METHOD_NOT_FOUND, message)


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


class FrameCodec:
    """Parse requests and serialize every bounded wire frame."""

    def parse_request(self, line: bytes) -> dict[str, Any]:
        request_id = _request_id_hint(line[:MAX_FRAME_BYTES])
        if len(line) > MAX_FRAME_BYTES:
            raise ProtocolError(
                ErrorDescriptor.INVALID_REQUEST,
                f"request frame exceeds {MAX_FRAME_BYTES} bytes",
                request_id=request_id,
            )
        try:
            value = json.loads(
                line,
                object_pairs_hook=_unique_json_object,
                parse_int=_parse_integer,
                parse_constant=_reject_constant,
            )
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            RecursionError,
            ValueError,
        ) as exc:
            raise ProtocolError(
                ErrorDescriptor.PARSE_ERROR,
                "invalid JSON frame",
                request_id=request_id,
            ) from exc
        if not isinstance(value, dict) or value.get("jsonrpc") != "2.0":
            raise ProtocolError(
                ErrorDescriptor.INVALID_REQUEST,
                "request must be a JSON-RPC 2.0 object",
                request_id=request_id,
            )

        raw_request_id = value.get("id")
        request_id = _safe_request_id(raw_request_id)
        if isinstance(raw_request_id, _OversizedInteger):
            raise ProtocolError(
                ErrorDescriptor.INVALID_REQUEST,
                f"numeric request id exceeds {MAX_NUMERIC_ID_DIGITS} digits",
                request_id=request_id,
            )
        if type(raw_request_id) is not str and type(raw_request_id) is not int:
            raise ProtocolError(
                ErrorDescriptor.INVALID_REQUEST,
                "request id must be a string or integer",
                request_id=request_id,
            )
        if isinstance(raw_request_id, str) and request_id is None:
            raise ProtocolError(
                ErrorDescriptor.INVALID_REQUEST,
                f"request id exceeds {MAX_REQUEST_ID_BYTES} UTF-8 bytes",
                request_id=request_id,
            )

        method = value.get("method")
        if not isinstance(method, str) or not method:
            raise ProtocolError(
                ErrorDescriptor.INVALID_REQUEST,
                "request method must be a nonempty string",
                request_id=request_id,
            )
        params = value.get("params", {})
        if not isinstance(params, dict):
            raise ProtocolError(
                ErrorDescriptor.INVALID_PARAMS,
                "request params must be an object",
                request_id=request_id,
            )
        # W3C trace context: kept raw here; the connection uses it only after `otel` was negotiated
        trace_context = {key: value[key] for key in ("traceparent", "tracestate") if key in value}
        return {"id": raw_request_id, "method": method, "params": params, "trace_context": trace_context}

    def response(self, request_id: str | int | None, result: object) -> _Frame:
        return self._bounded_json(result_response(request_id, result), request_id=request_id)

    def _result_response(self, request_id: str | int | None, result: object) -> _Frame | None:
        """The result frame, or None when only an error frame could go out."""
        try:
            payload = self._json_bytes(result_response(request_id, result))
        except (TypeError, UnicodeEncodeError, ValueError, RecursionError):
            return None
        return payload if len(payload) <= MAX_FRAME_BYTES else None

    def serialized_size(self, value: object) -> int:
        """Return the exact encoded size under this codec's JSON settings."""

        return len(self._json_bytes(value))

    def response_size(self, request_id: str | int | None, result: object) -> int:
        """Return the exact encoded response size without applying a fallback."""

        return self.serialized_size(result_response(request_id, result))

    def response_fits(self, request_id: str | int | None, result: object) -> bool:
        """Return whether a response can be sent without a size fallback."""

        return result_fits(request_id, result, MAX_FRAME_BYTES)

    def error_response(
        self,
        request_id: str | int | None,
        descriptor: ErrorDescriptor,
        message: str,
        data: dict[str, object] | None = None,
    ) -> _Frame:
        if not isinstance(descriptor, ErrorDescriptor):
            logger.error("refusing unregistered error descriptor: %r", descriptor)
            return self._minimal_error(
                request_id,
                ErrorDescriptor.INTERNAL_ERROR,
                ErrorDescriptor.INTERNAL_ERROR.meaning,
            )
        error: dict[str, Any] = {"code": descriptor.code, "message": message}
        wire_data = descriptor.data(data)
        if wire_data is not None:
            error["data"] = wire_data
        value = {"jsonrpc": "2.0", "id": request_id, "error": error}
        return self._bounded_json(value, request_id=request_id)

    def notification(
        self, event: EventDescriptor, session_id: str | None, **fields: object
    ) -> _Frame | None:
        if not isinstance(event, EventDescriptor):
            logger.error("refusing unregistered event descriptor: %r", event)
            return None
        params: dict[str, object] = {"event": event.value}
        if session_id is not None or event is EventDescriptor.ZETA_UPDATED:
            params["session_id"] = session_id
        params.update(fields)
        value = {"jsonrpc": "2.0", "method": "event", "params": params}
        try:
            payload = self._json_bytes(value)
        except (TypeError, UnicodeEncodeError, ValueError, RecursionError):
            return self._error_notification(
                session_id, event, "event could not be serialized"
            )
        if len(payload) <= MAX_FRAME_BYTES:
            return payload
        return self._error_notification(
            session_id, event, "event exceeds the size limit"
        )

    async def write(self, writer: Any, payload: _Frame) -> bool:
        """Write one codec-produced frame; report a disconnected peer."""

        if not isinstance(payload, _Frame):
            logger.error("refusing frame not constructed by FrameCodec")
            return False
        if len(payload) > MAX_FRAME_BYTES:
            payload = self.error_response(
                None,
                ErrorDescriptor.FRAME_TOO_LARGE,
                f"outbound frame exceeds {MAX_FRAME_BYTES} bytes",
            )
        try:
            writer.write(payload)
            await writer.drain()
        except (ConnectionError, BrokenPipeError):
            return False
        return True

    def _bounded_json(
        self, value: Mapping[str, Any], *, request_id: str | int | None
    ) -> _Frame:
        try:
            payload = self._json_bytes(value)
        except (TypeError, UnicodeEncodeError, ValueError, RecursionError):
            return self._minimal_error(
                request_id,
                ErrorDescriptor.INTERNAL_ERROR,
                "response could not be serialized",
            )
        if len(payload) <= MAX_FRAME_BYTES:
            return payload
        return self._minimal_error(
            request_id,
            ErrorDescriptor.FRAME_TOO_LARGE,
            f"outbound frame exceeds {MAX_FRAME_BYTES} bytes",
        )

    @staticmethod
    def _json_bytes(value: object) -> _Frame:
        return _Frame(encode_json_line(value))

    def _minimal_error(
        self, request_id: str | int | None, descriptor: ErrorDescriptor, message: str
    ) -> _Frame:
        safe_id = _safe_request_id(request_id)
        value = {
            "jsonrpc": "2.0",
            "id": safe_id,
            "error": {"code": descriptor.code, "message": message},
        }
        payload = self._json_bytes(value)
        if len(payload) <= MAX_FRAME_BYTES:
            return payload
        value["id"] = None
        return self._json_bytes(value)

    def _error_notification(
        self, session_id: str | None, event: EventDescriptor, message: str
    ) -> _Frame:
        params: dict[str, object] = {
            "event": EventDescriptor.ERROR.value,
            "error": {"code": "frame_too_large", "message": message},
            "data": {"event": event.value},
        }
        if session_id is not None:
            params["session_id"] = session_id
        try:
            payload = self._json_bytes(
                {"jsonrpc": "2.0", "method": "event", "params": params}
            )
        except (TypeError, UnicodeEncodeError, ValueError, RecursionError):
            params.pop("session_id", None)
            payload = self._json_bytes(
                {"jsonrpc": "2.0", "method": "event", "params": params}
            )
        if len(payload) <= MAX_FRAME_BYTES:
            return payload
        params.pop("data", None)
        params.pop("session_id", None)
        return self._json_bytes({"jsonrpc": "2.0", "method": "event", "params": params})


def _parse_integer(value: str) -> int | _OversizedInteger:
    digits = value.lstrip("-")
    if len(digits) > MAX_NUMERIC_ID_DIGITS:
        return _OversizedInteger(len(digits))
    return int(value)


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _safe_request_id(value: object) -> str | int | None:
    try:
        if type(value) is str:
            return value if len(value.encode("utf-8")) <= MAX_REQUEST_ID_BYTES else None
        if type(value) is int:
            return value if len(str(abs(value))) <= MAX_NUMERIC_ID_DIGITS else None
    except (UnicodeEncodeError, ValueError):
        return None
    return None


def _request_id_hint(line: bytes) -> str | int | None:
    """Read a top-level id even when the rest of a frame is malformed."""

    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError as exc:
        text = line[: exc.start].decode("utf-8")
    decoder = json.JSONDecoder(
        parse_int=_parse_integer,
        parse_constant=_reject_constant,
    )
    position = 0
    while position < len(text) and text[position].isspace():
        position += 1
    if position >= len(text) or text[position] != "{":
        return None
    position += 1
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text) and text[position] == "}":
            return None
        try:
            key, position = decoder.raw_decode(text, position)
        except (json.JSONDecodeError, RecursionError, ValueError):
            return None
        if not isinstance(key, str):
            return None
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text) or text[position] != ":":
            return None
        position += 1
        while position < len(text) and text[position].isspace():
            position += 1
        try:
            value, position = decoder.raw_decode(text, position)
        except (json.JSONDecodeError, RecursionError, ValueError):
            return None
        if key == "id":
            return _safe_request_id(value)
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text) or text[position] != ",":
            return None
        position += 1
    return None


def bounded(value: str, limit: int = TOOL_OUTPUT_MAX_BYTES) -> str:
    raw = value.encode("utf-8")
    if len(raw) <= limit:
        return value
    retained = raw[:limit].decode("utf-8", errors="ignore")
    return f"{retained}... [truncated: {len(raw) - limit} bytes]"


def bound_reconnect_approvals(
    rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], bool]:
    """Cap a reconnecting client's pending-approval rows at RECONNECT_APPROVAL_LIMIT;
    the flag says the list was truncated. One owner for the bound so the live
    projection and the durable-store fallback cut off at the same place."""

    return rows[:RECONNECT_APPROVAL_LIMIT], len(rows) > RECONNECT_APPROVAL_LIMIT


__all__ = [
    "FEATURES",
    "MAX_FRAME_BYTES",
    "MAX_NUMERIC_ID_DIGITS",
    "MAX_REQUEST_ID_BYTES",
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "TOOL_OUTPUT_MAX_BYTES",
    "FrameCodec",
    "ProtocolError",
    "bound_reconnect_approvals",
    "bounded",
    "negotiate_protocol_version",
]
