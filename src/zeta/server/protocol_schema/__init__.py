"""Generate the serve protocol doc tables and JSON Schema bundle from the registry.

``uv run python -m zeta.server.protocol_schema --write`` rewrites every
``<!-- generated:NAME -->`` block in docs/serve-protocol.md and the bundle
docs/serve-protocol.schema.json; without ``--write`` it exits 1 when either is stale.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from ..protocol import (
    SUPPORTED_PROTOCOL_VERSIONS,
    ErrorDescriptor,
    EventDescriptor,
    FeatureDescriptor,
    served_methods,
)
from . import methods
from .shapes import DEFS, ERROR_DATA_FIELDS, EVENT_PARAMS, HELLO_PARAMS, HELLO_RESULT

DOC = Path(__file__).parents[4] / "docs" / "serve-protocol.md"
BUNDLE = DOC.with_name("serve-protocol.schema.json")
WRITE_COMMAND = "uv run python -m zeta.server.protocol_schema --write"

# one line per feature for the feature table; requirements and implications come from FeatureDescriptor
FEATURE_EFFECTS: dict[FeatureDescriptor, str] = {
    FeatureDescriptor.IDEMPOTENT_NEW_SESSION_V1: (
        'protocol 1.1 or later: recover the exact session created by `new_session(operation_id)` on an enabled home'
    ),
    FeatureDescriptor.SESSION_TREE_BUDGET_WINDOWS_V1: "Configure UTC-day windows and observe committed budget changes (protocol 1.2).",
    FeatureDescriptor.SESSION_TREE_BUDGET_SET_V1: (
        "Replace or clear an existing root session-tree budget idempotently with `session_tree_budget_set` (protocol 1.2)."
    ),
    FeatureDescriptor.SESSION_TREE_BUDGET_V1: "Configure and observe an immutable root session-tree usage budget.",
    FeatureDescriptor.MCP_ACTION_REVISION_V1: (
        '`mcp_server_test`, `mcp_auth_start`, and `mcp_auth_logout` accept the revision from '
        '`mcp_server_list` and reject stale revisions before acting'
    ),
    FeatureDescriptor.OTEL: (
        '`session_settings` adds `telemetry` with enabled, state, and reason; requests accept top-level '
        '`traceparent` and `tracestate`'
    ),
    FeatureDescriptor.OPENAI_MODEL_METADATA: (
        '`model_catalog`, `session_settings`, and `set_settings` add OpenAI-compatible context and capability '
        'metadata'
    ),
    FeatureDescriptor.SESSION_CWD: '`new_session` accepts `cwd`',
    FeatureDescriptor.NEW_SESSION_SETTINGS: '`new_session` accepts `approval_mode` (with `model`) as an initial setting',
    FeatureDescriptor.NEW_SESSION_PROFILE_V1: (
        '`new_session` accepts optional `profile` (agent profile name) and `model_class` '
        '(configured or packaged class); explicit `model` wins over both'
    ),
    FeatureDescriptor.USER_MESSAGE_EVENT: '`send`, `steer`, and `send_images` emit `user_message`',
    FeatureDescriptor.USER_MESSAGE_DELIVERY_ID: (
        'with `user_message_event` and `delivery_id`, adds `delivery_id` to matching `user_message` events '
        'and `session_history` user rows'
    ),
    FeatureDescriptor.SEND_IMAGES_DELIVERY_ID: (
        'with `delivery_id`, lets `send_images` accept durable idempotency IDs; matching echoes and history '
        'rows use `user_message_delivery_id`'
    ),
    FeatureDescriptor.LIST_SESSIONS_PAGING: '`list_sessions` accepts `offset` and `limit` and always returns `next_offset`',
    FeatureDescriptor.MEMORY_UPDATED: 'automatic reconciliation emits `memory_updated` with a short `message`',
    FeatureDescriptor.LIVE_CONFIG_CHANGED: 'live skill, agent-profile, and home-instruction reloads emit `config_changed`',
    FeatureDescriptor.PING: 'the `ping` request exists and appears in `capabilities.requests`',
    FeatureDescriptor.ASSISTANT_RESET: (
        'enables post-stream provider retry and the `assistant_reset` event, which removes failed attempt '
        'output before replacement deltas'
    ),
    FeatureDescriptor.MODEL_INPUT_IDS: (
        '`slash_run` stores generated model input server-side and returns a single-use `input_id` accepted by '
        '`send`'
    ),
    FeatureDescriptor.PROJECTS: (
        'adds `list_projects`, `project_show`, `project_memory_log`, and `project_inbox`; `list_sessions` '
        'accepts `project_id`'
    ),
    FeatureDescriptor.PROJECTS_MEMORY_V2: '`project_show` and `project_memory_log` return the entry-memory views',
    FeatureDescriptor.ABORT_SCOPE: '`abort` accepts `scope: "session" \\| "foreground"`; adds `clear_steering`',
    FeatureDescriptor.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION_V1: (
        "protocol 1.2; adds terminal association receipts and `notification_context_associated`"
    ),
    FeatureDescriptor.NOTIFICATION_CONTEXT_V1: 'adds `notification_context_register` and `notification_context_claimed`',
    FeatureDescriptor.SEND_HOST_CONTEXT: (
        '`send` accepts `host_context`, bounded host data stored with that user message and framed for the '
        'model as data; `steer` and `send_images` reject it'
    ),
    FeatureDescriptor.DELIVERY_TOOL_POLICY_V1: (
        "enforces [delivery-scoped tool narrowing](#delivery-scoped-tool-policy) and enables its bounded result, "
        "status, event, and history projections"
    ),
    FeatureDescriptor.DELIVERY_ID: (
        '`send` and `steer` accept durable idempotency IDs; with `send_images_delivery_id`, `send_images` '
        'does too; adds `delivery_status`; with `session_history_fidelity`, also the `delivery_status` event'
    ),
    FeatureDescriptor.ABORT_EXPECTED_DELIVERY: (
        '`abort` accepts `expected_delivery_id` and stops only a turn that delivery started; otherwise it '
        'returns `skipped: "no_turn" \\| "other_turn"` (see [conditional abort](#conditional-abort))'
    ),
    FeatureDescriptor.SERVE_OBSERVERS: (
        '`hello` accepts `role: "observer"` for a read-only connection (see "read-only observers"); observers '
        'use the same `list_sessions` catalog projection as controllers'
    ),
    FeatureDescriptor.APPROVAL_HISTORY: (
        'advertises that `session_history` includes durable `approval_request` and `approval_end` rows; no '
        'rows then means the session had no approvals, and a failed decision or history write marks approval '
        'persistence unhealthy. it changes no output'
    ),
    FeatureDescriptor.APPROVAL_RECONNECT: (
        'keeps pending approvals for the configured grace after controller loss, replays them after a '
        "reclaiming controller's `hello`, and adds the bounded live status fields described above"
    ),
    FeatureDescriptor.SESSION_HISTORY_BACKWARD: 'enables newest-first `session_history` paging with `before`, `next_before`, and `history_validator`',
    FeatureDescriptor.SESSION_HOST_COMMANDS: 'allows controllers to bind validated session-scoped host commands on `new_session` and `resume`',
    FeatureDescriptor.SESSION_MCP_BINDINGS: (
        'allows controllers to bind transient headers for trusted global MCP servers on `new_session` and '
        '`resume`'
    ),
    FeatureDescriptor.SESSION_HISTORY_FIDELITY: (
        'preserves bounded tool arguments and structured results in live tool events and `session_history`; '
        'with `delivery_id`, adds dropped-steer `delivery_status` events; adds terminal steer history rows, '
        'tool-result image metadata stubs, bounded `memory_exclusion` summaries for MCP memory-excluded spans, '
        'and live `visible_response: true` receipts when a successful MCP result delivered the visible response'
    ),
    FeatureDescriptor.SESSION_REPLAY_SEQ: (
        'enables the atomic `session_history_and_subscribe` join; its result includes `replay.stream_id` and '
        '`replay.history_seq`, visible live events include `stream_id` and `seq`, an ended stream gets one '
        '`replay_stream_ended` event, and its implied features let a replay client receive the live '
        '`user_message` echo its history already includes'
    ),
    FeatureDescriptor.CHILD_RUN_HISTORY: "enables read-only paging of a selected child run's backward transcript history",
    FeatureDescriptor.CHILD_RUN_EVENTS: 'enables the atomic newest-page and live child lifecycle join',
    FeatureDescriptor.SERVED_TURN_END: (
        'includes one durable whole-turn outcome as `served_turn_end` in `session_history`; distinct from '
        'provider-segment `turn_end`'
    ),
    FeatureDescriptor.CONTENT_READ: (
        'enables `content_read` for inline image rows exposed by negotiated history fidelity; observers must '
        'negotiate both `serve_observers` and `content_read`'
    ),
    FeatureDescriptor.SESSION_GRANTS: (
        'adds `session_grants`, controller-only `revoke_session_grants`, and live `session_grants_changed` '
        'events for inspecting and removing session approval grants'
    ),
    FeatureDescriptor.PATH_COMPLETION: (
        'adds controller-only `path_complete` using the active session working directory and the TUI '
        'path-completion rules'
    ),
    FeatureDescriptor.CHILD_RUNS: (
        'adds observer-allowed `child_run_list` and controller-only `child_run_send` for inspecting the '
        'active session\'s child runs and sending one safe-point follow-up to a running child (see "child '
        'runs")'
    ),
    FeatureDescriptor.CHILD_RECOVERY: 'exposes suspended status and the child recovery notice',
    FeatureDescriptor.WATCH_V1: 'enables watch actions and terminal result events for active owners',
    FeatureDescriptor.DELIVERY_SESSION_GUARD: (
        'advertises that `send`, `steer`, and `send_images` reject a `session_id` that is not the attached '
        'session (see "delivery session guard"); the guard applies whether or not the feature was negotiated, '
        'and older servers ignore `session_id` on `send` and `steer`'
    ),
    FeatureDescriptor.RUN_WORK: 'adds `run_work_list` and `background_task_cancel`, plus background task and todo update events',
    FeatureDescriptor.ZETA_UPDATED: (
        'emits one `zeta_updated` event when the running source revision changes; revision values are opaque '
        'strings and clients must not parse them'
    ),
    FeatureDescriptor.APPROVAL_RESTART_REASON: (
        'exposes the `server_restarted` abort reason on `approval_end`; a client without this feature still '
        'receives the terminal end but never the reason (see "approve and deny")'
    ),
    FeatureDescriptor.SESSION_RETENTION: (
        'enables negotiated live `session_retention` events; durable retention history remains available '
        'through `/retention` after reconnect'
    ),
    FeatureDescriptor.MCP_REFRESH_TOOLS: (
        'adds controller-only `mcp_refresh_tools`, which publishes a forced MCP `tools/list` refresh before a '
        'later controller request is admitted'
    ),
    FeatureDescriptor.RESUME_ATTACH: (
        '`resume` of the active session during a busy turn attaches without a swap: it keeps the turn, '
        'approvals, and children, re-supplies `mcp_bindings` and `host_commands`, and returns `attached: '
        '"live_turn"`'
    ),
    FeatureDescriptor.TURN_RECONNECT: (
        'a controller disconnect keeps a running turn for the reconnect grace '
        "instead of cancelling it, a reclaiming controller's `hello` takes it over, and expiry cancels it "
        'with reason `disconnect` (see "reconnecting sessions and background completions")'
    ),
    FeatureDescriptor.IN_FLIGHT_REPLAY: (
        'a `session_history_and_subscribe` join during a reply starts its '
        'stream with the reply text, thinking, and running-tool output streamed so far, as ordinary '
        '`assistant_delta` and `tool_output` events (see "joining during a reply")'
    ),
    FeatureDescriptor.SESSION_PARK: (
        '`new_session` and `resume` of another session park a busy attached session '
        'instead of returning `-32004`, `resume` attaches a parked session again, a parked session closes '
        'once idle, at most 3 per connection are parked or closing (auto-closing the least recently used '
        'idle parked session before refusing with `-32004` `data.reason: "parked_limit"`), `status` adds '
        '`parked_sessions`, and the controller gets `parked_session_changed` events (see "parking a busy session")'
    ),
    FeatureDescriptor.TOOL_APPROVAL_ORIGIN: (
        'adds `approval_origin: "automatic" | "user"` to live `tool_start` calls and replayed history '
        '`tool_use` calls'
    ),
    FeatureDescriptor.TOOL_TIMING_V1: (
        'adds `started_at` to live `tool_start` and `started_at`/`ended_at` to `tool_result` on live '
        '`tool_end` and history rows (needs an advanced storage epoch)'
    ),
    FeatureDescriptor.TELEMETRY_READ_V1: (
        'enables the read-only `telemetry_status`, `telemetry_sessions`, `telemetry_trace`, '
        '`telemetry_overview`, `telemetry_models`, `telemetry_tools`, `telemetry_errors`, `telemetry_series`, '
        '`telemetry_agent_tree`, and `telemetry_session_detail` methods'
    ),
    FeatureDescriptor.TELEMETRY_CONTENT_V1: (
        'enables the read-only `telemetry_operation_evidence` method (the stored request, output, native '
        'activity, effect, and ACP child series of one operation, with capture state and loss) and the '
        '`telemetry_content` method (bounded, verified slices of their redacted canonical content)'
    ),
    FeatureDescriptor.USAGE_READ_V1: (
        'enables the controller-only `usage_query` method and serve `/usage`: retained token usage for one '
        'visible session or for the stored roots in the connection\'s read scope (never the whole home); '
        'no account attribution'
    ),
    FeatureDescriptor.WEB_DEVICES_V2: (
        'enables [web devices](#web-devices-web_devices_v2-feature): the `device_list`, `device_revoke`, '
        'and `device_allow` methods over the tailnet devices that opened the hosted web app'
    ),
    FeatureDescriptor.WEB_IDENTITY_V1: (
        'adds `web_identity` `{kind, login?}` (kind `tailnet` or `local`) to the `hello` result of a '
        'hosted web app socket (see [Packaged web client](#packaged-web-client))'
    ),
    FeatureDescriptor.STATE_READ_V1: (
        'enables `state_catalog`, `state_projects`, `state_memory`, `state_memory_detail`, `state_inbox`, '
        '`state_inbox_detail`, `state_attention`, `state_sessions`, `state_session`, `state_agents`, '
        '`state_background_tasks`, `state_settings`, `state_accounts`, `state_storage`, and `state_retention`'
    ),
    FeatureDescriptor.MEMORY_PROFILE_KINDS: (
        '`state_memory` and `state_memory_detail` report the real kind of entries in projects with a '
        'non-default memory profile instead of `legacy`, and the `kind` filter accepts those kinds'
    ),
    FeatureDescriptor.INBOX_REPLY_CAUSE_V1: (
        '`state_inbox` and `state_inbox_detail` relay rows add `reply_cause` `{code, resets_at?}` when the '
        "sending machine reported one: zeta resident nodes set it from typed failure data; information, "
        "not authority"
    ),
    FeatureDescriptor.PROJECT_MEMORY_ENTRY_OPS_V1: (
        '`project_memory_update` format 2 accepts `add` and `update`; without it they return `-32602`'
    ),
    FeatureDescriptor.INBOX_REPLY_TO_V1: (
        '`project_inbox_send` accepts `mutation.in_reply_to`, the id of the attention item or inbox '
        'message the reply answers; without it the field returns `-32602`'
    ),
    FeatureDescriptor.HOME_SETTINGS_V1: 'enables the [home settings](#home-settings-home_settings_v1-feature) resource family',
    FeatureDescriptor.AGENT_RUN_CATALOG_V1: 'enables the [agent run catalog](#agent-run-catalog-agent_run_catalog_v1-feature) resource family',
    FeatureDescriptor.CHILD_RUN_CONTROL_V1: 'enables the [child run control](#child-run-control-child_run_control_v1-feature) resource family',
    FeatureDescriptor.IDEMPOTENT_CHILD_RUN_SPAWN_V1: (
        '`child_run_spawn` accepts optional `worktree {name, base, branch?}` (mutually exclusive with `cwd`) '
        'and optional `operation_id` (1-128 UTF-8 bytes) for durable idempotent spawn and worktree recovery; '
        'returns `duplicate` and `worktree {path, branch, base, base_sha}` (needs storage epoch 21)'
    ),
    FeatureDescriptor.CHILD_RUN_SPAWN_WORKTREE_REPOSITORY_V1: (
        '`child_run_spawn` accepts optional `worktree.repository`, the absolute real path (no symbolic link, '
        'at most 4096 UTF-8 bytes) of a main checkout root; the worktree is created in that repository instead '
        'of the repository of the session\'s shell directory. Any other path returns `-32602` and creates '
        'nothing; when present the field is part of the `operation_id` request identity'
    ),
    FeatureDescriptor.MCP_MANAGEMENT_V1: 'enables the [MCP management](#mcp-management-mcp_management_v1-feature) resource family',
    FeatureDescriptor.ATTENTION_FORM_V1: "enables live MCP server forms in `attention_form` and `attention_forms_changed`",
    FeatureDescriptor.MCP_AUTH_COMPLETE_V1: (
        'enables `mcp_auth_complete` and `mcp_auth_start` `remote:true`, which returns the provider URL in the start '
        'reply; see [remote MCP authorization](#remote-mcp-authorization-mcp_auth_complete_v1-feature)'
    ),
    FeatureDescriptor.ACCOUNT_LIST_IDLE_V1: (
        'enables controller-only idle `account_list` and named `login_start`, including OpenRouter OAuth; '
        'adds public failed-account identity to live auth errors for controllers and observers'
    ),
    FeatureDescriptor.OPENAI_ACCOUNT_IMPORT_V1: (
        'enables the [OpenAI key import](#openai-key-import-openai_account_import_v1-feature) resource family'
    ),
    FeatureDescriptor.LIBRARY_READ_V1: 'enables the [skills and agent profiles](#skills-and-agent-profiles-library_read_v1-feature) resource family',
    FeatureDescriptor.LIBRARY_WRITE_V1: 'enables the [skill and agent profile writes](#skill-and-agent-profile-writes-library_write_v1-feature) resource family',
    FeatureDescriptor.HOME_INSTRUCTION_V1: 'enables the [home instructions](#home-instructions-home_instruction_v1-feature) resource family and `config_changed` `changes.home_instruction`',
    FeatureDescriptor.SESSION_HISTORY_READ_V1: 'enables the [session history read](#session-history-read-session_history_read_v1-feature) resource family',
    FeatureDescriptor.PROJECT_WRITES_V1: 'enables the [project writes](#project-writes-project_writes_v1-feature) resource family',
    FeatureDescriptor.PROJECT_INIT_V1: 'enables the [project init](#project-init-project_init_v1-feature) resource family',
    FeatureDescriptor.SHARED_SESSION_INTERACTION: (
        'enables exact-id [shared session interaction](#shared_session_interaction) through '
        '`session_interaction_join`'
    ),
    FeatureDescriptor.PROCESS_STATUS_V1: 'enables the independent live `process_status` snapshot',
    FeatureDescriptor.DURABLE_ROLES_V1: (
        'protocol 1.2: enables [durable roles](#durable-roles-durable_roles_v1-feature): `role_open`, '
        '`state_roles`, the Unix-only `role_release` takeover, and managed lanes: `state_lanes` and '
        '`lane_mutate`'
    ),
    FeatureDescriptor.RESUME_CANDIDATES_V1: (
        'enables [`resume_candidates`](#resume-candidates-resume_candidates_v1-feature): the sessions '
        'the TUI first screen offers to resume'
    ),
    FeatureDescriptor.LOGIN_CALLBACK_SUBMIT_V1: (
        'enables the [login callback submission](#login-callback-submission-login_callback_submit_v1-feature) '
        'resource family'
    ),
    FeatureDescriptor.MULTI_CONTROLLER: (
        'enables up to sixteen controllers, sessionless ones included, with exclusive ownership of attached and '
        'parked sessions, connection-local parking, and '
        'exact-id reclaim of independent per-session reconnect grace; see '
        '[`multi_controller`](#multi_controller) for limits and refusals'
    ),
    FeatureDescriptor.SESSION_IN_SCOPE: (
        '`list_sessions` rows and `state_sessions` items add `in_scope` (`true`, `false`, or `null` when '
        'unknown): whether the [session visibility](#session-visibility) rule lets this connection read the '
        'session; rows are never hidden'
    ),
    FeatureDescriptor.RELAY_ASSIGNMENT_SENDERS_V1: (
        '`session_settings` and `session_settings_changed` add `relay_assignment_senders` and `set_settings` '
        'accepts standalone `relay_assignment_senders` full replacement (needs an advanced storage epoch)'
    ),
    FeatureDescriptor.RESIDENT_HEALTH_V1: (
        'protocol 1.2 (needs an advanced storage epoch): adds controller-only `resident_health` '
        '(`zeta.resident_health_v1`) and `/resident-health <full-session-id>`; with '
        '`session_tree_budget_windows_v1`, accepts `assignment_limit: 200` on idle-root '
        '`new_session`/`resume`, enables `/resident-budget [enable [no-...]]`, and projects '
        '`session_tree_budget_window.assignments`'
    ),
    FeatureDescriptor.RESIDENT_BUDGET_CEILING_V1: (
        'protocol 1.2 (needs an advanced storage epoch): a resident root may choose no assignment and/or no '
        'token ceiling; `null` means no ceiling in resident create bodies, `session_tree_budget_set` resident '
        'bodies (`window.assignment_limit`), `assignments`, `resident_health`, and config-changed events, and '
        '`resident_health` adds `deferred_assignments`'
    ),
    FeatureDescriptor.REFUSE_SECRETS_V1: (
        '`skill_write`, `agent_profile_write`, and `home_instruction_write` accept optional '
        '`refuse_secrets: true` to refuse secret-looking documents with `-32602` `secret_detected` '
        'before any file mutation'
    ),
    FeatureDescriptor.SESSION_COMPACT_V1: (
        'protocol 1.2: adds `session_compact` (one owner-requested deterministic compaction of the attached root) '
        'and `cause`/`outcome` on `compaction_start`/`compaction_end`; see '
        '[idle-time compaction](#idle-time-compaction-session_compact_v1-feature)'
    ),
    FeatureDescriptor.FLEET_READ_V1: (
        'enables read-only `fleet.list`, `fleet.brief`, `/fleet [list [cursor]]`, and sessionless `role: "fleet_controller"` hello '
        'over controller-privileged local transports; see [fleet presence](#fleet-presence-fleet_read_v1-feature)'
    ),
    FeatureDescriptor.FLEET_SEND_V1: (
        'protocol 1.1+ (needs an advanced storage epoch): enables exact-root `fleet.send` on sessionless '
        '`role: "fleet_controller"` connections; see [fleet send](#fleet-send-fleet_send_v1-feature)'
    ),
    FeatureDescriptor.MODEL_AVAILABILITY_V1: (
        '`set_settings`, `new_session`, `child_run_spawn`, `send`, `send_images`, and `steer` refuse a model '
        'the serving account cannot use '
        'with `-32005` `model_unavailable` and bounded typed data; see '
        '[model availability](#model-availability-model_availability_v1-feature)'
    ),
    FeatureDescriptor.MODEL_SUCCESSOR_V1: (
        'adds the `model_successor` event: a configured default model no account can serve runs on its '
        'successor; see [model successor](#model-successor-model_successor_v1-feature)'
    ),
    FeatureDescriptor.OPERATOR_NOTIFICATION_V1: (
        'adds the live-only, unsequenced `operator_notification` sideband event: a root turn finished or failed, or an approval '
        'waits; see [operator notifications](#operator-notifications-operator_notification_v1-feature)'
    ),
    FeatureDescriptor.ATTENTION_CARD_V1: (
        '`state_attention` and `state_session` `collection: "attention"` rows read by a controller add '
        '`options`, `default` (option index or `null`), `recommendation` (advice or `null`), and `why`, so a '
        'client can show a decision card: the one-line `title` ask, options, and default before the context'
    ),
    FeatureDescriptor.ATTENTION_FYI_NOTED_V1: (
        '`state_attention` `list: "fyi"` also lists auto-acknowledged answer and decided notes (`status: "done"`), '
        'the same notes the TUI FYI panel and `/decisions fyi` list'
    ),
    FeatureDescriptor.ACCOUNT_POOL_V1: (
        'enables [`account_pool_status`](#account-pool-account_pool_v1-feature): the machine-wide account '
        'pool, its live picks, marks, and alert'
    ),
    FeatureDescriptor.ACCOUNT_FAILOVER_V1: (
        'adds the live `account_failover` event: a child continued on another account or model of its '
        'class; see [account failover](#account-failover-account_failover_v1-feature)'
    ),
    FeatureDescriptor.ACCOUNT_LOGIN_REMOTE_V1: (
        'enables [host-owned remote login](#remote-login-account_login_remote_v1-feature): '
        '`login_start {account, remote: true}` and `login_complete` by `login_id`'
    ),
    FeatureDescriptor.UPGRADE_V1: (
        'protocol 1.2: adds `upgrade_plan`, `upgrade_status`, and `upgrade_apply` for this home; see '
        '[local upgrade](#local-upgrade-upgrade_v1-feature)'
    ),
    FeatureDescriptor.HOME_READ_SCOPE_V1: (
        'hello adds `capabilities.read_scope` (`"home"` or `"launch"`), reporting whether serve was started '
        'with `--read-scope home` or the default launch scope; see [session visibility](#session-visibility)'
    ),
    FeatureDescriptor.STATE_SESSIONS_QUERY_V1: (
        '`state_sessions` accepts optional `query` (1-200 characters, bound to the cursor) for '
        'case-insensitive substring matching on `title`, `preview`, `cwd`, or a `session_id` prefix, and '
        'session rows add `preview` (at most 160 code points) and `cwd`'
    ),
    FeatureDescriptor.STATE_SESSION_GROUPS_V1: (
        'adds read-only `state_session_groups {rows?, limit?, cursor?}`: readable sessions grouped by project, '
        'newest group first, each with `session_count`, `latest_ns`, and its newest `rows` sessions; '
        '`state_sessions` accepts `no_project: true`; see [session state](#session-state-state_read_v1-feature)'
    ),
    FeatureDescriptor.SESSION_CLOSE_V1: (
        'protocol 1.2: adds controller-only `session_close {session_id, stop_work?}` to close an attached or parked '
        'session immediately with no grace; see [closing a session](#closing-a-session-session_close_v1-feature)'
    ),
    FeatureDescriptor.ACCOUNT_ADD_V1: (
        '`login_start` accepts `{provider, account, new: true}` (and with `remote: true` when '
        '`account_login_remote_v1` is negotiated) to register a new named account label (`[a-z0-9_-]{1,32}`); '
        'an existing label returns `-32602` with `data.reason: "account_exists"`'
    ),
    FeatureDescriptor.ACCOUNT_DEFAULT_V1: (
        'enables controller-only `account_set_default {account}` to set the provider default account '
        'and return `{account, revision}`'
    ),
    FeatureDescriptor.FOLDER_COMPLETE_V1: (
        'adds sessionless controller-only `folder_complete {text}` to complete directories under the '
        "serve user's home directory; see [home folder completion](#home-folder-completion-folder_complete_v1-feature)"
    ),
    FeatureDescriptor.HOME_SETTINGS_MODEL_V1: (
        '`home_settings_get` and `home_settings_update` project `settings.model {default, class, classes}`, '
        'and `home_settings_update` accepts `model.default` and `model.class` (new sessions only)'
    ),
    FeatureDescriptor.HOME_SETTINGS_RULES_V1: (
        '`home_settings_get` and `home_settings_update` project `settings.approval.rules {allow, ask, deny}`, '
        'and `home_settings_update` accepts `approval.rules.allow`, `approval.rules.ask`, and '
        '`approval.rules.deny` (whole list, up to 200 rules of up to 512 chars; bad rules return '
        '`-32602` with `data.reason: "invalid_rule"` and `data.index`)'
    ),
    FeatureDescriptor.SESSION_TAKEOVER_V1: (
        'protocol 1.2: adds controller-only `session_takeover {session_id, when}` to ask the TUI or serve that '
        'holds a session to release it; see [taking over a session](#taking-over-a-session-session_takeover_v1-feature)'
    ),
}


def _code(value: object) -> str:
    return f"`{value}`"


def _names(values: frozenset[str]) -> str:
    return ", ".join(_code(value) for value in sorted(values)) or "none"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]], align: tuple[str, ...] = ()) -> str:
    rule = align or tuple("---" for _ in header)
    return "\n".join("| " + " | ".join(row) + " |" for row in (header, rule, *rows))


def methods_table() -> str:
    return _table(("method", "since", "feature", "access", "control lane"), [
        (_code(item.wire), _code(item.since or "1.0"), _code(item.feature or "none"), _code(item.access.value),
         "yes" if item.control_lane else "no")
        for item in served_methods()
    ])


def errors_table() -> str:
    return _table(("name", "code", "data.code", "meaning"), [
        (_code(item.name.lower()), _code(item.code), _code(item.data_code) if item.data_code else "none", item.meaning)
        for item in ErrorDescriptor
    ], ("---", "---:", "---", "---"))


def events_table() -> str:
    return _table(("event", "features", "access", "destination", "legacy observers", "gated fields", "excluded features"), [
        (_code(item.value), _names(item.features), _code(item.access.value), item.destination,
         "yes" if item.legacy_observers else "no",
         "; ".join(f"{_code(name)} needs {_names(needs)}" for name, needs in item.field_features.items()) or "none",
         _names(item.excluded_features))
        for item in EventDescriptor
    ])


def features_table() -> str:
    missing = set(FeatureDescriptor) ^ FEATURE_EFFECTS.keys()
    if missing:
        raise RuntimeError(f"every feature needs exactly one FEATURE_EFFECTS line: {sorted(missing)}")
    return _table(("feature", "requires", "implies", "effect"), [
        (_code(item.value), _names(item.requires), _names(item.implies), FEATURE_EFFECTS[item])
        for item in FeatureDescriptor
    ])


TABLES: dict[str, Callable[[], str]] = {
    "methods": methods_table,
    "errors": errors_table,
    "events": events_table,
    "features": features_table,
}


def render(document: str) -> str:
    """Replace each generated block in ``document`` with the registry's table."""
    for name, table in TABLES.items():
        pattern = re.compile(rf"(<!-- generated:{name} -->\n).*?(\n<!-- /generated:{name} -->)", re.DOTALL)
        document, count = pattern.subn(lambda match, table=table: match[1] + table() + match[2], document)
        if count != 1:
            raise RuntimeError(f"docs/serve-protocol.md needs exactly one generated:{name} block, found {count}")
    return document


def _error_data(item: ErrorDescriptor) -> dict[str, object]:
    """JSON Schema of ``error.data``; a declared data code is always ``data.code``."""
    schema: dict[str, object] = {"type": "object"}
    if (
        item.name.startswith("NEW_SESSION_OPERATION_")
        or item is ErrorDescriptor.SESSION_TREE_BUDGET_WINDOW_CONFLICT
        or item in {
            ErrorDescriptor.SESSION_TREE_BUDGET_NOT_CONFIGURED,
            ErrorDescriptor.SESSION_TREE_BUDGET_SET_OPERATION_CONFLICT,
            ErrorDescriptor.SESSION_TREE_BUDGET_SET_OPERATION_LIMIT,
            ErrorDescriptor.SESSION_TREE_BUDGET_STORAGE_ERROR,
            ErrorDescriptor.FLEET_TARGET_OFFLINE,
            ErrorDescriptor.FLEET_OPERATION_CONFLICT,
            ErrorDescriptor.FLEET_SPOOL_FULL,
        }
        or item in {ErrorDescriptor.SECRET_DETECTED, ErrorDescriptor.MODEL_UNAVAILABLE}
    ):
        schema["additionalProperties"] = False
    fields = ERROR_DATA_FIELDS.get(item.name, ({}, {}))
    required = {**fields[0], **({"code": {"const": item.data_code}} if item.data_code else {})}
    if required:
        schema["required"] = sorted(required)
    if required or fields[1]:
        schema["properties"] = {**required, **fields[1]}
    return schema


def bundle() -> str:
    """The registry as one draft 2020-12 document; ``$ref`` targets are ``#/$defs/<name>``."""
    if EVENT_PARAMS.keys() != set(EventDescriptor):
        raise RuntimeError("every event needs exactly one params schema")
    if not ERROR_DATA_FIELDS.keys() <= ErrorDescriptor.__members__.keys():
        raise RuntimeError("error data fields must name declared errors")
    served = {item.wire: item for item in served_methods()}
    if methods.METHODS.keys() != served.keys():
        raise RuntimeError("every served method needs params and result schemas")
    value = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "zeta serve protocol",
        "protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
        "hello": {"params": HELLO_PARAMS, "result": HELLO_RESULT},
        "methods": {
            item.wire: {
                "since": item.since or "1.0", "feature": item.feature, "access": item.access.value,
                "control_lane": item.control_lane, **methods.METHODS[item.wire],
            }
            for item in served.values()
        },
        "events": {
            item.value: {
                "features": sorted(item.features), "access": item.access.value, "destination": item.destination,
                "legacy_observers": item.legacy_observers,
                **({"excluded_features": sorted(item.excluded_features)} if item.excluded_features else {}),
                "field_features": {name: sorted(needs) for name, needs in item.field_features.items()},
                "params": EVENT_PARAMS[item.value],
            }
            for item in EventDescriptor
        },
        "errors": {
            item.name.lower(): {
                "code": item.code, "data_code": item.data_code, "meaning": item.meaning, "data": _error_data(item),
            }
            for item in ErrorDescriptor
        },
        "features": {
            item.value: {"requires": sorted(item.requires), "implies": sorted(item.implies)}
            for item in FeatureDescriptor
        },
        "$defs": {**DEFS, **methods.DEFS},
    }
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    outputs = ((DOC, render(DOC.read_text(encoding="utf-8"))), (BUNDLE, bundle()))
    stale = [path for path, text in outputs if not path.is_file() or path.read_text(encoding="utf-8") != text]
    if not stale:
        return 0
    if "--write" in argv:
        for path, text in outputs:
            path.write_text(text, encoding="utf-8")
        return 0
    print(f"{', '.join(map(str, stale))} stale; run `{WRITE_COMMAND}`", file=sys.stderr)
    return 1
