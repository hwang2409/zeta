"""Home-wide stored-format gate and lossless JSON publication."""

from __future__ import annotations

import asyncio
import atexit
import copy
import fcntl
import hashlib
import json
import os
import stat
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Self

from ._unix_permissions import Absent, private_dir
from .locking import format_lock, open_created, shape_lock
from .mesh_status.bootstrap import _initialize_fresh_mesh_status, _publish_format_file
from .mesh_status.formats import MESH_KEY_SETS
from .session_incarnation import migrate_incarnations

WRITER_EPOCH: Final = 35
STATUS_FACTS_EPOCH: Final = 28
RELAY_EFFECT_EPOCH: Final = 27
P06_FEATURE_EPOCH: Final = 6
CHILD_QUESTION_STATES: Final = frozenset({"pending", "answered", "withdrawn"})


class StorageFeature(StrEnum):
    SESSION_INCARNATION = "session_incarnation"
    HISTORY_FIDELITY = "history_fidelity"
    TRANSCRIPT_REPAIR = "transcript_repair"
    PROJECT_WRITES = "project_writes"
    ATTENTION_KINDS = "attention_kinds"
    INBOX_DELEGATION = "inbox_delegation"
    PROJECT_LOCKS = "project_locks"
    APPROVAL_RESTART_REASON = "approval_restart_reason"
    SESSION_RETENTION = "session_retention"
    SESSION_RETENTION_ACTIVATION = "session_retention_activation"
    INBOX_DURABLE_INTENT = "inbox_durable_intent"
    TRANSCRIPT_TAIL_EVIDENCE = "transcript_tail_evidence"
    EXTERNAL_CHILD_PROCESS = "external_child_process"
    CHILD_RECOVERY = "child_recovery"
    PROVIDER_RECOVERY = "provider_recovery"
    CHILD_QUESTION_HOLD = "child_question_hold"
    SESSION_TREE_BUDGET = "session_tree_budget"
    DELIVERY_TOOL_POLICY = "delivery_tool_policy"
    DELIVERY_TOOL_POLICY_DEFERRED = "delivery_tool_policy_deferred"
    DELIVERY_TOOL_POLICY_CHILD = "delivery_tool_policy_child"
    DELIVERY_TOOL_POLICY_ACCEPTANCE = "delivery_tool_policy_acceptance"
    STAGED_NOTIFICATION_CONTEXT = "staged_notification_context"
    NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION = "notification_context_terminal_association"
    NOTIFICATION_CONTEXT = "notification_context"
    IDEMPOTENT_NEW_SESSION = "idempotent_new_session"
    SESSION_TREE_BUDGET_WINDOWS = "session_tree_budget_windows"
    TOOL_TIMING = "tool_timing"
    ATTENTION_MESSAGE_REPLY = "attention_message_reply"
    RELAY_ASSIGNMENT_SENDERS = "relay_assignment_senders"
    MCP_MEMORY_EXCLUSION = "mcp_memory_exclusion"
    IDEMPOTENT_CHILD_RUN_SPAWN = "idempotent_child_run_spawn"
    SESSION_TREE_BUDGET_MUTATION = "session_tree_budget_mutation"
    MESH_AUTHORITY = "mesh_authority"
    ROOT_AUTHORIZATION = "root_authorization"
    RELAY_INBOX_EFFECT = "relay_inbox_effect"
    MESH_STATUS = "mesh_status"
    MESH_STATUS_RECEIVERS = "mesh_status_receivers"
    VERIFIED_ATTENTION_REPLY = "verified_attention_reply"
    SESSION_TREE_BUDGET_RESIDENT_V1 = "session_tree_budget_resident_v1"
    MESH_CONTROL_DISPATCH = "mesh_control_dispatch"
    ORCHESTRATOR_LAUNCHER = "orchestrator_launcher"
    MESH_DEVICE_ISSUER = "mesh_device_issuer"
    MESH_DEVICE_CONFIG = "mesh_device_config"
    GOOGLE_ACCOUNT = "google_account"  # stored google entries stay readable; no writer


FEATURE_EPOCHS: Final[dict[StorageFeature, int]] = {
    StorageFeature.SESSION_INCARNATION: 19,
    StorageFeature.HISTORY_FIDELITY: 2,
    StorageFeature.TRANSCRIPT_REPAIR: 4,
    StorageFeature.PROJECT_WRITES: 4,
    StorageFeature.ATTENTION_KINDS: 5,
    StorageFeature.PROJECT_LOCKS: 6,
    StorageFeature.INBOX_DELEGATION: 7,
    StorageFeature.SESSION_RETENTION: 8,
    StorageFeature.SESSION_RETENTION_ACTIVATION: 11,
    StorageFeature.TRANSCRIPT_TAIL_EVIDENCE: 12,
    StorageFeature.CHILD_RECOVERY: 13,
    StorageFeature.GOOGLE_ACCOUNT: 14,
    StorageFeature.EXTERNAL_CHILD_PROCESS: 15,
    StorageFeature.SESSION_TREE_BUDGET: 16,
    StorageFeature.DELIVERY_TOOL_POLICY: 16,  # reserved root/revision format
    StorageFeature.DELIVERY_TOOL_POLICY_ACCEPTANCE: 16,  # live delivery rows
    StorageFeature.DELIVERY_TOOL_POLICY_DEFERRED: 16,
    StorageFeature.NOTIFICATION_CONTEXT: 16,
    StorageFeature.STAGED_NOTIFICATION_CONTEXT: 16,
    StorageFeature.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION: 17,
    StorageFeature.IDEMPOTENT_NEW_SESSION: 17,
    StorageFeature.SESSION_TREE_BUDGET_WINDOWS: 17,
    StorageFeature.TOOL_TIMING: 18,
    StorageFeature.ATTENTION_MESSAGE_REPLY: 20,
    StorageFeature.RELAY_ASSIGNMENT_SENDERS: 21,
    StorageFeature.MCP_MEMORY_EXCLUSION: 21,
    StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN: 21,
    StorageFeature.SESSION_TREE_BUDGET_MUTATION: 23,
    StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1: 22,
    StorageFeature.MESH_AUTHORITY: 24,
    StorageFeature.ROOT_AUTHORIZATION: 30,
    StorageFeature.RELAY_INBOX_EFFECT: 27,
    StorageFeature.MESH_STATUS: 29,
    StorageFeature.MESH_STATUS_RECEIVERS: 29,
    StorageFeature.VERIFIED_ATTENTION_REPLY: 25,
    StorageFeature.MESH_CONTROL_DISPATCH: 32,
    StorageFeature.ORCHESTRATOR_LAUNCHER: 32,
    StorageFeature.MESH_DEVICE_ISSUER: 34,  # mesh/issuer.json cache and device certificate issuance
    StorageFeature.MESH_DEVICE_CONFIG: 35,  # mesh/device.json device identity and signer config
    StorageFeature.DELIVERY_TOOL_POLICY_CHILD: 16,  # child resume lower bound and non-replayable approvals
    StorageFeature.CHILD_QUESTION_HOLD: 13,
    StorageFeature.PROVIDER_RECOVERY: 13,
    # APPROVAL_RESTART_REASON and INBOX_DURABLE_INTENT must be fixed int literals
    # (test_storage_feature_epochs forbids referencing WRITER_EPOCH here).
    # Recheck main+1 at the final merge.
    StorageFeature.APPROVAL_RESTART_REASON: 9,
    StorageFeature.INBOX_DURABLE_INTENT: 10,
}


ROOT_AUTHORIZATION_EPOCH: Final = FEATURE_EPOCHS[StorageFeature.ROOT_AUTHORIZATION]


def feature_enabled(home_epoch: int, feature: StorageFeature) -> bool:
    """Return whether a home can use the feature's stored shapes."""
    return home_epoch >= FEATURE_EPOCHS[feature]


@dataclass(frozen=True)
class StorageUpgrade:
    """A home below this writer's epoch, the stored features it keeps off, and the advance command."""

    home_epoch: int
    target_epoch: int
    features: tuple[StorageFeature, ...]

    @property
    def command(self) -> str:
        return (
            f"zeta storage-format advance --expected-epoch {self.home_epoch} "
            f"--target-epoch {self.target_epoch}"
        )

    def notice(self) -> str:
        names = ", ".join(self.features)
        return (
            f"this zeta home is at storage epoch {self.home_epoch}; {names} stay off until "
            f"it is advanced to epoch {self.target_epoch}. stop every zeta process that uses "
            f"this home, then run: {self.command}"
        )


def storage_upgrade(home_epoch: int) -> StorageUpgrade | None:
    """The one owner of "home below this writer's epoch, these features off, this command"."""
    if home_epoch >= WRITER_EPOCH:
        return None
    # GOOGLE_ACCOUNT has no writer, so an older home loses nothing by not having it.
    off = tuple(
        feature for feature in StorageFeature
        if feature is not StorageFeature.GOOGLE_ACCOUNT
        and FEATURE_EPOCHS[feature] <= WRITER_EPOCH
        and not feature_enabled(home_epoch, feature)
    )
    return StorageUpgrade(home_epoch, WRITER_EPOCH, off) if off else None


# Abort reasons a stored approval resolution may carry. `grace_expired` is
# reserved for the approval reconnect grace (not emitted yet). `server_restarted`
# is written by restart recovery at or above APPROVAL_RESTART_REASON's epoch.
# This is the one owner; _incremental_validation and the registry import it.
APPROVAL_RESOLUTION_REASONS: Final[frozenset[str]] = frozenset(
    {"controller_disconnected", "turn_canceled", "child_cleanup", "grace_expired", "server_restarted"}
)


def restart_abort_reason(home_epoch: int) -> str | None:
    """Pick the restart-recovery abort reason for a home at ``home_epoch``.

    One selector for every store in a recovered tree. All stores share the root
    writer lease, so they share this one observed home epoch.
    """
    return (
        "server_restarted"
        if feature_enabled(home_epoch, StorageFeature.APPROVAL_RESTART_REASON)
        else None
    )


def writer_epoch() -> int:
    """The epoch this writer publishes. Use this for writer-capability needs.

    Feature gates must compare against FEATURE_EPOCHS / feature_enabled() instead,
    so a new writer release does not silently change a home's feature set.
    """
    return WRITER_EPOCH

# These are the authoritative stored roots. An empty sessions/ directory is safe:
# startup can create it before a session exists. The lock, logs, caches, and other
# derived or ephemeral output are intentionally not gated.
GATED_HOME_PATHS: Final[tuple[tuple[str, str], ...]] = (
    ("mesh/*", "zeta.authority"),
    ("sessions/*", "zeta.core.store and zeta.session_retention"),
    (
        "projects",
        "zeta.project_registry projects and legacy lanes, zeta.memory, and zeta.project_inbox",
    ),
    ("accounts.json", "zeta.accounts.store"),
    ("accounts", "zeta.accounts.store OAuth credentials"),
    ("anthropic-oauth.json", "zeta.accounts.store legacy OAuth credentials"),
    ("codex-oauth.json", "zeta.accounts.store legacy OAuth credentials"),
    ("mcp-tokens", "zeta.mcp.oauth_store"),
)

# Persisted mappings that reject unknown keys.  Names are wire-shape names, not
# Python type names, so a conditional variant can be compared independently.
ACCEPTED_KEY_SETS: Final[dict[str, frozenset[str]]] = {
    **MESH_KEY_SETS,
    "wake_retry_message_metadata": frozenset({"zeta.step_delivery"}),
    "acp_config": frozenset({"agents"}),
    "acp_agent_config": frozenset({"command", "args", "enabled"}),
    # Retired: stored google entries stay readable; no writer.
    "oauth.google": frozenset({
        "version", "access_mode", "project_id", "paid_tier_id", "region",
        "api_endpoint", "account_binding",
    }),
    "child_question_state": frozenset({
        "question_id", "state", "question", "options", "held_at_turn_limit",
        "ancestor_target_ids", "settlement_turn",
    }),
    "child_suspended_notification": frozenset({
        "kind", "origin", "logical_id", "child_instance_id", "child_session_path", "description", "episode", "text", "display_only", "harness", "code", "next_retry_at",
    }),
    "child_recovered_notification": frozenset({
        "kind", "origin", "logical_id", "child_instance_id", "child_session_path", "description", "episode", "text", "display_only", "harness",
    }),
    "child_resume": frozenset({
        "preset", "requested_model", "model", "provider", "requested_max_turns",
        "effective_max_turns", "depth", "cwd", "description", "background",
        "follow_up", "explicit_finish", "account_pins", "selected_accounts",
    }),
    "external_child_resume": frozenset({
        "harness", "process", "depth", "cwd", "description", "session_id", "prompt_seq", "prompt_state",
        "effective_max_turns",
    }),
    "child_resume_policy_binding": frozenset({"delivery_tool_policy", "delivery_policy_bounds"}),
    "child_resume_preset": frozenset({
        "name", "source", "tool_names", "preamble", "prompt_suffix", "allow_delegation",
        "accepts_follow_ups", "explicit_finish", "max_child_depth", "max_turns",
    }),
    "hook_config": frozenset({"hook"}),
    "hook_record": frozenset({"event", "command", "timeout_seconds", "tools", "on_error"}),
    "notification_context_registered": frozenset({
        "version", "work", "correlation_key", "context", "ttl_seconds", "registered_at", "expires_at", "terminal_source",
    }),
    "zeta.session_tree_budget_v3": frozenset({
        "version", "root_session_id", "config", "total", "current_window_id", "windows",
        "in_flight_attempts", "outbox", "resident_reconciliation", "last_token_settlement",
    }),
    "zeta.session_tree_budget_windows_v1": frozenset({
        "version", "root_session_id", "config", "current_window_id", "windows",
        "in_flight_attempts", "outbox", "resident_reconciliation",
    }),
    "zeta.session_tree_budget_v4": frozenset({
        "version", "root_session_id", "state", "configuration_revision",
        "active_generation_id", "continuation_lineage_id",
        "next_generation_id", "next_lineage_id",
        "lineages", "generations", "last_mutation", "updated_at",
    }),
    "zeta.session_tree_budget_v4.last_mutation": frozenset({
        "operation_digest", "request_identity_digest", "committed",
    }),
    "zeta.session_tree_budget_v4.committed": frozenset({
        "session_id", "duplicate", "change_id", "configuration_revision",
        "prior_state", "state", "generation_id",
        "session_tree_budget", "session_tree_budget_window", "committed_at",
    }),
    "zeta.session_tree_budget_v4.lineage_cumulative": frozenset({
        "id", "mode", "used", "updated_at",
    }),
    "zeta.session_tree_budget_v4.lineage_utc_day": frozenset({
        "id", "mode", "current_window_id", "windows",
    }),
    "zeta.session_tree_budget_v4.generation": frozenset({
        "id", "lineage_id", "status", "limits", "policy",
        "admitted_turns", "in_flight_attempts", "outbox", "created_at",
    }),
    "zeta.session_tree_budget_v4.admitted_turn": frozenset({
        "id", "generation_id", "lineage_id", "owner_incarnation",
        "source_session_id", "source_kind", "created_at",
    }),
    "zeta.session_tree_budget_v4.marker": frozenset({
        "id", "generation_id", "owner_incarnation",
        "source_session_id", "source_kind", "created_at", "window_id",
    }),
    "zeta.session_tree_budget_window_event_v2": frozenset({
        "generation_id", "transition", "event_id", "window_id", "session_tree_budget_window",
        "metric", "threshold_percent", "source_session_id", "source_kind",
        "previous_window_id", "skipped_windows",
    }),
    "zeta.session_tree_budget_set_operation_v1": frozenset({
        "version", "operation_digest", "request_identity_digest", "state", "committed",
    }),
    "zeta.new_session_operation_v1": frozenset({
        "version", "operation_digest", "request_identity_digest", "initial_settings", "initial_settings_state",
    }),
    "zeta.child_run_spawn_operation_v1": frozenset({"version", "records"}),
    "zeta.child_run_spawn_operation_v1.worktree": frozenset({"name", "path", "branch", "base", "base_sha"}),
    "agent_lifecycle.worktree": frozenset({"name", "path", "branch", "base", "base_sha", "state"}),
    "zeta.session_tree_budget_window_event_v1": frozenset({
        "transition", "event_id", "window_id", "session_tree_budget_window", "metric", "threshold_percent",
        "source_session_id", "source_kind", "previous_window_id", "skipped_windows",
    }),
    "zeta.new_session_operation_v2": frozenset({
        "version", "operation_digest", "request_identity_digest", "initial_settings", "initial_settings_state",
    }),
    "zeta.new_session_operation_initial_settings_v2": frozenset({
        "provider", "model", "cwd", "approval_mode", "session_tree_budget", "session_tree_budget_window",
    }),
    "zeta.notification_context_v1": frozenset({"version", "matches"}),
    "notification_context_match": frozenset({"registration_row_id", "work", "correlation_key", "notification_ids"}),
    "notification_context_work": frozenset({"kind", "id"}),
    "notification_context_envelope": frozenset({"data", "label"}),
    "notification_marker": frozenset({"notification_id"}),
    "turn_history": frozenset({"turn_id", "reason"}),
    "prompt_component": frozenset({"offset", "length", "digest"}),
    "approval_fact": frozenset({"action"}),
    "approval_display": frozenset({"effective_cwd", "resolved_path", "utf8_bytes"}),
    "child_run": frozenset({"run_id", "parent_run_id", "name", "task", "started_at"}),
    "pending_queue_closed": frozenset(),
    "client_delivery_accepted_outcome": frozenset({"accepted", "session_id", "delivery_tool_policy"}),
    "client_delivery_steer_accepted_outcome": frozenset({"accepted", "delivery_tool_policy"}),
    "fact_floor_root": frozenset({"version", "oldest", "newest"}),
    "fact_floor_aggregate": frozenset({"fact", "first_seq", "last_seq", "value_rank"}),
    "fact_pr": frozenset({"type", "pr"}),
    "fact_pr_verdict": frozenset({"type", "pr", "verdict"}),
    "fact_pr_head": frozenset({"type", "pr", "sha"}),
    "fact_child_status": frozenset({"type", "handle", "status"}),
    "fact_child_head": frozenset({"type", "handle", "sha"}),
    "storage_manifest": frozenset({"writer_epoch"}),
    "project_session_reference": frozenset({"session_id", "transcript_path", "role", "parent_session_id", "recorded_at"}),
    "remote_memory_sync_state": frozenset({"schema", "project_id", "files", "conflicts"}),
    "remote_memory_sync_conflict": frozenset({"digests"}),
    "entry_sync_state": frozenset({"schema", "project_id", "format", "entries", "schema_digest", "conflicts", "transition"}),
    "entry_sync_schema_conflict": frozenset({"kind", "digests"}),
    "entry_sync_entry_conflict": frozenset({"kind", "entry_ids", "digests"}),
    "entry_sync_transition": frozenset({"id", "previous_state", "resolutions", "candidates"}),
    "entry_sync_schema_resolution_candidate": frozenset({"kind", "local", "remote", "prepared"}),
    "entry_sync_entry_resolution_candidate": frozenset({"kind", "entry_ids", "local", "remote", "prepared"}),
    "account_publication_marker": frozenset({"provider", "name", "sha256"}),
    "memory_history_provenance": frozenset({"session_id", "seq_start", "seq_end", "fragment_start", "fragment_end", "model", "usage"}),
    "entry_memory_snapshot_reference": frozenset({"state"}),
    "legacy_memory_snapshot": frozenset(
        {"brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md"}
    ),
    "eviction_reasoning_receipt_metadata": frozenset({"context_evicted", "source_seq"}),
    'todo_item': frozenset({'content', 'status'}),
    'response_action': frozenset({'action'}),
    'response_action_report': frozenset({'action', 'report'}),
    'response_report': frozenset({'head_sha', 'status', 'summary', 'verdict'}),
    'child_idle_notification': frozenset({'ask_parent_question_id', 'child_instance_id', 'child_session_path', 'description', 'display_only', 'kind', 'origin', 'status', 'text', "harness"}),
    'project_registry_record': frozenset({'canonical_integration_root', 'created_at', 'lanes', 'name', 'project_id', 'repo_agents', 'schema_version', 'scope', 'updated_at'}),
    'memory_state_root': frozenset({'compacted_through_version', 'entries', 'format', 'generation', 'project_id', 'schema'}),
    'memory_schema': frozenset({'kinds', 'profile', 'version'}),
    'memory_kind': frozenset({'default_expiry_days', 'description', 'key', 'name', 'prompt_max_entries', 'prompt_mode', 'prompt_priority'}),
    'memory_entry': frozenset({'accepted_at', 'accepted_by', 'automatic', 'created_at', 'expires_at', 'expiry_is_default', 'id', 'kind', 'last_operation_id', 'migration_order', 'migration_source', 'project_id', 'representation', 'section', 'seen_at', 'sources', 'status', 'superseded_by', 'supersedes', 'text', 'updated_at', 'valid_from', 'valid_until'}),
    'memory_missing_entry': frozenset({'id', 'missing'}),
    'memory_source': frozenset({'evidence_rank', 'observed_at', 'origins', 'seq_end', 'seq_start', 'session_id'}),
    'memory_migration_source': frozenset({'source_digest', 'source_version'}),
    'memory_operation_receipt': frozenset({'automatic', 'operation_id', 'reason', 'reconciliation_key', 'result_ids', 'target_ids', 'type'}),
    'background_output_journal_commit': frozenset({'length', 'offset', 'task_id'}),
    'client_delivery_send_acceptance': frozenset({'delivery_id', 'method', 'outcome', 'status', "delivery_tool_policy", "policy_request_digest"}),
    'client_delivery_steer_acceptance': frozenset({'delivery_id', 'method', 'outcome', 'status', "delivery_tool_policy", "policy_request_digest"}),
    'client_delivery_queued_steer_acceptance_message': frozenset({'accepted_message', 'delivery_id', 'method', 'outcome', 'status', "delivery_tool_policy", "policy_request_digest"}),
    'client_delivery_delivered_transition': frozenset({'delivery_id', 'method', 'status'}),
    'client_delivery_dropped_transition': frozenset({'delivery_id', 'method', 'reason', 'status'}),
    'tool_result_text': frozenset({'_meta', 'annotations', 'full_size', 'full_size_chars', 'next_offset', 'spill_path', 'text', 'truncated', 'type'}),
    'tool_result_image': frozenset({'_meta', 'annotations', 'caption', 'data', 'height', 'mimeType', 'path', 'size', 'type', 'width'}),
    'tool_result_resource': frozenset({'_meta', 'annotations', 'resource', 'type'}),
    'tool_result_resource_contents': frozenset({'blob', 'mimeType', 'text', 'uri'}),
    'tool_result_annotations': frozenset({'audience', 'lastModified', 'priority'}),
    'tool_result_meta': frozenset({'io.github.hwang2409.zeta/memory'}),
    'attention_record': frozenset({'created_at', 'kind', 'decision', 'entry_id', 'entry_seq', 'fork_session_id', 'id', 'lane', 'options', 'project_id', 'recommendation', 'resolved_at', 'resolved_by', 'session_id', 'status', 'title', 'unverified_replies', 'why'}),
    'attention_resolved_by': frozenset({'from_project', 'from_session', 'message_id', 'mesh_receipt_id', 'mesh_principal', 'mesh_authority', 'mesh_issuer_key_id', 'mesh_policy_revision'}),
    'attention_unverified_reply': frozenset({'from_project', 'from_session', 'message_id', 'received_at', 'via'}),
    'attention_fork_meta': frozenset({'attention_id', 'forked_at_entry', 'forked_from_session'}),
    "transcript_recovery.evidence": frozenset({
        "schema", "quarantine_id", "target", "source_digest", "source_size",
        "first_bad_row", "first_bad_offset", "valid_prefix_end", "retained_last_sequence",
        "repaired_digest", "diagnosed_at", "payload_digest", "payload_size",
    }),
    "transcript_recovery.state": frozenset({
        "schema", "quarantine_id", "target", "state", "expected_source_digest",
        "repaired_digest", "cutoff_sequence", "diagnosis_timestamp", "memory_step",
    }),
    "transcript_recovery.target": frozenset({"root_session_id", "child_run_id"}),
    "retention_arm": frozenset({
        "schema_version", "gate_version", "armed_by_zeta_version", "armed_at", "preview_id"
    }),
    "retention_state": frozenset({
        "root_id", "device", "inode", "cutoff", "walk_started_at", "lease_epoch",
        "frontier", "completed_directories", "max_activity", "bytes", "descendant_ids",
        "entry_count", "reference_cursor", "start_generation", "references", "phase", "preview"
    }),
    "retention_preview": frozenset({"preview_id", "days", "cutoff", "root_ids", "count", "bytes", "created_at"}),
    "retention_reservation": frozenset({"schema_version", "session_id", "transaction_id", "source_path", "trash_path", "device", "inode"}),
    "retention_manifest": frozenset({"schema_version", "session_id", "transaction_id", "device", "inode", "descendants", "bytes", "stage", "generation"}),
    "retention_history": frozenset({"timestamp", "mode", "days", "armed_by_zeta_version", "preview_id", "cutoff", "root_ids", "count", "descendant_count", "bytes", "skip_counts", "progress_counts", "errors", "disable_pending"}),
    "sent_message_ledger.v2_root": frozenset({"schema_version", "records"}),
    "sent_message_ledger.v2_record": frozenset(
        {"id", "created_at", "target_project", "publication", "envelope", "reported"}
    ),
    "sent_message_ledger.envelope": frozenset({
        "schema_version", "id", "origin", "from", "to_project", "to_session",
        "kind", "title", "body", "in_reply_to", "created_at",
    }),
    "sent_message_ledger.from": frozenset({"project", "session"}),
    "sent_message_ledger.recipient_body_ref": frozenset({"file"}),
    "sent_message_ledger.sender_spill_ref": frozenset({"file", "length", "sha256"}),
}


BROAD_OWNED_SUBTREES: Final[dict[str, frozenset[tuple[str, ...]]]] = {
    "memory-current.json": frozenset({("history",)}),
    "meta.json": frozenset({("prompt_components",)}),
    "workspace.json": frozenset({("snapshots",)}),
}

CLOSED_VARIANTS: Final[dict[str, frozenset[object]]] = {
    "external_child_resume.prompt_state": frozenset({None, "pending", "complete", "interrupted", "failed"}),
    "child_question_state.state": CHILD_QUESTION_STATES,
    "notification.child_suspended": frozenset({"child_suspended"}),
    "notification.child_recovered": frozenset({"child_recovered"}),
    "child_lifecycle.state": frozenset({"running", "idle", "finishing", "completed", "canceled", "failed", "suspended"}),
    "child_lifecycle.resume_mode": frozenset({"idle", "active"}),
    "child_lifecycle.suspension_reason": frozenset({"normal_exit", "owner_lost", "provider_unavailable"}),
    "child_lifecycle.retry_state": frozenset({"retrying", "stopped"}),
    "child_resume.account_pins": frozenset({"pending", "selected"}),
    "approval.resolution_reason": APPROVAL_RESOLUTION_REASONS,
    "attention.kind": frozenset({"decision", "answer", "decided", "deferred"}),
    "attention.unverified_via": frozenset({"inbox", "relay"}),
    "account.provider": frozenset({"anthropic", "codex", "google"}),
    # Retired: stored google entries stay readable; no writer.
    "oauth.google.version": frozenset({1}),
    "oauth.google.access_mode": frozenset({"antigravity"}),
    "account_registry.version": frozenset({1}),
    "retention.phase": frozenset({
        "discover", "lease", "walk", "references", "ready", "quarantined", "removing"
    }),
    "retention.mode": frozenset({"preview", "armed", "disarmed", "deleted", "disabled", "none"}),
    "retention.manifest_stage": frozenset({
        "quarantined", "projects", "inbox", "attention", "indexes",
        "references-clean", "removing", "removed", "id_republished"
    }),
    "conversation.entry_type": frozenset({
        "message", "child_run_started", "compaction", "client_delivery", "warning",
        "checkpoint", "fork", "approval_resolution", "approval_history", "notification",
        "notification_ack", "notification_tui_presented", "pending_prompt",
        "pending_prompt_ack", "pending_queue_closed", "terminal_transition",
    }),
    "inbox.kind": frozenset(
        {"bug_report", "change_request", "question", "info", "reply"}
    ),
    "inbox.schema_version": frozenset({1}),
    "memory.format": frozenset({1, 2}),
    "project.repo_agents": frozenset({"include", "ignore"}),
    "project.schema_version": frozenset({1}),
    "project.session_role": frozenset({"session", "orchestrator", "worker"}),
    "sent_message_ledger.reported_status": frozenset({"claimed", "done"}),
    "sent_message_ledger.schema_version": frozenset({1, 2}),
    "sent_message_ledger.publication": frozenset({"pending", "published"}),
    "transcript_recovery.evidence_schema": frozenset(
        {"zeta.transcript-quarantine.v1", "zeta.transcript-quarantine.v2"}
    ),
    "transcript_recovery.state_schema": frozenset({"zeta.transcript-recovery.v1"}),
    "transcript_recovery.state": frozenset({"pending", "committed", "abandoned"}),
    "transcript_recovery.memory_step": frozenset(
        {"not_required", "review_pending", "resumed"}
    ),
    "warning.transcript_recovery.kind": frozenset({"transcript_recovery"}),
    "tool_result_meta.memory": frozenset({"exclude"}),
}

RECOVERY_STATE_MEMORY_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("pending", "not_required"),
        ("pending", "review_pending"),
        ("committed", "not_required"),
        ("committed", "review_pending"),
        ("committed", "resumed"),
        ("abandoned", "not_required"),
    }
)
_MANIFEST = "storage-format.json"
_LOCK = ".storage-format.lock"
_BOOTSTRAP_WAIT_SECONDS = 10.0
_BOOTSTRAP_NOTICE_SECONDS = 1.0


class StorageFormatError(ValueError):
    """Raised when a home cannot be accessed by this stored-format version."""


class ReplacedHome(StorageFormatError):
    """A bound writer home no longer has the expected directory identity."""


class MissingManifest(StorageFormatError):
    """The home has no storage manifest to validate."""


def reject_unknown_keys(payload: Mapping[str, object], shape: str) -> None:
    """Enforce the one authoritative accepted-key declaration for a payload."""

    accepted = ACCEPTED_KEY_SETS.get(shape)
    if accepted is None:
        raise StorageFormatError(f"stored key shape is not registered: {shape}")
    unknown = set(payload) - accepted
    if unknown:
        raise StorageFormatError(
            f"unknown keys for {shape}: {sorted(unknown)!r}"
        )


def require_closed_variant(shape: str, value: object) -> object:
    """Return a registered stored variant or fail closed."""

    accepted = CLOSED_VARIANTS.get(shape)
    if accepted is None:
        raise StorageFormatError(f"stored variant shape is not registered: {shape}")
    if value not in accepted:
        raise StorageFormatError(f"unsupported stored variant for {shape}: {value!r}")
    return value


def _retention_text(value: object, name: str) -> str:
    if type(value) is not str or not value:
        raise StorageFormatError(f"invalid retention {name}")
    return value


def _retention_count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise StorageFormatError(f"invalid retention {name}")
    return value


def validate_retention_arm(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_arm")
    if payload.get("schema_version") != 1 or payload.get("gate_version") != 1:
        raise StorageFormatError("unsupported retention arm version")
    for name in ("armed_by_zeta_version", "armed_at", "preview_id"):
        _retention_text(payload.get(name), name)


def validate_retention_preview(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_preview")
    for name in ("preview_id", "cutoff", "created_at"):
        _retention_text(payload.get(name), name)
    days = _retention_count(payload.get("days"), "days")
    if days == 0:
        raise StorageFormatError("invalid retention days")
    roots = payload.get("root_ids")
    if type(roots) is not list or any(type(item) is not str or not item for item in roots):
        raise StorageFormatError("invalid retention root ids")
    if len(set(roots)) != len(roots):
        raise StorageFormatError("duplicate retention root id")
    if _retention_count(payload.get("count"), "count") != len(roots):
        raise StorageFormatError("retention preview count does not match roots")
    _retention_count(payload.get("bytes"), "bytes")


def validate_retention_history(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_history")
    _retention_text(payload.get("timestamp"), "timestamp")
    require_closed_variant("retention.mode", payload.get("mode"))
    days = payload.get("days")
    if type(days) is not int or not 0 <= days <= 3650:
        raise StorageFormatError("invalid retention days")
    for name in ("armed_by_zeta_version", "preview_id", "cutoff"):
        value = payload.get(name)
        if value is not None:
            _retention_text(value, name)
    roots = payload.get("root_ids")
    if type(roots) is not list or any(type(item) is not str or not item for item in roots):
        raise StorageFormatError("invalid retention root ids")
    if len(set(roots)) != len(roots):
        raise StorageFormatError("duplicate retention root id")
    if _retention_count(payload.get("count"), "count") != len(roots):
        raise StorageFormatError("retention history count does not match roots")
    for name in ("descendant_count", "bytes"):
        _retention_count(payload.get(name), name)
    for name in ("skip_counts", "progress_counts"):
        value = payload.get(name)
        if type(value) is not dict or any(
            type(key) is not str or type(item) is not int or item < 0
            for key, item in value.items()
        ):
            raise StorageFormatError(f"invalid retention {name}")
    errors = payload.get("errors")
    if type(errors) is not list or any(type(item) is not str or not item for item in errors):
        raise StorageFormatError("invalid retention errors")
    if type(payload.get("disable_pending")) is not bool:
        raise StorageFormatError("invalid retention disable_pending")


def validate_retention_reservation(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_reservation")
    if payload.get("schema_version") != 1:
        raise StorageFormatError("unsupported retention reservation version")
    for name in ("session_id", "transaction_id", "source_path", "trash_path"):
        _retention_text(payload.get(name), name)
    _retention_count(payload.get("device"), "device")
    _retention_count(payload.get("inode"), "inode")


def validate_retention_manifest(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_manifest")
    if payload.get("schema_version") != 1:
        raise StorageFormatError("unsupported retention manifest version")
    for name in ("session_id", "transaction_id"):
        _retention_text(payload.get(name), name)
    for name in ("device", "inode", "bytes", "generation"):
        _retention_count(payload.get(name), name)
    descendants = payload.get("descendants")
    if type(descendants) is not list or any(
        type(item) is not str or not item for item in descendants
    ):
        raise StorageFormatError("invalid retention descendants")
    if len(set(descendants)) != len(descendants):
        raise StorageFormatError("duplicate retention descendant")
    require_closed_variant("retention.manifest_stage", payload.get("stage"))


def validate_retention_state(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_state")
    for name in ("root_id", "cutoff", "walk_started_at", "lease_epoch"):
        _retention_text(payload.get(name), name)
    for name in ("device", "inode", "max_activity", "bytes", "entry_count", "start_generation"):
        _retention_count(payload.get(name), name)
    frontier = payload.get("frontier")
    if type(frontier) is not list or any(
        type(path) is not list
        or any(type(component) is not str or not component for component in path)
        for path in frontier
    ):
        raise StorageFormatError("invalid retention frontier")
    completed = payload.get("completed_directories")
    if type(completed) is not list or any(
        type(item) is not list
        or len(item) != 4
        or type(item[0]) is not str
        or any(type(value) is not int or value < 0 for value in item[1:])
        for item in completed
    ):
        raise StorageFormatError("invalid retention completed directories")
    descendants = payload.get("descendant_ids")
    if type(descendants) is not list or any(
        type(item) is not str or not item for item in descendants
    ):
        raise StorageFormatError("invalid retention descendant ids")
    cursor = payload.get("reference_cursor")
    references = payload.get("references")
    if type(cursor) is not dict or type(references) is not dict:
        raise StorageFormatError("invalid retention reference progress")
    require_closed_variant("retention.phase", payload.get("phase"))
    if "preview" not in payload:
        raise StorageFormatError("missing retention preview")
    preview = payload["preview"]
    if preview is not None:
        if type(preview) is not dict:
            raise StorageFormatError("invalid retention preview")
        validate_retention_preview(preview)


def registry_dump() -> dict[str, object]:
    """Return the deterministic compatibility registry for this release."""

    return {
        "writer_epoch": WRITER_EPOCH,
        "closed_variants": {
            name: sorted(values, key=lambda value: (type(value).__name__, repr(value)))
            for name, values in sorted(CLOSED_VARIANTS.items())
        },
        "broad_owned_subtrees": {
            name: sorted(".".join(path) for path in paths)
            for name, paths in sorted(BROAD_OWNED_SUBTREES.items())
        },
        "accepted_key_sets": {
            name: sorted(values) for name, values in sorted(ACCEPTED_KEY_SETS.items())
        },
    }


@dataclass(frozen=True, slots=True)
class VerificationReport:
    writer_epoch: int


@dataclass(frozen=True, slots=True)
class SetValue:
    path: tuple[str, ...]
    value: Any


@dataclass(frozen=True, slots=True)
class DeleteValue:
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplaceSubtree:
    """Replace a subtree that this format explicitly owns in full."""

    path: tuple[str, ...]
    value: Any


@dataclass(frozen=True, slots=True)
class PatchRecords:
    """Upsert and explicitly delete object records at one owned path."""

    path: tuple[str, ...]
    upserts: tuple[Mapping[str, Any], ...]
    identity: str | tuple[str, ...]
    delete_ids: tuple[str, ...] = ()


type Mutation = SetValue | DeleteValue | ReplaceSubtree | PatchRecords
PublishBytes = Callable[[int, str, bytes], None]


# Lease release that is safe to start from a garbage-collector finalizer.
# The collector can run a finalizer at any allocation on any thread, including
# while some thread holds a lease registry lock, so a finalizer that took that
# lock could deadlock. A finalizer only queues the release with release_later
# and never runs it. Normal code runs the queue at safe points with
# drain_releases: after the last registry lock in the process is released,
# before a lease is acquired, after an explicit close, and at exit. An explicit
# close releases its own leases with release_now, never through the queue, so
# its locks are free when it returns even if another thread is draining.
# Release callbacks may take only RegistryLock locks.


class _ThreadState(threading.local):
    held = 0
    draining = False


_STATE = _ThreadState()
_PENDING: deque[tuple[Callable[..., None], tuple[Any, ...]]] = deque()
# Only normal code touches the process-wide count; finalizers never read it.
_HELD_LOCK = threading.Lock()
_held = 0


def release_later(close: Callable[..., None], *args: Any) -> None:
    """Finalizer callback: queue ``close(*args)`` for the next safe point. Takes no lock."""

    _PENDING.append((close, args))


def pending_releases() -> bool:
    """Whether a release is queued. Takes no lock; a later append is seen next call."""

    return bool(_PENDING)


def drain_releases() -> None:
    """Run queued releases; a no-op on a thread that holds a registry lock or is draining."""

    if _STATE.held or _STATE.draining:
        return
    _STATE.draining = True
    try:
        # A collection inside a close only appends; this loop picks it up.
        while True:
            try:
                close, args = _PENDING.popleft()
            except IndexError:
                return
            try:
                close(*args)
            except Exception:  # noqa: BLE001 - a failed release must not fail the unrelated caller
                sys.excepthook(*sys.exc_info())
    finally:
        _STATE.draining = False


def release_now(finalizer: weakref.finalize) -> None:
    """Explicit close: run the owner's own release here, at most once, then drain the queue."""

    detached = finalizer.detach()  # the finalizer can no longer queue it too
    if detached is not None:
        _owner, _release_later, (close, *args), _kwargs = detached
        close(*args)
    drain_releases()


atexit.register(drain_releases)


class RegistryLock:
    """A non-reentrant lock; the last holder in the process drains releases after it lets go."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        global _held
        self._lock.acquire()
        with _HELD_LOCK:
            _held += 1
        _STATE.held += 1

    def __exit__(self, *_exc: object) -> None:
        global _held
        _STATE.held -= 1
        with _HELD_LOCK:
            _held -= 1
            last = not _held
        self._lock.release()
        if last and _PENDING:
            drain_releases()


@dataclass(slots=True)
class _RegistryEntry:
    fd: int
    home_fd: int
    identity: tuple[int, int]
    references: int
    epoch: int
    shape_locks: dict[tuple[int, int, str], tuple[threading.Lock, int]]


_REGISTRY: dict[tuple[int, int], _RegistryEntry] = {}
_REGISTRY_LOCK = RegistryLock()


@contextmanager
def _shape_lock(
    entry: _RegistryEntry, directory_fd: int, name: str
) -> Iterator[None]:
    info = os.fstat(directory_fd)
    shape = (info.st_dev, info.st_ino, name)
    digest = hashlib.sha256(f"{info.st_dev}:{info.st_ino}:{name}".encode()).hexdigest()
    with _REGISTRY_LOCK:
        thread_lock, users = entry.shape_locks.get(shape, (threading.Lock(), 0))
        entry.shape_locks[shape] = (thread_lock, users + 1)
    try:
        with thread_lock:
            lock_root = ".storage-format-shape-locks"
            try:
                os.mkdir(lock_root, mode=0o700, dir_fd=entry.home_fd)
            except FileExistsError:
                pass
            root_fd = os.open(
                lock_root,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_NOFOLLOW
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=entry.home_fd,
            )
            try:
                fd = open_created(
                    digest,
                    os.O_RDWR
                    | os.O_CREAT
                    | os.O_NOFOLLOW
                    | getattr(os, "O_CLOEXEC", 0),
                    0o600,
                    dir_fd=root_fd,
                )
            finally:
                os.close(root_fd)
            try:
                os.set_inheritable(fd, False)
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
    finally:
        with _REGISTRY_LOCK:
            _, users = entry.shape_locks[shape]
            if users == 1:
                del entry.shape_locks[shape]
            else:
                entry.shape_locks[shape] = (thread_lock, users - 1)


def _open_lock(home_fd: int) -> int:
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = open_created(_LOCK, flags, 0o600, dir_fd=home_fd)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise StorageFormatError("stored-format lock is not a private regular file")
    return fd


# Shipped to remote hosts (remote_sync/ssh.py): Python 3.8 stdlib only.
def _missing_manifest_text(home: Path) -> str:
    return (
        f"stored-format manifest is missing at {home}; run "
        "zeta storage-format advance --expected-epoch 0 "
        f"--target-epoch {WRITER_EPOCH}"
    )


def _missing_manifest_error(home: Path) -> MissingManifest:
    return MissingManifest(_missing_manifest_text(home))


def _read_manifest(home: Path, home_fd: int, *, absent_epoch: int | None = None) -> int:
    try:
        fd = os.open(_MANIFEST, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=home_fd)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise StorageFormatError("stored-format manifest is not a regular file")
            raw = stream.read()
    except FileNotFoundError:
        if absent_epoch is not None:
            return absent_epoch
        raise _missing_manifest_error(home) from None
    try:
        decoder = json.JSONDecoder()
        text = raw.decode()
        value, end = decoder.raw_decode(text)
        if text[end:].strip() or type(value) is not dict:
            raise ValueError
        reject_unknown_keys(value, "storage_manifest")
        epoch = value["writer_epoch"]
        if type(epoch) is not int or epoch < 0:
            raise ValueError
    except (UnicodeError, ValueError, KeyError) as exc:
        raise StorageFormatError(
            f"stored-format manifest is invalid at {home}"
        ) from exc
    return epoch


def _home_has_gated_state(home_fd: int) -> bool:
    for pattern, _owner in GATED_HOME_PATHS:
        # not str.remove*suffix (Python 3.9): this source ships to 3.8 hosts
        name = pattern[:-2] if pattern.endswith("/*") else pattern  # noqa: FURB188
        try:
            info = os.stat(name, dir_fd=home_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not pattern.endswith("/*") or not stat.S_ISDIR(info.st_mode):
            return True
        try:
            child_fd = os.open(
                name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=home_fd,
            )
        except OSError:
            return True
        try:
            if os.listdir(child_fd):
                return True
        finally:
            os.close(child_fd)
    return False


# the TUI points this at the terminal it kept while fd 2 goes to its capture log
NOTICE_SINK: Callable[[str], None] | None = None


def _say_waiting(fd: int, home: Path) -> None:
    pid = os.pread(fd, 32, 0).decode(errors="replace").strip()
    holder = f" (pid {pid})" if pid.isdigit() else ""
    if holder:
        try:
            os.kill(int(pid), 0)
        except PermissionError:
            pass  # alive, owned by another user
        except (ProcessLookupError, OverflowError):
            holder = ""  # a crashed holder left its pid behind
    message = f"zeta: waiting for another zeta process{holder} to finish creating {home}"
    if NOTICE_SINK is not None:
        NOTICE_SINK(message)
    else:
        print(message, file=sys.stderr, flush=True)


def _wait_for_bootstrap(fd: int, home: Path, deadline: float) -> bool:
    """Poll for a shared lock until the exclusive holder finishes or the deadline passes."""
    notice = time.monotonic() + _BOOTSTRAP_NOTICE_SECONDS
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            now = time.monotonic()
            if now >= deadline:
                return False
            if now >= notice:
                notice = deadline  # say it once
                _say_waiting(fd, home)
        time.sleep(0.01)


def _lease_home(fd: int, home: Path, home_fd: int) -> str:
    """Take a shared lease on the lock ``fd``, first publishing an empty home's manifest.

    The one first-open owner: every writer open, local or remote, calls this.
    Returns "" with the lease held, "busy" when another holder outlasts the
    bounded wait, or "gated" when stored state exists without a manifest.
    Shipped to remote hosts: Python 3.8 stdlib only. remote_sync ships this
    source (and its helpers) to hosts without zeta.
    """
    try:
        os.stat(_MANIFEST, dir_fd=home_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        fcntl.flock(fd, fcntl.LOCK_SH)
        return ""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        # another first start or advance holds the lock: wait a bounded time, then the
        # caller reads the manifest it published (still missing -> the usual refusal)
        if _wait_for_bootstrap(fd, home, time.monotonic() + _BOOTSTRAP_WAIT_SECONDS):
            return ""
        return "busy"
    try:
        os.stat(_MANIFEST, dir_fd=home_fd, follow_symlinks=False)
    except FileNotFoundError:
        if _home_has_gated_state(home_fd):
            return "gated"
        # the pid lets a waiting first start name this process; the lock is not stored state
        os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
        try:
            if WRITER_EPOCH >= _MESH_STATUS_EPOCH:
                _initialize_fresh_mesh_status(home_fd)
            _publish_manifest(home_fd, WRITER_EPOCH)
        finally:
            os.ftruncate(fd, 0)
    fcntl.flock(fd, fcntl.LOCK_SH)
    return ""


@contextmanager
def open_reader(home: str | Path) -> Iterator[int]:
    """Validate an existing home without a lease, bootstrapping, or writes."""
    yield verify(home).writer_epoch


def open_writer(
    home: str | Path, *, capability: int | None = None,
    expected_identity: tuple[int, int] | None = None,
) -> WriterLease:
    """Retain a process-shared home lease after checking writer compatibility."""
    drain_releases()
    path = Path(home).expanduser()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        on_loop = False
    else:
        on_loop = True
    with format_lock(), _REGISTRY_LOCK:
        # An account home already bound to an inode must not recreate a missing path.
        directory = private_dir(path, create=expected_identity is None and not on_loop)
        if isinstance(directory, Absent):
            if on_loop and expected_identity is None:
                raise StorageFormatError("stored-format lock acquisition must run off the event loop")
            raise ReplacedHome("stored-format home directory was replaced")
        with directory:
            info = os.fstat(directory.fd)
            identity = info.st_dev, info.st_ino
            if expected_identity is not None and identity != expected_identity:
                raise ReplacedHome("stored-format home directory was replaced")
            return _open_writer(path, directory.fd, identity, WRITER_EPOCH if capability is None else capability)


def _open_writer(home: Path, home_fd: int, identity: tuple[int, int], capability: int) -> WriterLease:
    registered = _REGISTRY.get(identity)
    if registered is not None:
        if registered.epoch > capability:
            raise StorageFormatError(
                f"stored format {registered.epoch} is newer than writer capability {capability}"
            )
        registered.references += 1
        return WriterLease(home, registered)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise StorageFormatError("stored-format lock acquisition must run off the event loop")
    fd = _open_lock(home_fd)
    try:
        if _lease_home(fd, home, home_fd):
            raise _missing_manifest_error(home)
        epoch = _read_manifest(home, home_fd)
        if epoch > capability:
            raise StorageFormatError(f"stored format {epoch} is newer than writer capability {capability}")
        if epoch >= ROOT_AUTHORIZATION_EPOCH:
            from .authority.store import check_root_writer
            check_root_writer(home_fd, epoch)
        registered = _RegistryEntry(fd, os.dup(home_fd), identity, 1, epoch, {})
        _REGISTRY[identity] = registered
        return WriterLease(home, registered)
    except BaseException:
        os.close(fd)
        raise


def _publish_manifest(home_fd: int, epoch: int) -> None:
    _publish_format_file(home_fd, _MANIFEST, f'{{"writer_epoch":{epoch}}}\n'.encode())


@contextmanager
def _exclusive_home(home: Path, *, create: bool) -> Iterator[int]:
    drain_releases()
    directory = private_dir(home, create=create)
    if isinstance(directory, Absent):
        raise _missing_manifest_error(home)
    with directory:
        fd = _open_lock(directory.fd)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StorageFormatError("stored-format home has active writers") from exc
            yield directory.fd
        finally:
            os.close(fd)


@contextmanager
def offline_home(home: Path):
    """Exclusively pin an existing manifest without advancing it."""
    with format_lock(), _exclusive_home(home, create=False) as fd:
        epoch = _read_manifest(home, fd)
        if epoch > WRITER_EPOCH:
            raise StorageFormatError("stored format is newer than writer capability")
        yield epoch, fd


_MESH_STATUS_EPOCH = FEATURE_EPOCHS[StorageFeature.MESH_STATUS_RECEIVERS]


def _initialize_mesh_status(fd: int, observed: int, target: int) -> None:
    if observed < FEATURE_EPOCHS[StorageFeature.MESH_STATUS_RECEIVERS] <= target:
        from .mesh_status.store import initialize

        try:
            initialize(fd, observed)
        except (OSError, ValueError) as exc:
            raise StorageFormatError("cannot initialize mesh status") from exc


def advance(home: str | Path, *, expected_epoch: int, target_epoch: int | None = None,
            root_migration: Path | None = None) -> None:
    """Advance an idle home to a strictly newer supported writer epoch."""
    target = WRITER_EPOCH if target_epoch is None else target_epoch
    if target > WRITER_EPOCH or target <= expected_epoch:
        raise StorageFormatError("stored-format target must be newer and supported")
    path = Path(home).expanduser()
    with format_lock(), _exclusive_home(path, create=True) as fd:
        observed = _read_manifest(path, fd, absent_epoch=0)
        root_transition = (expected_epoch, target) == (ROOT_AUTHORIZATION_EPOCH - 1, ROOT_AUTHORIZATION_EPOCH)
        if root_migration is not None and not root_transition:
            raise StorageFormatError("root_migration_input_unused")
        if target >= ROOT_AUTHORIZATION_EPOCH:
            from .authority.upgrade import publish, require_clean_upgrade_state
            from .authority.wire import AuthorityRefusal

            try:
                if root_transition and observed in (expected_epoch, target):
                    publish(fd, observed, root_migration, _publish_manifest)
                    return
                require_clean_upgrade_state(fd, observed)
            except AuthorityRefusal as exc:
                raise StorageFormatError(exc.code) from None
            except OSError:
                raise StorageFormatError("root_migration_incomplete") from None
        migration = expected_epoch < FEATURE_EPOCHS[StorageFeature.SESSION_INCARNATION] <= target
        relay_migration = expected_epoch < RELAY_EFFECT_EPOCH <= target
        if relay_migration and (observed == expected_epoch or observed == target == RELAY_EFFECT_EPOCH):
            from .authority.store import migrate_relay_effects
            from .authority.wire import AuthorityRefusal

            try:
                migrate_relay_effects(fd, observed)
            except (OSError, AuthorityRefusal) as exc:
                raise StorageFormatError("cannot migrate relay authority effects") from exc
        if (migration or relay_migration) and observed == target:
            # Publication may have completed before the caller observed success.
            os.fsync(fd)
            return
        if observed != expected_epoch:
            raise StorageFormatError(f"stored-format epoch changed: expected {expected_epoch}, found {observed}")
        if migration:
            try:
                migrate_incarnations(fd)
            except (OSError, ValueError) as exc:
                raise StorageFormatError("cannot migrate session incarnations") from exc
        _initialize_mesh_status(fd, max(observed, RELAY_EFFECT_EPOCH) if relay_migration else observed, target)
        _publish_manifest(fd, target)


def verify(home: str | Path, *, capability: int = WRITER_EPOCH) -> VerificationReport:
    path = Path(home).expanduser()
    directory = private_dir(path, create=False)
    if isinstance(directory, Absent):
        raise _missing_manifest_error(path)
    with directory:
        epoch = _read_manifest(path, directory.fd)
    if epoch > capability:
        raise StorageFormatError(
            f"stored format {epoch} is newer than writer capability {capability}"
        )
    return VerificationReport(writer_epoch=epoch)


def _mapping_at(
    root: dict[str, Any], path: tuple[str, ...], *, create: bool
) -> tuple[dict[str, Any], str]:
    if not path:
        raise StorageFormatError("a mutation path cannot be empty")
    parent = root
    for key in path[:-1]:
        child = parent.get(key)
        if child is None and create:
            child = {}
            parent[key] = child
        if type(child) is not dict:
            raise StorageFormatError(
                f"stored JSON path is not an object: {'.'.join(path)}"
            )
        parent = child
    return parent, path[-1]


def _merge_mapping(existing: dict[str, Any], value: Mapping[str, Any]) -> None:
    for key, child in value.items():
        if type(key) is not str:
            raise StorageFormatError("stored JSON object keys must be strings")
        current = existing.get(key)
        if type(child) is dict and type(current) is dict:
            _merge_mapping(current, child)
        else:
            existing[key] = copy.deepcopy(child)


def apply_mutations(raw: object, mutations: Iterable[Mutation]) -> dict[str, Any]:
    """Apply exact declared deltas while retaining every unowned JSON key."""

    if type(raw) is not dict:
        raise StorageFormatError("stored JSON root must be an object")
    return _apply_mutations_in_place(copy.deepcopy(raw), mutations)


def _apply_mutations_in_place(
    output: object, mutations: Iterable[Mutation]
) -> dict[str, Any]:
    """Apply deltas to a root the caller owns, such as a fresh parse."""

    if type(output) is not dict:
        raise StorageFormatError("stored JSON root must be an object")
    for mutation in mutations:
        parent, key = _mapping_at(
            output, mutation.path, create=not isinstance(mutation, DeleteValue)
        )
        if isinstance(mutation, DeleteValue):
            parent.pop(key, None)
        elif isinstance(mutation, ReplaceSubtree):
            parent[key] = copy.deepcopy(mutation.value)
        elif isinstance(mutation, PatchRecords):
            parent[key] = _apply_record_mutations(
                parent.get(key, []),
                mutation.upserts,
                identity=mutation.identity,
                delete_ids=mutation.delete_ids,
                name=".".join(mutation.path),
            )
        else:
            current = parent.get(key)
            if type(mutation.value) is dict and type(current) is dict:
                _merge_mapping(current, mutation.value)
            else:
                parent[key] = copy.deepcopy(mutation.value)
    return output


def mapping_mutations(
    value: Mapping[str, Any],
    *,
    delete: Iterable[str] = (),
    broad: Iterable[str] = (),
) -> tuple[Mutation, ...]:
    """Describe a normalized mapping as leaf patches and explicit broad sequences."""

    broad_paths = frozenset(broad)
    mutations: list[Mutation] = [DeleteValue((key,)) for key in delete]
    for key, item in value.items():
        mutation_type = (
            ReplaceSubtree if isinstance(item, list) or key in broad_paths else SetValue
        )
        mutations.append(mutation_type((key,), item))
    return tuple(mutations)


def _require_record_id(value: object, name: str) -> str:
    if type(value) is not str or not value:
        raise StorageFormatError(f"stored JSON record identity is invalid: {name}")
    return value


def _record_id(
    record: Mapping[str, Any], identity: str | tuple[str, ...], name: str
) -> str:
    if isinstance(identity, str):
        return _require_record_id(record.get(identity), name)
    values = tuple(record.get(field) for field in identity)
    if not identity or any(
        not isinstance(value, (str, int)) or isinstance(value, bool) for value in values
    ):
        raise StorageFormatError(f"stored JSON record identity is invalid: {name}")
    return json.dumps(values, separators=(",", ":"))


def _apply_record_mutations(
    raw: object,
    upserts: Iterable[Mapping[str, Any]],
    *,
    identity: str | tuple[str, ...],
    delete_ids: Iterable[str],
    name: str,
) -> list[dict[str, Any]]:
    if type(raw) is not list or any(type(item) is not dict for item in raw):
        raise StorageFormatError(f"stored JSON record collection is invalid: {name}")

    output = copy.deepcopy(raw)
    positions: dict[str, int] = {}
    for index, record in enumerate(output):
        record_id = _record_id(record, identity, name)
        if record_id in positions:
            raise StorageFormatError(f"stored JSON record identity is invalid: {name}")
        positions[record_id] = index

    deleted = {_require_record_id(record_id, name) for record_id in delete_ids}
    seen: set[str] = set()
    for record in upserts:
        record_id = _record_id(record, identity, name)
        if record_id in seen or record_id in deleted:
            raise StorageFormatError(f"stored JSON record identity is invalid: {name}")
        seen.add(record_id)
        if record_id in positions:
            _merge_mapping(output[positions[record_id]], record)
        else:
            positions[record_id] = len(output)
            current: dict[str, Any] = {}
            _merge_mapping(current, record)
            output.append(current)

    return [
        record for record in output if _record_id(record, identity, name) not in deleted
    ]


class WriterLease:
    """A retained shared lock with thread-safe retain and close operations."""

    __slots__ = ("_closed", "_entry", "home")

    def __init__(self, home: Path, entry: _RegistryEntry) -> None:
        self.home = home
        self._entry = entry
        self._closed = False

    @property
    def directory_fd(self) -> int:
        """Borrow the verified directory descriptor until this lease closes."""
        if self._closed:
            raise StorageFormatError("stored-format lease is closed")
        return self._entry.home_fd

    @property
    def observed_epoch(self) -> int:
        """Return the home epoch observed when this lease was acquired."""
        if self._closed:
            raise StorageFormatError("stored-format lease is closed")
        return self._entry.epoch

    def retain(self) -> WriterLease:
        with _REGISTRY_LOCK:
            if self._closed:
                raise StorageFormatError("stored-format lease is closed")
            self._entry.references += 1
            return WriterLease(self.home, self._entry)

    def publish_json(
        self,
        directory_fd: int,
        name: str,
        mutations: Iterable[Mutation],
        publish: PublishBytes,
        *,
        initial: object | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise StorageFormatError("stored-format lease is closed")
        with shape_lock(), _shape_lock(self._entry, directory_fd, name):
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
            except FileNotFoundError:
                raw = {} if initial is None else copy.deepcopy(initial)
            else:
                try:
                    with os.fdopen(fd, "rb") as stream:
                        raw = json.load(stream)
                except (OSError, ValueError) as exc:
                    raise StorageFormatError(f"stored JSON is invalid: {name}") from exc
            # The parse is owned here, so it is patched without a whole-file copy.
            output = _apply_mutations_in_place(raw, mutations)
            encoded = (
                json.dumps(output, separators=(",", ":"), sort_keys=True) + "\n"
            ).encode()
            publish(directory_fd, name, encoded)
            return output

    def publish_records(
        self,
        directory_fd: int,
        name: str,
        upserts: Iterable[Mapping[str, Any]],
        *,
        identity: str,
        delete_ids: Iterable[str],
        publish: PublishBytes,
        path: tuple[str, ...] = (),
        initial: object | None = None,
        validate: Callable[[object], None] | None = None,
        on_invalid_json: Callable[[], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Patch and explicitly delete object records by identity."""

        if self._closed:
            raise StorageFormatError("stored-format lease is closed")
        with shape_lock(), _shape_lock(self._entry, directory_fd, name):
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
            except FileNotFoundError:
                raw: object = ([] if not path else {}) if initial is None else initial
                exists = False
            else:
                exists = True
                try:
                    with os.fdopen(fd, "rb") as stream:
                        raw = json.load(stream)
                except (ValueError, RecursionError) as exc:
                    if on_invalid_json is not None:
                        on_invalid_json()
                    raise StorageFormatError(f"stored JSON is invalid: {name}") from exc
                except OSError as exc:
                    raise StorageFormatError(f"stored JSON is invalid: {name}") from exc
            if validate is not None and exists:
                validate(raw)
            records = raw
            if path:
                if type(raw) is not dict:
                    raise StorageFormatError("stored JSON root must be an object")
                parent, key = _mapping_at(raw, path, create=True)
                records = parent.get(key, [])
            output = _apply_record_mutations(
                records,
                upserts,
                identity=identity,
                delete_ids=delete_ids,
                name=name,
            )
            published: object = output
            if path:
                published = apply_mutations(raw, (ReplaceSubtree(path, output),))
            encoded = (
                json.dumps(published, separators=(",", ":"), sort_keys=True) + "\n"
            ).encode()
            publish(directory_fd, name, encoded)
            return output

    def delete(self, directory_fd: int, name: str) -> None:
        """Delete one authoritative shape while excluding all of its publishers."""

        if self._closed:
            raise StorageFormatError("stored-format lease is closed")
        with shape_lock(), _shape_lock(self._entry, directory_fd, name):
            try:
                os.unlink(name, dir_fd=directory_fd)
            except FileNotFoundError:
                return
            os.fsync(directory_fd)

    def publish_append(
        self,
        shape: str,
        variants: Iterable[object],
        publish: Callable[[], None],
    ) -> None:
        """Validate closed variants before an authoritative append."""
        if self._closed:
            raise StorageFormatError("stored-format lease is closed")
        for variant in variants:
            require_closed_variant(shape, variant)
        publish()

    def close(self) -> None:
        with _REGISTRY_LOCK:
            if self._closed:
                return
            self._closed = True
            self._entry.references -= 1
            if self._entry.references:
                return
            _REGISTRY.pop(self._entry.identity, None)
            os.close(self._entry.home_fd)
            fd, self._entry.fd = self._entry.fd, -1
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
