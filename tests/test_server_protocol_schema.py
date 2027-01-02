import json

import pytest
from jsonschema import Draft202012Validator

from zeta.server.protocol_schema import BUNDLE, DOC, WRITE_COMMAND, bundle, render


def test_generated_doc_tables_match_the_registry() -> None:
    document = DOC.read_text(encoding="utf-8")
    assert render(document) == document, f"docs/serve-protocol.md tables are stale; run `{WRITE_COMMAND}`"


def test_schema_bundle_matches_the_registry() -> None:
    committed = BUNDLE.read_text(encoding="utf-8")
    assert committed == bundle(), f"docs/serve-protocol.schema.json is stale; run `{WRITE_COMMAND}`"
    Draft202012Validator.check_schema(json.loads(committed))


def test_serve_contract_checks_method_params_and_results() -> None:
    from tests.support.serve_contract import validate_reply

    params = {"name": "page"}
    validate_reply("mcp_auth_status", params, {"result": {"data": {"state": "idle"}}})
    with pytest.raises(AssertionError, match="required property"):
        validate_reply("mcp_auth_status", params, {"result": {"data": {}}})
    with pytest.raises(AssertionError, match="Additional properties"):
        validate_reply("mcp_auth_status", {**params, "scope": "user"}, {"result": {"data": {"state": "idle"}}})
    # an error reply carries no result, so its request params are not checked
    validate_reply("mcp_auth_status", {"name": 1}, {"error": {"code": -32602, "message": "invalid params"}})


_HEX = "0123456789abcdef0123456789abcdef"
_CHILD = {"child_instance_id": "c1", "child_session_path": "agents/1", "description": "d", "text": "t"}


# real payloads the server accepts or sends; each was rejected by an earlier bundle
@pytest.mark.parametrize(("pointer", "value"), [
    # docs/serve-protocol.md params examples; read_page.resume reads a null cursor as the first page
    ("/methods/telemetry_sessions/params", {"limit": 50, "cursor": None, "start_ns": None, "end_ns": None,
                                            "status": "all", "profile": None, "model": None, "session_id": _HEX}),
    ("/methods/telemetry_trace/params", {"trace_id": _HEX, "cursor": None, "limit": 500}),
    ("/methods/telemetry_overview/params", {"start_ns": None, "end_ns": None, "bucket": "hour", "limit": 200,
                                            "cursor": None}),
    ("/methods/state_sessions/params", {"limit": 50, "cursor": None}),
    ("/methods/state_sessions/params", {"limit": 50, "cursor": None, "query": "search"}),
    ("/methods/state_sessions/params", {"query": None}),
    ("/hello/result", {
        "protocol_version": "1.2",
        "server": "zeta",
        "capabilities": {
            "requests": ["state_sessions"],
            "notifications": ["event"],
            "features": ["home_read_scope_v1", "state_read_v1", "state_sessions_query_v1"],
            "read_scope": "home",
        },
        "instance_id": _HEX,
        "enforce_approvals": False,
        "default_approval_mode": "ask",
        "persistent_approval_grants_allowed": True,
    }),
    ("/methods/session_history_read/params", {"session_id": "s", "cursor": None}),
    # runtime/loop/relay.py relay status notice
    ("/events/sub_agent_receipt/params", {"event": "sub_agent_receipt", "session_id": "s", "data": {
        "kind": "harness_notice", "notification_id": "n1", "text": "relay connected"}}),
    # runtime/loop/turn_persistence.py live hook diagnostic, an unmapped kind
    ("/events/sub_agent_receipt/params", {"event": "sub_agent_receipt", "session_id": "s", "data": {
        "kind": "hook_notice", "notification_id": "hook-notice:1", "text": "stop hook blocked again"}}),
    # handlers/lifecycle.py project registry notice, an unmapped kind
    ("/events/sub_agent_receipt/params", {"event": "sub_agent_receipt", "session_id": "s", "data": {
        "kind": "project_registry_busy", "notification_id": "n2", "text": "busy"}}),
    # accounts/exhaustion.py: an extra-usage 400 with no provider reset (ZETA-537)
    ("/events/account_limit/params", {"event": "account_limit", "session_id": "s", "data": {
        "account": "anthropic:first", "resets_at": "2026-12-18T19:05:00Z", "window_minutes": 5,
        "reset_local": "dec 18 19:05 utc", "reset_known": False,
        "detail": "You're out of extra usage. Add more at claude.ai/settings/usage and keep going."}}),
    # account_failover from a root session: no agent_instance_id (ZETA-630 S4)
    ("/events/account_failover/params", {"event": "account_failover", "session_id": "s", "data": {
        "cause": "usage_limit", "class": None, "from_account": "codex:first", "to_account": "codex:second",
        "from_model": "gpt-6.2-sol", "to_model": "gpt-6.2-sol"}}),
    # validation.optional_string accepts an explicit null
    ("/methods/new_session/params", {"model": None, "provider": None, "approval_mode": None}),
    ("/methods/project_init/params", {"directory": "/tmp/p", "name": None}),
    # a duplicate delivery id returns the stored outcome of another method
    ("/methods/send/result", {"accepted": True, "duplicate": True}),
    ("/methods/send/result", {"accepted": False, "duplicate": True, "status": "dropped"}),
    ("/methods/send_images/result", {"accepted": True, "duplicate": True}),
    # a notice stored before origin existed
    ("/events/child_idle/params", {"event": "child_idle", "session_id": "s", "data": {
        **_CHILD, "kind": "child_idle", "status": "child_idle"}}),
    # core/session.py SessionManager.delete returns its index repair warning as text
    ("/methods/delete_session/result", {"session_id": "s", "index_repair": "index entry was repaired"}),
    # connections.py rewrites user_message attachments as handle rows under content_read
    ("/events/user_message/params", {"event": "user_message", "session_id": "s", "text": "look", "mode": "send", "attachments": [
        {"type": "attachment", "name": "a.png", "size": 2, "handle": "r1.row.mc.1"}]}),
    ("/methods/telemetry_session_detail/params", {"session_id": _HEX}),
    ("/methods/telemetry_session_detail/params", {"session_id": _HEX, "operation_id": _HEX}),
    ("/methods/telemetry_session_detail/params", {"session_id": _HEX, "turn_id": "turn-1", "limit": 25, "cursor": "abc"}),
    ("/methods/telemetry_session_detail/params", {"session_id": _HEX, "parent_operation_id": "parent_1", "limit": 1}),
    ("/methods/telemetry_session_detail/result", {
        "schema": "telemetry_session_detail.v1", "session_id": _HEX, "owner_state": "live", "as_of_sequence": 1,
        "items": [{
            "operation_id": _HEX, "operation_sequence": 1, "operation_kind": "logical_call",
            "parent_operation_id": None, "turn_id": "turn-1", "turn_number": 1, "started_ns": 100,
            "terminal_kind": "success", "fact_completeness": "complete", "order_state": "ordered",
            "facts": [{"ordinal": 0, "kind": "open", "subtype": "logical_call", "offset_ns": 0, "value": {"kind": "logical_call"}}],
        }],
        "next_cursor": None,
    }),
    # ZETA-558: home_instruction_v1 methods and config_changed optional home_instruction delta
    ("/methods/home_instruction_read/params", {}),
    ("/methods/home_instruction_read/result", {
        "revision": "a" * 64, "document": "be helpful\n", "redacted": False, "active_revision": "b" * 64,
    }),
    ("/methods/home_instruction_read/result", {"revision": "a" * 64, "redacted": True}),
    ("/methods/home_instruction_write/params", {"mutation": {"document": "be helpful\n"}}),
    ("/methods/home_instruction_write/params", {"revision": "a" * 64, "mutation": {"document": "be helpful\n"}}),
    ("/methods/home_instruction_write/params", {"mutation": {"document": "be helpful\n"}, "refuse_secrets": True}),
    ("/methods/skill_write/params", {"name": "alpha", "scope": "home", "mutation": {"document": "x"}, "refuse_secrets": True}),
    ("/methods/agent_profile_write/params", {"name": "alpha", "scope": "home", "mutation": {"document": "x"}, "refuse_secrets": True}),
    ("/errors/secret_detected/data", {"code": "secret_detected"}),
    # ZETA-565: idempotent_child_run_spawn_v1 params, replies, errors, and ChildRun worktree
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "do work",
        "worktree": {"name": "wt-1", "base": "origin/main", "branch": "feat/wt-1"},
        "operation_id": "op-1",
    }),
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "do work",
        "cwd": "/tmp/work", "operation_id": "op-2",
    }),
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "do work",
        "operation_id": "op-3",
    }),
    # ZETA-560 slice 1: resident assignment budget params and status projection
    ("/methods/resume/params", {
        "session_id": _HEX,
        "session_tree_budget": {
            "request_limit": 2**63 - 1, "token_limit": 5_000_000, "provider_turn_limit": 2**63 - 1,
        },
        "session_tree_budget_window": {"kind": "utc_day", "warning_percents": [80], "assignment_limit": 200},
    }),
    ("/methods/status/result", {
        "session": None, "state": "idle", "explicit_finish": False,
        "pending_approvals": [], "usage": {}, "compaction_markers": 0,
        "session_tree_budget_window": {
            "root_session_id": _HEX, "state": "active", "kind": "utc_day",
            "window_id": "2026-12-17", "starts_at": "2026-12-17T00:00:00Z",
            "ends_at": "2026-12-18T00:00:00Z", "warning_percents": [80],
            "limits": {"requests": 2**63 - 1, "tokens": 5_000_000, "provider_turns": 2**63 - 1},
            "used": {"requests": 0, "tokens": 0, "provider_turns": 0},
            "remaining": {"requests": 2**63 - 1, "tokens": 5_000_000, "provider_turns": 2**63 - 1},
            "exhausted": [], "in_flight": 0, "updated_at": "2026-12-17T00:00:00.000000Z",
            "next_warning_percent": 80,
            "assignments": {
                "window_id": "2026-12-17", "starts_at": "2026-12-17T00:00:00Z",
                "ends_at": "2026-12-18T00:00:00Z", "limit": 200, "used": 0,
                "remaining": 200, "reconciling": 0,
            },
        },
    }),
    # ZETA-560 slice 4: resident_health params and full zeta.resident_health_v1 result
    ("/methods/resident_health/params", {"session_id": _HEX}),
    ("/methods/resident_health/result", {
        "schema": "zeta.resident_health_v1",
        "session_id": _HEX,
        "project_id": f"p_{_HEX}",
        "process": {
            "state": "ready", "pid": 1234, "started_at": "2026-12-23T00:00:00.000000Z",
            "updated_at": "2026-12-23T00:00:15.000000Z", "exit_code": None,
        },
        "relay": {"state": "live", "address": f"node-a/p_{_HEX}/resident", "reason": None},
        "inbox": {"state": "healthy", "reason": None, "turn": "idle"},
        "provider": {"state": "unknown", "reason": None},
        "memory": {"automatic": False},
        "assignments": {
            "window_id": "2026-12-23", "starts_at": "2026-12-23T00:00:00Z",
            "ends_at": "2026-12-24T00:00:00Z", "limit": 200, "used": 0,
            "remaining": 200, "reconciling": 0,
        },
        "tokens": {
            "window_id": "2026-12-23", "starts_at": "2026-12-23T00:00:00Z",
            "ends_at": "2026-12-24T00:00:00Z", "limit": 5_000_000, "used": 0,
            "remaining": 5_000_000, "in_flight": 0, "state": "active",
        },
        "last_turn": {"started_at": None, "ended_at": None, "outcome": None, "error_code": None},
    }),
    ("/methods/child_run_spawn/result", {
        "data": {
            "accepted": True, "run_id": "s1:1", "duplicate": False,
            "worktree": {
                "path": "/repo/.worktrees/wt-1",
                "branch": "feat/wt-1",
                "base": "origin/main",
                "base_sha": "a" * 40,
            },
        },
    }),
    ("/methods/child_run_spawn/result", {
        "data": {"accepted": True, "run_id": "s1:2", "duplicate": True},
    }),
    ("/errors/child_run_spawn_operation_conflict/data", {
        "code": "child_run_spawn_operation_conflict",
        "reason": "child_run_spawn_operation_conflict",
    }),
    ("/errors/child_run_spawn_operation_capacity/data", {
        "code": "child_run_spawn_operation_capacity",
        "reason": "child_run_spawn_operation_capacity",
    }),
    ("/methods/home_instruction_write/result", {"revision": "a" * 64, "redacted": False}),
    ("/methods/home_instruction_delete/params", {"revision": "a" * 64}),
    ("/methods/home_instruction_delete/result", {}),
    ("/methods/home_instruction_refresh/params", {"session_id": _HEX}),
    ("/methods/home_instruction_refresh/result", {"active_revision": "a" * 64}),
    ("/events/config_changed/params", {
        "event": "config_changed",
        "session_id": "s",
        "data": {
            "changes": {
                "skills": {"added_count": 0, "added": [], "removed_count": 0, "removed": [], "updated_count": 0, "updated": []},
                "agents": {"added_count": 0, "added": [], "removed_count": 0, "removed": [], "updated_count": 0, "updated": []},
                "home_instruction": {"active_revision": "a" * 64},
            },
            "diagnostics": [],
            "message": "home instructions refreshed",
        },
    }),
    # ZETA-577: session_tree_budget_set params/results/events/errors
    ("/methods/session_tree_budget_set/params", {
        "session_id": _HEX, "operation_id": "op-replace",
        "budget": {
            "limits": {"request_limit": 10, "token_limit": 1000, "provider_turn_limit": 10},
            "window": None,
        },
    }),
    ("/methods/session_tree_budget_set/params", {
        "session_id": _HEX, "operation_id": "op-window",
        "budget": {
            "limits": {"request_limit": 10, "token_limit": 1000, "provider_turn_limit": 10},
            "window": {"kind": "utc_day", "warning_percents": [70, 90]},
        },
    }),
    ("/methods/session_tree_budget_set/params", {
        "session_id": _HEX, "operation_id": "op-clear", "budget": None,
    }),
    ("/methods/session_tree_budget_set/result", {
        "session_id": _HEX, "duplicate": False, "change_id": "a" * 64, "state": "cleared",
        "session_tree_budget": None, "session_tree_budget_window": None,
    }),
    ("/events/session_tree_budget_config_changed/params", {
        "event": "session_tree_budget_config_changed", "session_id": _HEX,
        "data": {
            "change_id": "a" * 64, "state": "cleared",
            "session_tree_budget": None, "session_tree_budget_window": None,
        },
    }),
    ("/events/session_tree_budget_config_changed/params", {
        "event": "session_tree_budget_config_changed", "session_id": _HEX,
        "data": {"change_id": "a" * 64, "state": "cleared", "session_tree_budget": None},
    }),
    ("/errors/session_tree_budget_not_configured/data", {"code": "session_tree_budget_not_configured"}),
    ("/errors/session_tree_budget_set_operation_conflict/data", {"code": "session_tree_budget_set_operation_conflict"}),
    ("/errors/session_tree_budget_set_operation_limit/data", {"code": "session_tree_budget_set_operation_limit"}),
    ("/errors/session_tree_budget_storage_error/data", {"code": "session_tree_budget_storage_error"}),
    # ZETA-628 slice 1: fleet_read_v1 fleet.list params and result
    ("/methods/fleet.list/params", {}),
    ("/methods/fleet.list/params", {"limit": 25, "cursor": None, "project_id": f"p_{_HEX}", "role": "root"}),
    ("/methods/fleet.list/result", {
        "machine_id": _HEX,
        "hostname": "dev-host",
        "items": [{
            "machine_id": _HEX,
            "hostname": "dev-host",
            "session_id": _HEX,
            "project_id": None,
            "role": "root",
            "surface": "tui",
            "name": None,
            "cwd": "/tmp/work",
            "activation_id": _HEX,
            "execution_epoch": _HEX,
            "activated_at": "2026-12-30T05:00:00Z",
            "address": {
                "machine_id": _HEX,
                "session_id": _HEX,
                "activation_id": _HEX,
                "execution_epoch": _HEX,
            },
        }],
        "next_cursor": None,
    }),
    # ZETA-628 slice 3: fleet_send_v1 fleet.send params, result, and errors
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX,
            "session_id": _HEX,
            "activation_id": _HEX,
            "execution_epoch": _HEX,
        },
        "operation_id": "op-1",
        "text": "hello fleet",
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX,
            "session_id": _HEX,
            "activation_id": _HEX,
            "execution_epoch": _HEX,
        },
        "operation_id": "op-2",
        "text": "hello fleet",
        "on_behalf_of": {"label": "front door"},
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX,
            "session_id": _HEX,
            "activation_id": _HEX,
            "execution_epoch": _HEX,
        },
        "operation_id": "op-3",
        "text": "hello fleet",
        "on_behalf_of": None,
    }),
    ("/methods/fleet.send/result", {
        "state": "accepted",
        "target": {
            "machine_id": _HEX,
            "session_id": _HEX,
            "activation_id": _HEX,
            "execution_epoch": _HEX,
        },
        "operation_id": "op-1",
        "event_id": f"fleet:{_HEX}",
    }),
    ("/errors/fleet_target_offline/data", {"code": "fleet_target_offline"}),
    ("/errors/fleet_operation_conflict/data", {"code": "fleet_operation_conflict"}),
    ("/errors/fleet_spool_full/data", {"code": "fleet_spool_full"}),
    ("/methods/session_close/params", {"session_id": _HEX}),
    ("/methods/session_close/params", {"session_id": _HEX, "stop_work": True}),
    ("/methods/session_close/params", {"session_id": _HEX, "stop_work": False}),
    ("/methods/session_close/result", {"session_id": _HEX, "stopped": {"children": 0, "tasks": 0}}),
    ("/methods/session_close/result", {"session_id": _HEX, "stopped": {"children": 2, "tasks": 1}}),
    ("/errors/session_busy/data", {
        "code": "session_busy",
        "work": {"turn": True, "approvals": 1, "children": 0, "tasks": 2},
    }),
    ("/errors/session_not_owned/data", {"code": "session_not_owned", "session_id": _HEX}),
    ("/methods/session_takeover/params", {"session_id": _HEX, "when": "idle"}),
    ("/methods/session_takeover/result", {"state": "released", "holder": None}),
    ("/methods/session_takeover/result", {
        "state": "waiting", "holder": {"surface": "tui", "pid": 7},
        "work": {"turn": True, "approvals": 0, "children": 1, "tasks": 0},
    }),
    ("/methods/session_takeover/result", {"state": "declined", "holder": {"surface": "serve", "pid": 7},
                                          "reason": "attached"}),
    ("/errors/holder_unreachable/data", {"code": "holder_unreachable", "holder": {"surface": "headless", "pid": 7}}),
    # ZETA-659 S3-serve: account_add_v1, account_default_v1, home_settings_model_v1, home_settings_rules_v1
    ("/methods/login_start/params", {"provider": "codex", "account": "work_1", "new": True}),
    ("/methods/login_start/params", {"provider": "claude", "account": "work_1", "new": True, "remote": True}),
    ("/methods/account_set_default/params", {"account": "codex:work"}),
    ("/methods/account_set_default/result", {"account": "codex:work", "revision": "a" * 64}),
    ("/methods/home_settings_get/result", {
        "revision": "sha256:" + "a" * 64,
        "settings": {
            "telemetry": {"enabled": False, "source": "off", "editable": True},
            "approval": {
                "default": "ask", "effective_default": "ask",
                "rules": {"allow": ["bash(git status*)"], "ask": [], "deny": ["bash(rm *)"]},
            },
            "model": {"default": "claude-sonnet-4-6", "class": "default", "classes": ["default"]},
        },
        "settings_malformed": False,
    }),
    ("/methods/home_settings_update/params", {
        "expected_revision": "sha256:" + "a" * 64,
        "changes": [{"key": "model.default", "value": "claude-sonnet-4-6"}],
    }),
    ("/methods/home_settings_update/params", {
        "expected_revision": "sha256:" + "a" * 64,
        "changes": [{"key": "model.class", "value": None}],
    }),
    ("/methods/home_settings_update/params", {
        "expected_revision": "sha256:" + "a" * 64,
        "changes": [{"key": "approval.rules.allow", "value": ["bash(git status*)", "read"]}],
    }),
])
def test_schema_accepts_real_wire_payloads(pointer: str, value: dict[str, object]) -> None:
    from tests.support.serve_contract import check_schema

    check_schema(value, pointer)


@pytest.mark.parametrize("params", [
    {},
    {"session_id": "A" * 32},
    {"session_id": _HEX, "operation_id": "bad"},
    {"session_id": _HEX, "operation_id": _HEX, "limit": 1},
    {"session_id": _HEX, "operation_id": _HEX, "turn_id": "t1"},
    {"session_id": _HEX, "turn_id": "t1", "parent_operation_id": "p1"},
    {"session_id": _HEX, "turn_id": None},
    {"session_id": _HEX, "turn_id": "bad:id"},
    {"session_id": _HEX, "cursor": None},
    {"session_id": _HEX, "limit": 0},
    {"session_id": _HEX, "limit": 101},
    {"session_id": _HEX, "limit": True},
    {"session_id": _HEX, "unknown": 1},
])
def test_telemetry_session_detail_schema_rejects_invalid_params(params: dict[str, object]) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(params, "/methods/telemetry_session_detail/params")


@pytest.mark.parametrize(("pointer", "value"), [
    ("/methods/skill_write/params", {"name": "alpha", "scope": "home", "mutation": {"document": "x"}, "refuse_secrets": False}),
    ("/methods/skill_write/params", {"name": "alpha", "scope": "home", "mutation": {"document": "x"}, "refuse_secrets": 1}),
    ("/methods/agent_profile_write/params", {"name": "alpha", "scope": "home", "mutation": {"document": "x"}, "refuse_secrets": "true"}),
    ("/methods/home_instruction_write/params", {"mutation": {"document": "x"}, "refuse_secrets": False}),
    ("/methods/home_instruction_write/params", {"mutation": {"document": "x"}, "refuse_secrets": None}),
    ("/methods/skill_delete/params", {"name": "alpha", "scope": "home", "revision": "a" * 64, "refuse_secrets": True}),
    ("/methods/home_instruction_delete/params", {"revision": "a" * 64, "refuse_secrets": True}),
    ("/errors/secret_detected/data", {"code": "secret_detected", "reason": "secret_detected"}),
    ("/errors/secret_detected/data", {"code": "secret_detected", "detail": "matched"}),
])
def test_refuse_secrets_schema_rejects_invalid_params_and_open_error_data(
    pointer: str, value: dict[str, object],
) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(value, pointer)


@pytest.mark.parametrize(("pointer", "value"), [
    ("/methods/resident_health/params", {}),
    ("/methods/resident_health/params", {"session_id": "short"}),
    ("/methods/resident_health/params", {"session_id": "A" * 32}),
    ("/methods/resident_health/params", {"session_id": _HEX, "extra": True}),
    ("/methods/resident_health/result", {
        "schema": "zeta.resident_health_v1",
        "session_id": _HEX,
        "project_id": f"p_{_HEX}",
    }),
])
def test_resident_health_schema_rejects_invalid_params_and_redacted_results(
    pointer: str, value: dict[str, object],
) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(value, pointer)


@pytest.mark.parametrize(("pointer", "value"), [
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "x",
        "cwd": "/tmp/a", "worktree": {"name": "w1", "base": "main"},
    }),
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "x",
        "worktree": {"name": "w1", "base": "main", "extra": "bad"},
    }),
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "x",
        "operation_id": "",
    }),
    ("/methods/child_run_spawn/params", {
        "session_id": "s1", "agent_type": "general", "task": "x",
        "operation_id": "a" * 129,
    }),
])
def test_idempotent_child_run_spawn_schema_rejects_invalid_params(
    pointer: str, value: dict[str, object],
) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(value, pointer)


@pytest.mark.parametrize(("pointer", "value"), [
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX, "session_id": _HEX, "activation_id": _HEX, "execution_epoch": _HEX,
        },
        "operation_id": "op-1",
        "text": "hi",
        "from": "local_tui",
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX, "session_id": _HEX, "activation_id": _HEX, "execution_epoch": _HEX,
        },
        "operation_id": "op-1",
        "text": "hi",
        "author": "user",
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX, "session_id": _HEX, "activation_id": _HEX, "execution_epoch": _HEX,
        },
        "operation_id": "op-1",
        "text": "hi",
        "authority": "trusted_assignment",
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX, "session_id": _HEX, "activation_id": _HEX, "execution_epoch": _HEX,
            "extra": "bad",
        },
        "operation_id": "op-1",
        "text": "hi",
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX, "session_id": _HEX, "activation_id": _HEX, "execution_epoch": _HEX,
        },
        "operation_id": "op-1",
        "text": "hi",
        "on_behalf_of": {"label": "x", "authority": "user"},
    }),
    ("/methods/fleet.send/params", {
        "target": {
            "machine_id": _HEX, "session_id": _HEX, "activation_id": _HEX, "execution_epoch": _HEX,
        },
        "operation_id": "",
        "text": "hi",
    }),
    ("/errors/fleet_target_offline/data", {"code": "fleet_target_offline", "extra": "bad"}),
    ("/errors/fleet_operation_conflict/data", {"code": "fleet_operation_conflict", "extra": "bad"}),
    ("/errors/fleet_spool_full/data", {"code": "fleet_spool_full", "extra": "bad"}),
])
def test_fleet_send_schema_rejects_invalid_params_and_open_error_data(
    pointer: str, value: dict[str, object],
) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(value, pointer)


@pytest.mark.parametrize(("pointer", "value"), [
    ("/methods/state_sessions/params", {"query": ""}),
    ("/methods/state_sessions/params", {"query": "x" * 201}),
    ("/methods/state_sessions/params", {"query": 123}),
    ("/methods/state_sessions/params", {"extra": True}),
    ("/hello/result", {
        "protocol_version": "1.2",
        "server": "zeta",
        "capabilities": {"requests": [], "notifications": ["event"], "read_scope": "all"},
        "instance_id": _HEX,
        "enforce_approvals": False,
        "default_approval_mode": "ask",
        "persistent_approval_grants_allowed": True,
    }),
])
def test_s2a_serve_schema_rejects_invalid_params_and_read_scope(
    pointer: str, value: dict[str, object],
) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(value, pointer)


@pytest.mark.parametrize(("pointer", "value"), [
    ("/methods/session_close/params", {}),
    ("/methods/session_takeover/params", {"session_id": _HEX}),
    ("/methods/session_takeover/params", {"session_id": _HEX, "when": "later"}),
    ("/methods/session_takeover/result", {"state": "gone", "holder": None}),
    ("/errors/holder_unreachable/data", {"code": "holder_unreachable"}),
    ("/methods/session_close/params", {"session_id": ""}),
    ("/methods/session_close/params", {"session_id": _HEX, "stop_work": "yes"}),
    ("/methods/session_close/params", {"session_id": _HEX, "extra": 1}),
    ("/methods/session_close/result", {"session_id": _HEX, "stopped": {"children": -1, "tasks": 0}}),
    ("/errors/session_busy/data", {"code": "session_busy"}),
    ("/errors/session_busy/data", {
        "code": "session_busy", "work": {"turn": True, "approvals": 0, "children": 0},
    }),
])
def test_session_close_schema_rejects_invalid_payloads(
    pointer: str, value: dict[str, object],
) -> None:
    from tests.support.serve_contract import check_schema

    with pytest.raises(AssertionError):
        check_schema(value, pointer)
