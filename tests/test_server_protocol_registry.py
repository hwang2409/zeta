from __future__ import annotations

import ast
import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from tests.support.login import isolated_logins
from tests.support.owned import hang_guard
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeContract, validate_frame
from tests.support.server_client import open_serve_tcp, request
from tests.support.sockets import short_socket_path
from tests.test_watch_host_authority import write_watch_home
from zeta.core.slash import create_slash_registry
from zeta.mcp.forms import SessionForms
from zeta.project_registry import ProjectRegistry
from zeta.runtime.loop.idle_compaction import IdleCompaction
from zeta.server.handlers.projects import ProjectRequests
from zeta.server.handlers.registry import RESOLVE, Resolve
from zeta.server.handlers.resources import FAMILIES
from zeta.server.handlers.resources._mcp_auth import MCPAuth
from zeta.server.protocol import (
    Access,
    ErrorDescriptor,
    EventDescriptor,
    FrameCodec,
    MethodDescriptor,
    ProtocolError,
    SlashErrorCodeDescriptor,
    SlashResultKindDescriptor,
    served_methods,
)
from zeta.server.resource_protocol import collect_families
from zeta.server.server import ZetaServer
from zeta.server.session_visibility import ReadScope
from zeta.skills import SkillCatalog
from zeta.web_devices import WebDevices

ROOT = Path(__file__).parents[1]
PROTOCOL_DOC = ROOT / "docs" / "serve-protocol.md"
PROTOCOL_MODULE = ROOT / "src/zeta/server/protocol.py"
PROTOCOL_SOURCES = (ROOT / "src/zeta/server", ROOT / "src/zeta/protocol")
RAW_FRAME_BUILDERS = {
    "_bounded_json",
    "_error_notification",
    "_json_bytes",
    "_minimal_error",
}


def _section(document: str, heading: str, next_heading: str) -> str:
    return document.split(heading, 1)[1].split(next_heading, 1)[0]


def _documented_slash_result_kinds(document: str) -> set[str]:
    section = _section(
        document,
        "Returns a `kind` discriminator:",
        "The shared slash registry",
    )
    return set(re.findall(r"^  - `([a-z_]+)`:", section, re.MULTILINE))


def _documented_slash_error_codes(document: str) -> set[str]:
    section = _section(
        document,
        "Structured slash error codes are:",
        "The shared slash registry",
    )
    return set(re.findall(r"^\| `([a-z_]+)` \|", section, re.MULTILINE))


# Each key is either a legacy method or feature:method for a resource method.
_EXPECTED_OWNERSHIP = {
    Resolve.OWNED: """
        attention_form_v1:attention_form
        notification_context_v1:notification_context_register
        new_session resume send steer delete_session send_images slash_list account_list
        account_logout account_refresh account_switch login_start login_cancel run_work_list
        child_run_send
        account_list_idle_v1:account_list account_list_idle_v1:login_start
        account_default_v1:account_set_default
        child_run_control_v1:child_run_spawn child_run_control_v1:child_run_cancel
        home_settings_v1:home_settings_update library_write_v1:skill_write
        library_write_v1:skill_delete library_write_v1:agent_profile_write
        library_write_v1:agent_profile_delete
        home_instruction_v1:home_instruction_write
        home_instruction_v1:home_instruction_delete
        home_instruction_v1:home_instruction_refresh
        mcp_management_v1:mcp_server_add mcp_management_v1:mcp_server_remove
        mcp_management_v1:mcp_server_set_enabled mcp_management_v1:mcp_server_set_trusted
        mcp_management_v1:mcp_server_test mcp_management_v1:mcp_auth_start
        mcp_management_v1:mcp_auth_cancel mcp_management_v1:mcp_auth_logout
        mcp_auth_complete_v1:mcp_auth_complete
        project_writes_v1:project_memory_update project_writes_v1:project_inbox_send
        project_init_v1:project_init openai_account_import_v1:account_import_key login_callback_submit_v1:login_complete
        session_tree_budget_set_v1:session_tree_budget_set
        session_compact_v1:session_compact upgrade_v1:upgrade_apply
        session_close_v1:session_close
        session_takeover_v1:session_takeover
        watch_v1:watch
        durable_roles_v1:role_open durable_roles_v1:role_release durable_roles_v1:lane_mutate
        web_devices_v1:device_pair_start web_devices_v1:device_revoke
    """,
    Resolve.OBSERVER_VIEW: """
        status content_read model_catalog session_settings delivery_status session_grants
        library_read_v1:skill_catalog library_read_v1:skill_read
        library_read_v1:agent_profile_catalog library_read_v1:agent_profile_read
        home_instruction_v1:home_instruction_read
        mcp_management_v1:mcp_server_list session_history_read_v1:session_history_read
    """,
    Resolve.INTERACTION_JOIN: "shared_session_interaction:session_interaction_join",
    Resolve.SELECTED: """
        session_tree session_history session_history_and_subscribe
        child_run_history child_run_events path_complete child_run_list
    """,
    Resolve.OWNED_FIRST: """
        approve deny abort rename_session repair_transcript switch_branch
        fork_message set_settings set_compaction slash_run
        clear_steering revoke_session_grants background_task_cancel
        mcp_refresh_tools
    """,
    Resolve.NONE: """
        list_sessions login_status login_providers ping list_projects
        project_show project_memory_log project_inbox state_sessions
        state_session state_agents state_background_tasks state_catalog
        state_projects state_memory state_memory_detail state_inbox
        state_inbox_detail state_attention state_settings state_accounts
        state_storage state_retention telemetry_status telemetry_sessions
        telemetry_trace telemetry_overview telemetry_models telemetry_tools
        telemetry_errors telemetry_series telemetry_agent_tree
        telemetry_session_detail
        agent_run_catalog_v1:agent_run_catalog home_settings_v1:home_settings_get
        mcp_management_v1:mcp_auth_status process_status_v1:process_status
        resident_health_v1:resident_health resume_candidates_v1:resume_candidates usage_read_v1:usage_query
        upgrade_v1:upgrade_plan upgrade_v1:upgrade_status
        fleet_read_v1:fleet.list fleet_read_v1:fleet.brief
        fleet_send_v1:fleet.send
        account_pool_v1:account_pool_status
        web_devices_v1:device_pair_complete web_devices_v1:device_list
        telemetry_content_v1:telemetry_operation_evidence telemetry_content_v1:telemetry_content
        durable_roles_v1:state_roles durable_roles_v1:state_lanes
        folder_complete_v1:folder_complete
    """,
}


def test_only_the_interaction_join_can_select_an_exact_controller_write_target() -> None:
    from dataclasses import replace

    from zeta.server.handlers.registry import _valid_resolve_policy

    joins = [item for item in served_methods() if item.wire == "session_interaction_join"]
    [join] = joins
    assert _valid_resolve_policy(join, Resolve.INTERACTION_JOIN)
    assert not _valid_resolve_policy(join, Resolve.OWNED)
    unrelated = replace(join, wire="other_controller_write")
    assert not _valid_resolve_policy(unrelated, Resolve.INTERACTION_JOIN)
    assert _valid_resolve_policy(unrelated, Resolve.OWNED)


def test_request_ownership_is_exhaustive() -> None:
    expected = [
        (key, policy)
        for policy, methods in _EXPECTED_OWNERSHIP.items()
        for key in methods.split()
    ]
    actual = {
        key.wire if isinstance(key, MethodDescriptor) else ":".join(key): policy
        for key, policy in RESOLVE.items()
    }
    assert len(expected) == len(dict(expected)), "each method must have exactly one owner"
    assert actual == dict(expected)
    assert MethodDescriptor.PROJECT_INBOX.access is Access.CONTROLLER_READ

    server_root = PROTOCOL_MODULE.parent
    sources = {path.relative_to(server_root).as_posix(): ast.parse(path.read_text())
               for path in server_root.rglob("*.py")}
    accesses = {"attached": [], "selected": []}

    def scan(node, path, scope=()):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        if isinstance(node, ast.Attribute) and node.attr in accesses and (
            isinstance(node.value, ast.Attribute) and node.value.attr == "controllers"
        ):
            accesses[node.attr].append((path, ".".join(scope)))
        for child in ast.iter_child_nodes(node):
            scan(child, path, scope)

    for path, tree in sources.items():
        scan(tree, path)
    assert sorted(accesses["attached"]) == sorted([
        ("server.py", "ZetaServer.controls"),  # legacy attached + parked iteration
        ("server.py", "ZetaServer.new_pair"),  # legacy path without an explicit source
        ("server.py", "ZetaServer.attach"),  # legacy attached/parked swap
        ("server.py", "ZetaServer.start"),  # bootstrap project registry probe
        ("server.py", "ZetaServer.start"),  # bootstrap launch scope capture
    ])
    assert sorted(accesses["selected"]) == sorted([
        ("connections.py", "ConnectionRegistry.read_tree"),  # session_tree
        ("connections.py", "ConnectionRegistry.read_history"),  # session_history
        ("session_replay/__init__.py", "join_history_and_subscribe"),
        ("connections.py", "ConnectionRegistry.read_child_run_history"),
        ("handlers/registry.py", "child_run_events"),
        ("handlers/registry.py", "path_complete"),
        ("handlers/registry.py", "child_run_list"),
    ])
    client = next(node for node in sources["server.py"].body
                  if isinstance(node, ast.ClassDef) and node.name == "_Client")
    assert not any(isinstance(node, ast.Attribute) and node.attr == "projects"
                   and isinstance(node.value, ast.Name) and node.value.id == "self"
                   for node in ast.walk(client))
    assert not any(isinstance(node, ast.Attribute) and node.attr in {"runtime", "codec"}
                   for node in ast.walk(sources["handlers/projects.py"]))


_REVISION = "0" * 64
_MCP_OWNER = "zeta.mcp.management.MCPManagementService"
# Valid inputs and the owner entry point each registered method must reach.
_OWNER_FAILURE_CASES = {
    "attention_form": (
        "zeta.mcp.forms.SessionForms.detail",
        {"session_id": "test-session", "id": "0" * 32, "operation": "detail"},
    ),
    "notification_context_register": (
        "zeta.core.store.notification_context.NotificationContextRegistry.register",
        {"session_id": "test-session", "work": {"kind": "child_run", "id": "test-session:1"},
         "context": {"data": None}, "correlation_key": "test"},
    ),
    "session_interaction_join": ("zeta.server.session_replay.join_interaction", {"session_id": "session"}),
    "home_settings_get": ("zeta.config.home_settings.get", {}),
    "home_settings_update": ("zeta.config.home_settings.update", {
        "expected_revision": f"sha256:{_REVISION}", "changes": [{"key": "telemetry.enabled", "value": True}],
    }),
    "agent_run_catalog": ("zeta.server.handlers.resources._agent_run_catalog.read_page", {}),
    "child_run_spawn": ("zeta.agent.runner.spawn_child", {
        "session_id": "test-session", "agent_type": "worker", "task": "test task",
    }),
    "child_run_cancel": ("zeta.agent.child_run_owner.cancel_child_run", {
        "session_id": "test-session", "run_id": "test-run",
    }),
    "skill_catalog": ("zeta.skills.catalog.discover_session_skills", {}),
    "skill_read": ("zeta.skills.catalog.discover_session_skills", {"name": "test", "scope": "effective"}),
    "agent_profile_catalog": ("zeta.skills.agent_catalog.discover_session_agents", {}),
    "agent_profile_read": (
        "zeta.skills.agent_catalog.discover_session_agents", {"name": "test", "scope": "effective"},
    ),
    "skill_write": ("zeta.skills.resource_store.write", {"name": "test", "scope": "home", "mutation": {"document": "x"}}),
    "skill_delete": ("zeta.skills.resource_store.delete", {"name": "test", "scope": "home", "revision": _REVISION}),
    "agent_profile_write": (
        "zeta.skills.resource_store.write", {"name": "test", "scope": "project", "mutation": {"document": "x"}},
    ),
    "agent_profile_delete": (
        "zeta.skills.resource_store.delete", {"name": "test", "scope": "project", "revision": _REVISION},
    ),
    "home_instruction_read": ("zeta.config.home_instruction.read", {}),
    "home_instruction_write": (
        "zeta.config.home_instruction.write", {"mutation": {"document": "x"}},
    ),
    "home_instruction_delete": (
        "zeta.config.home_instruction.delete", {"revision": _REVISION},
    ),
    "home_instruction_refresh": (
        "zeta.server.handlers.resources.home_instruction.refresh_resident_home_instruction",
        {"session_id": "test-session"},
    ),
    "project_init": ("zeta.project_registry.ProjectRegistry.find_for_directory", {"directory": "/tmp"}),
    "session_history_read": ("zeta.server.handlers.resources.session_read._read", {"session_id": "other-session"}),
    "mcp_server_list": (f"{_MCP_OWNER}.read_disk", {}),
    "mcp_server_add": (f"{_MCP_OWNER}.add", {
        "revision": _REVISION, "mutation": {"name": "test", "scope": "user", "command": "test"},
    }),
    "mcp_server_remove": (f"{_MCP_OWNER}.remove", {
        "revision": _REVISION, "mutation": {"name": "test", "scope": "user"},
    }),
    "mcp_server_set_enabled": (f"{_MCP_OWNER}.set_enabled", {
        "revision": _REVISION, "mutation": {"name": "test", "scope": "user", "enabled": False},
    }),
    "mcp_server_set_trusted": (f"{_MCP_OWNER}.set_trusted", {
        "revision": _REVISION, "mutation": {"name": "test", "trusted": True},
    }),
    "mcp_server_test": (f"{_MCP_OWNER}.test", {"name": "test"}),
    "mcp_auth_start": (f"{_MCP_OWNER}.connectable_target", {"name": "test"}),
    "mcp_auth_status": ("zeta.server.handlers.resources._mcp_auth.MCPAuth.status", {"name": "test"}),
    "mcp_auth_cancel": ("zeta.server.handlers.resources._mcp_auth.MCPAuth.cancel", {"name": "test"}),
    "mcp_auth_logout": (f"{_MCP_OWNER}.logout", {"name": "test"}),
    "mcp_auth_complete": (
        "zeta.server.handlers.resources._mcp_auth.MCPAuth.complete", {"name": "test", "callback_url": "x"},
    ),
    "account_list": ("zeta.accounts.AccountStore.catalog_snapshot", {}),
    "account_import_key": ("zeta.accounts.login.import_openai_key", {
        "provider": "openai", "account": "test", "key": "fixture-key",
    }),
    "process_status": ("zeta.server.handlers.resources.process_status.read_process_status", {}),
    "resident_health": (
        "zeta.server.handlers.resources.resident_health.read_resident_health",
        {"session_id": "0" * 32},
    ),
    "fleet.list": (
        "zeta.server.handlers.resources.fleet.read_fleet_list_page",
        {},
    ),
    "fleet.brief": (
        "zeta.server.handlers.resources.fleet.read_fleet_brief_page",
        {"root": {
            "machine_id": "0" * 32, "session_id": "0" * 32,
            "activation_id": "1" * 32, "execution_epoch": "2" * 32,
        }},
    ),
    "fleet.send": (
        "zeta.server.handlers.resources.fleet.send.accept_fleet_send",
        {
            "target": {
                "machine_id": "0" * 32,
                "session_id": "0" * 32,
                "activation_id": "1" * 32,
                "execution_epoch": "2" * 32,
            },
            "operation_id": "op-1",
            "text": "hello",
        },
    ),
    "telemetry_operation_evidence": (
        "zeta.server.session_visibility.require_session_visible",
        {"session_id": "0" * 32, "operation_id": "1" * 32},
    ),
    "telemetry_content": (
        "zeta.server.session_visibility.require_session_visible",
        {"session_id": "0" * 32, "operation_id": "1" * 32, "relation": "request", "series_id": "call_x"},
    ),
    "login_start": ("zeta.server.login.Logins.login_start", {"provider": "claude"}),
    "login_complete": ("zeta.server.login.Logins.login_complete", {"provider": "claude", "callback_url": "x"}),
    "project_memory_update": ("zeta.project_registry.ProjectRegistry.show_project", {
        "project_id": "test-project", "revision": _REVISION,
        "mutation": {"format": 1, "op": "set", "file": "brief.md", "content": "test"},
    }),
    "project_inbox_send": ("zeta.project_registry.ProjectRegistry.show_project", {
        "project_id": "test-project",
        "mutation": {"kind": "question", "title": "test", "body": "test", "delivery_id": "test-delivery"},
    }),
    "session_tree_budget_set": (
        "zeta.server.handlers.resources.session_tree_budget._execute_set_budget",
        {"session_id": "0" * 32, "operation_id": "op-1", "budget": None},
    ),
    "session_compact": (
        "zeta.runtime.loop.idle_compaction.IdleCompaction.request", {"session_id": "test-session"},
    ),
    "watch": ("zeta.watch.reader.list_watches", {"session_id": "test-session", "action": "list"}),
    "resume_candidates": ("zeta.server.handlers.resources.resume_candidates.read_candidates", {}),
    "usage_query": ("zeta.server.handlers.usage.query_usage", {"by": "model"}),
    "role_open": ("zeta.server.handlers.roles._launch_project", {"role_id": "a" * 32}),
    "state_roles": ("zeta.server.handlers.roles._hosted_roots", {}),
    "role_release": ("zeta.server.handlers.roles._role_id", {"role_id": "a" * 32, "root_id": "b" * 32}),
    "state_lanes": ("zeta.server.handlers.roles._launch_project", {}),
    "lane_mutate": ("zeta.server.handlers.roles._launch_project", {"action": "skip", "lane_id": "a" * 32}),
    "account_pool_status": ("zeta.accounts.pool.AccountPool.status", {}),
    "account_set_default": ("zeta.accounts.selection.set_default_account", {"account": "codex:work"}),
    "device_pair_complete": ("zeta.web_devices.WebDevices.pair_complete", {"label": "phone"}),
    "device_pair_start": ("zeta.web_devices.WebDevices.pair_start", {}),
    "device_list": ("zeta.web_devices.WebDevices.devices", {}),
    "device_revoke": ("zeta.web_devices.WebDevices.revoke", {"all": True}),
    "upgrade_plan": ("zeta.upgrade.coordinator.plan", {}),
    "upgrade_status": ("zeta.upgrade.coordinator.status", {}),
    "upgrade_apply": ("zeta.upgrade.coordinator.plan", {"target": "a" * 40}),
    "folder_complete": ("zeta.core.commands.path_completion.complete_folders", {"text": "~/"}),
    "session_close": ("zeta.server.handlers.session_close.close_owned_session", {"session_id": "test-session"}),
    "session_takeover": ("zeta.server.session_visibility.require_session_visible", {
        "session_id": "test-session", "when": "now",
    }),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("method", [method.wire for family in FAMILIES for method in family.METHODS])
async def test_collected_resource_handler_closes_unexpected_errors(method: str, tmp_path: Path) -> None:
    assert method in _OWNER_FAILURE_CASES, f"add an owner failure case for {method}"
    target, params = _OWNER_FAILURE_CASES[method]
    handler = next(descriptor.handler for descriptor in collect_families() if descriptor.wire == method)

    async def run_blocking(call):
        return call()

    async def run_read(_client, call, _controller, *, fence):
        return await run_blocking(call)

    async def refresh_home_settings():
        from zeta.config import home_settings

        return await run_blocking(lambda: home_settings.get(tmp_path))

    registry = ProjectRegistry.for_state_read(tmp_path / "projects", 0)
    manager = SimpleNamespace(project_registry=registry)
    client = SimpleNamespace(
        role="controller",
        # web_devices_v1: a pairing connection reaches device_pair_complete; the others ignore the role
        max_role="pairing", device_id=None, pairing_code="0" * 64,
        peer_closed=lambda: False,
        features=frozenset(),
        connections=SimpleNamespace(
            run_blocking=run_blocking, run_read=run_read, peer_gone=lambda _client: asyncio.sleep(hang_guard()),
        ),
        logins=isolated_logins(tmp_path),
        mcp_auth_owner=None,
        server=SimpleNamespace(
            home=tmp_path, _mcp_auth=MCPAuth(),
            controllers=SimpleNamespace(require_current=lambda *_args: None, resident=lambda _session_id: None),
            refresh_home_settings=refresh_home_settings, commit_home_settings=run_blocking,
            projects=ProjectRequests(home=tmp_path, manager=manager, registry=registry),
            manager=manager, read_scope=lambda: ReadScope("test-project"),
            web_devices=WebDevices(tmp_path), _websocket=None,
        ),
    )
    controller = SimpleNamespace(
        is_current_binding=lambda _client: True,
        runtime=SimpleNamespace(
            opened=SimpleNamespace(store=object(), metadata=SimpleNamespace(project_id="test-project", cwd=tmp_path)),
            project_dir=tmp_path, session_id="test-session", attachment_generation=0,
            manager=manager, launch_scope=ReadScope("test-project"),
            state=SimpleNamespace(home_instruction_revision=None),
            loop=SimpleNamespace(
                _mcp_project_dir_value=tmp_path,
                tool_registry=SimpleNamespace(mcp_forms=SessionForms()),
                idle_compaction=IdleCompaction.__new__(IdleCompaction),
                store=SimpleNamespace(session_id="test-session"),
            ),
        ),
        control=SimpleNamespace(
            _reject_if_unhealthy=lambda: None,
            client_turn_detached=lambda: False,
            state_change_busy=lambda: False,
        ),
    )
    failure = RuntimeError("unexpected test exception at /private/test-config with test-secret-canary")
    with patch(target, side_effect=failure) as owner:
        if method == "attention_form":
            # This handler fixture bypasses hello and the lifecycle commit. Model
            # their committed result only after checking the closed paths.
            client.features = frozenset({"attention_form_v1"})
            for attachment in (None, SessionForms()):
                client._attention_forms = attachment
                with pytest.raises(ProtocolError) as refused:
                    await handler(client, 7, params, controller)
                assert refused.value.descriptor is ErrorDescriptor.NO_ACTIVE_SESSION
            # test-contract: seam prove denied requests never reached the owner
            owner.assert_not_called()
            client._attention_forms = controller.runtime.loop.tool_registry.mcp_forms
        if method in ("fleet.send", "fleet.brief"):
            # fleet.send is served only on fleet_controller connections; fleet.brief
            # checks session visibility first on every other connection.
            client.role = "fleet_controller"

        with pytest.raises(ProtocolError) as caught:
            await handler(client, 7, params, controller)
        # test-contract: seam prove the injected failure came from the owner, not adapter setup
        assert owner.call_count == 1, f"{method} did not reach its owner"

    error = caught.value
    assert json.loads(FrameCodec().error_response(7, error.descriptor, error.message, error.data)) == {
        "jsonrpc": "2.0",
        "id": 7,
        "error": {"code": -32000, "message": "unexpected server or storage failure"},
    }, f"{method} must return the fixed internal error for unexpected owner failures"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
async def test_observer_access_uses_shared_dispatch_table(transport: str, tmp_path: Path) -> None:
    contract = await ServeContract.start(tmp_path / transport, transport)  # type: ignore[arg-type]
    controller = observer = None
    try:
        controller = await contract.connect("controller")
        hello = await controller.request("controller-hello", "hello", {"protocol_version": "1.2"})
        assert "new_session" in hello["result"]["capabilities"]["requests"]
        controller_reply = await controller.request(
            "controller-new-session", "new_session", {"provider": "codex"}
        )
        assert "result" in controller_reply
        observer = await contract.connect("observer")
        await observer.request(
            "observer-hello",
            "hello",
            {"protocol_version": "1.2", "role": "observer", "features": ["serve_observers"]},
        )
        reply = await observer.request("observer-new-session", "new_session")
        assert reply["error"] == {
            "code": -32008,
            "message": "method is unavailable to read-only observers",
            "data": {"code": "observer_read_only", "method": "new_session"},
        }
    finally:
        await contract.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
async def test_every_observer_request_has_transport_parity(
    transport: str, tmp_path: Path
) -> None:
    contract = await ServeContract.start(tmp_path / transport, transport)  # type: ignore[arg-type]
    features = [
        "serve_observers",
        "content_read",
        "ping",
        "delivery_id",
        "session_grants",
    ]
    try:
        controller = await contract.connect("controller")
        await controller.request(
            "controller-hello",
            "hello",
            {"protocol_version": "1.2", "features": features},
        )
        observer = await contract.connect("observer")
        await observer.request(
            "observer-hello",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": features,
            },
        )
        idle_status = await observer.request("observer-idle-status", "status")
        assert idle_status["result"] == {
            "session": None,
            "state": "idle",
            "explicit_finish": False,
            "max_agent_depth": 3,
            "pending_approvals": [],
            "usage": {},
            "compaction_markers": 0,
        }
        created = await controller.request(
            "controller-new-session", "new_session", {"provider": "codex"}
        )
        session_id = created["result"]["session"]["session_id"]

        listing = await observer.request("observer-list", "list_sessions")
        controller_listing = await controller.request(
            "controller-list", "list_sessions"
        )
        assert listing["result"] == controller_listing["result"]

        status = await observer.request(
            "observer-status",
            "status",
            {"include_connection_setup_counts": True},
        )
        assert set(status["result"]) == {
            "compaction_markers",
            "explicit_finish",
            "max_agent_depth",
            "pending_approvals",
            "project_context_health",
            "session",
            "state",
            "usage",
        }
        assert status["result"]["session"]["session_id"] == session_id

        tree = await observer.request(
            "observer-tree", "session_tree", {"session_id": session_id}
        )
        assert tree["result"] == {"branches": []}
        history = await observer.request(
            "observer-history", "session_history", {"session_id": session_id}
        )
        assert history["result"] == {"messages": [], "next_offset": None}
        content = await observer.request(
            "observer-content", "content_read", {"handle": "missing"}
        )
        assert content["error"] == {
            "code": -32012,
            "message": "content not found",
            "data": {"code": "content_not_found"},
        }

        catalog = await observer.request("observer-catalog", "model_catalog")
        controller_catalog = await controller.request(
            "controller-catalog", "model_catalog"
        )
        assert catalog["result"] == controller_catalog["result"]
        settings = await observer.request(
            "observer-settings", "session_settings", {"session_id": session_id}
        )
        assert settings["result"] == {
            "model": "gpt-5.6-luna",
            "approval_mode": "ask",
        }
        ping = await observer.request("observer-ping", "ping")
        assert ping["result"] == {"pong": True}
        delivery = await observer.request(
            "observer-delivery",
            "delivery_status",
            {"delivery_id": "missing"},
        )
        assert delivery["result"] == {
            "delivery_id": "missing",
            "status": "unknown",
        }
        grants = await observer.request("observer-grants", "session_grants")
        assert grants["result"] == {
            "session_id": session_id,
            "default": "ask",
            "precedence": ["deny", "ask", "allow", "default"],
            "rules": {"deny": [], "ask": [], "allow": []},
            "session_grants": [],
        }
        denied = await observer.request(
            "observer-new-session", "new_session", {"provider": "codex"}
        )
        assert denied == {
            "jsonrpc": "2.0",
            "id": "observer-new-session",
            "error": {
                "code": -32008,
                "message": "method is unavailable to read-only observers",
                "data": {"code": "observer_read_only", "method": "new_session"},
            },
        }
    finally:
        await contract.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
async def test_real_method_conformance_matrix(transport: str, tmp_path: Path) -> None:
    table = [
        (item.wire, item.since or "1.0", item.feature or "none", item.access.value)
        for item in served_methods()
    ]
    for version, features in (
        ("1.0", []),
        ("1.1", []),
        ("1.1", ["abort_scope", "delivery_id", "ping"]),
        ("1.2", ["abort_scope", "delivery_id", "ping", "serve_observers"]),
    ):
        contract = await ServeContract.start(
            tmp_path / f"{version}-{len(features)}", transport
        )  # type: ignore[arg-type]
        controller = observer = None
        try:
            controller = await contract.connect("controller")
            hello = await controller.request(
                "controller-hello",
                "hello",
                {"protocol_version": version, "features": features},
            )
            advertised = hello["result"]["capabilities"]["requests"]
            expected = [
                name
                for name, since, feature, _access in table
                if (since == "1.0" or version != "1.0")
                and (feature == "none" or feature in features)
            ]
            assert advertised == expected
            observer = await contract.connect("observer")
            observer_hello = await observer.request(
                "observer-hello",
                "hello",
                {"protocol_version": version, "role": "observer", "features": features},
            )
            if "serve_observers" not in features:
                assert observer_hello["error"]["code"] == -32602
                continue
            observer_expected = [
                name
                for name, since, feature, access in table
                if access == "read"
                and (since == "1.0" or version != "1.0")
                and (feature == "none" or feature in features)
            ]
            assert observer_hello["result"]["capabilities"]["requests"] == sorted(
                observer_expected
            )
            for method in ("send", "clear_steering"):
                reply = await observer.request(f"observer-{method}", method)
                assert reply["error"]["code"] == -32008
            for method in ("clear_steering", "delivery_status"):
                reply = await controller.request(f"w4-{method}", method)
                if method == "clear_steering" and "abort_scope" in features:
                    continue
                if method == "delivery_status" and "delivery_id" in features:
                    continue
                assert reply["error"]["code"] == -32601
        finally:
            await contract.close()




def test_builtin_busy_policy_is_explicit_and_read_only() -> None:
    registry = create_slash_registry(skill_catalog=SkillCatalog(()), surface="serve")
    safe = {
        command.name
        for command in registry.builtin_commands
        if command.serve is not None and command.serve.can_run_while_busy("")
    }
    assert safe == {
        "accounts",
        "brief",
        "decisions",
        "fleet",
        "help",
        "inbox",
        "memory",
        "model",
        "project",
        "relay-authority",
        "resident-budget",
        "resident-health",
        "retention",
        "status",
        "upgrade",
        "usage",
        "vim",
    }
    assert all(
        command.serve is not None and command.serve.mutates is not None
        for command in registry.builtin_commands
        if command.name in safe
    )
    assert registry.command_for("memory").serve.can_run_while_busy("")
    assert not registry.command_for("memory").serve.can_run_while_busy("undo")
    assert not registry.command_for("relay-authority").serve.can_run_while_busy("off")
    assert registry.command_for("resident-budget").serve.can_run_while_busy("")
    assert not registry.command_for("resident-budget").serve.can_run_while_busy("enable")
    assert registry.command_for("resident-health").serve.can_run_while_busy("")
    assert registry.command_for("resident-health").serve.can_run_while_busy("0" * 32)
    assert not registry.command_for("plan").serve.can_run_while_busy("")
    assert not registry.command_for("plan").serve.can_run_while_busy("on")
    assert not registry.command_for("plan").serve.can_run_while_busy("write a plan")
    assert not registry.command_for("implement").serve.can_run_while_busy("")





def test_protocol_registry_matches_documented_slash_kinds_and_codes() -> None:
    document = PROTOCOL_DOC.read_text(encoding="utf-8")
    assert _documented_slash_result_kinds(document) == {
        kind.value for kind in SlashResultKindDescriptor
    }, "register and document each slash_run result kind"
    assert _documented_slash_error_codes(document) == {
        code.value for code in SlashErrorCodeDescriptor
    }, "register and document each structured slash_run error code"


def _annotation_name(argument: ast.arg) -> str | None:
    return argument.annotation.id if isinstance(argument.annotation, ast.Name) else None


def _class_methods(
    class_name: str,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(PROTOCOL_MODULE.read_text(encoding="utf-8"))
    class_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return {
        node.name: node
        for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_frame_codec_is_the_typed_error_and_notification_chokepoint() -> None:
    methods = _class_methods("FrameCodec")
    protocol_error_descriptor = _class_methods("ProtocolError")["__init__"].args.args[1]
    error_descriptor = methods["error_response"].args.args[2]
    event_descriptor = methods["notification"].args.args[1]
    assert _annotation_name(protocol_error_descriptor) == "ErrorDescriptor"
    assert _annotation_name(error_descriptor) == "ErrorDescriptor"
    assert _annotation_name(event_descriptor) == "EventDescriptor"
    assert not (
        {name for name in methods if not name.startswith("_")}
        - {
            "parse_request",
            "response",
            "serialized_size",
            "response_size",
            "response_fits",
            "error_response",
            "notification",
            "write",
        }
    ), "FrameCodec has an unreviewed public raw frame builder"


def _wire_keys(mapping: ast.Dict) -> set[str]:
    return {
        key.value
        for key in mapping.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }


def _is_wire_error_or_notification(keys: set[str]) -> bool:
    return "jsonrpc" in keys and bool({"error", "method"} & keys)


def _enum_member(node: ast.AST | None, enum_name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == enum_name
    )


def _event_descriptor_expression(node: ast.AST | None) -> bool:
    return _enum_member(node, "EventDescriptor") or (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr in {"AUXILIARY_WIRE_EVENTS", "STREAM_EVENT_WIRE_EVENTS"}
    )


def _error_descriptor_expression(node: ast.AST | None) -> bool:
    if _enum_member(node, "ErrorDescriptor"):
        return True
    return (
        isinstance(node, ast.IfExp)
        and _error_descriptor_expression(node.body)
        and _error_descriptor_expression(node.orelse)
    )


def _call_argument(call: ast.Call, position: int, keyword: str) -> ast.AST | None:
    if len(call.args) > position:
        return call.args[position]
    return next((item.value for item in call.keywords if item.arg == keyword), None)


class _RawFrameBypassVisitor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.violations: list[str] = []
        self.typed_events: set[str] = set()
        self.derived_events: set[str] = set()
        self.derived_errors: set[str] = set()
        self.protocol_error_aliases = {"ProtocolError"}
        self.mapping_keys: dict[str, set[str]] = {}

    def _add(self, node: ast.AST, reason: str) -> None:
        try:
            label = self.path.relative_to(ROOT)
        except ValueError:
            label = self.path
        self.violations.append(f"{label}:{node.lineno}: {reason}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = (
            self.typed_events,
            self.derived_events,
            self.derived_errors,
            self.protocol_error_aliases,
            self.mapping_keys,
        )
        self.typed_events = {
            argument.arg
            for argument in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
            if _annotation_name(argument) == "EventDescriptor"
        }
        self.derived_events = set()
        self.derived_errors = set()
        self.protocol_error_aliases = {"ProtocolError"}
        self.mapping_keys = {}
        for statement in node.body:
            self.visit(statement)
        (
            self.typed_events,
            self.derived_events,
            self.derived_errors,
            self.protocol_error_aliases,
            self.mapping_keys,
        ) = previous

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._record_assignment(target, node.value)
        self.generic_visit(node.value)

    def _record_assignment(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            self._record_name_assignment(target, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            self._record_sequence_assignment(target, value)
        elif isinstance(target, ast.Subscript):
            self._record_subscript_assignment(target)

    def _record_name_assignment(self, target: ast.Name, value: ast.expr) -> None:
        if isinstance(value, ast.Dict):
            self.mapping_keys[target.id] = _wire_keys(value)
        if isinstance(value, ast.Name) and value.id == "ProtocolError":
            self.protocol_error_aliases.add(target.id)
        if (
            isinstance(value, ast.Call)
            and _call_name(value.func) == "notification_wire_event"
        ) or _event_descriptor_expression(value):
            self.derived_events.add(target.id)
        if _error_descriptor_expression(value):
            self.derived_errors.add(target.id)

    def _record_sequence_assignment(
        self, target: ast.Tuple | ast.List, value: ast.expr
    ) -> None:
        if (
            isinstance(value, ast.Call)
            and _call_name(value.func) == "project_request_error"
            and target.elts
            and isinstance(target.elts[0], ast.Name)
        ):
            self.derived_errors.add(target.elts[0].id)

    def _record_subscript_assignment(self, target: ast.Subscript) -> None:
        if not (
            isinstance(target.value, ast.Name)
            and isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, str)
        ):
            return
        keys = self.mapping_keys.setdefault(target.value.id, set())
        keys.add(target.slice.value)
        if _is_wire_error_or_notification(keys):
            self._add(target, "build error and notification frames through FrameCodec")

    def visit_Compare(self, node: ast.Compare) -> None:
        if (
            self.path.name in {"server.py", "mutation.py"}
            and isinstance(node.left, ast.Name)
            and node.left.id == "method"
        ):
            literals = []
            for item in node.comparators:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    literals.append(item.value)
                elif isinstance(item, ast.Set):
                    literals.extend(
                        value.value
                        for value in item.elts
                        if isinstance(value, ast.Constant)
                        and isinstance(value.value, str)
                    )
            if any(value != "hello" for value in literals):
                self._add(node, "dispatch method names must use MethodDescriptor")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in RAW_FRAME_BUILDERS:
            self._add(node, f"raw frame builder {node.attr} is private to protocol.py")
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        if _is_wire_error_or_notification(_wire_keys(node)):
            self._add(node, "build error and notification frames through FrameCodec")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name == "_Frame":
            self._add(node, "only FrameCodec may construct transport frames")
        self._check_error_call(node, name)
        self._check_event_call(node, name)
        self._check_raw_write(node, name)
        self.generic_visit(node)

    def _check_error_call(self, node: ast.Call, name: str | None) -> None:
        if name not in self.protocol_error_aliases | {"error_response"}:
            return
        position = 0 if name in self.protocol_error_aliases else 1
        descriptor = _call_argument(node, position, "descriptor")
        valid = (
            _error_descriptor_expression(descriptor)
            or (
                isinstance(descriptor, ast.Attribute)
                and descriptor.attr == "descriptor"
            )
            or (
                isinstance(descriptor, ast.Name)
                and descriptor.id in self.derived_errors
            )
        )
        if not valid:
            self._add(node, "error emissions require an ErrorDescriptor member")
        data = _call_argument(node, position + 2, "data")
        if isinstance(data, ast.Name):
            keys = self.mapping_keys.get(data.id, set())
        elif isinstance(data, ast.Dict):
            keys = _wire_keys(data)
        else:
            keys = set()
        if "code" in keys:
            self._add(node, "descriptor data owns the structured error code")

    def _check_event_call(self, node: ast.Call, name: str | None) -> None:
        if name in {"publish_session", "publish_session_event", "publish_connection"}:
            position = 1
        elif name in {"notification", "publish_global", "_notify"}:
            position = 0
        else:
            return
        event = _call_argument(node, position, "event")
        valid = (
            _event_descriptor_expression(event)
            or isinstance(event, ast.Starred)
            or (
                isinstance(event, ast.Name)
                and event.id in self.typed_events | self.derived_events
            )
        )
        if not valid:
            self._add(node, "event emissions require an EventDescriptor member")

    def _check_raw_write(self, node: ast.Call, name: str | None) -> None:
        if not node.args or name not in {"write", "_write", "_write_physical"}:
            return
        argument = node.args[-1]
        raw_bytes = (
            isinstance(argument, ast.Constant)
            and isinstance(argument.value, bytes)
            and b'"jsonrpc"' in argument.value
        )
        raw_mapping = isinstance(argument, ast.Name) and _is_wire_error_or_notification(
            self.mapping_keys.get(argument.id, set())
        )
        receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
        codec_write = name == "write" and (
            isinstance(receiver, ast.Name)
            and receiver.id == "codec"
            or isinstance(receiver, ast.Call)
            and _call_name(receiver.func) == "FrameCodec"
        )
        if raw_mapping or (codec_write and raw_bytes):
            self._add(node, "transport writes require a FrameCodec frame")


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _source_bypasses(source: str) -> list[str]:
    visitor = _RawFrameBypassVisitor(Path("mutation.py"))
    visitor.visit(ast.parse(source))
    return visitor.violations


def _raw_frame_bypasses() -> list[str]:
    violations: list[str] = []
    for source_root in PROTOCOL_SOURCES:
        for path in source_root.rglob("*.py"):
            if path == PROTOCOL_MODULE:
                continue
            visitor = _RawFrameBypassVisitor(path)
            visitor.visit(
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            )
            violations.extend(visitor.violations)
    return violations


class _SlashRegistryBypassVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[str] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if (
                isinstance(target, ast.Name)
                and "EXECUTABLE" in target.id
                and isinstance(node.value, (ast.Set, ast.Call))
            ):
                self.violations.append(
                    f"line {node.lineno}: slash availability belongs in ServeSlash"
                )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if (
            isinstance(node.left, ast.Name)
            and node.left.id == "name"
            and any(
                isinstance(comparator, ast.Constant)
                and isinstance(comparator.value, str)
                for comparator in node.comparators
            )
        ):
            self.violations.append(
                f"line {node.lineno}: slash dispatch belongs in SlashCommand"
            )
        self.generic_visit(node)


def _slash_registry_bypasses(source: str) -> list[str]:
    visitor = _SlashRegistryBypassVisitor()
    visitor.visit(ast.parse(source))
    return visitor.violations


def test_no_serve_slash_allowlist_or_named_dispatch_bypasses_registry() -> None:
    source = (ROOT / "src/zeta/server/slash_commands.py").read_text()
    assert not (violations := _slash_registry_bypasses(source)), "\n".join(violations)


@pytest.mark.parametrize(
    "source",
    (
        'EXECUTABLE_BUILTINS = frozenset({"status", "mcp"})',
        'def run(name):\n    if name == "mcp":\n        return "special"',
    ),
)
def test_slash_registry_gate_rejects_committed_bypass_mutations(source: str) -> None:
    assert _slash_registry_bypasses(source)


@pytest.mark.parametrize(
    "source",
    (
        'def dispatch(method):\n    if method == "ping":\n        return True\n',
        'def dispatch(method):\n    if method in {"approve", "deny"}:\n        return True\n',
    ),
)
def test_static_gate_rejects_raw_method_dispatch_mutations(source: str) -> None:
    assert _source_bypasses(source)


def _is_wire_literal(node: ast.AST | None, wires: set[str]) -> bool:
    return isinstance(node, ast.Constant) and node.value in wires


def _is_descriptor_value(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "MethodDescriptor"
    )


def _dispatch_aliases(tree: ast.AST) -> set[str]:
    aliases = {"method", "wire", "descriptor"}
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)]
    while additions := {
        target.id
        for node in assignments
        if isinstance(node.value, ast.Name) and node.value.id in aliases
        for target in node.targets
        if isinstance(target, ast.Name) and target.id not in aliases
    }:
        aliases.update(additions)
    return aliases


class _DispatchMappingVisitor(ast.NodeVisitor):
    def __init__(
        self,
        path: Path,
        wires: set[str],
        function_names: set[str],
        allowed_table: ast.AST | None,
        aliases: set[str],
    ) -> None:
        self.path = path
        self.wires = wires
        self.function_names = function_names
        self.allowed_table = allowed_table
        self.aliases = aliases
        self.violations: list[str] = []

    def report(self, node: ast.AST, message: str) -> None:
        self.violations.append(
            f"{self.path.relative_to(ROOT)}:{node.lineno}: {message}"
        )

    def visit_Compare(self, node: ast.Compare) -> None:
        values = (node.left, *node.comparators)
        routes = any(
            isinstance(value, ast.Name) and value.id in self.aliases for value in values
        )
        if routes and any(_is_wire_literal(value, self.wires) for value in values):
            self.report(node, "method strings belong in handlers/registry.py")
        if routes and any(_is_descriptor_value(value) for value in values):
            self.report(node, "descriptor branches may not select implementations")
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        values = (
            pattern.value
            for case in node.cases
            for pattern in ast.walk(case.pattern)
            if isinstance(pattern, ast.MatchValue)
        )
        if (
            isinstance(node.subject, ast.Name)
            and node.subject.id in self.aliases
            and any(
                _is_wire_literal(value, self.wires) or _is_descriptor_value(value)
                for value in values
            )
        ):
            self.report(node, "serve methods may not be selected with match")
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        callable_values = any(
            isinstance(value, ast.Lambda)
            or isinstance(value, ast.Name) and value.id in self.function_names
            for value in node.values
        )
        if callable_values and any(
            _is_wire_literal(key, self.wires) for key in node.keys
        ):
            self.report(node, "method strings may not map to callables")
        if (
            callable_values
            and node is not self.allowed_table
            and any(_is_descriptor_value(key) for key in node.keys)
        ):
            self.report(node, "HANDLERS is the only descriptor-to-callable map")
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        if any(
            isinstance(item, ast.Name) and item.id == "MethodDescriptor"
            for generator in node.generators
            for item in ast.walk(generator.iter)
        ):
            self.report(node, "generated descriptor handler maps are forbidden")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Name)
            and node.args[1].id in self.aliases
        ):
            self.report(node, "getattr may not dispatch serve methods")
        self.generic_visit(node)


def _dispatch_mapping_bypasses(sources: dict[Path, str]) -> list[str]:
    wires = {item.wire for item in served_methods()}
    violations: list[str] = []
    for path, source in sources.items():
        tree = ast.parse(source)
        function_names = {
            item.name
            for item in tree.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        allowed_table = next(
            (
                item.value
                for item in tree.body
                if path == ROOT / "src/zeta/server/handlers/registry.py"
                and isinstance(item, ast.AnnAssign)
                and isinstance(item.target, ast.Name)
                and item.target.id == "HANDLERS"
            ),
            None,
        )
        visitor = _DispatchMappingVisitor(
            path, wires, function_names, allowed_table, _dispatch_aliases(tree)
        )
        visitor.visit(tree)
        violations.extend(visitor.violations)
    return violations


def _server_sources() -> dict[Path, str]:
    root = ROOT / "src/zeta/server"
    return {path: path.read_text() for path in root.rglob("*.py")}


def test_one_table_is_the_only_serve_method_dispatch_authority() -> None:
    registry = ROOT / "src/zeta/server/handlers/registry.py"
    tree = ast.parse(registry.read_text())
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            child.parent = parent
    handlers = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "HANDLERS"
    )
    assert isinstance(handlers, ast.Dict)
    names = """
        LIST_SESSIONS NEW_SESSION RESUME SEND STEER APPROVE DENY ABORT STATUS RENAME_SESSION
        DELETE_SESSION REPAIR_TRANSCRIPT SESSION_TREE SESSION_HISTORY SESSION_HISTORY_AND_SUBSCRIBE
        CHILD_RUN_HISTORY CHILD_RUN_EVENTS CONTENT_READ SWITCH_BRANCH FORK_MESSAGE MODEL_CATALOG
        SESSION_SETTINGS SET_SETTINGS SET_COMPACTION SEND_IMAGES PATH_COMPLETE SLASH_LIST SLASH_RUN
        ACCOUNT_LIST ACCOUNT_LOGOUT ACCOUNT_REFRESH ACCOUNT_SWITCH LOGIN_START LOGIN_STATUS
        LOGIN_CANCEL LOGIN_PROVIDERS PING LIST_PROJECTS PROJECT_SHOW
        PROJECT_MEMORY_LOG PROJECT_INBOX CLEAR_STEERING DELIVERY_STATUS SESSION_GRANTS
        REVOKE_SESSION_GRANTS RUN_WORK_LIST BACKGROUND_TASK_CANCEL CHILD_RUN_LIST CHILD_RUN_SEND
        MCP_REFRESH_TOOLS STATE_SESSIONS STATE_SESSION STATE_AGENTS STATE_BACKGROUND_TASKS
        STATE_CATALOG STATE_PROJECTS STATE_MEMORY STATE_MEMORY_DETAIL STATE_INBOX STATE_INBOX_DETAIL
        STATE_ATTENTION STATE_SETTINGS STATE_ACCOUNTS STATE_STORAGE STATE_RETENTION TELEMETRY_STATUS
        TELEMETRY_SESSIONS TELEMETRY_TRACE TELEMETRY_OVERVIEW TELEMETRY_MODELS TELEMETRY_TOOLS
        TELEMETRY_ERRORS TELEMETRY_SERIES TELEMETRY_AGENT_TREE TELEMETRY_SESSION_DETAIL
    """
    legacy = frozenset(names.split())
    message = "add new methods through src/zeta/server/resource_protocol.py and handlers/resources/, not the legacy registry"
    assert {item.name for item in MethodDescriptor} == legacy, message
    assert {ast.unparse(key).removeprefix("MethodDescriptor.") for key in handlers.keys} == legacy, message
    assert len(handlers.keys) == len(legacy), message
    assert all(isinstance(value, ast.Name) for value in handlers.values)
    assert len({value.id for value in handlers.values}) == len(legacy)
    assert not (
        violations := _dispatch_mapping_bypasses(_server_sources())
    ), "\n".join(violations)


@pytest.mark.parametrize(
    ("relative_path", "mutation"),
    (
        ("accounts.py", 'if method == "account_list": pass'),
        ("accounts.py", 'SECOND = {"ping": refresh}'),
        (
            "handlers/registry.py",
            "SECOND = {MethodDescriptor.PING: ping}",
        ),
        (
            "handlers/registry.py",
            "def bypass(descriptor): return ping if descriptor is MethodDescriptor.PING else status",
        ),
        (
            "accounts.py",
            'def bypass(method):\n    route = method\n    if route == "ping":\n        return True',
        ),
    ),
)
def test_dispatch_guard_rejects_production_mutations(
    relative_path: str, mutation: str
) -> None:
    sources = _server_sources()
    path = ROOT / "src/zeta/server" / relative_path
    sources[path] += f"\n{mutation}\n"
    assert _dispatch_mapping_bypasses(sources)


def test_no_code_bypasses_the_typed_frame_codec() -> None:
    assert not (violations := _raw_frame_bypasses()), (
        "error and notification wire frames have one typed chokepoint in "
        "src/zeta/server/protocol.py:\n" + "\n".join(violations)
    )


@pytest.mark.parametrize(
    "source",
    (
        "async def emit(codec, event):\n    await codec.notification(event, 's')\n",
        "async def emit(client):\n    frame = {}\n    frame['jsonrpc'] = '2.0'\n    frame['error'] = {}\n    await client._write(frame)\n",
        'async def emit(codec, writer):\n    await codec.write(writer, b\'{"jsonrpc":"2.0"}\')\n',
        "def emit(code):\n    return ProtocolError(descriptor=code, message='bad')\n",
        "def emit(codec, code):\n    return codec.error_response(request_id=1, descriptor=code, message='bad')\n",
        "def emit(code):\n    error = ProtocolError\n    return error(code, 'bad')\n",
        "def emit(value):\n    data = {'code': value}\n    return ProtocolError(ErrorDescriptor.INVALID_PARAMS, 'bad', data)\n",
    ),
)
def test_static_gate_rejects_committed_bypass_mutations(source: str) -> None:
    assert _source_bypasses(source)


STRUCTURED_ERROR_FIXTURES = (
    (
        ErrorDescriptor.NOTIFICATION_CONTEXT_INVALID,
        "invalid notification context registration",
        {"reason": "depth"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"invalid notification context registration","data":{"code":"notification_context_invalid","reason":"depth"}}}\n',
    ),
    (
        ErrorDescriptor.NOTIFICATION_CONTEXT_TOO_LARGE,
        "notification context is too large",
        {"limit_bytes": 16384, "bytes": 16385},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"notification context is too large","data":{"code":"notification_context_too_large","limit_bytes":16384,"bytes":16385}}}\n',
    ),
    (
        ErrorDescriptor.NOTIFICATION_CONTEXT_WORK_NOT_FOUND,
        "notification context work was not found",
        {"work": {"kind": "child_run", "id": "root:1"}},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32012,"message":"notification context work was not found","data":{"code":"notification_context_work_not_found","work":{"kind":"child_run","id":"root:1"}}}}\n',
    ),
    (
        ErrorDescriptor.NOTIFICATION_CONTEXT_CONFLICT,
        "work already has a different registration",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"work already has a different registration","data":{"code":"notification_context_conflict"}}}\n',
    ),
    (
        ErrorDescriptor.NOTIFICATION_CONTEXT_WORK_RETIRED,
        "notification context work is retired",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"notification context work is retired","data":{"code":"notification_context_work_retired"}}}\n',
    ),
    (
        ErrorDescriptor.NOTIFICATION_CONTEXT_CAPACITY,
        "notification context capacity reached",
        {"limit": 256},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"notification context capacity reached","data":{"code":"notification_context_capacity","limit":256}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_EXTERNAL_HARNESS,
        "external harness child refused: session tree usage budget is configured",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"external harness child refused: session tree usage budget is configured","data":{"code":"session_tree_budget_external_harness"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_CONFLICT,
        "session tree budget limits are immutable",
        {"request_limit": 10, "token_limit": 20, "provider_turn_limit": 30},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session tree budget limits are immutable","data":{"code":"session_tree_budget_conflict","request_limit":10,"token_limit":20,"provider_turn_limit":30}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_WINDOW_CONFLICT,
        "session tree budget configuration is immutable",
        {"session_tree_budget": {"request_limit": 10, "token_limit": 20, "provider_turn_limit": 30},
         "session_tree_budget_window": {"kind": "utc_day", "warning_percents": [70, 90]}},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session tree budget configuration is immutable","data":{"code":"session_tree_budget_window_conflict","session_tree_budget":{"request_limit":10,"token_limit":20,"provider_turn_limit":30},"session_tree_budget_window":{"kind":"utc_day","warning_percents":[70,90]}}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_ENABLE_BUSY,
        "session tree is not idle",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"session tree is not idle","data":{"code":"session_tree_budget_enable_busy"}}}\n',
    ),
    (
        ErrorDescriptor.APPROVAL_MODE_ENFORCED,
        "approval_mode is fixed by enforce_approvals",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"approval_mode is fixed by enforce_approvals","data":{"code":"approval_mode_enforced"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_CONTROLLED,
        "the requested session is controlled by another client; the connection stays open",
        {
            "session_id": "s1",
            "holder": {"client_version": "1.4", "connected_for_ms": 12000},
        },
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32014,"message":"the requested session is controlled by another client; the connection stays open","data":{"code":"session_controlled","session_id":"s1","holder":{"client_version":"1.4","connected_for_ms":12000}}}}\n',
    ),
    (
        ErrorDescriptor.UNATTACHED_IDLE_TIMEOUT,
        "unattached connection idle deadline expired",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32001,"message":"unattached connection idle deadline expired","data":{"code":"unattached_idle_timeout"}}}\n',
    ),
    (
        ErrorDescriptor.STALE_EVENT_SEQUENCE,
        "replay continuity was invalidated",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32009,"message":"replay continuity was invalidated","data":{"code":"stale_event_sequence"}}}\n',
    ),
    (
        ErrorDescriptor.HISTORY_SNAPSHOT_STALE,
        "session history changed",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32009,"message":"session history changed","data":{"code":"stale_history_snapshot"}}}\n',
    ),
    (
        ErrorDescriptor.CONTENT_NOT_FOUND,
        "content not found",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32012,"message":"content not found","data":{"code":"content_not_found"}}}\n',
    ),
    (
        ErrorDescriptor.CHILD_RUN_NOT_FOUND,
        "child run not found",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32012,"message":"child run not found","data":{"code":"child_run_not_found"}}}\n',
    ),
    (
        ErrorDescriptor.CORRUPT_TRANSCRIPT,
        "transcript terminated invalid conversation row at row 2 (session s1)",
        {
            "kind": "invalid_row",
            "row": 2,
            "repairable": True,
            "session_id": "s1",
            "actions": [],
        },
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"transcript terminated invalid conversation row at row 2 (session s1)","data":{"code":"corrupt_transcript","kind":"invalid_row","row":2,"repairable":true,"session_id":"s1","actions":[]}}}\n',
    ),
    (
        ErrorDescriptor.ACTIVE_SESSION,
        "select another session",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"select another session","data":{"code":"active_session"}}}\n',
    ),
    (
        ErrorDescriptor.ACCOUNT_LOCK_TIMEOUT,
        "account lock timeout",
        {"retryable": True},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32008,"message":"account lock timeout","data":{"code":"account_lock_timeout","retryable":true}}}\n',
    ),
    (
        ErrorDescriptor.APPROVAL_PERSISTENCE_FAILED,
        "approval persistence failed",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"approval persistence failed","data":{"code":"approval_persistence_failed"}}}\n',
    ),
    (
        ErrorDescriptor.HOST_BINDING_REQUIRED,
        "session is not attached",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32003,"message":"session is not attached","data":{"code":"host_binding_required"}}}\n',
    ),
    (
        ErrorDescriptor.HOST_CONTEXT_INVALID,
        "host_context must be an object with data and an optional one-line label",
        {"reason": "label"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"host_context must be an object with data and an optional one-line label","data":{"code":"host_context_invalid","reason":"label"}}}\n',
    ),
    (
        ErrorDescriptor.HOST_CONTEXT_TOO_LARGE,
        "host_context exceeds 16384 bytes",
        {"limit_bytes": 16384, "bytes": 16385},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"host_context exceeds 16384 bytes","data":{"code":"host_context_too_large","limit_bytes":16384,"bytes":16385}}}\n',
    ),
    (
        ErrorDescriptor.INVALID_CONTENT_READ,
        "invalid content read",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"invalid content read","data":{"code":"invalid_content_read"}}}\n',
    ),
    (
        ErrorDescriptor.INVALID_SESSION_GRANTS_PARAMS,
        "session_grants takes no params",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"session_grants takes no params","data":{"code":"invalid_session_grants_params"}}}\n',
    ),
    (
        ErrorDescriptor.INVALID_SESSION_GRANTS_REVOKE,
        "invalid revoke_session_grants params",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"invalid revoke_session_grants params","data":{"code":"invalid_session_grants_revoke"}}}\n',
    ),
    (
        ErrorDescriptor.LOGIN_IN_PROGRESS,
        "login is already pending",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"login is already pending","data":{"code":"login_in_progress"}}}\n',
    ),
    (
        ErrorDescriptor.LOGIN_NOT_PENDING,
        "no pending login for this provider",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"no pending login for this provider","data":{"code":"login_not_pending"}}}\n',
    ),
    (
        ErrorDescriptor.LOGIN_CALLBACK_ALREADY_SUBMITTED,
        "a callback was already accepted for this login",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"a callback was already accepted for this login","data":{"code":"login_callback_already_submitted"}}}\n',
    ),
    (
        ErrorDescriptor.MCP_AUTH_NOT_PENDING,
        "no pending MCP authorization for this server on this connection",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"no pending MCP authorization for this server on this connection","data":{"code":"mcp_auth_not_pending"}}}\n',
    ),
    (
        ErrorDescriptor.MCP_AUTH_EXPIRED,
        "the MCP authorization attempt expired",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"the MCP authorization attempt expired","data":{"code":"mcp_auth_expired"}}}\n',
    ),
    (
        ErrorDescriptor.MCP_AUTH_CALLBACK_ALREADY_SUBMITTED,
        "a callback was already accepted for this MCP authorization",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"a callback was already accepted for this MCP authorization","data":{"code":"mcp_auth_callback_already_submitted"}}}\n',
    ),
    (
        ErrorDescriptor.OBSERVER_READ_ONLY,
        "method is unavailable",
        {"method": "send"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32008,"message":"method is unavailable","data":{"code":"observer_read_only","method":"send"}}}\n',
    ),
    (
        ErrorDescriptor.PROJECT_NOT_FOUND,
        "project missing",
        {"project_id": "p1"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"project missing","data":{"code":"project_not_found","project_id":"p1"}}}\n',
    ),
    (
        ErrorDescriptor.PROJECT_REGISTRY_BUSY,
        "project registry busy",
        {"retryable": False},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"project registry busy","data":{"code":"project_registry_busy","retryable":false}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_GRANT_NOT_FOUND,
        "session grant not found",
        {"grant": "bash"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"session grant not found","data":{"code":"session_grant_not_found","grant":"bash"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_ID_AMBIGUOUS,
        "session id 'abcd' is ambiguous; matches: abcd1111, abcd2222; please provide more characters",
        {"session_id": "abcd", "candidates": ["abcd1111", "abcd2222"]},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"session id \'abcd\' is ambiguous; matches: abcd1111, abcd2222; please provide more characters","data":{"code":"session_id_ambiguous","session_id":"abcd","candidates":["abcd1111","abcd2222"]}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_MISMATCH,
        "session is not active",
        {"attached_session_id": "s1", "session_id": "s2"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32003,"message":"session is not active","data":{"code":"session_mismatch","attached_session_id":"s1","session_id":"s2"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_NOT_FOUND,
        "session missing",
        {"session_id": "s1"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"session missing","data":{"code":"session_not_found","session_id":"s1"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_OUT_OF_SCOPE,
        "out of scope",
        {"reason": "session_out_of_scope", "session_id": "s1", "scope_project_id": None},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"out of scope","data":{"code":"session_out_of_scope","reason":"session_out_of_scope","session_id":"s1","scope_project_id":null}}}\n',
    ),
    (
        ErrorDescriptor.MCP_TOOL_REFRESH_FAILED,
        "MCP tool refresh failed",
        {"session_id": "s1", "server": "page", "reason": "request failed"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"MCP tool refresh failed","data":{"code":"mcp_tool_refresh_failed","session_id":"s1","server":"page","reason":"request failed"}}}\n',
    ),
    (
        ErrorDescriptor.TRANSCRIPT_REPAIR_REQUIRES_UPGRADE,
        "transcript repair needs the stored-format upgrade (home epoch 2, needs 4)",
        {"home_epoch": 2, "required_epoch": 4},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32013,"message":"transcript repair needs the stored-format upgrade (home epoch 2, needs 4)","data":{"code":"transcript_repair_requires_upgrade","home_epoch":2,"required_epoch":4}}}\n',
    ),
    (
        ErrorDescriptor.INVALID_TELEMETRY_PARAMS,
        "invalid params",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"invalid params","data":{"code":"invalid_params"}}}\n',
    ),
    (
        ErrorDescriptor.INVALID_STATE_PARAMS,
        "invalid params",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"invalid params","data":{"code":"invalid_params"}}}\n',
    ),
    (
        ErrorDescriptor.STATE_READ_UNAVAILABLE,
        "state unavailable",
        {"retryable": True},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"state unavailable","data":{"code":"state_unavailable","retryable":true}}}\n',
    ),
    (
        ErrorDescriptor.CORRUPT_STATE,
        "stored state is invalid",
        {"resource": "storage-format.json"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"stored state is invalid","data":{"code":"corrupt_state","resource":"storage-format.json"}}}\n',
    ),
    (
        ErrorDescriptor.STALE_STATE_SNAPSHOT,
        "snapshot changed; retry",
        {"retryable": True},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32009,"message":"snapshot changed; retry","data":{"code":"stale_state_snapshot","retryable":true}}}\n',
    ),
    (
        ErrorDescriptor.TRACE_NOT_FOUND,
        "resource not found",
        {"id": "00112233445566778899aabbccddeeff"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"resource not found","data":{"code":"trace_not_found","id":"00112233445566778899aabbccddeeff"}}}\n',
    ),
    (
        ErrorDescriptor.TELEMETRY_OPERATION_NOT_FOUND,
        "resource not found",
        {"operation_id": "11111111111111111111111111111111"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"resource not found","data":{"code":"telemetry_operation_not_found","operation_id":"11111111111111111111111111111111"}}}\n',
    ),
    (
        ErrorDescriptor.TELEMETRY_EVIDENCE_NOT_FOUND,
        "resource not found",
        {"operation_id": "11111111111111111111111111111111", "relation": "output", "series_id": "call_x"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"resource not found","data":{"code":"telemetry_evidence_not_found","operation_id":"11111111111111111111111111111111","relation":"output","series_id":"call_x"}}}\n',
    ),
    (
        ErrorDescriptor.TELEMETRY_OFF,
        "state unavailable",
        {"retryable": True},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"state unavailable","data":{"code":"telemetry_off","retryable":true}}}\n',
    ),
    (
        ErrorDescriptor.TELEMETRY_SCHEMA_MISMATCH,
        "telemetry schema is unsupported",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"telemetry schema is unsupported","data":{"code":"telemetry_schema_mismatch"}}}\n',
    ),
    (
        ErrorDescriptor.RESULT_TOO_LARGE,
        "result exceeds frame limit",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32007,"message":"result exceeds frame limit","data":{"code":"result_too_large"}}}\n',
    ),
    (
        ErrorDescriptor.NEW_SESSION_OPERATION_CONFLICT,
        "session operation request differs",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session operation request differs","data":{"code":"new_session_operation_conflict"}}}\n',
    ),
    (
        ErrorDescriptor.NEW_SESSION_OPERATION_COLLISION,
        "session ID belongs to another generation",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session ID belongs to another generation","data":{"code":"new_session_operation_collision"}}}\n',
    ),
    (
        ErrorDescriptor.NEW_SESSION_OPERATION_IN_PROGRESS,
        "session operation in progress; retry",
        {'retryable': True},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"session operation in progress; retry","data":{"code":"new_session_operation_in_progress","retryable":true}}}\n',
    ),
    (
        ErrorDescriptor.NEW_SESSION_OPERATION_SETTINGS_TOO_LARGE,
        "initial session settings exceed the artifact limit",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"initial session settings exceed the artifact limit","data":{"code":"new_session_operation_settings_too_large"}}}\n',
    ),
    (
        ErrorDescriptor.RESOURCE_BUSY,
        "another process is writing this resource",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"another process is writing this resource","data":{"code":"operation_busy"}}}\n',
    ),
    (
        ErrorDescriptor.CUSTOM_HOME_SETTING,
        "the setting has a custom value that serve does not change",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"the setting has a custom value that serve does not change","data":{"code":"custom_home_setting"}}}\n',
    ),
    (
        ErrorDescriptor.STALE_REVISION,
        "settings.toml changed since the given revision",
        {"current_revision": "sha256:" + "0" * 64},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32009,"message":"settings.toml changed since the given revision","data":{"code":"stale_revision","current_revision":"sha256:0000000000000000000000000000000000000000000000000000000000000000"}}}\n',
    ),
    (
        ErrorDescriptor.SETTINGS_BUSY,
        "another zeta process is writing settings.toml",
        {"retryable": True},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32009,"message":"another zeta process is writing settings.toml","data":{"code":"settings_busy","retryable":true}}}\n',
    ),
    (
        ErrorDescriptor.SETUP_REQUIRED,
        "session setup is required before a session can be created",
        {'reason': 'provider_missing', 'provider': None, 'accounts': [], 'accounts_truncated': False, 'recoveries': [], 'recoveries_truncated': False, 'retryable': False},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session setup is required before a session can be created","data":{"code":"setup_required","reason":"provider_missing","provider":null,"accounts":[],"accounts_truncated":false,"recoveries":[],"recoveries_truncated":false,"retryable":false}}}\n',
    ),
    (
        ErrorDescriptor.HOME_UNSAFE,
        "the zeta or account home is unsafe",
        {'reason': 'home_unsafe', 'action': 'relocate the home', 'kind': 'symlink', 'evidence': {'home_role': 'zeta', 'component_index': 1, 'reason': 'is a symlink; zeta never follows the home itself'}, 'recovery_commands': [], 'provider': None, 'accounts': [], 'accounts_truncated': False, 'recoveries': [], 'recoveries_truncated': False, 'retryable': False},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"the zeta or account home is unsafe","data":{"code":"home_unsafe","reason":"home_unsafe","action":"relocate the home","kind":"symlink","evidence":{"home_role":"zeta","component_index":1,"reason":"is a symlink; zeta never follows the home itself"},"recovery_commands":[],"provider":null,"accounts":[],"accounts_truncated":false,"recoveries":[],"recoveries_truncated":false,"retryable":false}}}\n',
    ),
    (
        ErrorDescriptor.SETTINGS_MALFORMED,
        "settings.toml does not parse or validate",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"settings.toml does not parse or validate","data":{"code":"settings_malformed"}}}\n',
    ),
    (
        ErrorDescriptor.SETTINGS_UNSAFE,
        "settings.toml is a link or not a regular, unshared file",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"settings.toml is a link or not a regular, unshared file","data":{"code":"settings_unsafe"}}}\n',
    ),
    (
        ErrorDescriptor.HOME_INSTRUCTION_UNSAFE,
        "home instruction file is unsafe or invalid",
        {"reason": "unsafe_path"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32000,"message":"home instruction file is unsafe or invalid","data":{"code":"unsafe_path","reason":"unsafe_path"}}}\n',
    ),
    (
        ErrorDescriptor.HOME_INSTRUCTION_REFRESH_BUSY,
        "session is busy and cannot refresh home instructions",
        {"reason": "home_instruction_refresh_busy"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"session is busy and cannot refresh home instructions","data":{"code":"home_instruction_refresh_busy","reason":"home_instruction_refresh_busy"}}}\n',
    ),
    (
        ErrorDescriptor.HOME_INSTRUCTION_NOT_APPLICABLE,
        "session prompt recipe is not eligible for home instruction refresh",
        {"reason": "home_instruction_not_applicable"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session prompt recipe is not eligible for home instruction refresh","data":{"code":"home_instruction_not_applicable","reason":"home_instruction_not_applicable"}}}\n',
    ),
    (
        ErrorDescriptor.TELEMETRY_UNAVAILABLE,
        "telemetry cannot start in this zeta install or environment",
        {"detail": "OpenTelemetry support is not installed; install zeta[otel]"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"telemetry cannot start in this zeta install or environment","data":{"code":"telemetry_unavailable","detail":"OpenTelemetry support is not installed; install zeta[otel]"}}}\n',
    ),
    (
        ErrorDescriptor.SECRET_DETECTED,
        "document looks like it contains a secret",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"document looks like it contains a secret","data":{"code":"secret_detected"}}}\n',
    ),
    (
        ErrorDescriptor.MODEL_UNAVAILABLE,
        "codex:work1 cannot use gpt-x",
        {
            "reason": "model_not_in_accessible_catalog", "model": "gpt-x", "account": "codex:work1",
            "available_models": ["gpt-a"], "available_count": 1, "available_on": [],
            "checked_at": "2026-12-30T09:14:00Z",
        },
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"codex:work1 cannot use gpt-x","data":{"code":"model_unavailable","reason":"model_not_in_accessible_catalog","model":"gpt-x","account":"codex:work1","available_models":["gpt-a"],"available_count":1,"available_on":[],"checked_at":"2026-12-30T09:14:00Z"}}}\n',
    ),
    (
        ErrorDescriptor.UNAUTHORIZED,
        "the method is not allowed for this connection's role",
        {"reason": "unauthorized"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32001,"message":"the method is not allowed for this connection\'s role","data":{"code":"unauthorized","reason":"unauthorized"}}}\n',
    ),
    (
        ErrorDescriptor.DEVICE_CANNOT_PAIR,
        "a device-authenticated connection cannot mint pairing codes",
        {"reason": "device_cannot_pair"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32001,"message":"a device-authenticated connection cannot mint pairing codes","data":{"code":"device_cannot_pair","reason":"device_cannot_pair"}}}\n',
    ),
    (
        ErrorDescriptor.PAIRING_CODE_CONSUMED,
        "the pairing code was already used or expired",
        {"reason": "pairing_code_consumed"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"the pairing code was already used or expired","data":{"code":"pairing_code_consumed","reason":"pairing_code_consumed"}}}\n',
    ),
    (
        ErrorDescriptor.DEVICE_LIMIT,
        "32 devices are already paired",
        {"reason": "device_limit"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"32 devices are already paired","data":{"code":"device_limit","reason":"device_limit"}}}\n',
    ),
    (
        ErrorDescriptor.DEVICE_NOT_FOUND,
        "no paired device has this id",
        {"reason": "device_not_found"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"no paired device has this id","data":{"code":"device_not_found","reason":"device_not_found"}}}\n',
    ),
    (
        ErrorDescriptor.WEB_DEVICES_UNAVAILABLE,
        "the home is below the web-devices storage epoch, or its devices file is refused",
        {"reason": "web_devices_unavailable"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"the home is below the web-devices storage epoch, or its devices file is refused","data":{"code":"web_devices_unavailable","reason":"web_devices_unavailable"}}}\n',
    ),
    (
        ErrorDescriptor.CHILD_RUN_SPAWN_OPERATION_CONFLICT,
        "child spawn operation request differs",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"child spawn operation request differs","data":{"code":"child_run_spawn_operation_conflict"}}}\n',
    ),
    (
        ErrorDescriptor.CHILD_RUN_SPAWN_OPERATION_CAPACITY,
        "child spawn operation capacity reached",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"child spawn operation capacity reached","data":{"code":"child_run_spawn_operation_capacity"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_NOT_CONFIGURED,
        "session tree budget is not configured",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session tree budget is not configured","data":{"code":"session_tree_budget_not_configured"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_SET_OPERATION_CONFLICT,
        "session tree budget operation request differs",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session tree budget operation request differs","data":{"code":"session_tree_budget_set_operation_conflict"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_SET_OPERATION_LIMIT,
        "session tree budget operation limit reached",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"session tree budget operation limit reached","data":{"code":"session_tree_budget_set_operation_limit"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_TREE_BUDGET_STORAGE_ERROR,
        "session tree budget storage failure",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32603,"message":"session tree budget storage failure","data":{"code":"session_tree_budget_storage_error"}}}\n',
    ),
    (
        ErrorDescriptor.WATCH_ACCESS_REFUSED,
        "watch is unavailable to this caller",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32012,"message":"watch is unavailable to this caller","data":{"code":"watch_access_refused"}}}\n',
    ),    (
        ErrorDescriptor.ROLE_BUSY,
        'role_busy: role a is hosted by tui pid 7',
        {'role_id': 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'holder': 'tui pid 7'},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"role_busy: role a is hosted by tui pid 7","data":{"code":"role_busy","role_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","holder":"tui pid 7"}}}\n',
    ),
    (
        ErrorDescriptor.ROLE_CONFLICT,
        'the role changed; reread it and decide again',
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"the role changed; reread it and decide again","data":{"code":"role_conflict"}}}\n',
    ),
    (
        ErrorDescriptor.ROLE_ROOT_SUPERSEDED,
        'this root handed its role to a newer root',
        {'role_id': 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'current_root': 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"this root handed its role to a newer root","data":{"code":"role_root_superseded","role_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","current_root":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}}\n',
    ),
    (
        ErrorDescriptor.FLEET_TARGET_OFFLINE,
        "exact fleet activation is offline or unavailable",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"exact fleet activation is offline or unavailable","data":{"code":"fleet_target_offline"}}}\n',
    ),
    (
        ErrorDescriptor.FLEET_OPERATION_CONFLICT,
        "fleet send operation already has a different target or payload",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"fleet send operation already has a different target or payload","data":{"code":"fleet_operation_conflict"}}}\n',
    ),
    (
        ErrorDescriptor.FLEET_SPOOL_FULL,
        "fleet send spool capacity reached",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32005,"message":"fleet send spool capacity reached","data":{"code":"fleet_spool_full"}}}\n',
    ),
    (
        ErrorDescriptor.FLEET_REMOTE_ROOT,
        "the fleet root is on another machine; read it through that machine's serve",
        None,
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"the fleet root is on another machine; read it through that machine\'s serve","data":{"code":"fleet_remote_root"}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_BUSY,
        "session has active work; pass stop_work: true to close it",
        {"work": {"turn": True, "approvals": 0, "children": 1, "tasks": 2}},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"session has active work; pass stop_work: true to close it","data":{"code":"session_busy","work":{"turn":true,"approvals":0,"children":1,"tasks":2}}}}\n',
    ),
    (
        ErrorDescriptor.SESSION_NOT_OWNED,
        "the session is not attached to or parked by this connection",
        {"session_id": "s1"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32003,"message":"the session is not attached to or parked by this connection","data":{"code":"session_not_owned","session_id":"s1"}}}\n',
    ),
    (
        ErrorDescriptor.HOLDER_UNREACHABLE,
        "the session's holder cannot be asked to release it",
        {"holder": {"surface": "headless", "pid": 7}},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32004,"message":"the session\'s holder cannot be asked to release it","data":{"code":"holder_unreachable","holder":{"surface":"headless","pid":7}}}}\n',
    ),
    (
        ErrorDescriptor.PROFILE_NOT_FOUND,
        "unknown profile 'missing'",
        {"reason": "profile_not_found"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"unknown profile \'missing\'","data":{"code":"profile_not_found","reason":"profile_not_found"}}}\n',
    ),
    (
        ErrorDescriptor.INVALID_PROFILE,
        "external harness profile 'agy-fixture' cannot be used for a root session",
        {"reason": "invalid_profile"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"external harness profile \'agy-fixture\' cannot be used for a root session","data":{"code":"invalid_profile","reason":"invalid_profile"}}}\n',
    ),
    (
        ErrorDescriptor.MODEL_CLASS_NOT_FOUND,
        "unknown model class 'missing'",
        {"reason": "model_class_not_found"},
        b'{"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"unknown model class \'missing\'","data":{"code":"model_class_not_found","reason":"model_class_not_found"}}}\n',
    ),
)


def test_documented_slash_table_matches_shared_registry() -> None:
    document = PROTOCOL_DOC.read_text()
    table = document.split(
        "The shared slash registry has this order and surface availability:", 1
    )[1].split("\n\n", 2)[1]
    documented = []
    for line in table.splitlines()[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|", 2)]
        documented.append(
            (
                cells[0].strip("`"),
                cells[1] == "yes",
                cells[2].replace("`", ""),
            )
        )

    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())
    actual = [
        (command.name, command.serve is not None, command.description)
        for command in registry.builtin_commands
    ]
    assert documented == actual


def test_structured_error_frames_match_pinned_bytes() -> None:
    codec = FrameCodec()
    assert {descriptor for descriptor, _, _, _ in STRUCTURED_ERROR_FIXTURES} == {
        descriptor for descriptor in ErrorDescriptor if descriptor.data_code is not None
    }
    for descriptor, message, fields, origin_main_frame in STRUCTURED_ERROR_FIXTURES:
        assert codec.error_response(7, descriptor, message, fields) == origin_main_frame
        validate_frame(json.loads(origin_main_frame))


def test_registered_protocol_values_match_pinned_bytes() -> None:
    codec = FrameCodec()
    assert (
        codec.notification(
            EventDescriptor.SESSION_GRANTS_CHANGED,
            "s1",
            data={"change": "clear", "changed": ["bash"], "grants": {}},
        )
        == b'{"jsonrpc":"2.0","method":"event","params":{"event":"session_grants_changed","session_id":"s1","data":{"change":"clear","changed":["bash"],"grants":{}}}}\n'
    )
    assert (
        codec.response(
            7,
            {
                "history": [
                    {
                        "id": "row1",
                        "role": "system",
                        "event": EventDescriptor.SERVED_TURN_END,
                        "data": {"turn_id": "turn1", "reason": "completed"},
                    }
                ]
            },
        )
        == b'{"jsonrpc":"2.0","id":7,"result":{"history":[{"id":"row1","role":"system","event":"served_turn_end","data":{"turn_id":"turn1","reason":"completed"}}]}}\n'
    )
    assert (
        codec.response(
            7,
            {
                "kind": SlashResultKindDescriptor.OUTPUT,
                "text": "credential error",
                "credential_store_error": {
                    "code": SlashErrorCodeDescriptor.MCP_CREDENTIAL_STORE,
                    "reason": "invalid_json",
                    "server": "live",
                    "credential_file": "/home/.zeta/mcp-oauth.json",
                    "operation": "load",
                    "recovery": "move_aside_then_auth",
                    "text": "credential error",
                },
            },
        )
        == b'{"jsonrpc":"2.0","id":7,"result":{"kind":"output","text":"credential error","credential_store_error":{"code":"mcp_credential_store","reason":"invalid_json","server":"live","credential_file":"/home/.zeta/mcp-oauth.json","operation":"load","recovery":"move_aside_then_auth","text":"credential error"}}}\n'
    )


_TELEMETRY_HEALTHY = {"enabled": True, "state": "healthy", "reason": None}
_TELEMETRY_OFF = {"enabled": False, "state": "off", "reason": None}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "negotiated", "telemetry"),
    [
        (False, False, None),
        (True, False, None),
        (False, True, _TELEMETRY_OFF),
        (True, True, _TELEMETRY_HEALTHY),
    ],
    ids=["off-plain", "on-plain", "off-otel", "on-otel"],
)
async def test_session_settings_telemetry_is_negotiated_on_every_reply(
    tmp_path: Path, configured: bool, negotiated: bool, telemetry: dict | None
) -> None:
    if configured:
        (tmp_path / "home").mkdir(mode=0o700)
        # nothing listens here, and slice 1 records no span, so the exporter stays healthy
        (tmp_path / "home" / "settings.toml").write_text(
            '[otel]\nendpoint = "http://127.0.0.1:9/v1/traces"\n'
        )
    features = ["serve_observers", *(["otel"] if negotiated else [])]
    contract = await ServeContract.start(tmp_path, "unix")
    try:
        controller = await contract.connect("controller")
        await controller.request(
            "hello", "hello", {"protocol_version": "1.2", "features": features}
        )
        created = await controller.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        observer = await contract.connect("observer")
        await observer.request(
            "hello",
            "hello",
            {"protocol_version": "1.2", "role": "observer", "features": features},
        )
        raw = [
            await controller.request_raw("get", "session_settings", {"session_id": session_id}),
            await controller.request_raw(
                "set",
                "set_settings",
                {"session_id": session_id, "model": "gpt-5.6-luna", "approval_mode": "ask"},
            ),
            await observer.request_raw("observe", "session_settings", {"session_id": session_id}),
        ]
    finally:
        await contract.close()

    extra = {} if telemetry is None else {"telemetry": telemetry}
    assert [json.loads(reply)["result"] for reply in raw] == [
        {"model": "gpt-5.6-luna", "approval_mode": "ask", **extra, "plan_mode": False},
        {"model": "gpt-5.6-luna", "approval_mode": "ask", **extra},
        {"model": "gpt-5.6-luna", "approval_mode": "ask", **extra},
    ]
    if not negotiated:
        # no telemetry fields on the wire unless negotiated
        assert raw == [
            '{"jsonrpc":"2.0","id":"get","result":{"model":"gpt-5.6-luna","approval_mode":"ask","plan_mode":false}}\n',
            '{"jsonrpc":"2.0","id":"set","result":{"model":"gpt-5.6-luna","approval_mode":"ask"}}\n',
            '{"jsonrpc":"2.0","id":"observe","result":{"model":"gpt-5.6-luna","approval_mode":"ask"}}\n',
        ]


def test_refuse_secrets_feature_is_stateless_and_not_storage_gated() -> None:
    from zeta.server.protocol import (
        STORAGE_GATED_FEATURES,
        FeatureDescriptor,
        negotiated_features,
        storage_gated_off,
    )

    feature = FeatureDescriptor.REFUSE_SECRETS_V1
    assert feature.value == "refuse_secrets_v1"
    assert feature.requires == frozenset()
    assert feature.implies == frozenset()
    assert feature not in STORAGE_GATED_FEATURES
    assert "refuse_secrets_v1" not in storage_gated_off(0)
    assert negotiated_features(["refuse_secrets_v1"]) == ["refuse_secrets_v1"]


def test_idempotent_child_run_spawn_feature_requires_control_and_is_epoch_21_gated() -> None:
    from zeta.server.protocol import (
        STORAGE_GATED_FEATURES,
        FeatureDescriptor,
        negotiated_features,
        storage_gated_off,
        storage_upgrade_signal,
    )
    from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, storage_upgrade

    feature = FeatureDescriptor.IDEMPOTENT_CHILD_RUN_SPAWN_V1
    assert feature.value == "idempotent_child_run_spawn_v1"
    assert feature.requires == frozenset({"child_run_control_v1"})
    assert feature.implies == frozenset()
    assert STORAGE_GATED_FEATURES[feature] is StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN
    assert "idempotent_child_run_spawn_v1" in storage_gated_off(20)
    assert "idempotent_child_run_spawn_v1" not in storage_gated_off(21)
    assert negotiated_features(["idempotent_child_run_spawn_v1"]) == []
    assert negotiated_features(["child_run_control_v1", "idempotent_child_run_spawn_v1"]) == [
        "child_run_control_v1",
        "idempotent_child_run_spawn_v1",
    ]
    upgrade_19 = storage_upgrade(19)
    assert upgrade_19 is not None
    assert "idempotent_child_run_spawn_v1" in storage_upgrade_signal(upgrade_19)["unavailable_features"]
    upgrade_20 = storage_upgrade(20)
    assert upgrade_20 is not None
    assert {
        "relay_assignment_senders_v1",
        "idempotent_child_run_spawn_v1",
        "session_tree_budget_set_v1",
        "resident_health_v1",
        "resident_budget_ceiling_v1",
        "openai_account_import_v1",
        "fleet_send_v1",
        "watch_v1",
        "account_failover_v1",
        "account_login_remote_v1", "account_pool_v1",
        "web_devices_v1",
    } == set(storage_upgrade_signal(upgrade_20)["unavailable_features"])
    upgrade_21 = storage_upgrade(21)
    assert upgrade_21 is not None
    assert set(storage_upgrade_signal(upgrade_21)["unavailable_features"]) == {
        "session_tree_budget_set_v1",
        "resident_health_v1",
        "resident_budget_ceiling_v1",
        "openai_account_import_v1",
        "fleet_send_v1",
        "watch_v1",
        "account_failover_v1",
        "account_login_remote_v1", "account_pool_v1",
        "web_devices_v1",
    }
    upgrade_22 = storage_upgrade(22)
    assert upgrade_22 is not None
    assert storage_upgrade_signal(upgrade_22)["unavailable_features"] == [
        "account_failover_v1",
        "account_login_remote_v1", "account_pool_v1",
        "fleet_send_v1",
        "openai_account_import_v1",
        "resident_budget_ceiling_v1",
        "session_tree_budget_set_v1",
        "watch_v1",
        "web_devices_v1",
    ]
    W, P = StorageFeature.WATCH_INPUT, StorageFeature.CHILD_PARK
    upgrade_23 = storage_upgrade(23)
    assert upgrade_23 is not None and upgrade_23.features == (
        StorageFeature.OPENAI_ACCOUNTS,
        W, P,
        StorageFeature.CHILD_NOTICE_DISPOSITION,
        StorageFeature.FLEET_DELIVERY,
        StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS,
        StorageFeature.MODEL_CATALOG_TERMINAL_ERROR,
        StorageFeature.EVICTION_VIEW_ZLIB,
        StorageFeature.REPLY_CAUSE,
        StorageFeature.ATTENTION_DEFAULT,
        StorageFeature.CATALOG_LOGIN_ID,
        StorageFeature.MODEL_LISTING,
        StorageFeature.INBOX_RETIREMENT, StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    # zlib eviction views change no serve method or field; openai_accounts gates openai_account_import_v1.
    assert storage_upgrade_signal(upgrade_23)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "openai_account_import_v1", "resident_budget_ceiling_v1", "watch_v1", "web_devices_v1",
    ]
    assert STORAGE_GATED_FEATURES[FeatureDescriptor.OPENAI_ACCOUNT_IMPORT_V1] is StorageFeature.OPENAI_ACCOUNTS
    assert STORAGE_GATED_FEATURES[FeatureDescriptor.FLEET_SEND_V1] is StorageFeature.FLEET_DELIVERY
    assert "openai_account_import_v1" in storage_gated_off(24)
    assert "openai_account_import_v1" not in storage_gated_off(25)
    assert "resident_budget_ceiling_v1" in storage_gated_off(25)
    assert "resident_budget_ceiling_v1" not in storage_gated_off(26)
    assert "fleet_send_v1" in storage_gated_off(26)
    assert "fleet_send_v1" in storage_gated_off(27)
    assert "fleet_send_v1" in storage_gated_off(28)
    assert "fleet_send_v1" in storage_gated_off(29)
    assert "fleet_send_v1" in storage_gated_off(30)
    assert "fleet_send_v1" in storage_gated_off(32)
    assert "fleet_send_v1" not in storage_gated_off(33)
    assert "watch_v1" in storage_gated_off(37)
    assert "watch_v1" not in storage_gated_off(38)
    upgrade_24 = storage_upgrade(24)
    assert upgrade_24 is not None and upgrade_24.features == (
        StorageFeature.OPENAI_ACCOUNTS,
        W, P,
        StorageFeature.CHILD_NOTICE_DISPOSITION,
        StorageFeature.FLEET_DELIVERY,
        StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS,
        StorageFeature.MODEL_CATALOG_TERMINAL_ERROR,
        StorageFeature.REPLY_CAUSE,
        StorageFeature.ATTENTION_DEFAULT,
        StorageFeature.CATALOG_LOGIN_ID,
        StorageFeature.MODEL_LISTING,
        StorageFeature.INBOX_RETIREMENT,
        StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_24)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "openai_account_import_v1", "resident_budget_ceiling_v1", "watch_v1", "web_devices_v1",
    ]
    upgrade_25 = storage_upgrade(25)
    assert upgrade_25 is not None
    assert upgrade_25.features == (
        W, P,
        StorageFeature.CHILD_NOTICE_DISPOSITION,
        StorageFeature.FLEET_DELIVERY,
        StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS,
        StorageFeature.MODEL_CATALOG_TERMINAL_ERROR,
        StorageFeature.REPLY_CAUSE,
        StorageFeature.ATTENTION_DEFAULT,
        StorageFeature.CATALOG_LOGIN_ID,
        StorageFeature.MODEL_LISTING,
        StorageFeature.INBOX_RETIREMENT,
        StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_25)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "resident_budget_ceiling_v1", "watch_v1", "web_devices_v1",
    ]
    upgrade_26 = storage_upgrade(26)
    assert upgrade_26 is not None
    assert upgrade_26.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.FLEET_DELIVERY,
        StorageFeature.MODEL_CATALOG_TERMINAL_ERROR, StorageFeature.REPLY_CAUSE,
        StorageFeature.ATTENTION_DEFAULT, StorageFeature.CATALOG_LOGIN_ID, StorageFeature.MODEL_LISTING,
        StorageFeature.INBOX_RETIREMENT, StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_26)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "watch_v1", "web_devices_v1",
    ]
    upgrade_27 = storage_upgrade(27)
    assert upgrade_27 is not None
    assert upgrade_27.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.FLEET_DELIVERY,
        StorageFeature.REPLY_CAUSE, StorageFeature.ATTENTION_DEFAULT,
        StorageFeature.CATALOG_LOGIN_ID, StorageFeature.MODEL_LISTING, StorageFeature.INBOX_RETIREMENT,
        StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    # a home below 28 stores no cause; inbox_reply_cause_v1 then has no rows to project
    assert storage_upgrade_signal(upgrade_27)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "watch_v1", "web_devices_v1",
    ]
    # the attention default changes no negotiated feature: attention_card_v1 reports null below it
    upgrade_28 = storage_upgrade(28)
    assert upgrade_28 is not None and upgrade_28.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.FLEET_DELIVERY,
        StorageFeature.ATTENTION_DEFAULT, StorageFeature.CATALOG_LOGIN_ID, StorageFeature.MODEL_LISTING,
        StorageFeature.INBOX_RETIREMENT, StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_28)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "watch_v1", "web_devices_v1",
    ]
    # catalog_login_id and model_listing change no serve method or field.
    upgrade_29 = storage_upgrade(29)
    assert upgrade_29 is not None and upgrade_29.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.FLEET_DELIVERY,
        StorageFeature.CATALOG_LOGIN_ID, StorageFeature.MODEL_LISTING, StorageFeature.INBOX_RETIREMENT,
        StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_29)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "watch_v1", "web_devices_v1",
    ]
    # inbox retirement changes no negotiated feature: maintenance is a CLI command
    upgrade_30 = storage_upgrade(30)
    assert upgrade_30 is not None and upgrade_30.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.FLEET_DELIVERY,
        StorageFeature.INBOX_RETIREMENT, StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_30)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "watch_v1", "web_devices_v1",
    ]
    # a home at 32 upgrades to fleet delivery (epoch 33), child notice disposition (epoch 34),
    # the child cancel reason (epoch 35), compact completion mirrors (epoch 36), account autopilot (epoch 37),
    # and child park and watch input (epoch 38).
    upgrade_32 = storage_upgrade(32)
    assert upgrade_32 is not None
    assert upgrade_32.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.FLEET_DELIVERY, StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_32)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "fleet_send_v1", "watch_v1", "web_devices_v1",
    ]
    # child notice disposition (epoch 34) changes stored notification rows only, no serve method or field.
    upgrade_33 = storage_upgrade(33)
    assert upgrade_33 is not None
    assert upgrade_33.features == (
        W, P, StorageFeature.CHILD_NOTICE_DISPOSITION, StorageFeature.CHILD_CANCEL_REASON,
        StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_33)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "watch_v1", "web_devices_v1",
    ]
    # the cancel reason changes no negotiated feature: older rows omit cancel_reason, head, and dirty
    upgrade_34 = storage_upgrade(34)
    assert upgrade_34 is not None and upgrade_34.features == (
        W, P, StorageFeature.CHILD_CANCEL_REASON, StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_34)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "watch_v1", "web_devices_v1",
    ]
    # compact completion mirrors (epoch 36) change stored notification rows only, no serve method or field.
    upgrade_35 = storage_upgrade(35)
    assert upgrade_35 is not None and upgrade_35.features == (
        W, P, StorageFeature.COMPACT_COMPLETION_MIRROR,
        StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_35)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "watch_v1", "web_devices_v1",
    ]
    upgrade_36 = storage_upgrade(36)
    assert upgrade_36 is not None and upgrade_36.features == (
        W, P, StorageFeature.WEB_DEVICES, StorageFeature.ACCOUNT_POOL, StorageFeature.ACCOUNT_FAILOVER,
    )
    assert storage_upgrade_signal(upgrade_36)["unavailable_features"] == [
        "account_failover_v1", "account_login_remote_v1", "account_pool_v1", "watch_v1", "web_devices_v1",
    ]
    upgrade_37 = storage_upgrade(37)
    assert upgrade_37 is not None and upgrade_37.features == (W, P)
    assert storage_upgrade_signal(upgrade_37)["unavailable_features"] == ["watch_v1"]
    # epoch 38 owns both CHILD_PARK, which gates watch_v1, and WATCH_INPUT, which gates no serve feature
    assert FEATURE_EPOCHS[StorageFeature.CHILD_PARK] == FEATURE_EPOCHS[StorageFeature.WATCH_INPUT] == 38
    assert STORAGE_GATED_FEATURES[FeatureDescriptor.WATCH_V1] is StorageFeature.CHILD_PARK
    assert storage_upgrade(38) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("listener, key, notice", [
    ("unix", True, None),
    ("unix", False, "github watches off: private key is missing"),
    ("tcp", True, "github watches off: serve has a TCP listener"),
])
async def test_hello_names_a_gated_off_github_watch_host(
    tmp_path: Path, listener: str, key: bool, notice: str | None,
) -> None:
    home, _ = write_watch_home(
        tmp_path, key=rsa.generate_private_key(public_exponent=65537, key_size=2048) if key else None,
    )
    if listener == "unix":
        server = ZetaServer(home=home, socket_path=short_socket_path(tmp_path), provider="codex")
    else:
        server = ZetaServer(home=home, port=0, provider="codex")
    await server.start()
    writer = None
    try:
        if listener == "unix":
            reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        else:
            reader, writer = await open_serve_tcp(server)
        frames = await request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        hello, = (frame["result"] for frame in frames if frame.get("id") == 1)
        assert (server.manager.watch_effects is None) == (notice is not None)
    finally:
        await close_serve(server, *((writer,) if writer is not None else ()))
    shown = [line for line in hello.get("notices", []) if "github watches" in line]
    assert shown == ([] if notice is None else [notice])
