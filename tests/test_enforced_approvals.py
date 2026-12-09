"""Regression coverage for the hosted approval policy."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _event, _request
from tests.test_status_card import _render_status
from zeta.agent.finish_gate import _register_handoff
from zeta.cli.main import build_parser
from zeta.config.settings import SettingsError
from zeta.protocol.types import TextContent, ToolCall
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tools.ask_parent import register_ask_parent
from zeta.tools.finish import register as register_finish
from zeta.tools.inbox import register as register_inbox
from zeta.tools.registry import ToolRegistry
from zeta.tools.relay import register_relay
from zeta.tools.resolve_attention import register_fork
from zeta.tui.app import create_app

_EXEMPT_CALLS = [
    ("agent", {"prompt": "probe", "description": "probe"}),
    ("agent_cancel", {"handle": "probe"}),
    ("agent_handoff", {"reason": "probe", "outputs": "none"}),
    ("agent_output", {"handle": "probe"}),
    ("agent_send", {"child_instance_id": "probe", "message": "probe"}),
    ("agent_status", {}),
    ("ask_parent", {"question": "probe"}),
    ("code", {"script": "output(1)"}),
    ("finish", {"status": "done", "summary": "probe"}),
    ("inbox", {"action": "list"}),
    ("inbox", {"action": "projects"}),
    ("inbox", {"action": "sent"}),
    ("list_attention", {}),
    ("mcp_discover", {"action": "search", "query": "probe"}),
    ("project", {}),
    ("recall_history", {"query": "probe"}),
    ("relay", {"action": "addresses"}),
    ("relay", {"action": "status"}),
    ("request_attention", {"title": "probe", "why": "probe"}),
    ("resolve_attention", {"attention_id": "probe", "decision": "probe"}),
    ("task_kill", {"task_id": "probe"}),
    ("task_output", {"task_id": "probe"}),
    ("todo", {}),
    ("resolve_attention", {"decision": "probe"}),
]


_OPERATIONAL_BASH_DENIES = {
    "bash(launchctl *)": "launchctl list",
    "bash(tailscale *)": "tailscale status",
    "bash(gh pr merge *)": "gh pr merge 1",
    "bash(git push * main*)": "git push origin main",
}


@asynccontextmanager
async def _serve(home, *, enabled=True, backend=None, audit=False):
    denies = ["list_attention", *_OPERATIONAL_BASH_DENIES]
    policy = f'[approval]\nallow = ["todo"]\ndeny = {denies!r}\n'
    if audit:
        names = sorted({name for name, _ in _EXEMPT_CALLS})
        policy = f"[approval]\ndeny = {names!r}\n[code_mode]\nenabled = true\n"
    (home / "settings.toml").write_text(
        ("enforce_approvals = true\n" if enabled else "yolo = true\n") + policy
    )
    server = ZetaServer(
        home=home, cwd=home, port=0, provider="codex",
        backend_factory=lambda provider, model, home: (backend or FakeBackend([]), model or "offline"),
    )
    writer = None
    try:
        reader, writer = await _connect(server)
        hello = (await _request(reader, writer, "hello", "hello", {
            "protocol_version": "1.2", "features": ["new_session_settings"],
        }))[-1]["result"]

        async def rpc(method, **params):
            return (await _request(reader, writer, method, method, params))[-1]

        yield server, reader, rpc, hello
    finally:
        await close_serve(server, *([writer] if writer is not None else []))


async def test_enforced_serve_hello_before_session(tmp_path):
    async with _serve(tmp_path) as (server, _, rpc, hello):
        assert hello.get("enforce_approvals") is True
        assert hello.get("default_approval_mode") == "ask"
        assert hello.get("persistent_approval_grants_allowed") is False
        # Changing the file does not invalidate the server's handshake guarantee.
        (tmp_path / "settings.toml").write_text("")
        assert "result" in await rpc("new_session")
        assert server.controllers.attached().runtime.loop.tool_registry.enforce_approvals


@pytest.mark.parametrize("enabled", [True, False])
async def test_home_setting_controls_registry_decisions(tmp_path, enabled):
    async with _serve(tmp_path, enabled=enabled) as (server, _, rpc, hello):
        assert "result" in await rpc("new_session")
        registry = server.controllers.attached().runtime.loop.tool_registry
        result = await await_or_fail(
            registry.execute(ToolCall("attention-call", "list_attention", {})),
            what="configured attention decision",
        )
        assert (result.get("structuredContent", {}).get("error", {}).get("kind") == "denied"), result
        if not enabled:
            assert hello.get("enforce_approvals") is False
            assert hello.get("persistent_approval_grants_allowed") is True
            assert hello["default_approval_mode"] == "allow"

            def forbid_execution(tool, arguments):
                pytest.fail(f"home deny let {tool} reach execution: {arguments}")

            registry.set_pre_execute_hook(forbid_execution)
            for index, command in enumerate(_OPERATIONAL_BASH_DENIES.values()):
                result = await await_or_fail(
                    registry.execute(
                        ToolCall(f"shell-{index}", "bash", {"command": command}), _skip_approval=True,
                    ),
                    what=f"deny {command} under permissive home default",
                )
                assert result["structuredContent"]["error"]["kind"] == "denied", result
            return
        allowed = await await_or_fail(
            registry.execute(ToolCall("todo-call", "todo", {})),
            what="exact home allow for todo",
        )
        assert not allowed.get("isError", False), allowed


@pytest.mark.parametrize("enabled", [True, False])
async def test_every_registry_approval_exemption_still_obeys_deny(tmp_path, enabled):
    async with _serve(tmp_path, enabled=enabled, audit=True) as (server, _, rpc, _):
        assert "result" in await rpc("new_session")
        loop = server.controllers.attached().runtime.loop
        registry = loop.tool_registry
        # Install conditional definitions using the same registration functions
        # as composition and the child runner. No handler should be reached.
        registry.project_id = "probe"
        register_inbox(registry)
        register_relay(registry, Mock())
        register_ask_parent(registry, channel=Mock(), child_instance_id="probe")
        child = SimpleNamespace(
            tool_registry=registry, _child_run_owner=Mock(), _explicit_finish_report=None,
        )
        register_finish(registry, child_loop=child)
        _register_handoff(child, Mock())
        for index, (name, arguments) in enumerate(_EXEMPT_CALLS):
            if index == len(_EXEMPT_CALLS) - 1:
                register_fork(registry)
            assert not registry.resolve_call(name, arguments).requires_approval
            result = await await_or_fail(
                registry.execute(ToolCall(f"probe-{index}", name, arguments)),
                what=f"deny {name} {arguments}",
            )
            assert result["content"][0]["text"].startswith("tool execution denied"), (
                name, arguments, result
            )


async def test_set_settings_cannot_replace_home_mode(tmp_path):
    async with _serve(tmp_path) as (server, _, rpc, _):
        assert "result" in await rpc("new_session")
        runtime = server.controllers.attached().runtime
        params = {"session_id": runtime.session_id, "model": "gpt-5.4-mini"}
        response = await rpc("set_settings", approval_mode="allow", **params)
        assert response.get("error", {}).get("code") == -32602, response
        assert runtime.policy.default.value == "ask"
        assert "result" in await rpc("set_settings", **params)
        assert runtime.model == "gpt-5.4-mini"
        assert runtime.policy.default.value == "ask"


async def test_new_session_cannot_replace_home_mode(tmp_path):
    async with _serve(tmp_path) as (server, _, rpc, _):
        response = await rpc("new_session", model="gpt-5.4-mini", approval_mode="allow")
        assert response.get("error", {}).get("code") == -32602, response
        assert server.controllers.attached().runtime.opened is None


async def test_persistent_grant_refused_but_once_works(tmp_path):
    (tmp_path / "file.txt").write_text("file\n")
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("read-1", "read", {"path": "file.txt"})]),
        ScriptedTurn([TextContent("done")]),
    ])
    async with _serve(tmp_path, backend=backend) as (server, reader, rpc, _):
        assert "result" in await rpc("new_session")
        assert "result" in await rpc("send", text="read the file")
        assert (await _event(reader, "approval_request"))["request_id"] == "read-1"
        response = await rpc("approve", request_id="read-1", scope="always_tool")
        assert response.get("error", {}).get("code") == -32602, response
        assert "result" in await rpc("approve", request_id="read-1", scope="once")
        await _event(reader, "turn_end")
        runtime = server.controllers.attached().runtime
        assert not runtime.policy.session_allow
        assert not runtime.loop.store.tool_result("read-1").is_error


def test_enforced_registry_refuses_missing_policy(tmp_path):
    with pytest.raises(ValueError, match="enforced approvals require a policy"):
        ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), enforce_approvals=True)


@pytest.mark.parametrize("cli_yolo", [True, False])
def test_process_approval_mode_override_is_rejected(tmp_path, cli_yolo):
    (tmp_path / "settings.toml").write_text("enforce_approvals = true\n")
    with pytest.raises(SettingsError, match="enforce_approvals"):
        ZetaServer(home=tmp_path, provider="codex", cli_yolo=cli_yolo)


async def test_tui_status_renders_effective_enforcement(tmp_path, monkeypatch):
    (tmp_path / "settings.toml").write_text("enforce_approvals = true\nyolo = true\n")
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    try:
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        app.open_status_card(app.slash_status())
        width, height = 100, 40
        screen = await _render_status(session, width, height)
        text = "\n".join(
            "".join(screen.data_buffer[y][x].char for x in range(width))
            for y in range(height)
        )
        assert "approval_mode: ask" in text
        assert "approval_policy_lock: on" in text
        assert app.approval_policy.default.value == "ask"
    finally:
        await asyncio.wait_for(app.close(), 10)


@pytest.mark.parametrize("tier", ["deny", "ask", "allow"])
async def test_explicit_deny_wins_over_scoped_and_delegated_exemptions(tmp_path, tier):
    from zeta.core.approval import ApprovalDecision, ApprovalPolicy
    from zeta.core.store import ConversationStore
    from zeta.tools.agent.approval import ChildApprovalPolicy

    parent_store = ConversationStore(tmp_path / "parent", cwd=tmp_path)
    child_store = ConversationStore(tmp_path / "child", cwd=tmp_path)
    rules = ["bash(echo probe)", "write(probe.txt)", "mcp__test__probe", "code"]
    parent = ApprovalPolicy(store=parent_store, default=ApprovalDecision.ALLOW, **{f"always_{tier}": rules})
    child = ChildApprovalPolicy(parent, child_store, "probe", "probe", parent_cwd=tmp_path, child_cwd=tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), approval_policy=parent, code_mode_enabled=True)
    delegated = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), approval_policy=child)

    async def mounted(_arguments):
        return "mounted probe"

    class UnusedNested:
        exposed_names = frozenset()

        async def __call__(self, *_args):
            pytest.fail("the code probe does not call nested tools")

    try:
        assert registry.register_mcp("mcp__test__probe", mounted, owner=object(), generation=1, requires_approval=False)
        for owner, call, kwargs in (
            (registry, ToolCall("shell", "bash", {"command": "echo probe"}), {"_skip_approval": True}),
            (delegated, ToolCall("path", "write", {"path": "probe.txt", "content": "probe"}), {"_skip_approval": True}),
            (registry, ToolCall("mcp", "mcp__test__probe", {}), {}),
            (registry, ToolCall("nested", "code", {"script": "output(1)"}), {"_nested_tool_executor": UnusedNested()}),
        ):
            if tier != "ask" or not kwargs.get("_skip_approval"):
                assert await owner.prepare_approval(call) is None
            result = await await_or_fail(owner.execute(call, **kwargs), what=f"{tier} at {call.id} exemption")
            if tier == "deny":
                assert result["content"][0]["text"] == "tool execution denied", result
            else:
                assert not result.get("isError"), result
        assert (tmp_path / "probe.txt").exists() == (tier != "deny")
    finally:
        await registry.close()
        await delegated.close()
        await asyncio.to_thread(child_store.close)
        await asyncio.to_thread(parent_store.close)
