from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_entries
from tests.support.fake_backend import FakeBackend
from zeta.cli.main import build_parser
from zeta.config.settings import load_settings
from zeta.core.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalRule,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, ToolCall, ToolUseContent
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools.registry import ToolRegistry
from zeta.tui.app import TUIApp, create_app


@pytest.mark.parametrize("cli_yolo", [True, False], ids=["yolo", "no-yolo"])
async def test_permissions_shows_effective_policy_without_changing_it(
    tmp_path: Path,
    cli_yolo: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir(mode=0o700)
    (project / ".zeta").mkdir(parents=True)
    settings_path = home / "settings.toml"
    settings_path.write_text(
        f"yolo = {str(not cli_yolo).lower()}\n"
        'tools = ["bash", "write", "read"]\ndisallowed_tools = ["read"]\n'
        '[approval]\nallow = ["bash(git status*)", "read", "todo(*)"]\n'
        'ask = ["bash(git push*)"]\ndeny = ["bash(rm *)"]\n',
        encoding="utf-8",
    )
    (project / ".zeta" / "settings.toml").write_text(
        'tools = ["bash", "read"]\n[approval]\nallow = ["write"]\n',
        encoding="utf-8",
    )
    # A custom executable command must not intercept this read-only built-in.
    (home / "commands").mkdir()
    (home / "commands" / "permissions.md").write_text(
        "---\nkind: exec\n---\necho should-not-run\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project)
    monkeypatch.setenv("ZETA_HOME", str(home))
    backend = FakeBackend([])
    monkeypatch.setattr("zeta.tui.app.build_backend", lambda *_args, **_kwargs: (backend, "offline"))
    args = build_parser().parse_args([
        "--provider", "codex", "--no-auto-memory", "--yolo" if cli_yolo else "--no-yolo",
    ])
    app = await asyncio.to_thread(create_app, args)
    output = StringIO()
    app.console = Console(file=output, width=80, force_terminal=False)
    policy = app.loop.tool_registry.approval_policy
    registry = app.loop.tool_registry
    try:
        settings_before = settings_path.read_bytes()
        rules_before = (policy.always_deny, policy.always_ask, policy.always_allow)
        entries_before = branch_entries(app.loop.store)
        capabilities = [
            registry.resolve_call("bash", {"command": command})
            for command in ("rm file", "git push", "git status", "echo hello")
        ]
        expected = ["deny", "ask", "allow", "allow" if cli_yolo else "ask"]
        assert [policy.decide(call) for call in capabilities] == expected

        await app._handle_prompt_value("/permissions")
        assert "Permissions · current session" in output.getvalue()
        view = await app._slash_commands.dispatch(app, "/permissions")
        assert f"Current session default: {expected[-1]}" in view
        assert "deny > ask > allow > default" in view
        assert "Deny rules:\n  bash(rm *)" in view
        assert "Ask rules:\n  bash(git push*)" in view
        assert (
            "Allow rules (including session grants):\n  bash(git status*)\n  read"
            in view
        )
        assert "Session grants (/always):\n  none" in view
        assert "Ignored approval rules:" in view and "todo(*)" in view
        assert str(settings_path) in view
        assert "bash, write, read" in view and "bash, read" in view
        assert "Deny: read" in view
        assert "a call must match every layer" in view
        assert "Project settings cannot set approval rules" in view
        assert not registry.tool_policy.allows("read")
        assert policy.always_allow == {
            ApprovalRule("bash", "git status*"),
            ApprovalRule("read"),
        }
        assert (
            policy.always_deny,
            policy.always_ask,
            policy.always_allow,
        ) == rules_before
        assert [policy.decide(call) for call in capabilities] == expected
        assert settings_path.read_bytes() == settings_before
        assert branch_entries(app.loop.store) == entries_before
        assert not backend.calls

        commands = app._slash_commands
        assert commands.exec_command_for("/permissions") is None
        assert any(
            "shadows built-in /permissions" in notice for notice in commands.notices
        )
        help_text = await commands.dispatch(app, "/help")
        assert (
            "/permissions" in help_text
            and "tool/action for the running session" in help_text
        )
        assert any(name == "permissions" for name, _, _ in commands.completion_entries)
        assert "usage:" in await commands.dispatch(app, "/permissions allow bash")
        durable = "ask" if cli_yolo else "allow"
        assert f"Home default for new processes/sessions: {durable}" in view
        assert f"Effective default for new sessions in this process: {expected[-1]}" in view
        output.truncate(0)
        output.seek(0)
        await app._handle_prompt_value("/permissions default allow" if cli_yolo else "/permissions default ask")
        if cli_yolo:
            # First persist allow, then prove the explicit --yolo survives a change back to ask.
            output.truncate(0)
            output.seek(0)
            await app._handle_prompt_value("/permissions default ask")
            assert "Home approval default changed to ask." in output.getvalue()
            assert "Effective default for new sessions in this process: allow" in output.getvalue()
            assert settings_path.read_bytes() == settings_before
        else:
            assert "Home approval default changed to ask." in output.getvalue()
        assert "Current session unchanged." in output.getvalue()
        assert policy.default.value == expected[-1]
        # The next view uses the live policy, not cached settings or constructor state.
        policy.default = ApprovalDecision.DENY
        assert "Current session default: deny" in await commands.dispatch(app, "/permissions")
    finally:
        await app.close()


async def test_permissions_tracks_always_scope_and_session_lifetime(
    tmp_path: Path,
) -> None:
    (tmp_path / "home").mkdir(mode=0o700)
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, always_ask={"bash(git push*)"})
    backend = FakeBackend([])
    registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        project_id="test-project",
        inbox_enabled=True,
    )
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools=registry,
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        ),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        approval_policy=policy,
        console=Console(file=StringIO(), width=160),
    )
    registry = app.loop.tool_registry
    pending: asyncio.Task | None = None
    try:
        for call in (
            ToolCall("shell", "bash", {"command": "echo first"}),
            ToolCall(
                "send",
                "inbox",
                {
                    "action": "send",
                    "project": "demo",
                    "kind": "question",
                    "title": "one",
                    "body": "first",
                },
            ),
        ):
            pending = asyncio.create_task(
                policy.authorize(
                    call,
                    asyncio.Event(),
                    persist_request=False,
                    capability=registry.resolve_call(call.name, call.arguments),
                )
            )
            # Let authorize publish its request before answering.
            await asyncio.sleep(0)
            requests_before = (await policy.pending_requests())
            assert len(requests_before) == 1
            view = await app._slash_commands.dispatch(app, "/permissions")
            assert "with any arguments" in view
            assert (await policy.pending_requests()) == requests_before
            await app._handle_prompt_value(f"/always {call.id}")
            assert await asyncio.wait_for(pending, timeout=5) is ApprovalDecision.ALLOW
            policy.forget_ephemeral(call.id)

        assert policy.session_allow == {
            ApprovalRule("bash"),
            ApprovalRule("inbox", action="send"),
        }
        view = await app._slash_commands.dispatch(app, "/permissions")
        assert "Session grants (/always):\n  bash\n  inbox(send)" in view
        for name, arguments, expected in (
            ("bash", {"command": "echo different"}, "allow"),
            ("bash", {"command": "git push"}, "ask"),
            (
                "inbox",
                {
                    "action": "send",
                    "project": "different",
                    "kind": "question",
                    "title": "two",
                    "body": "second",
                },
                "allow",
            ),
            ("inbox", {"action": "claim", "id": "other"}, "ask"),
        ):
            assert policy.decide(registry.resolve_call(name, arguments)) == expected
        receipt = app.console.file.getvalue()
        assert "always allowed bash for this session" in receipt
        assert "always allowed inbox(send) for this session" in receipt
        assert not (tmp_path / "home" / "settings.toml").exists()
        assert not backend.calls
        # Reconstructing a policy does not restore an /always session grant.
        restarted = ApprovalPolicy(store=store)
        registry.set_approval_policy(restarted)
        view = await app._slash_commands.dispatch(app, "/permissions")
        assert "Session grants (/always):\n  none" in view
        assert (
            restarted.decide(
                registry.resolve_call("bash", {"command": "echo different"})
            )
            is ApprovalDecision.ASK
        )
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.wait_for(asyncio.gather(pending, return_exceptions=True), 10)
        await app.close()


async def test_revocation_preserves_configured_grants_across_resolver_refresh(
    tmp_path: Path,
) -> None:
    policy = ApprovalPolicy(always_allow={"bash", "inbox(send)"})
    registry = ToolRegistry(
        tmp_path,
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
        project_id="test-project",
        inbox_enabled=True,
    )
    try:
        configured = policy.always_allow
        for tool, action in (("bash", None), ("inbox", "send"), ("write", None)):
            policy.remember_allow(
                ApprovalRequest("grant", ToolCall("grant", tool, {}), action=action)
            )
        assert policy.session_allow == configured | {ApprovalRule("write")}
        # Tool discovery refreshes the resolver; it must not turn session grants
        # into configuration, or reinterpret an action as a subject pattern.
        registry.set_approval_policy(policy)
        assert policy.revoke_session_allow(ApprovalRule("inbox", action="send"))
        assert ApprovalRule("inbox", action="send") in policy.always_allow
        assert policy.revoke_session_allow(ApprovalRule("bash"))
        assert ApprovalRule("bash") in policy.always_allow
        assert not policy.revoke_session_allow(ApprovalRule("bash"))

        child_call = registry.resolve_call(
            "write", {"path": "output.txt", "content": "hello"}
        )
        assert (
            policy.decide(child_call)
            is ApprovalDecision.ALLOW
        )
        assert policy.clear_session_allow() == {ApprovalRule("write")}
        registry.set_approval_policy(policy)
        assert policy.always_allow == configured
        assert (
            policy.decide(child_call)
            is ApprovalDecision.ASK
        )
        assert not policy.session_allow
        assert not policy.clear_session_allow()
        # Explicit replacement of the complete allow set must still work.
        policy.remember_allow(ApprovalRequest("again", ToolCall("again", "bash", {})))
        policy.always_allow = ()
        registry.set_approval_policy(policy)
        assert not policy.always_allow and not policy.session_allow
    finally:
        await registry.close()


@pytest.mark.parametrize("default", ["ask", "allow"])
async def test_permissions_revokes_only_session_grants_without_replaying_calls(
    tmp_path: Path,
    default: str,
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    settings_path = home / "settings.toml"
    settings_path.write_text(
        '[approval]\nallow = ["bash(git status*)"]\nask = ["bash(git push*)"]\ndeny = ["bash(rm *)"]\n',
        encoding="utf-8",
    )
    settings = load_settings(home=home).settings
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(
        store=store,
        default=default,
        always_allow=settings.approval_allow,
        always_ask=settings.approval_ask,
        always_deny=settings.approval_deny,
    )
    registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        project_id="test-project",
        inbox_enabled=True,
        tool_deny=("read",),
    )
    backend = FakeBackend([])
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools=registry,
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), width=160),
    )
    try:
        calls = [
            ToolCall("approved", "bash", {"command": "echo approved"}),
            ToolCall("pending", "bash", {"command": "git push"}),
        ]
        store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call) for call in calls]),
            [(call.id, call) for call in calls],
        )
        policy.approve("approved")
        for tool, action in (("bash", None), ("inbox", "send"), ("inbox", "claim")):
            policy.remember_allow(
                ApprovalRequest("grant", ToolCall("grant", tool, {}), action=action)
            )
        grants = policy.session_allow
        entries = branch_entries(store)
        pending = (await policy.pending_requests())
        settings_bytes = settings_path.read_bytes()
        restrictions = registry.tool_policy
        commands = app._slash_commands
        for command in (
            "/permissions",
            "/permissions revoke",
            "/permissions clear extra",
            "/permissions revoke bash*",
            "/permissions revoke inbox",
            "/permissions revoke missing",
            "/permissions allow bash",
        ):
            assert await commands.dispatch(app, command)
            assert policy.session_allow == grants

        await app._handle_prompt_value("/permissions revoke inbox(send)")
        assert policy.session_allow == {
            ApprovalRule("bash"),
            ApprovalRule("inbox", action="claim"),
        }
        send = registry.resolve_call(
            "inbox",
            {
                "action": "send",
                "project": "demo",
                "kind": "question",
                "title": "next",
                "body": "next",
            },
        )
        claim = registry.resolve_call("inbox", {"action": "claim", "id": "next"})
        assert policy.decide(send) == default
        assert policy.decide(claim) is ApprovalDecision.ALLOW
        assert "no session grant matches" in await commands.dispatch(
            app, "/permissions revoke inbox(send)"
        )
        await app._handle_prompt_value("/permissions clear")
        assert not policy.session_allow
        assert "no session grants to clear" in await commands.dispatch(
            app, "/permissions clear"
        )
        for command, expected in (
            ("git status", "allow"),
            ("git push", "ask"),
            ("rm file", "deny"),
            ("echo next", default),
        ):
            capability = registry.resolve_call("bash", {"command": command})
            assert policy.decide(capability) == expected
        assert policy.always_allow == {ApprovalRule("bash", "git status*")}
        assert policy.always_ask == {ApprovalRule("bash", "git push*")}
        assert policy.always_deny == {ApprovalRule("bash", "rm *")}
        assert (await policy.pending_requests()) == pending
        assert (await store.approval_state("approved"))[1] == "allow"
        assert branch_entries(store) == entries
        assert settings_path.read_bytes() == settings_bytes
        assert registry.tool_policy == restrictions
        assert not registry.tool_policy.allows("read")
        assert not backend.calls
        receipt = app.console.file.getvalue()
        assert "permissions · session grant revoked: inbox(send)" in receipt
        assert "permissions · session grants cleared: bash, inbox(claim)" in receipt
        assert f"Default: {default}" in receipt and "bash(git status*)" in receipt
        assert "remaining allow rules or default allow" in receipt.lower()
        assert "revocation adds no deny rule" in receipt
        assert "/permissions revoke <grant>" in await commands.dispatch(app, "/help")
        assert "/permissions clear" in await commands.dispatch(app, "/help")
        assert "Session grants (/always):\n  none" in await commands.dispatch(
            app, "/permissions"
        )
    finally:
        await app.close()
