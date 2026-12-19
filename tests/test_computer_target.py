"""Behavior and surface tests for ``computer_target`` (PR 2c, ZETA-553)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, request
from tests.support.sockets import short_socket_path
from zeta.agent.tool_results import validated_tool_result
from zeta.core.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRule,
    parse_approval_rule,
)
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import HALT_TEXT, ToolBatchOutcome, dispatch_tool_calls
from zeta.protocol.types import (
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.computer.executor import (
    TargetApp,
    TargetWindow,
)
from zeta.tools.computer.fake import FakeComputerExecutor
from zeta.tools.computer.macos import MacOSComputerExecutor
from zeta.tools.registry import ToolRegistry
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event, tool_summary

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def _render_plain(renderable: Any, width: int = 120) -> str:
    buffer = StringIO()
    Console(file=buffer, width=width, force_terminal=False, color_system=None).print(
        renderable
    )
    return buffer.getvalue()


def _png_b64(width: int = 1280, height: int = 800) -> str:
    image = Image.new("RGB", (width, height), color=(16, 24, 40))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _registry(
    tmp_path: Path,
    *,
    computer_executor: Any = None,
    approval_policy: ApprovalPolicy | None = None,
    enforce_approvals: bool = False,
) -> ToolRegistry:
    policy = approval_policy or ApprovalPolicy(default=ApprovalDecision.ALLOW)
    return ToolRegistry(
        tmp_path,
        approval_policy=policy,
        enforce_approvals=enforce_approvals,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        computer_executor=computer_executor,
    )


async def _dispatch_one(loop: AgentLoop, call: ToolCall) -> ToolResult:
    batch = ToolBatchOutcome(loop, [call], validated_tool_result)
    results = [
        event.tool_result
        async for event in dispatch_tool_calls(batch)
        if (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_result is not None
        )
    ]
    assert len(results) == 1
    return results[0]


@pytest.mark.asyncio
async def test_registration_gate_and_root_session_only(tmp_path: Path) -> None:
    disabled = _registry(tmp_path, computer_executor=None)
    try:
        assert "computer" not in disabled.registered_names
        assert "computer_target" not in disabled.registered_names
    finally:
        await disabled.close()

    root = _registry(tmp_path, computer_executor=FakeComputerExecutor())
    child_store = ConversationStore(tmp_path, session_id="child-target")
    try:
        assert "computer" in root.registered_names
        assert "computer_target" in root.registered_names
        comp_def = root.definitions_by_name.get("computer")
        target_def = root.definitions_by_name.get("computer_target")
        assert comp_def is not None and target_def is not None
        assert target_def.binding == comp_def.binding == "loop"
        assert target_def.requires_approval is True

        child = root.clone_for_session(child_store)
        try:
            assert "computer" not in child.registered_names
            assert "computer_target" not in child.registered_names
        finally:
            await child.close()
    finally:
        await root.close()
        child_store.close()


@pytest.mark.asyncio
async def test_fake_select_pins_target_and_next_screenshot_uses_it(
    tmp_path: Path,
) -> None:
    textedit = TargetApp(
        bundle_id="com.apple.TextEdit",
        pid=42,
        windows=(
            TargetWindow(id=201, title="Draft"),
            TargetWindow(id=202, title="Notes"),
        ),
    )
    safari = TargetApp(
        bundle_id="com.apple.Safari",
        pid=88,
        windows=(TargetWindow(id=301, title="Docs"),),
    )
    terminal = TargetApp(
        bundle_id="com.apple.Terminal",
        pid=99,
        windows=(TargetWindow(id=401, title="zsh"),),
    )
    notes = TargetApp(
        bundle_id="com.apple.Notes",
        pid=123,
        windows=(TargetWindow(id=501, title="Scratch"),),
    )
    fake = FakeComputerExecutor(
        apps=[textedit, safari, terminal],
        hard_denied={"com.apple.Terminal"},
        launchable={"com.apple.Notes": notes},
    )
    registry = _registry(tmp_path, computer_executor=fake)
    store = ConversationStore(tmp_path / "target-fake", cwd=tmp_path)
    loop = AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )
    try:
        listed = await _dispatch_one(
            loop, ToolCall("t-list", "computer_target", {"action": "list"})
        )
        assert not listed.is_error
        assert "com.apple.TextEdit" in listed.content
        assert "com.apple.Safari" in listed.content
        assert "com.apple.Terminal" not in listed.content
        assert [app["bundle_id"] for app in listed.structured_content["targets"]] == [
            "com.apple.TextEdit",
            "com.apple.Safari",
        ]

        selected = await _dispatch_one(
            loop,
            ToolCall(
                "t-sel",
                "computer_target",
                {
                    "action": "select",
                    "bundle_id": "com.apple.TextEdit",
                    "window_title": "Notes",
                },
            ),
        )
        assert not selected.is_error
        expected_target = "com.apple.TextEdit pid 42 window 202"
        assert selected.structured_content == {
            "target": expected_target,
            "title": "Notes",
        }
        assert expected_target in selected.content

        shot = await _dispatch_one(
            loop, ToolCall("t-shot", "computer", {"action": "screenshot"})
        )
        assert not shot.is_error
        screenshot_actions = [a for a in fake.actions if a[0] == "screenshot"]
        assert screenshot_actions[-1][1] == expected_target

        launched = await _dispatch_one(
            loop,
            ToolCall(
                "t-launch",
                "computer_target",
                {"action": "launch", "bundle_id": "com.apple.Notes"},
            ),
        )
        assert not launched.is_error
        assert launched.structured_content == {
            "bundle_id": "com.apple.Notes",
            "pid": 123,
        }

        reselected = await _dispatch_one(
            loop,
            ToolCall(
                "t-sel-notes",
                "computer_target",
                {"action": "select", "bundle_id": "com.apple.Notes"},
            ),
        )
        assert not reselected.is_error
        notes_target = "com.apple.Notes pid 123 window 501"
        assert reselected.structured_content == {
            "target": notes_target,
            "title": "Scratch",
        }

        # Action before taking a fresh screenshot on the new target is stale.
        stale_click = await _dispatch_one(
            loop,
            ToolCall(
                "t-click",
                "computer",
                {"action": "left_click", "coordinate": [10, 10]},
            ),
        )
        assert stale_click.is_error
        assert stale_click.content.startswith("stale: ")

        shot_notes = await _dispatch_one(
            loop, ToolCall("t-shot-2", "computer", {"action": "screenshot"})
        )
        assert not shot_notes.is_error
        screenshot_actions = [a for a in fake.actions if a[0] == "screenshot"]
        assert screenshot_actions[-1][1] == notes_target
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_hard_denied_and_macos_helper_lease_ops(tmp_path: Path) -> None:
    # 1. A failed select halts the rest of the batch for the whole computer group, so
    # later input never goes to the window pinned before the failed select.
    fake = FakeComputerExecutor(hard_denied={"com.apple.Terminal"})
    fake_registry = _registry(
        tmp_path,
        computer_executor=fake,
        approval_policy=ApprovalPolicy(default=ApprovalDecision.ALLOW),
        enforce_approvals=True,
    )
    fake_store = ConversationStore(tmp_path / "target-deny-fake", cwd=tmp_path)
    fake_loop = AgentLoop(
        FakeBackend([]),
        fake_store,
        registry=fake_registry,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        await _dispatch_one(fake_loop, ToolCall("t-shot", "computer", {"action": "screenshot"}))
        fake.actions.clear()
        calls = [
            ToolCall("t-hd-1", "computer_target", {"action": "select", "bundle_id": "com.apple.Terminal"}),
            ToolCall("t-hd-2", "computer", {"action": "type", "text": "never"}),
            ToolCall("t-hd-3", "computer_target", {"action": "list"}),
        ]
        batch = ToolBatchOutcome(fake_loop, calls, validated_tool_result)
        results = [
            event.tool_result
            async for event in dispatch_tool_calls(batch)
            if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None
        ]
        assert results[0].is_error and results[0].content.startswith("hard_denied: ")
        assert [r.content for r in results[1:]] == [HALT_TEXT, HALT_TEXT]
        assert [action[0] for action in fake.actions] == ["select"]
    finally:
        await fake_loop.close()
        fake_store.close()

    # 2. MacOSComputerExecutor forwards targets/select/launch over the helper lease-op path.
    sock = short_socket_path(tmp_path, "cu-target")
    png_b64 = _png_b64(1280, 800)
    seen_ops: list[dict[str, Any]] = []
    pinned_target: list[str] = ["com.apple.TextEdit pid 42 window 7"]

    async def handle_client(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                line = await await_or_fail(
                    # test-contract: transport fake computer helper unix socket
                    reader.readline(),
                    what="helper request line",
                )
                if not line:
                    break
                req = json.loads(line.decode("utf-8"))
                seen_ops.append(req)
                req_id = req["id"]
                op = req["op"]
                if op == "open_lease":
                    reply: dict[str, Any] = {"id": req_id, "ok": True, "lease_id": "L1"}
                elif op == "close_lease":
                    reply = {"id": req_id, "ok": True}
                elif op == "targets":
                    reply = {
                        "id": req_id,
                        "ok": True,
                        "targets": [
                            {
                                "bundle_id": "com.apple.TextEdit",
                                "pid": 42,
                                "windows": [{"id": 7, "title": "Draft"}],
                            }
                        ],
                    }
                elif op == "launch":
                    bundle = req["bundle_id"]
                    if bundle == "com.apple.Terminal":
                        reply = {
                            "id": req_id,
                            "ok": False,
                            "kind": "hard_denied",
                            "message": "com.apple.Terminal is never allowed (terminal)",
                            "completed": False,
                        }
                    else:
                        reply = {
                            "id": req_id,
                            "ok": True,
                            "bundle_id": bundle,
                            "pid": 55,
                        }
                elif op == "select":
                    bundle = req["bundle_id"]
                    if bundle == "com.apple.Terminal":
                        reply = {
                            "id": req_id,
                            "ok": False,
                            "kind": "hard_denied",
                            "message": "com.apple.Terminal is never allowed (terminal)",
                            "completed": False,
                        }
                    else:
                        title = req.get("window_title") or "Draft"
                        pinned_target[0] = f"{bundle} pid 42 window 7"
                        reply = {
                            "id": req_id,
                            "ok": True,
                            "target": pinned_target[0],
                            "title": title,
                        }
                elif op == "capture":
                    reply = {
                        "id": req_id,
                        "ok": True,
                        "png_base64": png_b64,
                        "width": 1280,
                        "height": 800,
                        "scale": 2.0,
                        "origin_x": 0.0,
                        "origin_y": 0.0,
                        "target": pinned_target[0],
                        "title": "Draft",
                    }
                else:
                    reply = {
                        "id": req_id,
                        "ok": False,
                        "kind": "bad_request",
                        "message": f"unexpected op {op}",
                        "completed": False,
                    }
                writer.write((json.dumps(reply) + "\n").encode("utf-8"))
                await await_or_fail(writer.drain(), what="helper reply drain")
        finally:
            writer.close()
            with suppress(Exception):
                await await_or_fail(writer.wait_closed(), what="helper writer close")

    server = await asyncio.start_unix_server(handle_client, path=str(sock))
    executor = MacOSComputerExecutor(socket_path=sock, session_id="s-target")
    registry = _registry(tmp_path, computer_executor=executor)
    store = ConversationStore(tmp_path / "target-macos", cwd=tmp_path)
    loop = AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )
    try:
        res_list = await _dispatch_one(
            loop, ToolCall("m-list", "computer_target", {"action": "list"})
        )
        assert not res_list.is_error
        assert res_list.structured_content == {
            "targets": [
                {
                    "bundle_id": "com.apple.TextEdit",
                    "pid": 42,
                    "windows": [{"id": 7, "title": "Draft"}],
                }
            ]
        }

        res_launch = await _dispatch_one(
            loop,
            ToolCall(
                "m-launch",
                "computer_target",
                {"action": "launch", "bundle_id": "com.apple.Notes"},
            ),
        )
        assert not res_launch.is_error
        assert res_launch.structured_content == {
            "bundle_id": "com.apple.Notes",
            "pid": 55,
        }

        res_sel = await _dispatch_one(
            loop,
            ToolCall(
                "m-sel",
                "computer_target",
                {
                    "action": "select",
                    "bundle_id": "com.apple.TextEdit",
                    "window_title": "Draft",
                },
            ),
        )
        assert not res_sel.is_error
        assert res_sel.structured_content == {
            "target": "com.apple.TextEdit pid 42 window 7",
            "title": "Draft",
        }

        res_shot = await _dispatch_one(
            loop, ToolCall("m-shot", "computer", {"action": "screenshot"})
        )
        assert not res_shot.is_error

        res_deny = await _dispatch_one(
            loop,
            ToolCall(
                "m-deny",
                "computer_target",
                {"action": "select", "bundle_id": "com.apple.Terminal"},
            ),
        )
        assert res_deny.is_error
        assert (
            res_deny.content
            == "hard_denied: com.apple.Terminal is never allowed (terminal)"
        )

        # Single lease reused across targets/launch/select/capture/denied select.
        ops = [req["op"] for req in seen_ops]
        assert ops.count("open_lease") == 1
        assert ["targets", "launch", "select", "capture", "select"] == [
            op for op in ops if op not in {"open_lease", "close_lease"}
        ]
        assert next(req for req in seen_ops if req["op"] == "select")["window_title"] == "Draft"
    finally:
        await loop.close()
        store.close()
        server.close()
        with suppress(Exception):
            await asyncio.wait_for(server.wait_closed(), hang_guard())


@pytest.mark.asyncio
async def test_approval_subject_parses_and_matches_bundle_id(tmp_path: Path) -> None:
    policy = ApprovalPolicy(
        default=ApprovalDecision.ASK,
        always_allow=["computer_target(select com.apple.TextEdit)"],
    )
    registry = _registry(
        tmp_path,
        computer_executor=FakeComputerExecutor(),
        approval_policy=policy,
        enforce_approvals=True,
    )
    try:
        assert not policy.notices
        resolved_select = registry.resolve_approval_rule(
            parse_approval_rule("computer_target(select com.apple.TextEdit)")
        )
        assert resolved_select == ApprovalRule(
            tool="computer_target",
            action="select",
            subject_pattern="com.apple.TextEdit",
        )
        resolved_launch = registry.resolve_approval_rule(
            parse_approval_rule("computer_target(launch com.apple.TextEdit)")
        )
        assert resolved_launch == ApprovalRule(
            tool="computer_target",
            action="launch",
            subject_pattern="com.apple.TextEdit",
        )
        resolved_list = registry.resolve_approval_rule(
            parse_approval_rule("computer_target(list)")
        )
        assert resolved_list == ApprovalRule(
            tool="computer_target", action="list", subject_pattern=None
        )
        with pytest.raises(ValueError, match="declares no approval subject"):
            registry.resolve_approval_rule(
                parse_approval_rule("computer_target(list com.apple.TextEdit)")
            )

        assert (
            policy.decide(
                registry.resolve_tool_call_capability(
                    ToolCall(
                        "a-1",
                        "computer_target",
                        {"action": "select", "bundle_id": "com.apple.TextEdit"},
                    )
                )
            )
            is ApprovalDecision.ALLOW
        )
        assert (
            policy.decide(
                registry.resolve_tool_call_capability(
                    ToolCall(
                        "a-2",
                        "computer_target",
                        {"action": "select", "bundle_id": "com.apple.Safari"},
                    )
                )
            )
            is ApprovalDecision.ASK
        )
        assert (
            policy.decide(
                registry.resolve_tool_call_capability(
                    ToolCall(
                        "a-3",
                        "computer_target",
                        {"action": "launch", "bundle_id": "com.apple.TextEdit"},
                    )
                )
            )
            is ApprovalDecision.ASK
        )
    finally:
        await registry.close()


def test_tui_render_list_select_launch_folded_and_terminal_safe() -> None:
    cases = [
        (
            "ct-list",
            {"action": "list"},
            'com.apple.TextEdit (pid 42): [1] "Draft"',
            "computer_target list",
        ),
        (
            "ct-select",
            {
                "action": "select",
                "bundle_id": "com.apple.TextEdit",
                "window_title": "Draft",
            },
            'selected com.apple.TextEdit pid 42 window 1 ("Draft")',
            'computer_target select com.apple.TextEdit "Draft"',
        ),
        (
            "ct-launch",
            {"action": "launch", "bundle_id": "com.apple.Notes"},
            "launched com.apple.Notes (pid 55)",
            "computer_target launch com.apple.Notes",
        ),
    ]
    for call_id, args, result_text, expected_header in cases:
        call = ToolCall(call_id, "computer_target", args)
        running_plain = _render_plain(
            render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call))
        )
        assert expected_header in running_plain
        assert "running" in running_plain

        end_event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call_id, result_text, is_error=False),
        )
        rendered = render_event(end_event)
        assert isinstance(rendered, Fold)
        assert expected_header in tool_summary(end_event).plain
        assert expected_header in _render_plain(rendered.summary)
        full_plain = _render_plain(rendered.full)
        assert expected_header in full_plain
        assert result_text in full_plain

    err_event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall(
            "ct-err",
            "computer_target",
            {"action": "select", "bundle_id": "com.apple.Terminal"},
        ),
        tool_result=ToolResult(
            "ct-err",
            "hard_denied: com.apple.Terminal is never allowed",
            is_error=True,
        ),
    )
    rendered_err = render_event(err_event)
    assert not isinstance(rendered_err, Fold)
    err_plain = _render_plain(rendered_err)
    assert "computer_target select com.apple.Terminal" in err_plain
    assert "· error" in err_plain
    assert "hard_denied: com.apple.Terminal is never allowed" in err_plain

    # Terminal escape sequences and newlines in header arguments are neutralized.
    unsafe_call = ToolCall(
        "ct-unsafe",
        "computer_target",
        {
            "action": "select",
            "bundle_id": "\x1b[2Jcom.apple.TextEdit\nfake",
            "window_title": "\x1b]0;pwn\x07Draft\nLine2",
        },
    )
    unsafe_plain = _render_plain(
        render_event(
            StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=unsafe_call)
        )
    )
    assert "\x1b" not in unsafe_plain and "\x07" not in unsafe_plain
    assert "\n" not in unsafe_plain.strip()


@pytest.mark.asyncio
async def test_serve_tcp_renders_list_select_launch_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(
        '[retention]\ndays = 0\n\n[computer]\nexecutor = "fake"\n',
        encoding="utf-8",
    )
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall("ct-1", "computer_target", {"action": "list"}),
                    ToolCall(
                        "ct-2",
                        "computer_target",
                        {"action": "launch", "bundle_id": "com.apple.Notes"},
                    ),
                    ToolCall(
                        "ct-3",
                        "computer_target",
                        {"action": "select", "bundle_id": "com.apple.Notes"},
                    ),
                    ToolCall("ct-4", "computer", {"action": "screenshot"}),
                ]
            ),
            ScriptedTurn([TextContent("targeted and captured")]),
        ]
    )
    server = ZetaServer(
        home=home,
        cwd=tmp_path,
        port=0,
        provider="claude",
        backend_factory=lambda _p, model, _h: (backend, model or "claude-opus-5-5"),
        approval_reconnect_grace=0,
    )
    await server.start()
    assert server.port is not None
    token = json.loads((home / "run" / f"serve.tcp.{server.port}.json").read_text())[
        "token"
    ]
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", server.port, limit=4 * 1024 * 1024
    )
    try:
        features = [
            "session_history_fidelity",
            "session_history_read_v1",
            "session_replay_seq",
        ]
        hello = await request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.2", "token": token, "features": features},
        )
        assert "result" in hello[-1]
        created = await request(
            reader,
            writer,
            2,
            "new_session",
            {"provider": "claude", "model": "claude-opus-5-5"},
        )
        session_id = created[-1]["result"]["session"]["session_id"]
        policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
        assert policy is not None
        policy.default = ApprovalDecision.ALLOW

        await request(reader, writer, 3, "send", {"text": "list launch select"})
        frames = await frames_until_event(reader, "agent_end")
        tool_ends = {
            f["params"]["tool_call"]["id"]: f["params"]
            for f in frames
            if f.get("params", {}).get("event") == "tool_end"
        }
        assert set(tool_ends) == {"ct-1", "ct-2", "ct-3", "ct-4"}
        assert tool_ends["ct-1"]["tool_call"]["name"] == "computer_target"
        assert tool_ends["ct-1"]["tool_call"]["arguments"] == {"action": "list"}
        assert tool_ends["ct-1"]["tool_result"]["is_error"] is False
        assert tool_ends["ct-1"]["tool_result"]["structured_content"]["targets"]

        assert tool_ends["ct-2"]["tool_call"]["arguments"] == {
            "action": "launch",
            "bundle_id": "com.apple.Notes",
        }
        assert tool_ends["ct-2"]["tool_result"]["structured_content"]["bundle_id"] == (
            "com.apple.Notes"
        )

        assert tool_ends["ct-3"]["tool_call"]["arguments"] == {
            "action": "select",
            "bundle_id": "com.apple.Notes",
        }
        assert tool_ends["ct-3"]["tool_result"]["structured_content"]["target"].startswith(
            "com.apple.Notes pid "
        )
        assert tool_ends["ct-4"]["tool_result"]["is_error"] is False

        # Read back persisted tool results via session_history_read.
        await request(
            reader,
            writer,
            4,
            "new_session",
            {"provider": "claude", "model": "claude-opus-5-5"},
        )
        history = await request(
            reader, writer, 5, "session_history_read", {"session_id": session_id}
        )
        stored = {
            row["tool_result"]["tool_call_id"]: row["tool_result"]
            for row in history[-1]["result"]["messages"]
            if row.get("role") == "tool_result" and row.get("tool_result")
        }
        for call_id in ("ct-1", "ct-2", "ct-3"):
            assert stored[call_id]["is_error"] is False
            assert stored[call_id]["content"] == tool_ends[call_id]["tool_result"]["content"]
            assert (
                stored[call_id]["structured_content"]
                == tool_ends[call_id]["tool_result"]["structured_content"]
            )
    finally:
        await close_serve(server, writer)
