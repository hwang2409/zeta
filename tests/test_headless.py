from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.agent.presets import GENERAL_PRESET
from zeta.cli.main import build_parser, main
from zeta.core.approval import ApprovalDecision, ApprovalPolicy, ApprovalRule
from zeta.core.session import SessionManager, env_home
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
)
from zeta.runtime.headless import DENIAL_MARKER, drive_turn, run_headless
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools import ToolRegistry
from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

# hang guard for a cold full cli start on loaded CI runners
CLI_RUN_TIMEOUT = 60


def _capability(
    tool: str, arguments: dict[str, object]
) -> ResolvedCapability:
    subject = "command" if tool == "bash" else None
    return ResolvedCapability(
        tool,
        None,
        True,
        subject,
        None if subject is None else arguments.get(subject),
        ApprovalBinding.NONE,
        None,
        arguments,
    )


async def _drive(loop: AgentLoop, prompt: str, output_format: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await drive_turn(
        loop,
        prompt, origin=MessageOrigin.USER,
        format=output_format,
        stdout=stdout,
        stderr=stderr,
    )
    return code, stdout.getvalue(), stderr.getvalue()


@pytest.mark.asyncio
async def test_headless_thinking_only_max_tokens_is_an_error(tmp_path: Path) -> None:
    loop = AgentLoop(
        FakeBackend(
            [
                ScriptedTurn([ThinkingContent("planning", "sig-1")], stop_reason="max_tokens"),
                ScriptedTurn([ThinkingContent("still planning", "sig-2")], stop_reason="max_tokens"),
            ]
        ),
        ConversationStore(tmp_path),
        skill_catalog=SkillCatalog.empty(),
    )
    code, _stdout, stderr = await _drive(loop, "hello", "text")
    assert code == 1
    assert "output-token limit" in stderr


async def test_headless_text_marks_restarted_assistant_output() -> None:
    final = Message(MessageRole.ASSISTANT, [TextContent("keep me")])

    class RetryingLoop:
        context_assembler = SimpleNamespace(
            descendant_usage={}, descendant_usage_by_model={}
        )

        async def run_turn(
            self,
            _prompt: str,
            *,
            origin: MessageOrigin,
            user_message: Message | None = None,
        ):
            del origin
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="discard me")
            yield StreamEvent(StreamEventType.RETRY, data={"text": "retry scheduled"})
            yield StreamEvent(StreamEventType.ASSISTANT_RESET)
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="keep me")
            yield StreamEvent(StreamEventType.TURN_END, message=final)

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await drive_turn(
        RetryingLoop(),  # type: ignore[arg-type]
        "hello", origin=MessageOrigin.USER,
        format="text",
        stdout=stdout,
        stderr=stderr,
    )

    assert code == 0
    assert stdout.getvalue() == (
        "discard me\n[assistant response restarted]\nkeep me\n"
    )
    assert "retry scheduled" in stderr.getvalue()


@pytest.mark.asyncio
async def test_headless_renders_tool_output_limit_recovery_and_error() -> None:
    class LimitedLoop:
        context_assembler = SimpleNamespace(
            descendant_usage={}, descendant_usage_by_model={}
        )

        async def run_turn(
            self,
            _prompt: str,
            *,
            origin: MessageOrigin,
            user_message: Message | None = None,
        ):
            del origin, user_message
            yield StreamEvent(
                StreamEventType.RETRY,
                data={
                    "kind": "output_limit_recovery",
                    "reason": "max_tokens",
                    "text": "output token limit reached while writing a <write> call",
                },
            )
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo(
                    "max_tokens",
                    "the model reached its output-token limit while thinking and did not produce a reply",
                ),
            )

    code, stdout, stderr = await _drive(LimitedLoop(), "hello", "json")  # type: ignore[arg-type]

    rows = [json.loads(line) for line in stdout.splitlines()]
    assert code == 1
    assert next(row for row in rows if row["type"] == "retry") == {
        "type": "retry",
        "text": "output token limit reached while writing a <write> call",
        "kind": "output_limit_recovery",
        "reason": "max_tokens",
    }
    assert rows[-1] == {
        "type": "error",
        "code": "max_tokens",
        "message": "the model reached its output-token limit while thinking and did not produce a reply",
    }
    assert "max_tokens" in stderr


def test_print_mode_runs_session_hook_inside_async_activation(
    tmp_path: Path,
) -> None:
    home = tmp_path / "isolated-home"
    home.mkdir()
    artifact = home / "session-hook-ran"
    hook_code = f"from pathlib import Path; Path({str(artifact)!r}).write_text('ran')"
    hook = f"{shlex.quote(sys.executable)} -c {shlex.quote(hook_code)}"
    (home / "hooks.toml").write_text(
        f'[[hook]]\nevent = "session_start"\ncommand = {json.dumps(hook)}\n',
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(home)
    environment["PYTHONPATH"] = str(Path(__file__).parents[1]) + os.pathsep + str(Path(__file__).parents[1] / "src")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.support.scripted_cli",
            "--provider",
            "codex",
            "-p",
            "hello",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=CLI_RUN_TIMEOUT,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("you said: hello")
    assert artifact.read_text(encoding="utf-8") == "ran"


@pytest.mark.parametrize(
    "policy_args", [["--tools", "remote__*"], ["--disallowed-tools", "bash"]]
)
def test_restricted_session_disables_command_hooks_by_default(
    tmp_path: Path, policy_args: list[str]
) -> None:
    home = tmp_path / "isolated-home"
    home.mkdir()
    artifact = home / "session-hook-ran"
    (home / "hooks.toml").write_text(
        f'[[hook]]\nevent = "session_start"\ncommand = "touch {artifact}"\n',
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(home)
    environment["PYTHONPATH"] = str(Path(__file__).parents[1]) + os.pathsep + str(Path(__file__).parents[1] / "src")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.support.scripted_cli",
            "--provider",
            "codex",
            *policy_args,
            "-p",
            "hello",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=CLI_RUN_TIMEOUT,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert not artifact.exists()


def test_allow_hooks_explicitly_enables_hooks_in_restricted_session(
    tmp_path: Path,
) -> None:
    home = tmp_path / "isolated-home"
    home.mkdir()
    artifact = home / "session-hook-ran"
    (home / "hooks.toml").write_text(
        f'[[hook]]\nevent = "session_start"\ncommand = "touch {artifact}"\n',
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(home)
    environment["PYTHONPATH"] = str(Path(__file__).parents[1]) + os.pathsep + str(Path(__file__).parents[1] / "src")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.support.scripted_cli",
            "--provider",
            "codex",
            "--tools",
            "remote__*",
            "--allow-hooks",
            "-p",
            "hello",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=CLI_RUN_TIMEOUT,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert artifact.read_text(encoding="utf-8") == ""


def test_headless_json_reports_mcp_mount_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    (home / "mcp.json").write_text(
        json.dumps(
            {"servers": {"broken": {"transport": "stdio", "command": "definitely-not-a-server"}}}
        )
    )
    args = build_parser().parse_args(
        ["--provider", "codex", "--format", "json", "-p", "hi"]
    )

    assert run_headless(args, args.prompt) == 0
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines() if line]
    assert any(event["type"] == "notice" and "broken" in event["text"] for event in events)
    assert "broken" not in captured.err


def test_headless_json_excludes_background_notices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from zeta.runtime import headless

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "--format", "json", "-p", "hi"])

    async def emit_notices(loop: AgentLoop, _prompt: str, **kwargs: Any) -> int:
        loop.tool_registry.background_tasks._notice("background task exited")
        if loop.hooks is not None and loop.hooks.notice_sink is not None:
            loop.hooks.notice_sink("hook notice")
        kwargs["stdout"].write('{"type":"message","role":"assistant","text":"ok"}\n')
        return 0

    monkeypatch.setattr(headless, "drive_turn", emit_notices)
    assert run_headless(args, args.prompt) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line) for line in lines] == [
        {"type": "message", "role": "assistant", "text": "ok"}
    ]


def test_headless_waits_for_cross_model_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from zeta.tui import app as app_module

    class LunaBackend(FakeBackend):
        model = "gpt-5.6-luna"

    child_backend = LunaBackend([
        ScriptedTurn(
            tool_calls=[ToolCall("child-read", "read", {"path": "missing"})],
            usage={"input_tokens": 7, "output_tokens": 2},
        ),
        ScriptedTurn(
            content=[TextContent("implemented")],
            usage={"input_tokens": 3, "output_tokens": 1},
        ),
    ])

    def resolve_child_backend(_loop, model):
        assert model == child_backend.model
        return child_backend, None

    monkeypatch.setattr("zeta.agent.runner.resolve_child_backend", resolve_child_backend)
    parent_backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "implement",
                        "agent",
                        {
                            "prompt": "make the change",
                            "description": "implementation",
                            "model": "gpt-5.6-luna",
                            "background": True,
                        },
                    )
                ],
                usage={"input_tokens": 5, "output_tokens": 1},
            ),
            ScriptedTurn(
                content=[TextContent("finished")],
                usage={"input_tokens": 4, "output_tokens": 1},
            ),
        ]
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(
        parent_backend,
        store,
        max_turns=3,
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
        agent_catalog=AgentCatalog((
            GENERAL_PRESET,
            replace(GENERAL_PRESET, name="luna", model=child_backend.model),
        )),
    )

    async def close() -> None:
        await loop.close()

    monkeypatch.setattr(
        app_module,
        "create_app",
        lambda _args: SimpleNamespace(
            loop=loop, approval_policy=None, ephemeral_root=None, close=close
        ),
    )
    args = build_parser().parse_args(["--provider", "codex", "--format", "json", "-p", "go"])

    assert run_headless(args, args.prompt) == 0
    result = next(message.tool_result for message in branch_messages(store) if message.tool_result)
    assert result.content.startswith("implemented ·")
    assert child_backend.calls
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1]["text"] == "finished"
    assert next(event for event in events if event.get("id") == "child-read")[
        "agent_instance_id"
    ] == f"{store.session_id}:1"
    assert sum(event["usage"]["input_tokens"] for event in events if event["type"] == "usage") == 9
    child_usage = next(event for event in events if event["type"] == "child_usage")
    assert child_usage["usage"]["input_tokens"] == 10
    assert child_usage["by_model"]["gpt-5.6-luna"]["input_tokens"] == 10


async def test_text_mode_prints_final_message_and_exits_zero(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("hello world")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())

    code, out, err = await _drive(loop, "greet", "text")

    assert code == 0
    assert out == "hello world\n"
    assert err == ""


async def test_json_mode_streams_documented_lifecycle(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    backend = FakeBackend(
        [
            ScriptedTurn(
                content=[TextContent("done")],
                usage={"input_tokens": 3, "output_tokens": 4},
            )
        ]
    )
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())

    code, out, err = await _drive(loop, "hi", "json")

    assert code == 0
    assert err == ""
    events = [json.loads(line) for line in out.splitlines() if line]
    types = [event["type"] for event in events]
    assert types[0] == "turn_start"
    assert events[0]["prompt"] == "hi"
    assert "usage" in types
    usage_event = next(event for event in events if event["type"] == "usage")
    assert usage_event["usage"]["input_tokens"] == 3
    assert "turn_end" in types
    assert next(event for event in events if event["type"] == "turn_end")["tool_calls"] == 0
    assert types[-1] == "message"
    assert events[-1] == {"type": "message", "role": "assistant", "text": "done"}


async def test_json_mode_records_tool_call_and_result(tmp_path: Path) -> None:
    tool_call = ToolCall("call-1", "echo", {"value": "ok"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[tool_call]),
            ScriptedTurn(content=[TextContent("finished")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("echo", lambda arguments: f"got {arguments['value']}")
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())

    code, out, _err = await _drive(loop, "run", "json")

    assert code == 0
    events = [json.loads(line) for line in out.splitlines() if line]
    call_event = next(event for event in events if event["type"] == "tool_call")
    assert call_event == {
        "type": "tool_call",
        "id": "call-1",
        "name": "echo",
        "arguments": {"value": "ok"},
    }
    result_event = next(event for event in events if event["type"] == "tool_result")
    assert result_event["id"] == "call-1"
    assert result_event["name"] == "echo"
    assert result_event["is_error"] is False
    assert result_event["content"] == "got ok"


async def test_json_mode_bounds_large_tool_result(tmp_path: Path) -> None:
    call = ToolCall("call-1", "spam", {})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    big = "a" * 20_000
    registry.register("spam", lambda arguments: big)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())

    code, out, _err = await _drive(loop, "go", "json")

    assert code == 0
    events = [json.loads(line) for line in out.splitlines() if line]
    result_event = next(event for event in events if event["type"] == "tool_result")
    assert "[truncated:" in result_event["content"]
    assert len(result_event["content"]) < len(big)


async def test_json_mode_tool_result_bound_is_byte_based(tmp_path: Path) -> None:
    from zeta.runtime.headless import TOOL_RESULT_MAX_BYTES

    call = ToolCall("call-1", "wide", {})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    # Four-byte UTF-8 emoji: char count is well under the limit, byte count is
    # well over it. Char-based bounds would silently ship the whole payload.
    big = "\U0001f600" * (TOOL_RESULT_MAX_BYTES // 2)
    registry.register("wide", lambda arguments: big)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())

    code, out, _err = await _drive(loop, "go", "json")

    assert code == 0
    events = [json.loads(line) for line in out.splitlines() if line]
    result_event = next(event for event in events if event["type"] == "tool_result")
    assert "[truncated:" in result_event["content"]
    assert len(result_event["content"].encode("utf-8")) <= (TOOL_RESULT_MAX_BYTES + 64)


async def test_json_mode_bounds_large_tool_call_arguments(tmp_path: Path) -> None:
    from zeta.runtime.headless import TOOL_RESULT_MAX_BYTES

    big_arg = "z" * (TOOL_RESULT_MAX_BYTES * 2)
    call = ToolCall("call-1", "sink", {"payload": big_arg})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("sink", lambda arguments: "ok")
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())

    code, out, _err = await _drive(loop, "go", "json")

    assert code == 0
    events = [json.loads(line) for line in out.splitlines() if line]
    call_event = next(event for event in events if event["type"] == "tool_call")
    arguments = call_event["arguments"]
    assert isinstance(arguments, str)
    assert "[truncated:" in arguments
    assert len(arguments.encode("utf-8")) <= (TOOL_RESULT_MAX_BYTES + 64)


async def test_headless_hook_rejection_does_not_show_yolo_hint(tmp_path: Path) -> None:
    call = ToolCall("call-1", "vetoed", {})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("recovered")]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("vetoed", lambda arguments: "must not run")
    registry.set_pre_execute_hook(lambda name, arguments: False)
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())

    code, out, err = await _drive(loop, "start", "text")

    assert code == 0
    assert "recovered" in out
    # Hook denial is distinct from approval-required denial. Headless must not
    # falsely suggest --yolo unlocks it — that only unlocks the approval path.
    assert "--yolo" not in err
    tool_results = [message.tool_result for message in branch_messages(store) if message.tool_result]
    assert tool_results[0].content == "tool execution denied by hook"


def test_headless_run_headless_hard_denies_always_ask_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Governance: headless must never block on ASK prompts.

    Even if a caller populates always_ask, the headless driver must strip it
    so the run terminates instead of polling for a UI answer that will never
    come.
    """

    from zeta.runtime.headless import run_headless

    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "hi"])

    import zeta.tui.app as tui_app

    original_create_app = tui_app.create_app
    captured: list[Any] = []

    def _wrapped_create_app(parsed: argparse.Namespace) -> tui_app.TUIApp:
        app = original_create_app(parsed)
        policy = app.approval_policy
        assert policy is not None
        policy.always_ask = frozenset({"anything"})
        captured.append(policy)
        return app

    monkeypatch.setattr(tui_app, "create_app", _wrapped_create_app)

    code = run_headless(args, args.prompt)
    capsys.readouterr()

    assert code == 0
    assert captured, "wrapped create_app should have been called"
    policy = captured[0]
    assert policy.always_ask == frozenset()
    assert policy.default is ApprovalDecision.DENY


def test_headless_respects_settings_yolo_without_cli_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """settings.toml yolo=true must reach the headless policy the same way
    it reaches the TUI: no --yolo on the command line, no --no-yolo, but the
    resolved default is ALLOW so headless does not clobber it to DENY.
    """

    from zeta.runtime.headless import run_headless

    home = tmp_path / "zeta-home"
    home.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    (home / "settings.toml").write_text("yolo = true\n")

    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "hi"])
    assert args.yolo is None

    import zeta.tui.app as tui_app

    original_create_app = tui_app.create_app
    captured_policies: list[ApprovalPolicy] = []

    def _wrapped_create_app(parsed: argparse.Namespace) -> tui_app.TUIApp:
        app = original_create_app(parsed)
        assert app.approval_policy is not None
        captured_policies.append(app.approval_policy)
        return app

    monkeypatch.setattr(tui_app, "create_app", _wrapped_create_app)

    code = run_headless(args, args.prompt)
    capsys.readouterr()

    assert code == 0
    assert captured_policies, "wrapped create_app should have been called"
    policy = captured_policies[0]
    assert policy.default is ApprovalDecision.ALLOW


def test_headless_no_yolo_flag_beats_settings_yolo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--no-yolo on the CLI must override settings.toml yolo=true and force
    the headless policy back to DENY.
    """

    from zeta.runtime.headless import run_headless

    home = tmp_path / "zeta-home"
    home.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    (home / "settings.toml").write_text("yolo = true\n")

    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "--no-yolo", "-p", "hi"])
    assert args.yolo is False

    import zeta.tui.app as tui_app

    original_create_app = tui_app.create_app
    captured_policies: list[ApprovalPolicy] = []

    def _wrapped_create_app(parsed: argparse.Namespace) -> tui_app.TUIApp:
        app = original_create_app(parsed)
        assert app.approval_policy is not None
        captured_policies.append(app.approval_policy)
        return app

    monkeypatch.setattr(tui_app, "create_app", _wrapped_create_app)

    code = run_headless(args, args.prompt)
    capsys.readouterr()

    assert code == 0
    assert captured_policies, "wrapped create_app should have been called"
    policy = captured_policies[0]
    assert policy.default is ApprovalDecision.DENY


def test_headless_hard_denies_argument_scoped_ask_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression (ZETA-86): a scoped ask rule from settings is neutralised too.

    The override assigns an empty rule set; if the rule representation ever
    stops flowing through that assignment, a ``bash(git push*)`` ask rule
    would survive and headless would poll for a UI answer that never comes.
    """

    from zeta.runtime.headless import run_headless

    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text('[approval]\nask = ["bash(git push*)"]\n', encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "hi"])

    import zeta.tui.app as tui_app

    original_create_app = tui_app.create_app
    captured_policies: list[ApprovalPolicy] = []

    def _wrapped_create_app(parsed: argparse.Namespace) -> tui_app.TUIApp:
        app = original_create_app(parsed)
        policy = app.approval_policy
        assert policy is not None
        assert policy.always_ask == {ApprovalRule("bash", "git push*")}
        assert policy.decide(_capability("bash", {"command": "git push"})) is ApprovalDecision.ASK
        captured_policies.append(policy)
        return app

    monkeypatch.setattr(tui_app, "create_app", _wrapped_create_app)

    code = run_headless(args, args.prompt)
    capsys.readouterr()

    assert code == 0
    policy = captured_policies[0]
    assert policy.always_ask == frozenset()
    assert policy.default is ApprovalDecision.DENY


def test_headless_yolo_denies_ask_rule_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression (AR-002): under yolo an ask rule must deny, not wait forever.

    Headless cannot answer ASK, so the ask rule becomes a deny rule while
    the yolo default still allows every other tool.
    """

    from zeta.runtime.headless import run_headless

    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text(
        'yolo = true\n[approval]\nask = ["bash(git push*)"]\n', encoding="utf-8"
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "hi"])

    import zeta.tui.app as tui_app

    original_create_app = tui_app.create_app
    captured_policies: list[ApprovalPolicy] = []

    def _wrapped_create_app(parsed: argparse.Namespace) -> tui_app.TUIApp:
        app = original_create_app(parsed)
        assert app.approval_policy is not None
        captured_policies.append(app.approval_policy)
        return app

    monkeypatch.setattr(tui_app, "create_app", _wrapped_create_app)

    code = run_headless(args, args.prompt)
    capsys.readouterr()

    assert code == 0
    policy = captured_policies[0]
    assert policy.default is ApprovalDecision.ALLOW
    assert policy.decide(_capability("bash", {"command": "git push"})) is ApprovalDecision.DENY
    assert policy.decide(_capability("bash", {"command": "git status"})) is ApprovalDecision.ALLOW
    assert policy.always_ask == frozenset()
    assert policy.decide(_capability("bash", {"command": "git push origin main"})) is ApprovalDecision.DENY
    assert policy.decide(_capability("bash", {"command": "git status"})) is ApprovalDecision.DENY


def test_headless_reports_dropped_scoped_rules_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from zeta.runtime.headless import run_headless

    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text('[approval]\nallow = ["todo(*)"]\n', encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "hi"])

    code = run_headless(args, args.prompt)
    captured = capsys.readouterr()

    assert code == 0
    assert "dropped rule 'todo(*)'" in captured.err
    assert "dropped rule" not in captured.out


async def test_headless_denies_ask_tool_and_writes_stderr_note(tmp_path: Path) -> None:
    call = ToolCall("call-1", "danger", {})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("recovered")]),
        ]
    )
    store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(default=ApprovalDecision.DENY, store=store)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("danger", lambda arguments: "must not run")
    loop = AgentLoop(backend, store, registry=registry, approval_policy=policy, skill_catalog=SkillCatalog.empty())

    code, out, err = await _drive(loop, "start", "text")

    assert code == 0
    assert "recovered" in out
    assert "denied tool call 'danger'" in err
    assert "--yolo" in err
    tool_results = [message.tool_result for message in branch_messages(store) if message.tool_result]
    assert tool_results[0].content == DENIAL_MARKER


async def test_max_turns_error_returns_exit_one(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("call-1", "loop", {})]),
            ScriptedTurn(tool_calls=[ToolCall("call-2", "loop", {})]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("loop", lambda arguments: "again")
    loop = AgentLoop(backend, store, registry=registry, max_turns=1, skill_catalog=SkillCatalog.empty())

    code, out, err = await _drive(loop, "start", "text")

    assert code == 1
    assert out == ""
    assert "max_turns" in err


async def test_json_mode_surfaces_error_event(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("call-1", "loop", {})]),
            ScriptedTurn(tool_calls=[ToolCall("call-2", "loop", {})]),
        ]
    )
    store = ConversationStore(tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("loop", lambda arguments: "again")
    loop = AgentLoop(backend, store, registry=registry, max_turns=1, skill_catalog=SkillCatalog.empty())

    code, out, err = await _drive(loop, "start", "json")

    assert code == 1
    events = [json.loads(line) for line in out.splitlines() if line]
    error_events = [event for event in events if event["type"] == "error"]
    assert error_events and error_events[-1]["code"] == "max_turns"
    assert "max_turns" in err


def test_cli_headless_scripted_provider_writes_final_text_to_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "hello"])
    assert args.prompt == "hello"

    code = run_headless(args, args.prompt)

    captured = capsys.readouterr()
    assert code == 0
    assert "you said: hello" in captured.out
    assert captured.err == ""
    # session persisted for this working directory
    cwd = str(tmp_path.resolve())
    sessions = [item for item in SessionManager(env_home()).list_sessions() if item.cwd == cwd]
    assert sessions, "headless run should persist a session"


def test_cli_headless_json_mode_yields_valid_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "greet", "--format", "json"])

    code = run_headless(args, args.prompt)

    captured = capsys.readouterr()
    assert code == 0
    lines = [line for line in captured.out.splitlines() if line]
    events = [json.loads(line) for line in lines]
    assert events[0]["type"] == "turn_start"
    assert events[0]["prompt"] == "greet"
    assert events[-1]["type"] == "message"
    assert "you said: greet" in events[-1]["text"]


def test_cli_headless_resume_reuses_persisted_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    parser = build_parser()

    first = parser.parse_args(["--provider", "codex", "-p", "first turn"])
    assert run_headless(first, first.prompt) == 0
    capsys.readouterr()

    manager = SessionManager(env_home())
    cwd = str(tmp_path.resolve())
    sessions = [item for item in manager.list_sessions() if item.cwd == cwd]
    assert len(sessions) == 1
    session_id = sessions[0].session_id

    second = parser.parse_args(["--provider", "codex", "--resume", session_id, "-p", "second turn"])
    assert run_headless(second, second.prompt) == 0
    capsys.readouterr()

    resumed = ConversationStore(manager.sessions_dir, session_id=session_id)
    user_texts = [
        "".join(block.text for block in message.content if isinstance(block, TextContent))
        for message in branch_messages(resumed)
        if message.role.value == "user"
    ]
    assert "first turn" in user_texts
    assert "second turn" in user_texts


def test_cli_rejects_empty_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "-p", "   "])
    code = run_headless(args, args.prompt)
    captured = capsys.readouterr()
    assert code == 2
    assert "nonempty" in captured.err


def test_cli_format_requires_print_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        main(["--provider", "codex", "--format", "json"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "--format requires --print" in captured.err
