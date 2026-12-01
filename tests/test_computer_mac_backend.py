"""MacBackend translation of the helper protocol, and the tool's per-action error messages."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import threading
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from zeta.config.settings import ComputerUseConfig, load_settings, resolve
from zeta.core.project_context import ProjectContext
from zeta.core.session import SessionManager
from zeta.core.slash import UsageTracker, build_slash_status
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.runtime.cleanup import close_session
from zeta.runtime.composition import compose_runtime
from zeta.runtime.status import capture_slash_status
from zeta.server.event_contract import tool_end
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.server.runtime import ServerRuntime
from zeta.server.slash_commands import run_command
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools import ToolRegistry
from zeta.tools.computer import mac as mac_module
from zeta.tools.computer.backend import (
    Button,
    ComputerError,
    Modifiers,
    ScreenFrame,
    ScreenState,
    SettleOutcome,
)
from zeta.tools.computer.fake import FakeBackend
from zeta.tools.computer.mac import MacBackend
from zeta.tools.computer.scaling import ScreenGeometry
from zeta.tui.app import _status_card_lines
from zeta.tui.render import render_event

FAKE = Path(__file__).parent / "fixtures" / "computer_fake_helper.py"


def make_backend() -> MacBackend:
    return MacBackend([sys.executable, str(FAKE)])


@pytest.mark.asyncio
@pytest.mark.parametrize("visual", [False, True])
async def test_repeated_cancellation_drains_one_cleanup_and_restarts(visual: bool) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.release = threading.Event()
            self.request_started = threading.Event()
            self.started = 0
            self.cancelled = 0
            self.closed = 0

        def start(self) -> None:
            self.started += 1

        def request(self, op: str, **_args: object) -> dict:
            if op == "hello":
                return {"screen_recording": True, "accessibility": True, "kill_switch": True}
            if op == "settle":
                assert _args["timeout"] == pytest.approx(0.4)
                assert type(_args["deadline_ns"]) is int
            self.request_started.set()
            self.release.wait(10)
            return {}

        def cancel(self) -> None:
            self.cancelled += 1
            self.release.set()

        def close(self) -> None:
            self.closed += 1

    client = FakeClient()
    backend = make_backend()
    backend._client = client  # type: ignore[assignment]
    dispatch = backend.settle("dev.zeta.fake", duration=0.25) if visual else backend.move(1, 2)
    call = asyncio.create_task(dispatch)
    await asyncio.wait_for(asyncio.to_thread(client.request_started.wait, 10), 10)
    call.cancel()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, 10)
    assert (client.cancelled, client.closed, backend._spawn) == (1, 1, None)

    await asyncio.wait_for(backend._call("move", x=1, y=2), 10)
    assert client.started == 2


def _compose(tmp_path: Path, computer: ComputerUseConfig):
    config = resolve(
        load_settings(home=tmp_path / "home").settings,
        cli_provider="codex",
        cli_model="offline",
        cli_yolo=None,
        cli_token_budget=None,
    )
    return compose_runtime(
        home=tmp_path / "home",
        cwd=tmp_path,
        manager=SessionManager(tmp_path / "home"),
        config=dataclasses.replace(config, computer=computer),
        provider="codex",
        model="offline",
        project_context=ProjectContext("system", ()),
        backend_builder=lambda *_args, **_kwargs: (object(), "offline"),
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    )


@pytest.mark.asyncio
async def test_composition_closes_helper_on_session_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = make_backend()
    monkeypatch.setattr(mac_module, "make_mac_backend", lambda _config=None: backend)
    runtime = await asyncio.to_thread(
        _compose, tmp_path, ComputerUseConfig(enabled=True, default_app_access="allow")
    )
    try:
        await backend.state()
        assert backend._client._proc is not None
    finally:
        await close_session(runtime.loop)
    assert backend._client._proc is None


@pytest.mark.asyncio
@pytest.mark.parametrize("default, expected", [("deny", "the allow-list is empty"), ("allow", "default app access=allow")])
async def test_status_reports_effective_empty_allow_list_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, default: str, expected: str
) -> None:
    monkeypatch.setattr(mac_module, "make_mac_backend", lambda _config=None: None)
    runtime = await asyncio.to_thread(
        _compose,
        tmp_path,
        ComputerUseConfig(enabled=True, default_app_access=default),
    )
    try:
        loop = runtime.loop
        snapshot = capture_slash_status(
            loop,
            session_id=runtime.opened.metadata.session_id,
            provider="codex",
            model="offline",
            context_files=(),
            vim_mode=False,
            pending_approvals=(),
            usage_tracker=UsageTracker(loop.context_assembler, provider="codex"),
            project_context_health=None,
        )
        tui_text = "\n".join(
            "".join(text for _style, text in line)
            for line in _status_card_lines(build_slash_status(snapshot))
        )
        serve = ServerRuntime.borrowed(
            home=tmp_path / "home",
            opened=runtime.opened,
            loop=loop,
            policy=runtime.policy,
            project_dir=runtime.project_dir,
            repo_root=runtime.repo_root,
        )
        result = await run_command(serve, "/status")
    finally:
        await close_session(runtime.loop)
    assert result["kind"] == "output"
    for text in (tui_text, result["text"]):
        assert "computer: enabled, allowed app count=0" in text
        assert expected in text
        if default == "deny":
            assert '[computer.macos.bundle_ids]\n"com.apple.Safari" = "allow"' in text


@pytest.mark.asyncio
async def test_screenshot_decodes_frame() -> None:
    backend = make_backend()
    try:
        frame = await backend.screenshot()
    finally:
        backend.close()
    assert isinstance(frame, ScreenFrame)
    assert frame.media_type == "image/png"
    assert frame.width == 1 and frame.height == 1 and frame.scale == 2.0
    assert frame.image.startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_state_and_cursor_round_trip() -> None:
    backend = make_backend()
    try:
        state = await backend.state()
        cursor = await backend.cursor_position()
    finally:
        backend.close()
    assert state == ScreenState(False, False, "dev.zeta.fake")
    assert cursor == (12, 34)


@pytest.mark.asyncio
async def test_helper_error_maps_to_computer_error() -> None:
    backend = make_backend()
    try:
        with pytest.raises(ComputerError) as excinfo:
            await backend.screenshot(99)  # fixture sentinel -> secure_input error
    finally:
        backend.close()
    assert excinfo.value.code == "secure_input"


@pytest.mark.asyncio
async def test_read_text_accepts_only_bounded_string_replies() -> None:
    backend = make_backend()
    try:
        assert await backend.read_text("text", "dev.zeta.fake") == "a\n🙂"
        for element_id in ("number", "huge"):
            with pytest.raises(ComputerError, match="invalid AX text reply"):
                await backend.read_text(element_id, "dev.zeta.fake")
    finally:
        backend.close()


class _RefusingBackend(FakeBackend):
    """A backend whose click is refused, to check the tool's per-action message."""

    async def screenshot(self, display: int | None = None) -> ScreenFrame:
        raise AssertionError("not called")

    async def click(self, x: int, y: int, button: Button, count: int, modifiers: Modifiers = ()) -> None:
        raise ComputerError("locked", "screen is locked")


@pytest.mark.asyncio
async def test_tool_reports_action_specific_refusal(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        computer=ComputerUseConfig(enabled=True, default_app_access="allow"),
    )
    registry.computer_backend = _RefusingBackend()  # type: ignore[assignment]
    registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1.0, 0, 0)
    try:
        result = await registry.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [1, 2]})
        )
    finally:
        await registry.close()
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "left_click failed" in text
    assert "screen is locked" in text


def _receipt(call: ToolCall, result: dict) -> tuple[str, bytes]:
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id, result["content"][0]["text"], result["isError"],
            content_blocks=result["content"], structured_content=result["structuredContent"],
        ),
    )
    out = StringIO()
    Console(file=out, width=140, force_terminal=False).print(render_event(event))
    wire = FrameCodec().notification(EventDescriptor.TOOL_END, "session", **tool_end(event))
    return out.getvalue(), wire


@pytest.mark.asyncio
async def test_settle_evidence_renders_in_tui_and_serve(tmp_path: Path) -> None:
    class UnchangedBackend(FakeBackend):
        async def settle(self, bundle, *, token=None, duration=0.75):
            return SettleOutcome(230, 3, False, False)

    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), computer=ComputerUseConfig(
        enabled=True, default_app_access="allow",
    ))
    registry.computer_backend = UnchangedBackend()
    call = ToolCall("verify", "computer", {"action": "type", "text": "private fixture input"})
    try:
        result = await registry.execute(call)
    finally:
        await registry.close()

    tui, wire = _receipt(call, result)
    assert "settle 230 ms, 3 probes" in tui
    assert "no visible change" in tui
    assert b'"settle":{"elapsed_ms":230,"samples":3,"changed":false,"timed_out":false}' in wire
    assert b"private fixture input" not in wire


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable_at", ["fingerprint", "settle"])
async def test_unverified_window_skips_settle_without_retrying_input(tmp_path: Path, unavailable_at: str) -> None:
    ops = []

    class UnverifiedBackend(FakeBackend):
        async def fingerprint(self, bundle):
            ops.append("fingerprint")
            if unavailable_at == "fingerprint":
                raise ComputerError("settle_unavailable", "settle unavailable")
            return 1

        async def settle(self, bundle, *, token=None, duration=0.75):
            ops.append("settle")
            raise ComputerError("settle_unavailable", "settle unavailable")

    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), computer=ComputerUseConfig(
        enabled=True, default_app_access="allow",
    ))
    backend = registry.computer_backend = UnverifiedBackend()
    call = ToolCall("skip", "computer", {"action": "type", "text": "fixture"})
    try:
        result = await registry.execute(call)
    finally:
        await registry.close()

    assert not result["isError"], "missing probe identity must not fail the input"
    assert [action for action in backend.actions if action[0] != "state"] == [
        ("type_text", "fixture"), ("screenshot", None),
    ], "missing probe identity must neither skip nor retry the input or final capture"
    assert ops == (["fingerprint"] if unavailable_at == "fingerprint" else ["fingerprint", "settle"])
    assert result["content"][-1]["text"] == "settle unavailable"
    assert "settle" not in result["structuredContent"]["computer"]
    tui, wire = _receipt(call, result)
    assert "settle unavailable" in tui
    assert b'"settle_unavailable":true' in wire


@pytest.mark.asyncio
@pytest.mark.parametrize("missing,grant,granted", [
    ("screen_recording", "Screen & System Audio Recording", "Accessibility"),
    ("accessibility", "Accessibility", "Screen & System Audio Recording"),
])
async def test_missing_grant_refuses_before_input_and_shows_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str, grant: str, granted: str,
) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_MISSING", missing)
    registry = ToolRegistry(
        tmp_path, skill_catalog=SkillCatalog.empty(),
        computer=ComputerUseConfig(enabled=True, default_app_access="allow"),
    )
    backend = registry.computer_backend = make_backend()
    registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1.0, 0, 0)
    call = ToolCall("c", "computer", {"action": "left_click", "coordinate": [1, 2]})
    try:
        result = await registry.execute(call)
    finally:
        await asyncio.to_thread(backend.close)
        await registry.close()
    assert result["isError"] is True, "preflight must refuse input when a grant is missing"
    assert ops.read_text().splitlines() == ["hello"]
    tui, wire = _receipt(call, result)
    for text in (result["content"][0]["text"], " ".join(tui.split()), wire.decode()):
        assert f"System Settings > Privacy & Security > {grant}" in text
        assert granted not in text
        assert str(Path(sys.executable).resolve()) in text
        assert "re-toggle" in text


@pytest.mark.asyncio
async def test_first_receipt_warns_before_late_kill_switch_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_KILL_WARNING", "1")
    registry = ToolRegistry(
        tmp_path, skill_catalog=SkillCatalog.empty(),
        computer=ComputerUseConfig(enabled=True, default_app_access="allow"),
    )
    backend = registry.computer_backend = make_backend()
    registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1.0, 0, 0)
    call = ToolCall("c", "computer", {"action": "cursor_position"})
    try:
        result = await registry.execute(call)
        again = await registry.execute(call)
    finally:
        await asyncio.to_thread(backend.close)
        await registry.close()
    assert result["isError"] is again["isError"] is False
    tui, wire = _receipt(call, result)
    for text in (tui, wire.decode()):
        assert "kill switch unavailable" in text, "first receipt must not depend on stderr arriving"
        assert "ctrl+opt+cmd+esc" not in text
    assert ops.read_text().splitlines() == ["hello", "state", "cursor_position", "state", "cursor_position"]
