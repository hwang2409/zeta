"""Tests for the opt-in ``computer`` tool and its backend seam (slice 1)."""

from __future__ import annotations

import asyncio
import base64
import json
from collections import Counter
from contextlib import asynccontextmanager
from io import StringIO
from pathlib import Path
from textwrap import dedent

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend as FakeModelBackend
from tests.support.owned import await_or_fail
from zeta.agent.tool_results import validated_tool_result
from zeta.config.settings import (
    SETTINGS_FILENAME,
    ComputerUseConfig,
    computer_allow_guidance,
    load_settings,
    resolve,
)
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalPolicy
from zeta.core.retention.computer import ComputerScreenshotRetention
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import dispatch_tool_calls
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    ToolCall,
)
from zeta.providers.anthropic import build_messages_payload
from zeta.providers.codex import build_responses_payload
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import tool_end
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import computer as computer_module
from zeta.tools.computer.backend import (
    AccessibilitySnapshot,
    ComputerError,
    ScreenState,
    SettleOutcome,
)
from zeta.tools.computer.fake import FakeBackend
from zeta.tools.computer.observation import (
    describe_snapshot,
    describe_text,
    valid_element_id,
)
from zeta.tools.computer.scaling import ScreenGeometry
from zeta.tui.render import render_event


@asynccontextmanager
async def _computer_registry(
    tmp_path: Path, *, enabled: bool = True, backend: FakeBackend | None = None
):
    registry = ToolRegistry(
        tmp_path, skill_catalog=SkillCatalog.empty(), computer=ComputerUseConfig(enabled=enabled, default_app_access="allow")
    )
    if backend is not None:
        registry.computer_backend = backend
    try:
        yield registry
    finally:
        await registry.close()


def _ops(backend: FakeBackend) -> list[tuple]:
    return [action for action in backend.actions if action[0] != "state"]


_ACTION_CASES = [
    ({"action": "screenshot"}, [("state",), ("screenshot", None)]),
    ({"action": "observe"}, [("state",), ("state",), ("ax_snapshot", "com.example.app"), ("state",), ("screenshot", None), ("state",)]),
    ({"action": "left_click", "coordinate": [10, 20]}, [("state",), ("click", 10, 20, "left", 1), ("state",), ("screenshot", None)]),
    ({"action": "right_click", "coordinate": [1, 2]}, [("state",), ("click", 1, 2, "right", 1), ("state",), ("screenshot", None)]),
    ({"action": "middle_click", "coordinate": [2, 3]}, [("state",), ("click", 2, 3, "middle", 1), ("state",), ("screenshot", None)]),
    ({"action": "double_click", "coordinate": [3, 4]}, [("state",), ("click", 3, 4, "left", 2), ("state",), ("screenshot", None)]),
    ({"action": "triple_click", "coordinate": [5, 6]}, [("state",), ("click", 5, 6, "left", 3), ("state",), ("screenshot", None)]),
    ({"action": "mouse_move", "coordinate": [7, 8]}, [("state",), ("move", 7, 8), ("state",), ("screenshot", None)]),
    ({"action": "left_click_drag", "start_coordinate": [0, 0], "coordinate": [4, 5]}, [("state",), ("drag", [(0, 0), (4, 5)]), ("state",), ("screenshot", None)]),
    ({"action": "left_mouse_down", "coordinate": [9, 1]}, [("state",), ("mouse_down", 9, 1, "left"), ("state",), ("screenshot", None)]),
    ({"action": "left_mouse_up", "coordinate": [2, 3]}, [("state",), ("mouse_up", 2, 3, "left"), ("state",), ("screenshot", None)]),
    ({"action": "type", "text": "hi"}, [("state",), ("type_text", "hi"), ("state",), ("screenshot", None)]),
    ({"action": "key", "text": "cmd+s"}, [("state",), ("key", "cmd+s"), ("state",), ("screenshot", None)]),
    ({"action": "scroll", "coordinate": [1, 1], "scroll_direction": "down", "scroll_amount": 3}, [("state",), ("scroll", 1, 1, 0, -3), ("state",), ("screenshot", None)]),
    ({"action": "cursor_position"}, [("state",), ("cursor_position",)]),
    ({"action": "wait"}, [("state",), ("state",), ("screenshot", None)]),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("arguments", "expected_actions"), _ACTION_CASES, ids=[row[0]["action"] for row in _ACTION_CASES])
async def test_computer_action_acceptance_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict, expected_actions: list[tuple]) -> None:
    original_sleep = asyncio.sleep

    async def yielding_sleep(_delay: float) -> None:
        await original_sleep(0)

    monkeypatch.setattr(computer_module.asyncio, "sleep", yielding_sleep)
    backend = FakeBackend(cursor=(42, 7))
    config = ComputerUseConfig(enabled=True, bundle_ids={"com.example.app": "allow"})
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_config = config
        registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1, 0, 0)
        result = await registry.execute(ToolCall("case", "computer", arguments))

    action = arguments["action"]
    has_screenshot = action != "cursor_position"
    assert result["isError"] is False
    assert result["structuredContent"]["computer"] == {
        "action": action,
        "control": "idle",
        "kill_switch": "ctrl+opt+cmd+esc",
        "frontmost_bundle_id": "com.example.app",
        "has_screenshot": has_screenshot,
        **({"ax_elements": 0, "ax_partial": False} if action == "observe" else {}),
        **({"settle": {"changed": True, "elapsed_ms": 0, "samples": 1, "timed_out": False}}
           if action in {"left_click", "right_click", "middle_click", "double_click", "triple_click",
                         "left_click_drag", "type", "key", "scroll"} else {}),
    }
    if "settle" in result["structuredContent"]["computer"]:
        expected_actions = [("state",), *expected_actions, ("state",)]
    assert backend.actions == expected_actions
    assert any(block["type"] == "image" for block in result["content"]) is has_screenshot
    if action == "cursor_position":
        assert result["structuredContent"] == {
            "computer": result["structuredContent"]["computer"],
            "x": 42,
            "y": 7,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "arguments", "frontmost", "control", "is_error", "expected_actions", "message"),
    [
        ("no_backend", {"action": "screenshot"}, None, "idle", True, [], "no computer backend"),
        ("absent_bundle", {"action": "screenshot"}, None, "denied", True, [("state",)], "not allowed"),
        ("empty_bundle", {"action": "screenshot"}, "", "denied", True, [("state",)], "not allowed"),
        ("unknown_bundle", {"action": "screenshot"}, "com.unknown.app", "denied", True, [("state",)], "not allowed"),
        ("no_prefix", {"action": "screenshot"}, "com.example.app.beta", "denied", True, [("state",)], "not allowed"),
        ("locked", {"action": "screenshot"}, "com.example.app", "idle", True, [("state",)], "locked"),
        ("secure", {"action": "screenshot"}, "com.example.app", "idle", True, [("state",)], "secure input"),
        ("killed", {"action": "left_click", "coordinate": [1, 2]}, "com.example.app", "killed", True, [("state",), ("click", 1, 2, "left", 1)], "kill switch"),
        ("backend_error", {"action": "left_click", "coordinate": [1, 2]}, "com.example.app", "idle", True, [("state",), ("click", 1, 2, "left", 1)], "input failed"),
        ("focus_change", {"action": "left_click", "coordinate": [1, 2]}, "com.denied.app", "denied", False, [("state",), ("click", 1, 2, "left", 1), ("state",)], "screenshot failed"),
        ("capture_failure", {"action": "left_click", "coordinate": [1, 2]}, "com.example.app", "idle", False, [("state",), ("click", 1, 2, "left", 1), ("state",), ("screenshot", None)], "done; screenshot failed"),
        ("optional_coordinate", {"action": "left_click"}, "com.example.app", "idle", False, [("state",), ("cursor_position",), ("click", 0, 0, "left", 1), ("state",), ("screenshot", None)], "screenshot"),
    ],
)
async def test_computer_exit_acceptance_table(tmp_path: Path, case: str, arguments: dict, frontmost: str | None, control: str, is_error: bool, expected_actions: list[tuple], message: str) -> None:
    class CaseBackend(FakeBackend):
        async def state(self) -> ScreenState:
            self.actions.append(("state",))
            return ScreenState(self.locked, self.secure_input, self.frontmost_bundle_id)

        async def click(self, x: int, y: int, button: str, count: int, modifiers: tuple[str, ...] = ()) -> None:
            self.actions.append(("click", x, y, button, count))
            if case == "focus_change":
                self.frontmost_bundle_id = "com.denied.app"
            if case == "killed":
                raise ComputerError("killed", "kill switch engaged")
            if case == "backend_error":
                raise ComputerError("internal", "input failed")

        async def screenshot(self, display: int | None = None):
            if case == "capture_failure":
                self.actions.append(("screenshot", display))
                raise ComputerError("not_permitted", "screen recording denied")
            return await super().screenshot(display)

    initial_bundle = "com.example.app" if case in {"focus_change", "capture_failure"} else frontmost
    backend = None if case == "no_backend" else CaseBackend(frontmost_bundle_id=initial_bundle, locked=case == "locked", secure_input=case == "secure")
    config = ComputerUseConfig(enabled=True, bundle_ids={"com.example.app": "allow", "com.changed.app": "allow"})
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_config = config
        registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1, 0, 0)
        result = await registry.execute(ToolCall(case, "computer", arguments))

    action = arguments["action"] if isinstance(arguments["action"], str) else "action"
    assert result["isError"] is is_error
    assert result["structuredContent"]["computer"] == {
        "action": action,
        "control": control,
        "kill_switch": "ctrl+opt+cmd+esc" if backend is not None else None,
        "frontmost_bundle_id": frontmost,
        "has_screenshot": bool(expected_actions) and case != "capture_failure" and expected_actions[-1][0] == "screenshot",
        **({"settle": {"changed": True, "elapsed_ms": 0, "samples": 1, "timed_out": False}}
           if case in {"optional_coordinate", "capture_failure"} else {}),
    }
    if case in {"killed", "backend_error", "focus_change", "capture_failure", "optional_coordinate"}:
        expected_actions = [("state",), *expected_actions]
        if case == "optional_coordinate":
            expected_actions.append(("state",))
    actual_actions = [] if backend is None else backend.actions
    assert actual_actions == expected_actions
    assert Counter(op[0] for op in actual_actions) == Counter(op[0] for op in expected_actions)
    assert message in result["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "bogus"},
        {"action": 7},
        {"action": "screenshot", "coordinate": "not-an-array"},
        {"action": "screenshot", "scroll_amount": 0},
    ],
)
async def test_schema_rejects_irrelevant_malformed_fields_before_desktop(
    tmp_path: Path, arguments: dict
) -> None:
    backend = FakeBackend()
    async with _computer_registry(tmp_path, backend=backend) as registry:
        result = await registry.execute(ToolCall("c", "computer", arguments))

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["kind"] == "invalid_arguments"
    assert result["structuredContent"]["computer"] == {
        "action": arguments["action"] if isinstance(arguments["action"], str) else "action",
        "control": "idle",
        "kill_switch": None,
        "frontmost_bundle_id": None,
        "has_screenshot": False,
    }
    assert "invalid arguments:" in result["content"][0]["text"]
    assert backend.actions == []


@pytest.mark.asyncio
async def test_non_computer_registry_validation_error_is_byte_identical(
    tmp_path: Path,
) -> None:
    async def unused(_arguments: dict) -> dict:
        raise AssertionError("invalid arguments reached the handler")

    async with _computer_registry(tmp_path) as registry:
        registry.register(
            "schema_test",
            unused,
            parameters={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        )
        result = await registry.execute(
            ToolCall("schema", "schema_test", {"value": "wrong"})
        )

    message = "invalid arguments: arguments.value must be integer"
    expected = {
        "content": [
            {
                "type": "text",
                "text": message,
                "truncated": False,
                "full_size": len(message.encode()),
            }
        ],
        "isError": True,
        "structuredContent": {
            "error": {
                "kind": "invalid_arguments",
                "hint": "reread the tool schema and retry with correct arguments",
                "message": message,
                "tool": "schema_test",
            }
        },
    }
    assert json.dumps(result, sort_keys=True, separators=(",", ":")).encode() == json.dumps(
        expected, sort_keys=True, separators=(",", ":")
    ).encode()


@pytest.mark.asyncio
async def test_wait_yields_before_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def controlled_sleep(_delay: float) -> None:
        entered.set()
        await await_or_fail(release.wait(), what="computer wait release")

    monkeypatch.setattr(computer_module.asyncio, "sleep", controlled_sleep)
    backend = FakeBackend()
    async with _computer_registry(tmp_path, backend=backend) as registry:
        task = asyncio.create_task(registry.execute(ToolCall("wait", "computer", {"action": "wait"})))
        try:
            await await_or_fail(entered.wait(), what="computer wait to yield")
            assert backend.actions == [("state",)]
            release.set()
            result = await await_or_fail(task, what="computer wait result")
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
    assert result["isError"] is False
    assert backend.actions == [("state",), ("state",), ("screenshot", None)]


@pytest.mark.asyncio
async def test_schema_lists_supported_actions(tmp_path: Path) -> None:
    async with _computer_registry(tmp_path, backend=FakeBackend()) as registry:
        schema = next(schema for schema in registry.schemas if schema["name"] == "computer")
    schema_actions = schema["parameters"]["properties"]["action"]["enum"]
    accepted_actions = [arguments["action"] for arguments, _expected in _ACTION_CASES]
    assert len(schema_actions) == len(set(schema_actions))
    assert {*accepted_actions, "press", "focus", "set_value", "select_text", "read_text", "edit_text", "batch"} == set(schema_actions)


def _tool_names(registry: ToolRegistry) -> set[str]:
    return {schema["name"] for schema in registry.schemas}


@pytest.mark.asyncio
async def test_native_action_semantics_are_bounded_and_ordered(tmp_path: Path) -> None:
    backend = FakeBackend(cursor=(8, 9))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1, 0, 0)
        repeat = await registry.execute(ToolCall("k", "computer", {
            "action": "key", "text": "a", "repeat": 2, "hold": True,
        }))
        drag = await registry.execute(ToolCall("d", "computer", {
            "action": "left_click_drag", "path": [[1, 2], [3, 4], [5, 6]],
        }))
        wait = await registry.execute(ToolCall("w", "computer", {
            "action": "wait", "duration": 11,
        }))
    assert repeat["isError"] is False
    assert drag["isError"] is False
    assert wait["isError"] is True
    assert ("key", "a", 2, True, False) in backend.actions
    assert ("drag", [(1, 2), (3, 4), (5, 6)]) in backend.actions
    assert "duration" in wait["content"][0]["text"]


@pytest.mark.asyncio
async def test_computer_tool_is_opt_in(tmp_path: Path) -> None:
    async with _computer_registry(tmp_path, enabled=False) as off:
        assert "computer" not in _tool_names(off)
    async with _computer_registry(tmp_path, enabled=True) as on:
        assert "computer" in _tool_names(on)


@pytest.mark.asyncio
async def test_cursor_position_edge_can_be_reused_for_click(tmp_path: Path) -> None:
    backend = FakeBackend(width=1280, height=800, cursor=(1280, 800))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        await registry.execute(ToolCall("s", "computer", {"action": "screenshot"}))
        position = await registry.execute(
            ToolCall("p", "computer", {"action": "cursor_position"})
        )
        point = position["structuredContent"]
        result = await registry.execute(
            ToolCall(
                "c",
                "computer",
                {"action": "left_click", "coordinate": [point["x"], point["y"]]},
            )
        )

    assert position["isError"] is False
    assert {key: point[key] for key in ("x", "y")} == {"x": 1279, "y": 799}
    assert result["isError"] is False
    assert ("click", 1279, 799, "left", 1) in _ops(backend)


@pytest.mark.asyncio
async def test_child_registry_does_not_inherit_parent_screenshot(
    tmp_path: Path,
) -> None:
    backend = FakeBackend()
    (tmp_path / "parent").mkdir()
    parent = ToolRegistry(
        tmp_path / "parent",
        skill_catalog=SkillCatalog.empty(),
        computer=ComputerUseConfig(enabled=True, default_app_access="allow"),
    )
    child_store = ConversationStore(tmp_path / "child", cwd=tmp_path)
    child: ToolRegistry | None = None
    try:
        parent.computer_backend = backend
        await parent.execute(ToolCall("s", "computer", {"action": "screenshot"}))
        child = parent.clone_for_session(child_store)
        child_backend = FakeBackend()
        child.computer_backend = child_backend
        result = await child.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [1, 2]})
        )
        assert result["isError"] is True
        assert "computer" in result["content"][0]["text"]
        assert _ops(child_backend) == []
    finally:
        if child is not None:
            await child.close()
        await parent.close()
        child_store.close()


@pytest.mark.asyncio
async def test_coordinate_action_before_screenshot_is_a_clear_error(
    tmp_path: Path,
) -> None:
    backend = FakeBackend()
    async with _computer_registry(tmp_path, backend=backend) as registry:
        result = await registry.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [1, 2]})
        )

    assert result["isError"] is True
    assert "screenshot" in result["content"][0]["text"]
    assert _ops(backend) == []


@pytest.mark.asyncio
async def test_screenshot_reaches_provider_payloads_as_image(tmp_path: Path) -> None:
    async with _computer_registry(tmp_path, backend=FakeBackend()) as registry:
        raw = await registry.execute(
            ToolCall("shot", "computer", {"action": "screenshot"})
        )
    tool_result = validated_tool_result(raw, "shot")
    message = Message(MessageRole.TOOL_RESULT, tool_result=tool_result)

    anthropic = build_messages_payload(
        [message], [], model="claude-test", max_tokens=4096, thinking_budget=2048
    )
    content = anthropic["messages"][0]["content"][0]["content"]
    image = next(block for block in content if block["type"] == "image")
    assert image["source"]["type"] == "base64"
    assert base64.b64decode(image["source"]["data"]) == FakeBackend().image

    codex = build_responses_payload([message], [], model="codex-test")
    codex_image = codex["input"][1]["content"][0]
    assert codex_image["type"] == "input_image"
    assert codex_image["image_url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_click_maps_through_downscaled_retina_window_crop(tmp_path: Path) -> None:
    # Crop at (300, 425) global points; the 3x image downscale and 2x
    # backing-store scale do not cancel. Neither may be treated as identity.
    backend = FakeBackend(width=2880, height=2400, scale=2.0, origin_x=300, origin_y=425)
    async with _computer_registry(tmp_path, backend=backend) as registry:
        await registry.execute(ToolCall("s", "computer", {"action": "screenshot"}))
        geometry = registry.computer_geometry
        assert (geometry.image_width, geometry.image_height) == (960, 800)
        result = await registry.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [240, 200]})
        )

    assert result["isError"] is False
    assert ("click", 660, 725, "left", 1) in _ops(backend)


@pytest.mark.asyncio
async def test_out_of_bounds_coordinate_is_rejected(tmp_path: Path) -> None:
    backend = FakeBackend(width=1280, height=800)
    async with _computer_registry(tmp_path, backend=backend) as registry:
        await registry.execute(ToolCall("s", "computer", {"action": "screenshot"}))
        result = await registry.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [2000, 10]})
        )

    assert result["isError"] is True
    assert "outside" in result["content"][0]["text"]
    assert all(action[0] != "click" for action in _ops(backend))


def _write_settings(base: Path, body: str) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / SETTINGS_FILENAME).write_text(dedent(body).lstrip(), encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("table", "existing"),
    [
        ("", {}),
        ("[computer.macos.bundle_ids]\n", {}),
        ('[computer.macos.bundle_ids]\n"com.apple.finder" = "allow"\n', {"com.apple.finder": "allow"}),
    ],
    ids=["missing", "empty", "nonempty"],
)
async def test_denied_app_guidance_is_parseable_and_allows_app(
    tmp_path: Path, table: str, existing: dict[str, str]
) -> None:
    home = tmp_path / "home"
    _write_settings(home, "[computer]\nenabled = true\n" + table)
    initial = load_settings(home=home).settings.computer
    backend = FakeBackend(frontmost_bundle_id="com.apple.Safari")
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_config = initial
        denied = await registry.execute(ToolCall("c", "computer", {"action": "screenshot"}))
        text = denied["content"][0]["text"]
        assert text.endswith(
            computer_allow_guidance(
                "com.apple.Safari",
                has_existing_table=initial.bundle_ids_table_present,
            )
        )
        suggestion = text.split("settings.toml:\n", 1)[1]
        settings_path = home / SETTINGS_FILENAME
        settings_path.write_text(
            settings_path.read_text(encoding="utf-8") + suggestion + "\n",
            encoding="utf-8",
        )
        registry.computer_config = resolve(
            load_settings(home=home).settings,
            cli_provider="claude",
            cli_model=None,
            cli_yolo=None,
            cli_token_budget=None,
        ).computer
        assert registry.computer_config.bundle_ids == existing | {"com.apple.Safari": "allow"}
        allowed = await registry.execute(ToolCall("c", "computer", {"action": "screenshot"}))
    assert allowed["isError"] is False


def _resolved_computer_enabled(home: Path, project: Path | None = None) -> bool:
    settings = load_settings(home=home, project_dir=project).settings
    return resolve(
        settings,
        cli_provider="claude",
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
    ).computer_enabled


def test_computer_defaults_disabled(tmp_path: Path) -> None:
    assert _resolved_computer_enabled(tmp_path / "empty") is False


def test_home_can_enable_computer(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_settings(home, "[computer]\nenabled = true\n")
    assert _resolved_computer_enabled(home) is True


def test_project_cannot_enable_computer(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write_settings(home, 'provider = "claude"\n')
    _write_settings(project, "[computer]\nenabled = true\n")
    assert _resolved_computer_enabled(home, project) is False

@pytest.mark.asyncio
async def test_plan_1_missing_config_omits_schema_and_backend(tmp_path: Path) -> None:
    async with _computer_registry(tmp_path, enabled=False) as registry:
        assert "computer" not in _tool_names(registry)
        assert registry.computer_backend is None


def test_plan_2_project_settings_cannot_enable_or_broaden(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write_settings(home, """
        [computer]
        enabled = true
    """)
    _write_settings(project, """
        [computer]
        enabled = true
        default_app_access = "allow"
    """)
    settings = load_settings(home=home, project_dir=project).settings
    assert settings.computer.enabled is True
    assert settings.computer.default_app_access == "deny"


@pytest.mark.parametrize("value", ["[]", "{}"])
def test_invalid_whole_computer_setting_falls_back_to_deny(
    tmp_path: Path, value: str
) -> None:
    home = tmp_path / "home"
    _write_settings(
        home,
        f"[computer]\nenabled = true\ndefault_app_access = {value}\n",
    )
    loaded = load_settings(home=home)
    assert loaded.settings.computer.default_app_access == "deny"
    assert any("default_app_access" in notice for notice in loaded.notices)


def test_whole_computer_setting_is_honored_and_default_stays_deny(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_settings(home, "[computer]\nenabled = true\ndefault_app_access = \"allow\"\n")
    loaded = load_settings(home=home)
    assert loaded.settings.computer.default_app_access == "allow"
    assert not any("default_app_access=allow" in notice for notice in loaded.notices)
    assert load_settings(home=tmp_path / "default").settings.computer.default_app_access == "deny"


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["locked", "secure_input"])
async def test_whole_computer_setting_uses_production_guards(
    tmp_path: Path, blocked: str
) -> None:
    home = tmp_path / "home"
    _write_settings(home, "[computer]\nenabled = true\ndefault_app_access = \"allow\"\n")
    config = load_settings(home=home).settings.computer
    backend = FakeBackend(
        frontmost_bundle_id="com.apple.Terminal",
        locked=blocked == "locked",
        secure_input=blocked == "secure_input",
    )
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_config = config
        screenshot = await registry.execute(
            ToolCall("s", "computer", {"action": "screenshot"})
        )
        click = await registry.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [1, 2]})
        )
    assert screenshot["isError"] is True
    assert click["isError"] is True
    assert all(action[0] == "state" for action in backend.actions)


@pytest.mark.asyncio
async def test_whole_computer_setting_allows_frontmost_app_and_follow_up_screenshot(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_settings(home, "[computer]\nenabled = true\ndefault_app_access = \"allow\"\n")
    config = load_settings(home=home).settings.computer
    backend = FakeBackend(frontmost_bundle_id="com.apple.Terminal")
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_config = config
        screenshot = await registry.execute(
            ToolCall("s", "computer", {"action": "screenshot"})
        )
        click = await registry.execute(
            ToolCall("c", "computer", {"action": "left_click", "coordinate": [1, 2]})
        )
    assert screenshot["isError"] is False
    assert click["isError"] is False
    assert ("click", 1, 2, "left", 1) in backend.actions
    assert backend.actions[-2:] == [("screenshot", None), ("state",)]
    assert any(block["type"] == "image" for block in click["content"])


@pytest.mark.asyncio
async def test_plan_7_child_registry_has_no_computer_capability(tmp_path: Path) -> None:
    async with _computer_registry(tmp_path, backend=FakeBackend()) as registry:
        child_store = ConversationStore(tmp_path / "child")
        child = registry.clone_for_session(child_store)
        try:
            assert "computer" not in _tool_names(child)
        finally:
            await child.close()
            child_store.close()


def test_plan_8_settings_reject_disabled_safety_controls(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_settings(home, """
        [computer]
        enabled = true
        indicator = false
        kill_switch = false
    """)
    loaded = load_settings(home=home).settings
    assert loaded.computer.indicator is True
    assert loaded.computer.kill_switch is True


@pytest.mark.asyncio
async def test_observe_maps_bounds_and_redacts_secure_values_and_durable_snapshot(tmp_path: Path) -> None:
    backend = FakeBackend(width=2560, height=1280, scale=2, origin_x=-1280, snapshot=AccessibilitySnapshot([
        {"id": "", "role": "AXButton", "label": "Fixture", "bounds": [-1290, 10, 50, 30]},
        {"id": "", "role": "AXTextField", "subrole": "AXSecureTextField", "value": "secure-data", "label": "secure-label"},
        {"id": "", "role": "AXTextArea", "value": "x" * 500},
    ]))
    call = ToolCall("observe", "computer", {"action": "observe"})
    async with _computer_registry(tmp_path, backend=backend) as registry:
        first = await registry.execute(call)
        second = await registry.execute(call)
    text = first["content"][-1]["text"]
    lines = text.splitlines()
    second_lines = second["content"][-1]["text"].splitlines()
    ids = [line.split()[0] for line in lines[1:]]
    assert len(ids) == len(set(ids)) == 3
    assert len({element_id.split(":")[0] for element_id in ids}) == 1
    assert set(ids).isdisjoint(line.split()[0] for line in second_lines[1:])
    assert 'label="Fixture" bounds=[0,10,40,30]' in text
    assert "secure-data" not in text and "secure-label" not in text
    assert f'value="{"x" * 120}"' in text and "x" * 121 not in text
    result = validated_tool_result(first, call.id)
    retention = ComputerScreenshotRetention()
    durable = retention.durable(result)
    assert "Fixture" not in json.dumps(durable.to_dict())
    assert durable.structured_content["computer"]["ax_elements"] == 3
    assert "Fixture" in result.content


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["", "x" * 120], ids=["compact", "long-values"])
async def test_observe_reports_partial_with_bounded_output(tmp_path: Path, value: str) -> None:
    backend = FakeBackend(snapshot=AccessibilitySnapshot([
        {"id": "", "role": "AXButton", "value": value} for _ in range(301)
    ]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        result = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
    block = result["content"][-1]
    text = block["text"]
    computer = result["structuredContent"]["computer"]
    assert computer["ax_partial"] is True
    assert len(text.encode("utf-8")) <= 10_000
    assert block["truncated"] is False and "spill_path" not in block
    assert computer["ax_elements"] == len(text.splitlines()) - 1
    assert 0 < computer["ax_elements"] < 300


@pytest.mark.asyncio
@pytest.mark.parametrize("guard", ["not_allowed", "secure_input", "locked", "killed", "app_switched"])
async def test_observe_does_not_disclose_snapshot_when_guard_refuses(tmp_path: Path, guard: str) -> None:
    class GuardedBackend(FakeBackend):
        async def ax_snapshot(self, frontmost_bundle_id: str) -> AccessibilitySnapshot:
            if guard == "killed":
                raise ComputerError("killed", "kill switch engaged")
            snapshot = await super().ax_snapshot(frontmost_bundle_id)
            self.frontmost_bundle_id = "com.example.other"
            return snapshot

    backend = GuardedBackend(locked=guard == "locked", secure_input=guard == "secure_input",
                             snapshot=AccessibilitySnapshot([{"id": "", "role": "AXTextArea", "value": "private-data"}]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        if guard == "not_allowed":
            registry.computer_config = ComputerUseConfig(enabled=True)
        result = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
    assert result["isError"] is True
    assert "private-data" not in json.dumps(result)
    assert not any(op[0] == "screenshot" for op in backend.actions)
    if guard in {"not_allowed", "secure_input", "locked"}:
        assert backend.actions == [("state",)]


@pytest.mark.asyncio
async def test_observe_renders_table_rows_with_one_pressable_id_per_cell(tmp_path: Path) -> None:
    header = {"role": "AXRow", "cells": [{"text": "Select"}, {"role": "AXButton", "label": "Units"}]}
    row = {"role": "AXRow", "cells": [
        {"role": "AXCheckBox", "label": "Select R07", "value": "0", "bounds": [10, 20, 10, 10]},
        {"text": "R07\nWest | " + "x" * 60},
        {"role": "AXTextField", "subrole": "AXSecureTextField", "value": "secret-cell", "text": "secret-text"},
        {},
    ]}
    backend = FakeBackend(snapshot=AccessibilitySnapshot([header, row, {"id": "", "role": "AXButton", "label": "Submit"}]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        lines = observation["content"][-1]["text"].splitlines()
        checkbox = lines[2].split(" | ")[1].split()[0].removeprefix("[")
        pressed = await registry.execute(ToolCall("press", "computer", {"action": "press", "element_id": checkbox}))
    header_cells = lines[1].split(" | ")
    sort = header_cells[2].split()[0].removeprefix("[")
    assert header_cells[0] == "AXRow" and header_cells[1:] == ["Select", f'[{sort} AXButton label="Units"]']
    cells = lines[2].split(" | ")
    assert cells[1].startswith("[") and cells[1].endswith(' AXCheckBox label="Select R07" value="0" bounds=[10,20,10,10]]')
    assert cells[2] == "R07 West \\| " + "x" * 29
    assert cells[3] == "[AXTextField/AXSecureTextField] secret-text" and "secret-cell" not in lines[2]
    assert cells[4] == ""
    assert cells[0] == "AXRow"
    ids = [checkbox, sort, lines[3].split()[0]]
    assert all(map(valid_element_id, ids)) and len(set(ids)) == 3
    assert lines[3].endswith(' AXButton label="Submit"') and observation["structuredContent"]["computer"]["ax_elements"] == 3
    assert not pressed["isError"] and ("press", checkbox, None) in backend.actions


def test_snapshot_budget_drops_whole_table_rows() -> None:
    geometry = ScreenGeometry(100, 100, 100, 100, 1.0, 0, 0)
    rows = [
        {"role": "AXRow", "bounds": [0, i, 10, 1], "cells": [{"text": f"R{i:02} " + "y" * 30}] * 12}
        for i in range(1, 38)
    ]
    text, count, partial = describe_snapshot(AccessibilitySnapshot(rows), geometry, text_budget=4_000)
    lines = text.splitlines()
    assert partial and 0 < count < 37 and len(lines) == count + 1
    assert lines[0].startswith(f"AX snapshot: {count} elements (partial); table rows 1-{count} shown;")
    assert all(line.count(" | ") == 12 for line in lines[1:]) and f" R{count:02} " in lines[-1]
    assert len(text.encode()) <= 4_000


def test_snapshot_renders_malformed_cells_as_empty() -> None:
    geometry = ScreenGeometry(100, 100, 100, 100, 1.0, 0, 0)
    row = {"role": "AXRow", "cells": ["bad", {"role": 3, "text": 4}, {"role": "AXLink", "id": "not-an-id", "label": 5}]
           + [{"text": "z"}] * 20}
    text, count, partial = describe_snapshot(AccessibilitySnapshot([row]), geometry, text_budget=10_000)
    assert text.splitlines()[1] == "AXRow |  |  | [AXLink]" + " | z" * 9
    assert (count, partial) == (1, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ("press", "focus", "set_value", "select_text"))
async def test_element_action_uses_current_snapshot_once(tmp_path: Path, action: str) -> None:
    backend = FakeBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXTextField"}]))
    args = {"set_value": {"text": ""}, "select_text": {"text": "Status: draft"}}.get(action, {})
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        call = ToolCall("element", "computer", {"action": action, "element_id": element_id, **args})
        rejected = await registry.execute(ToolCall("ambiguous", "computer", {**call.arguments, "coordinate": [1, 2]}))
        result = await registry.execute(call)
        replay = await registry.execute(call)
    assert rejected["isError"] and "separate coordinate" in rejected["content"][0]["text"]
    assert not result["isError"] and any(block["type"] == "image" for block in result["content"])
    assert replay["isError"] and "take a fresh observation" in replay["content"][0]["text"]
    assert backend.actions.count((action, element_id, args.get("text"))) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("guard", ["next_snapshot", "coordinate_input", "different_app", "locked", "secure_input", "killed", "not_allowed", "denied_approval", "secure_target"])
async def test_element_action_refuses_stale_or_guarded_target(tmp_path: Path, guard: str) -> None:
    secure_target = guard == "secure_target"
    node = {"id": "", "role": "AXTextField", "subrole": "AXSecureTextField"} if secure_target else {"id": "", "role": "AXButton"}
    backend = FakeBackend(snapshot=AccessibilitySnapshot([node]))
    with ConversationStore(tmp_path / "sessions") as store:
        async with _computer_registry(tmp_path, backend=backend) as registry:
            observe = ToolCall("obs", "computer", {"action": "observe"})
            observation = await registry.execute(observe)
            element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
            if guard == "next_snapshot":
                await registry.execute(observe)
            elif guard == "coordinate_input":
                await registry.execute(ToolCall("move", "computer", {"action": "mouse_move", "coordinate": [1, 1]}))
            elif guard == "different_app":
                backend.frontmost_bundle_id = "com.example.other"
            elif guard == "not_allowed":
                registry.computer_config = ComputerUseConfig(enabled=True)
            elif guard == "denied_approval":
                registry.set_approval_policy(ApprovalPolicy(always_deny={"computer(press)"}, default="allow", store=store))
            elif not secure_target:
                setattr(backend, guard, True)
            action = "set_value" if secure_target else "press"
            args = {"text": "not a password"} if secure_target else {}
            result = await registry.execute(ToolCall("element", "computer", {"action": action, "element_id": element_id, **args}))
    assert result["isError"]
    text = result["content"][0]["text"].lower()
    if guard in {"next_snapshot", "coordinate_input", "different_app", "secure_target"}:
        assert "stale element id" in text and "take a fresh observation" in text
    elif guard == "denied_approval":
        assert "denied" in text
    assert not any(op[0] == action for op in backend.actions)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_during", ["action", "screenshot"])
async def test_element_action_suppresses_followup_image_on_app_switch(tmp_path: Path, switch_during: str) -> None:
    class SwitchingBackend(FakeBackend):
        async def element_action(self, *args):
            await super().element_action(*args)
            if switch_during == "action":
                self.frontmost_bundle_id = "com.example.other"

        async def screenshot(self, display=None):
            if switch_during == "screenshot" and any(op[0] == "press" for op in self.actions):
                self.frontmost_bundle_id = "com.example.other"
            return await super().screenshot(display)

    backend = SwitchingBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXButton"}]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        result = await registry.execute(ToolCall("press", "computer", {"action": "press", "element_id": element_id}))
    assert not any(block["type"] == "image" for block in result["content"])
    assert not result["isError"] and "done; screenshot failed" in result["content"][0]["text"]
    assert backend.actions.count(("press", element_id, None)) == 1


@pytest.mark.parametrize(("args", "error"), [
    ({"text": "a" * 4096}, None),
    ({"text": "🙂" * 1024, "occurrence": 1000}, None),
    ({"text": ""}, "select_text requires text"),
    ({"text": "a" * 4097}, "select_text requires text"),
    ({"text": "é" * 2049}, "select_text requires text"),
    ({}, "select_text requires text"),
    ({"text": "a", "occurrence": 1001}, "occurrence is above the maximum"),
    ({"text": "a", "occurrence": True}, "occurrence must be"),
    ({"text": "a", "element_id": None}, "select_text requires an element_id"),
])
async def test_select_text_validates_anchor_and_occurrence_before_input(tmp_path: Path, args: dict, error: str | None) -> None:
    backend = FakeBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXTextArea"}]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        arguments = {"action": "select_text", "element_id": element_id, **args}
        arguments = {key: value for key, value in arguments.items() if value is not None}
        result = await registry.execute(ToolCall("select", "computer", arguments))
    selected = [op for op in backend.actions if op[0] == "select_text"]
    if error is None:
        assert not result["isError"], result["content"][0]["text"]
        expected = (element_id, args["text"], *([args["occurrence"]] if "occurrence" in args else []))
        assert selected == [("select_text", *expected)]
    else:
        assert result["isError"] and error in result["content"][0]["text"]
        assert selected == []


@pytest.mark.parametrize("batch", [False, True])
async def test_set_value_readback_mismatch_completes_with_warning(tmp_path: Path, batch: bool) -> None:
    backend = FakeBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXTextField"}]), set_value_differs=True)
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        member = {"action": "set_value", "element_id": element_id, "text": "2.5.0"}
        arguments = {"action": "batch", "actions": [member, {"action": "key", "text": "tab"}]} if batch else member
        result = await registry.execute(ToolCall("set", "computer", arguments))
    assert not result["isError"]
    assert result["structuredContent"]["computer"]["value_differs"] is True
    assert result["structuredContent"]["computer"]["has_screenshot"] is True
    assert "value differs after set_value; read_text to inspect" in [block.get("text") for block in result["content"]]
    assert ("set_value", element_id, "2.5.0") in backend.actions


@pytest.mark.parametrize(("arguments", "combos"), [
    ({"action": "key", "text": "s", "modifiers": ["cmd"]}, ["cmd+s"]),
    ({"action": "key", "text": "ARROWRIGHT", "modifiers": ["shift", "opt"]}, ["shift+opt+right"]),
    ({"action": "batch", "actions": [
        {"action": "key", "text": "a", "modifiers": ["cmd"]}, {"action": "key", "text": "shift+ArrowDown"},
    ]}, ["cmd+a", "shift+down"]),
])
async def test_key_merges_modifiers_into_one_combo(tmp_path: Path, arguments: dict, combos: list[str]) -> None:
    backend = FakeBackend()
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1, 0, 0)
        result = await registry.execute(ToolCall("k", "computer", arguments))
    assert result["isError"] is False, result["content"][0]["text"]
    assert [op for op in _ops(backend) if op[0] == "key"] == [("key", combo) for combo in combos]


@pytest.mark.parametrize(("member", "message"), [
    ({"action": "key", "text": "s", "modifiers": ["hyper"]}, "unknown modifier"),
    ({"action": "key", "text": "s", "modifiers": ["cmd", "cmd"]}, "duplicate modifier"),
    ({"action": "key", "text": "cmd+s", "modifiers": ["CMD"]}, "duplicate modifier"),
    ({"action": "key", "text": "shift", "modifiers": ["cmd"]}, "key combo needs a key besides modifiers"),
    ({"action": "key", "text": "cmd+pgdn"}, "unknown key 'pgdn'"),
])
@pytest.mark.parametrize("batch", [False, True])
async def test_key_refuses_bad_modifiers_before_input(tmp_path: Path, member: dict, message: str, batch: bool) -> None:
    backend = FakeBackend()
    arguments = {"action": "batch", "actions": [{"action": "type", "text": "first"}, member]} if batch else member
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1, 0, 0)
        result = await registry.execute(ToolCall("k", "computer", arguments))
    assert _ops(backend) == []
    assert result["isError"] and message in result["content"][0]["text"]


@pytest.mark.parametrize("members", [
    None,
    [],
    [{"action": "type", "text": "first"}],
    [{"action": "wait"}] * 6,
    *([
        {"action": "type", "text": "first"}, second,
    ] for second in [
        "key", {}, {"action": "observe"}, {"action": "screenshot"},
        {"action": "cursor_position"}, {"action": "batch"},
        {"action": "left_mouse_down"}, {"action": "left_mouse_up"},
        {"action": "key", "text": "a", "hold": True},
        {"action": "key", "text": "a", "release": True},
        {"action": "key", "text": "cmd+made_up"},
        {"action": "type", "text": ""},
        {"action": "left_click", "modifiers": ["invalid"]},
        {"action": "mouse_move", "coordinate": [100, 0]},
        {"action": "left_click_drag", "path": [[0, 0], [100, 0]]},
        {"action": "scroll", "scroll_amount": 2},
        {"action": "wait", "duration": 11},
        {"action": "focus", "element_id": "10000000-0000-0000-0000-000000000000:1"},
        {"action": "select_text", "element_id": "10000000-0000-0000-0000-000000000000:1", "text": "a"},
    ]),
    *([member, {"action": "type", "text": "second"}] for member in [
        {"action": "select_text", "text": "a"},
        {"action": "select_text", "element_id": "10000000-0000-0000-0000-000000000000:1", "text": ""},
        {"action": "select_text", "element_id": "10000000-0000-0000-0000-000000000000:1", "text": "a", "occurrence": 0},
        {"action": "press", "element_id": "10000000-0000-0000-0000-000000000000:1", "occurrence": 1},
    ]),
    [{"action": "press", "element_id": "10000000-0000-0000-0000-000000000000:1"}] * 2,
])
async def test_batch_prevalidates_before_input(tmp_path: Path, members: object) -> None:
    backend = FakeBackend()
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_geometry = ScreenGeometry(100, 100, 100, 100, 1, 0, 0)
        args = {"action": "batch"}
        if members is not None:
            args["actions"] = members
        result = await registry.execute(ToolCall("batch", "computer", args))
    assert result["isError"]
    assert _ops(backend) == []


@pytest.mark.parametrize("stop", ["none", "switched", "denied", "locked", "secure_input", "killed", "input_error", "capture_switch"])
async def test_batch_guards_stop_and_capture(tmp_path: Path, stop: str) -> None:
    class BatchBackend(FakeBackend):
        async def type_text(self, text):
            await super().type_text(text)
            if stop == "switched":
                self.frontmost_bundle_id = "com.example.other"
            elif stop == "denied":
                self.frontmost_bundle_id = "com.denied.app"
            elif stop in ("locked", "secure_input", "killed"):
                setattr(self, stop, True)

        async def state(self):
            state = await super().state()
            if self.killed:
                raise ComputerError("killed", "killed")
            return state

        async def key(self, *args):
            if stop == "input_error":
                raise ComputerError("internal", "key failed", show_in_receipt=True)
            await super().key(*args)

        async def screenshot(self, display=None):
            frame = await super().screenshot(display)
            if stop == "capture_switch":
                self.frontmost_bundle_id = "com.example.other"
            return frame

    backend = BatchBackend()
    backend.kill_switch_available = stop != "input_error"
    async with _computer_registry(tmp_path, backend=backend) as registry:
        registry.computer_config = ComputerUseConfig(enabled=True, bundle_ids={"com.example.app": "allow", "com.example.other": "allow"})
        result = await registry.execute(ToolCall("batch", "computer", {"action": "batch", "actions": [
            {"action": "type", "text": "first"}, {"action": "key", "text": "TAB"}, {"action": "type", "text": "last"},
        ]}))
    complete = stop in {"none", "capture_switch"}
    capture = complete or stop == "input_error"
    state = result["structuredContent"]["computer"]
    assert result["isError"] is not complete
    assert state["batch_total"] == 3
    if stop == "input_error":
        assert state["kill_switch_unavailable"] is True
        assert state["helper_diagnostic"] == "key failed"
        assert result["content"][-1]["text"] == "warning: kill switch unavailable"
    else:
        assert state["kill_switch"] == "ctrl+opt+cmd+esc"
    assert state["batch_completed"] == (3 if complete else 1)
    assert state["has_screenshot"] is (stop in {"none", "input_error"})
    assert _ops(backend) == [
        ("type_text", "first"),
        *([("key", "TAB"), ("type_text", "last")] if complete else []),
        *([("screenshot", None)] if capture else []),
    ]
    if not complete:
        assert (state["stopped_index"], state["stopped_action"]) == (1, "key")
        assert "do not retry completed members" in result["content"][0]["text"]
    elif stop == "capture_switch":
        assert "screenshot failed: frontmost app changed" in result["content"][0]["text"]


@pytest.mark.parametrize("stale", [False, True])
async def test_batch_ax_checks_and_counts_dispatched_member(tmp_path: Path, stale: bool) -> None:
    class PostGuardBackend(FakeBackend):
        async def element_action(self, *args):
            await super().element_action(*args)
            raise ComputerError("secure_input", "capture blocked", completed=True)

    backend = PostGuardBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXButton"}]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        if stale:
            await registry.execute(ToolCall("move", "computer", {"action": "mouse_move", "coordinate": [1, 1]}))
        backend.actions.clear()
        result = await registry.execute(ToolCall("batch", "computer", {"action": "batch", "actions": [
            {"action": "press", "element_id": element_id}, {"action": "type", "text": "never sent"},
        ]}))
    assert result["isError"]
    assert _ops(backend) == ([] if stale else [("press", element_id, None)])
    state = result["structuredContent"]["computer"]
    assert (state["batch_completed"], state["stopped_action"]) == ((0, "press") if stale else (1, "type"))
    assert state["has_screenshot"] is False


@pytest.mark.parametrize(("rule", "allowed"), [("computer(left_click)", False), ("computer(batch)", True), ("computer", True)])
async def test_batch_has_own_approval_subject(tmp_path: Path, rule: str, allowed: bool) -> None:
    backend = FakeBackend()
    with ConversationStore(tmp_path / "sessions") as store:
        async with _computer_registry(tmp_path, backend=backend) as registry:
            registry.set_approval_policy(ApprovalPolicy(always_allow={rule}, default="deny", store=store))
            call = ToolCall("batch", "computer", {"action": "batch", "actions": [
                {"action": "left_click"}, {"action": "type", "text": "second"},
            ]})
            result = await registry.execute(call)
    assert result["isError"] is not allowed
    assert bool(_ops(backend)) is allowed


@pytest.mark.parametrize("batch", [False, True])
async def test_visual_verification_orders_guard_input_and_capture(tmp_path: Path, batch: bool) -> None:
    class SettleBackend(FakeBackend):
        async def state(self):
            self.actions.append(("guard",))
            return await super().state()

        async def fingerprint(self, bundle):
            self.actions.append(("fingerprint", bundle))
            return 42

        async def settle(self, bundle, *, token):
            self.actions.append(("settle", bundle, token))
            return SettleOutcome(230, 3, False, False)

    backend = SettleBackend()
    action = {"action": "type", "text": "first"}
    wait = {"action": "wait", "duration": 0}
    args = {"action": "batch", "actions": [action, wait]} if batch else action
    async with _computer_registry(tmp_path, backend=backend) as registry:
        result = await registry.execute(ToolCall("visual", "computer", args))
    bundle = "com.example.app"
    assert _ops(backend) == [
        ("guard",), *([("guard",)] if batch else []), ("fingerprint", bundle), ("guard",),
        ("type_text", "first"), ("settle", bundle, 42), *([("guard",)] if batch else []),
        ("guard",), ("screenshot", None), ("guard",),
    ]
    assert not result["isError"]
    assert sum(block["type"] == "image" for block in result["content"]) == 1
    note = "no visible change; the action may have missed or the UI may still be updating"
    assert result["content"][-1]["text"] == note
    assert result["structuredContent"]["computer"]["settle"] == {
        "elapsed_ms": 230, "samples": 3, "changed": False, "timed_out": False,
    }


@pytest.mark.parametrize(("value", "start", "budget", "expected"), [
    ("a\nbb\n", 1, 100, ("read_text lines 1-2 of 2, 5 chars total, ends with newline", "a\nbb\n", [1, 2, 2], True)),
    ("a\nbb", 1, 100, ("read_text lines 1-2 of 2, 4 chars total, no final newline", "a\nbb", [1, 2, 2], True)),
    ("a\nbb\n", 1, 5, ("read_text lines 1-2 of 2, 5 chars total, ends with newline", "a\nbb\n", [1, 2, 2], True)),
    ("a\nbb\n", 1, 4, ("read_text line 1 of 2, 5 chars total (partial); continue with start_line=2", "a\n", [1, 1, 2], False)),
    ("a\nbb\n", 2, 4, ("read_text line 2 of 2, 5 chars total, ends with newline (partial)", "bb\n", [2, 2, 2], False)),
    ("a\r\nb\r\n", 1, 3, ("read_text line 1 of 2, 6 chars total (partial); continue with start_line=2", "a\r\n", [1, 1, 2], False)),
    ("🙂🙂🙂\nz", 1, 9, (
        "read_text line 1 of 2, 5 chars total; line 1 truncated at 8 of 13 bytes (partial); continue with start_line=2",
        "🙂🙂", [1, 1, 2], False,
    )),
    ("", 1, 100, ("read_text: the element text is empty", "", [0, 0, 0], True)),
], ids=["complete", "no-final-newline", "exact-budget", "over-budget", "continuation", "crlf", "long-line-utf8", "empty"])
def test_read_text_window_is_whole_lines_within_utf8_budget(value: str, start: int, budget: int, expected: tuple) -> None:
    assert describe_text(value, start, budget) == expected


@pytest.mark.parametrize(("value", "start", "last"), [("a\n", 2, 1), ("", 2, 0)])
def test_read_text_refuses_start_past_end(value: str, start: int, last: int) -> None:
    with pytest.raises(ValueError, match=f"start_line {start} is past the last line \\({last}\\)"):
        describe_text(value, start, 100)


@pytest.mark.asyncio
async def test_read_text_pages_without_spill_and_keeps_element_id(tmp_path: Path) -> None:
    document = "".join(f"line {index:04d} " + "é" * 40 + "\n" for index in range(1, 301))
    backend = FakeBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXTextArea", "value": document}]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        pages, start = [], 1
        while start:
            result = await registry.execute(ToolCall(f"read-{start}", "computer", {
                "action": "read_text", "element_id": element_id, "start_line": start,
            }))
            assert not result["isError"] and result["structuredContent"]["computer"]["has_screenshot"] is False
            assert sum(len(block["text"]) for block in result["content"]) <= registry.max_output_chars
            assert all(block["truncated"] is False and "spill_path" not in block for block in result["content"])
            first, end, total = result["structuredContent"]["computer"]["text_lines"]
            assert (first, total) == (start, 300)
            pages.append(result["content"][1]["text"])
            start = end + 1 if end < total else 0
        pressed = await registry.execute(ToolCall("press", "computer", {"action": "press", "element_id": element_id}))
        stale = await registry.execute(ToolCall("again", "computer", {"action": "read_text", "element_id": element_id}))
    assert len(pages) > 1 and "".join(pages) == document
    assert not pressed["isError"]
    assert stale["isError"] and "take a fresh observation" in stale["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["secure", "role_changed"])
async def test_read_text_refuses_secure_or_changed_target(tmp_path: Path, target: str) -> None:
    node = {"id": "", "role": "AXTextField", "value": "private-data"}
    if target == "secure":
        node["subrole"] = "AXSecureTextField"
    backend = FakeBackend(snapshot=AccessibilitySnapshot([node]))
    async with _computer_registry(tmp_path, backend=backend) as registry:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        if target == "role_changed":
            backend.snapshot = AccessibilitySnapshot([{**node, "subrole": "AXSecureTextField"}])
        result = await registry.execute(ToolCall("read", "computer", {"action": "read_text", "element_id": element_id}))
    assert result["isError"] and "stale element id" in result["content"][0]["text"]
    assert "private-data" not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", [
    "none", "read", "changed", "input", "bundle", "read-bundle", "unavailable", "unsampled",
    "failed", "refused", "invalid", "canceled", "in-flight-cancel", "unsampled-action", "capture-failed", "new-session",
    "plan-dispatch", "plan-resumed-approval",
])
async def test_repeated_noop_receipt(tmp_path: Path, boundary: str) -> None:
    entered_settle = asyncio.Event()
    release_settle = asyncio.Event()

    class Backend(FakeBackend):
        outcome = SettleOutcome(0, 1, False, False)
        pause_settle = False
        fail_capture = False

        async def settle(self, bundle, *, token):
            if self.pause_settle:
                entered_settle.set()
                await await_or_fail(release_settle.wait(), what="release pending settle")
            if self.outcome is None:
                raise ComputerError("settle_unavailable", "probe unavailable")
            return self.outcome

        async def type_text(self, text):
            if text == "fail":
                raise ComputerError("not_permitted", "input failed")
            await super().type_text(text)

        async def screenshot(self, display=None):
            if self.fail_capture:
                raise ComputerError("screenshot_failed", "no screenshot")
            return await super().screenshot(display)

    backend = Backend()
    same = {"action": "type", "text": "same"}
    receipt = "no progress after 3 identical inputs; do not repeat this input again without a different strategy"

    async def attempt(registry, *, hard=False, display=None):
        before = backend.actions.count(("type_text", "same"))
        args = same if display is None else {**same, "display": display}
        call = ToolCall("attempt", "computer", args)
        result = await registry.execute(call)
        assert backend.actions.count(("type_text", "same")) == before + 1
        assert result["isError"] is hard, "the third dispatched sampled no-op must be a completed-action error"
        assert result["structuredContent"]["computer"]["settle"]["changed"] is False
        assert result["structuredContent"]["computer"]["has_screenshot"] is True
        text = "\n".join(block["text"] for block in result["content"] if block["type"] == "text")
        if hard:
            assert f"type done; {receipt}" in text
            if boundary == "none" and before == 2:
                actual = validated_tool_result(result, call.id)
                event = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=actual)
                output = StringIO()
                Console(file=output, force_terminal=False, width=120).print(render_event(event))
                assert "type done; no progress after 3 identical inputs" in output.getvalue()

                frame = FrameCodec().notification(EventDescriptor.TOOL_END, "session", **tool_end(event))
                wire = json.loads(frame)["params"]["tool_result"]
                assert wire["is_error"] is True
                assert wire["content"] == f"type done; {receipt}"
                assert wire["content_blocks"][0]["data_omitted"] is True

                store = ConversationStore(tmp_path / "history")
                try:
                    store.append_message(Message(MessageRole.TOOL_RESULT, [], tool_result=ComputerScreenshotRetention().durable(actual)))
                    entry = store.entry(store.branch_refs()[0])
                    history = _history_entry_rows(entry, {}, fidelity=True)[0]["tool_result"]
                    assert history["content"] == wire["content"]
                    assert history["is_error"] is True
                finally:
                    store.close()
        else:
            assert "no visible change" in text
            assert receipt not in text

    async with _computer_registry(tmp_path, backend=backend) as registry:
        if boundary in {"plan-dispatch", "plan-resumed-approval"}:
            store = ConversationStore(tmp_path / "plan", cwd=str(tmp_path))
            try:
                loop = AgentLoop(
                    FakeModelBackend([]), store, registry=registry,
                    skill_catalog=registry.skill_catalog, skip_mcp_mount=True,
                )
                try:
                    await attempt(registry)
                    await attempt(registry, display=1)
                    call = ToolCall("denied", "computer", same)
                    if boundary == "plan-resumed-approval":
                        store.append_approval_request(call.id, call)
                        await store.resolve_approval_async(call.id, "allow")
                    loop.set_plan_mode(True)
                    if boundary == "plan-resumed-approval":
                        denied = await loop.resume_pending_tool(call.id)
                    else:
                        events = [event async for event in dispatch_tool_calls(loop, [call], validated_tool_result)]
                        denied = events[-1].tool_result
                    assert denied is not None and denied.is_error
                    assert denied.content == "tool execution denied in plan mode: computer is not allowed"
                    assert backend.actions.count(("type_text", "same")) == 2
                    loop.set_plan_mode(False)
                    await attempt(registry)
                finally:
                    await loop.close()
            finally:
                store.close()
            return

        await attempt(registry)
        await attempt(registry, display=1)
        if boundary == "new-session":
            async with _computer_registry(tmp_path, backend=backend) as fresh:
                await attempt(fresh)
                await attempt(fresh)
                await attempt(fresh, hard=True)
            await attempt(registry, hard=True)
            session = ConversationStore(tmp_path / "bound")
            try:
                registry.bind_session_store(session)
                await attempt(registry)
                await attempt(registry)
                await attempt(registry, hard=True)
            finally:
                session.close()
            return

        old_outcome = backend.outcome
        args = {
            "read": {"action": "screenshot"},
            "read-bundle": {"action": "screenshot"},
            "input": {"action": "type", "text": "different"},
            "failed": {"action": "type", "text": "fail"},
            "invalid": {"action": "type", "text": 123},
            "unsampled-action": {"action": "key", "text": "a", "hold": True},
        }.get(boundary, same)
        if boundary in {"bundle", "read-bundle"}:
            backend.frontmost_bundle_id = "com.example.other"
        if boundary == "changed":
            backend.outcome = SettleOutcome(0, 1, True, False)
        if boundary == "unsampled":
            backend.outcome = SettleOutcome(0, 0, False, True)
        if boundary == "unavailable":
            backend.outcome = None
        backend.locked = boundary == "refused"
        backend.fail_capture = boundary == "capture-failed"
        if boundary == "in-flight-cancel":
            backend.pause_settle = True
            signal = AbortSignal()
            task = asyncio.create_task(registry.execute(ToolCall("boundary", "computer", same), abort_signal=signal))
            try:
                await await_or_fail(entered_settle.wait(), what="settle after dispatch")
                assert backend.actions.count(("type_text", "same")) == 3
                signal.abort()
                middle = await await_or_fail(task, what="canceled tool result")
                assert middle["isCanceled"] is True
            finally:
                release_settle.set()
                if not task.done():
                    task.cancel()
                    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
            backend.pause_settle = False
        elif boundary != "none":
            signal = AbortSignal()
            if boundary == "canceled":
                signal.abort()
            middle = await registry.execute(ToolCall("boundary", "computer", args), abort_signal=signal)
            assert middle["isError"] is (boundary in {"failed", "refused", "invalid", "canceled"})
            if boundary == "changed":
                assert middle["structuredContent"]["computer"]["settle"]["changed"] is True
                assert backend.actions.count(("type_text", "same")) == 3
        backend.outcome = old_outcome
        backend.locked = backend.fail_capture = False
        if boundary in {"bundle", "read-bundle"}:
            backend.frontmost_bundle_id = "com.example.app"
        if boundary not in {"none", "read"}:
            await attempt(registry)
            await attempt(registry)
        await attempt(registry, hard=True)
        await attempt(registry, hard=True)
