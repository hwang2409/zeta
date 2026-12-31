from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.account_homes import build_account_home
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.tui_render import render_full_screen
from zeta.accounts import AccountId
from zeta.agent.plan_mode import PLAN_MODE_PREAMBLE, PLAN_MODE_TOOLS, plan_mode_messages
from zeta.cli.main import build_parser
from zeta.config.tool_policy import ToolPolicy
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.slash import create_slash_registry
from zeta.core.store import ConversationStore
from zeta.model_input import ModelInputEnvelope
from zeta.protocol.types import MessageOrigin, StreamEvent, TextContent, ToolCall
from zeta.providers.codex import CodexBackend
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import advance, open_writer
from zeta.tools.registry import ToolAction
from zeta.tui import theme
from zeta.tui.app import create_app
from zeta.tui.render import format_status


@pytest.fixture(autouse=True)
def retain_test_storage_home(tmp_path: Path):
    lease = open_writer(tmp_path.parent)
    yield
    lease.close()


@pytest.fixture
def plan_launch_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "zeta-home"
    account = (AccountId("codex", "default"),)
    build_account_home(home, account, available=account, defaults=account)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("ZETA_ACCOUNT_HOME", raising=False)
    return home


@pytest.fixture(autouse=True)
async def close_test_loops(monkeypatch: pytest.MonkeyPatch):
    loops: list[AgentLoop] = []
    loop_init = AgentLoop.__init__

    def tracked_init(loop, *args, **kwargs):
        loop_init(loop, *args, **kwargs)
        loops.append(loop)

    monkeypatch.setattr(AgentLoop, "__init__", tracked_init)
    yield
    for loop in reversed(loops):
        if not loop._closed:
            await loop.close()
        if not loop.tool_registry._closed:
            await loop.tool_registry.close()
        if not loop.store._closed:
            loop.store.close()


async def collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


def schema_names(schemas: list[dict]) -> set[str]:
    return {schema["name"] for schema in schemas}


def build_loop(tmp_path: Path, turns: list[ScriptedTurn]) -> AgentLoop:
    backend = FakeBackend(turns)
    store = ConversationStore(tmp_path, cwd=str(tmp_path))
    return AgentLoop(
        backend,
        store,
        approval_policy=ApprovalPolicy(
            store=store, default=ApprovalDecision.ALLOW, always_ask=()
        ),
        skip_mcp_mount=True,
skill_catalog=SkillCatalog.empty(),
    )


def build_app(tmp_path: Path, turns: list[ScriptedTurn]):
    from zeta.tui.app import TUIApp

    return TUIApp(
        build_loop(tmp_path, turns),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )


# --- schema exposure -------------------------------------------------------


async def test_plan_mode_has_no_exit_tool(tmp_path: Path) -> None:
    loop = build_loop(tmp_path, [ScriptedTurn(content=[TextContent("ok")])])
    await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
    _, schemas = loop.backend.calls[0]
    assert "exit_plan_mode" not in schema_names(schemas)
    assert "bash" in schema_names(schemas)


async def test_plan_mode_narrows_the_schemas_the_provider_sees(
    tmp_path: Path,
) -> None:
    loop = build_loop(tmp_path, [ScriptedTurn(content=[TextContent("ok")])])
    loop.set_plan_mode(True)
    await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
    _, schemas = loop.backend.calls[0]
    names = schema_names(schemas)
    assert names == PLAN_MODE_TOOLS | {"agent"}
    assert not names & {"bash", "edit", "write"}
    assert "zeta_allowed_tools" in loop.backend.calls[0][0][0].metadata
    assert "zeta_allowed_tools" not in loop.context_assembler.system_prompt.metadata


async def test_leaving_plan_mode_restores_the_full_schemas(tmp_path: Path) -> None:
    loop = build_loop(
        tmp_path,
        [
            ScriptedTurn(content=[TextContent("one")]),
            ScriptedTurn(content=[TextContent("two")]),
        ],
    )
    loop.set_plan_mode(True)
    await collect(loop.run_turn("hi", origin=MessageOrigin.USER))
    loop.set_plan_mode(False)
    await collect(loop.run_turn("again", origin=MessageOrigin.USER))
    assert "bash" not in schema_names(loop.backend.calls[0][1])
    assert "bash" in schema_names(loop.backend.calls[1][1])
    assert "exit_plan_mode" not in schema_names(loop.backend.calls[1][1])


def test_gpt56_plan_mode_advertises_stable_tools_with_server_allowlist(
    tmp_path: Path,
) -> None:
    loop = AgentLoop(
        CodexBackend(model="gpt-5.6-luna"),
        ConversationStore(tmp_path, cwd=str(tmp_path)),
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
    )
    full = schema_names(loop._active_tool_schemas())
    loop.set_plan_mode(True)
    assert schema_names(loop._active_tool_schemas()) == full
    assert "bash" in full
    assert "zeta_allowed_tools" not in loop.context_assembler.system_prompt.metadata
    marked = plan_mode_messages([loop.context_assembler.system_prompt])[0]
    assert "bash" not in marked.metadata["zeta_allowed_tools"]
    assert not loop.plan_mode_allows(ToolCall("bash-call", "bash", {}))
    loop.apply_backend_state(
        loop.prepare_backend_state(CodexBackend(model="gpt-5.5"))
    )
    assert "bash" not in schema_names(loop._active_tool_schemas())


def test_plan_mode_is_idempotent(tmp_path: Path) -> None:
    loop = build_loop(tmp_path, [])
    original = loop.context_assembler.system_prompt
    loop.set_plan_mode(True)
    composed = loop.context_assembler.system_prompt
    loop.set_plan_mode(True)
    assert loop.context_assembler.system_prompt is composed
    loop.set_plan_mode(False)
    assert loop.context_assembler.system_prompt is original


# --- system prompt ---------------------------------------------------------


def test_plan_mode_wraps_and_restores_the_system_prompt(tmp_path: Path) -> None:
    loop = build_loop(tmp_path, [])
    original = loop.context_assembler.system_prompt
    loop.set_plan_mode(True)
    text = "".join(
        block.text
        for block in loop.context_assembler.system_prompt.content
        if isinstance(block, TextContent)
    )
    assert "PLAN MODE" in text
    assert "deliver" in text
    # ZETA-65 deleted the approval-gated exit, so the plan-mode preamble must
    # never tell the model to seek approval. Scope this to the preamble: the
    # asserting over the whole composed prompt made unrelated prompt edits fail.
    assert "approve" not in PLAN_MODE_PREAMBLE
    loop.set_plan_mode(False)
    assert loop.context_assembler.system_prompt is original


# --- execution gate --------------------------------------------------------


def test_plan_mode_checks_the_allowlist_without_mutating_approval_policy(
    tmp_path: Path,
) -> None:
    loop = build_loop(tmp_path, [])
    policy = loop.tool_registry.approval_policy
    assert policy is not None
    assert policy.decide(loop.tool_registry.resolve_call("bash", {})) is ApprovalDecision.ALLOW

    loop.set_plan_mode(True)
    for name in ("bash", "edit", "write", "agent"):
        call = ToolCall(f"call-{name}", name, {})
        if name == "agent":
            assert loop.plan_mode_allows(call), name
        else:
            assert not loop.plan_mode_allows(call), name
    for name in sorted(PLAN_MODE_TOOLS):
        arguments = {"read": {"path": "README.md"}, "search": {"pattern": "plan"}}.get(name, {})
        assert loop.plan_mode_allows(ToolCall(f"call-{name}", name, arguments)), name
    assert not loop.plan_mode_allows(ToolCall("call-read-empty", "read", {}))
    assert policy.decide(loop.tool_registry.resolve_call("bash", {})) is ApprovalDecision.ALLOW

    loop.set_plan_mode(False)
    assert policy.decide(loop.tool_registry.resolve_call("bash", {})) is ApprovalDecision.ALLOW


@pytest.mark.asyncio
async def test_plan_mode_filters_and_rejects_actions_with_one_policy(
    tmp_path: Path,
) -> None:
    call = ToolCall(
        "fixture-start",
        "fixture",
        {"action": "start", "command": "pytest"},
    )
    loop = build_loop(
        tmp_path,
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn(content=[TextContent("done")]),
        ],
    )
    executed: list[str] = []
    loop.tool_registry.register(
        "fixture",
        lambda arguments: executed.append(str(arguments["action"])) or "ran",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "command": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        actions={
            "status": ToolAction(
                required_fields=frozenset(),
                allowed_fields=frozenset({"action"}),
                requires_approval=False,
                capability_class="read",
            ),
            "start": ToolAction(
                required_fields=frozenset({"command"}),
                allowed_fields=frozenset({"action", "command"}),
                requires_approval=False,
                capability_class="exec",
            ),
        },
    )
    loop._plan_mode_policy = ToolPolicy.create(("fixture(status)",))
    loop.set_plan_mode(True)

    schemas = loop._active_tool_schemas()
    assert schema_names(schemas) == {"fixture"}
    assert schemas[0]["parameters"]["properties"]["action"]["enum"] == [
        "status"
    ]
    await collect(loop.run_turn("inspect", origin=MessageOrigin.USER))

    assert executed == []
    result = next(
        message.tool_result
        for message in branch_messages(loop.store)
        if message.tool_result is not None
    )
    assert result.is_error is True
    assert "denied in plan mode" in result.content


# --- turn boundaries and persistence --------------------------------------


async def test_plan_delivery_ends_the_turn_without_implementation(
    tmp_path: Path,
) -> None:
    loop = build_loop(
        tmp_path,
        [ScriptedTurn(content=[TextContent("1. do the thing")])],
    )
    loop.set_plan_mode(True)
    await collect(loop.run_turn("plan it", origin=MessageOrigin.USER))
    assert loop.plan_mode is True
    assert len(loop.backend.calls) == 1


async def test_plan_mode_persists_across_follow_up_turns(tmp_path: Path) -> None:
    loop = build_loop(
        tmp_path,
        [
            ScriptedTurn(content=[TextContent("first plan")]),
            ScriptedTurn(content=[TextContent("revised plan")]),
        ],
    )
    loop.set_plan_mode(True)
    await collect(loop.run_turn("plan it", origin=MessageOrigin.USER))
    await collect(loop.run_turn("revise it", origin=MessageOrigin.USER))
    assert loop.plan_mode is True
    assert all(
        schema_names(call[1]) == PLAN_MODE_TOOLS | {"agent"}
        for call in loop.backend.calls
    )


async def test_plan_prompt_enters_mode_and_submits_in_one_action(
    tmp_path: Path,
) -> None:
    app = build_app(tmp_path, [ScriptedTurn(content=[TextContent("the plan")])])
    await app._handle_prompt_value("/plan inspect the repository")
    assert app._active_task is not None
    await app._active_task

    assert app.loop.plan_mode is True
    assert len(app.loop.backend.calls) == 1
    user_message = next(
        message
        for message in app.loop.backend.calls[0][0]
        if message.role.value == "user"
    )
    assert user_message.content[0].text == "inspect the repository"
    await app.close()


async def test_implement_exits_plan_mode_on_a_later_turn(
    tmp_path: Path,
) -> None:
    app = build_app(
        tmp_path,
        [
            ScriptedTurn(content=[TextContent("the plan")]),
            ScriptedTurn(content=[TextContent("implemented")]),
        ],
    )
    await app._handle_prompt_value("/plan inspect the repository")
    assert app._active_task is not None
    await app._active_task
    assert app.loop.plan_mode is True

    await app._handle_prompt_value("/implement")
    assert app._active_task is not None
    await app._active_task

    assert app.loop.plan_mode is False
    assert len(app.loop.backend.calls) == 2
    second_user_message = [
        message
        for message in app.loop.backend.calls[1][0]
        if message.role.value == "user"
    ][-1]
    assert second_user_message.content[0].text == (
        "implement the plan you proposed above"
    )
    assert "bash" in schema_names(app.loop.backend.calls[1][1])
    await app.close()


async def test_general_sub_agents_are_rejected_in_plan_mode(tmp_path: Path) -> None:
    loop = build_loop(
        tmp_path,
        [],
    )
    loop.set_plan_mode(True)
    result = await loop.tool_registry.execute(
        ToolCall(
            "call-1",
            "agent",
            {
                "prompt": "inspect this",
                "description": "inspect this",
                "agent_type": "general",
            },
        )
    )
    assert result["isError"] is True
    assert "general agents are unavailable in plan mode" in result["content"][0][
        "text"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", ["explore", "plan"])
async def test_allowed_sub_agents_complete_a_turn_in_plan_mode(
    tmp_path: Path, agent_type: str
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall(
                "agent-call",
                "agent",
                {
                    "prompt": "inspect this",
                    "description": "task research",
                    "agent_type": agent_type,
                },
            )]),
            ScriptedTurn([TextContent("child complete")]),
        ]
    )
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    store = await asyncio.to_thread(ConversationStore, tmp_path / "root")
    loop = AgentLoop(
        backend,
        store,
        max_turns=1,
        approval_policy=ApprovalPolicy(
            store=store, default=ApprovalDecision.ALLOW
        ),
skill_catalog=SkillCatalog.empty(),
    )
    loop.set_plan_mode(True)

    await collect(loop.run_turn("start", origin=MessageOrigin.USER))

    child_result = next(
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    )
    assert child_result.is_error is False
    assert child_result.content.startswith("child complete")
    assert len(backend.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("approval_default", [ApprovalDecision.ALLOW, ApprovalDecision.ASK])
async def test_late_mounted_tool_is_rejected_in_plan_mode(
    tmp_path: Path, approval_default: ApprovalDecision
) -> None:
    executed = False

    async def late_tool(arguments: dict[str, object]) -> str:
        del arguments
        nonlocal executed
        executed = True
        return "must not run"

    call = ToolCall("late-call", "remote:write", {})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    store = await asyncio.to_thread(ConversationStore, tmp_path / "root")
    loop = AgentLoop(
        backend,
        store,
        approval_policy=ApprovalPolicy(store=store, default=approval_default),
skill_catalog=SkillCatalog.empty(),
    )
    loop.set_plan_mode(True)
    loop.tool_registry.register(
        "remote:write",
        late_tool,
        parameters={"type": "object"},
    )

    await collect(loop.run_turn("start", origin=MessageOrigin.USER))

    result = next(
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result is not None
    )
    assert result.is_error is True
    assert "remote:write is not allowed" in result.content
    assert executed is False
    assert (await store.pending_approval_page()).items == ()


# --- the /plan command -----------------------------------------------------


class PlanSession:
    def __init__(self) -> None:
        self.plan_mode = False
        self.active = False
        self.pending_approvals: tuple[object, ...] = ()
        self.loop = self

    def set_plan_mode(self, enabled: bool) -> None:
        self.plan_mode = enabled

    def _invalidate_prompt(self) -> None:
        return None


async def dispatch(session: object, value: str) -> str | ModelInputEnvelope | None:
    return await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(session, value)


async def test_plan_command_reports_and_toggles() -> None:
    from zeta.tui.slash_handlers import SlashHandlerMixin

    class Session(SlashHandlerMixin, PlanSession):
        pass

    session = Session()
    assert await dispatch(session, "/plan") == (
        "plan mode: on (read-only tools; deliver the plan as your answer)"
    )
    assert session.plan_mode is True
    assert await dispatch(session, "/plan") == "plan mode: off"
    assert await dispatch(session, "/plan on") == (
        "plan mode: on (read-only tools; deliver the plan as your answer)"
    )
    assert await dispatch(session, "/plan off") == "plan mode: off"
    assert session.plan_mode is False


async def test_plan_command_submits_prompt_when_text_is_present() -> None:
    from zeta.tui.slash_handlers import SlashHandlerMixin

    class Session(SlashHandlerMixin, PlanSession):
        pass

    session = Session()
    result = await dispatch(session, "/plan inspect the repository")
    assert isinstance(result, ModelInputEnvelope)
    assert result.text == "inspect the repository"
    assert result.display_text == "/plan inspect the repository"
    assert result.origin is MessageOrigin.SLASH_EXPANSION
    assert session.plan_mode is True


async def test_plan_command_refuses_while_a_turn_is_active() -> None:
    from zeta.tui.slash_handlers import SlashHandlerMixin

    class Session(SlashHandlerMixin, PlanSession):
        pass

    session = Session()
    session.active = True
    assert await dispatch(session, "/plan on") == (
        "plan mode unchanged: cannot change plan mode while a turn or "
        "approval is active"
    )
    assert session.plan_mode is False


@pytest.mark.asyncio
async def test_plan_command_refuses_live_background_work_then_allows_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))
    app = build_app(tmp_path, [])
    watcher = asyncio.create_task(asyncio.sleep(0))
    app.loop._background_owner.register(
        "macro:test",
        lambda: None,
        watcher,
        description="/build",
    )

    blocked = await dispatch(app, "/plan on")
    assert blocked == (
        "plan mode unchanged: background work is active: /build; stop it or wait"
    )
    assert app.loop.plan_mode is False

    await watcher
    app.loop._background_owner.unregister("macro:test")
    assert await dispatch(app, "/plan on") == (
        "plan mode: on (read-only tools; deliver the plan as your answer)"
    )
    assert app.loop.plan_mode is True
    await app.close()


@pytest.mark.asyncio
async def test_plan_command_refuses_running_background_process_then_allows_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))
    app = build_app(tmp_path, [ScriptedTurn(content=[TextContent("noted")])])
    task_id, _ = await app.loop.tool_registry.background_tasks.start(
        "sleep 0.2", tmp_path
    )

    assert await dispatch(app, "/plan on") == (
        "plan mode unchanged: background work is active: sleep 0.2; stop it or wait"
    )
    assert app.loop.plan_mode is False

    await app.loop.tool_registry.background_tasks.wait(task_id)
    # The task exit durably notifies and wakes a notification turn; plan-mode
    # toggles are (correctly) rejected while any turn is active, so let the wake
    # turn settle before toggling.
    async with asyncio.timeout(5):
        while app._submissions.active or app.loop.store.agent_notifications():
            await asyncio.sleep(0)
    assert await dispatch(app, "/plan on") == (
        "plan mode: on (read-only tools; deliver the plan as your answer)"
    )
    assert app.loop.plan_mode is True
    await app.close()


def test_plan_command_is_listed_in_help() -> None:
    assert "/plan" in create_slash_registry(skill_catalog=SkillCatalog.empty()).help_text()
    assert "/implement" in create_slash_registry(skill_catalog=SkillCatalog.empty()).help_text()


async def test_implement_exits_and_submits_the_explicit_request() -> None:
    from zeta.tui.slash_handlers import SlashHandlerMixin

    class Session(SlashHandlerMixin, PlanSession):
        pass

    session = Session()
    session.set_plan_mode(True)
    result = await dispatch(session, "/implement")
    assert isinstance(result, ModelInputEnvelope)
    assert result.text == "implement the plan you proposed above"
    assert session.plan_mode is False


# --- surfaces --------------------------------------------------------------


async def test_status_bar_shows_and_styles_the_plan_segment(tmp_path: Path) -> None:
    app = build_app(tmp_path, [])
    app.loop.set_plan_mode(True)
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)

    screen = render_full_screen(session, 80)
    footer = "".join(screen.data_buffer[23][column].char for column in range(80))
    plan_start = footer.index("PLAN")
    plan_cells = [
        screen.data_buffer[23][column]
        for column in range(plan_start, plan_start + len("PLAN"))
    ]

    assert "".join(cell.char for cell in plan_cells) == "PLAN"
    assert all(theme.PLAN_STATE in cell.style for cell in plan_cells)
    await app.close()


def test_status_bar_omits_the_plan_segment_when_off() -> None:
    rendered = format_status("claude", "claude-sonnet-4-6", "idle", None, None)
    assert "PLAN" not in rendered.plain


def test_yolo_has_no_plan_mode_approval_flow(
    plan_launch_home: Path,
) -> None:
    app = create_app(
        build_parser().parse_args(["--provider", "codex", "--yolo"])
    )
    policy = app.loop.tool_registry.approval_policy
    assert policy is not None
    assert policy.decide(app.loop.tool_registry.resolve_call("bash", {})) is ApprovalDecision.ALLOW


async def test_status_command_reports_plan_mode(
    plan_launch_home: Path,
) -> None:
    app = await asyncio.to_thread(
        create_app, build_parser().parse_args(["--provider", "codex"])
    )
    assert "plan_mode: off" in await dispatch(app, "/status")
    app.loop.set_plan_mode(True)
    assert "plan_mode: on" in await dispatch(app, "/status")
    await app.close()


def test_plan_mode_persists_and_restores_session_metadata(
    plan_launch_home: Path,
) -> None:
    home = plan_launch_home
    app = create_app(build_parser().parse_args(["--provider", "codex"]))
    app.loop.set_plan_mode(True)
    session_id = app.loop.store.session_id
    metadata = json.loads((home / "sessions" / session_id / "meta.json").read_text())
    assert metadata["plan_mode"] is True

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    assert resumed.loop.plan_mode is True
    asyncio.run(app.close())
    asyncio.run(resumed.close())


# --- the shift+tab binding -------------------------------------------------


async def test_shift_tab_toggles_plan_mode() -> None:
    import asyncio

    from prompt_toolkit import PromptSession
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from zeta.tui.key_bindings import build_key_bindings

    toggles: list[str] = []
    prompt_ready = asyncio.Event()
    toggle_seen = asyncio.Event()

    def on_plan_toggle() -> None:
        toggles.append("toggle")
        toggle_seen.set()

    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_plan_toggle=on_plan_toggle,
            ),
            multiline=True,
        )
        def on_prompt_ready() -> None:
            prompt_ready.set()

        task = asyncio.create_task(
            session.prompt_async(" > ", pre_run=on_prompt_ready)
        )
        await asyncio.wait_for(prompt_ready.wait(), timeout=5)
        pipe.send_text("\x1b[Z")  # shift+tab
        await asyncio.wait_for(toggle_seen.wait(), timeout=1)
        assert toggles == ["toggle"]

        # It is not a printable key, so it works with text in the composer too.
        toggle_seen.clear()
        pipe.send_text("hello\x1b[Z")
        await asyncio.wait_for(toggle_seen.wait(), timeout=1)
        assert toggles == ["toggle", "toggle"]
        assert session.default_buffer.text == "hello"

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_shift_tab_is_inert_without_a_handler() -> None:
    from zeta.tui.key_bindings import build_key_bindings

    bindings = build_key_bindings(
        on_history_previous=lambda _buffer: None,
        on_history_next=lambda _buffer: None,
        on_interrupt=lambda: None,
        on_exit=lambda: None,
    )
    assert not [
        binding
        for binding in bindings.bindings
        if any(str(key).endswith("BackTab") for key in binding.keys)
    ]


async def test_key_toggle_reports_through_the_same_path_as_the_command() -> None:
    from zeta.tui.slash_handlers import SlashHandlerMixin

    printed: list[str] = []

    class Session(SlashHandlerMixin, PlanSession):
        def _print_system(self, output: str) -> None:
            printed.append(output)

    session = Session()
    session.toggle_plan_mode()
    await asyncio.sleep(0)
    assert session.plan_mode is True
    assert printed == [
        "plan mode: on (read-only tools; deliver the plan as your answer)"
    ]
    session.toggle_plan_mode()
    await asyncio.sleep(0)
    assert session.plan_mode is False
    assert printed[-1] == "plan mode: off"
