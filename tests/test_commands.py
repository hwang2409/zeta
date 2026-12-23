import asyncio
import shlex
import subprocess
import threading
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console

from tests.support.approval_seed import seed_approval_request
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, owned_app
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.commands.custom_commands import COMMAND_FILE_SIZE_LIMIT
from zeta.core.commands.slash_registry import SlashLock
from zeta.core.slash import (
    INIT_PROMPT,
    CustomCommand,
    create_slash_registry,
    load_custom_commands,
)
from zeta.core.store import ConversationStore
from zeta.mcp import MCPPrompt, MCPPromptArgument
from zeta.model_input import ModelInputEnvelope
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import bash as bash_module
from zeta.tools._shared.shell import (
    INLINE_SHELL_BATCH_TIMEOUT_MESSAGE,
    INLINE_SHELL_OUTPUT_LIMIT_MESSAGE,
    INLINE_SHELL_SPAN_LIMIT_MESSAGE,
    MacroDisplay,
    run_inline_shell_batch,
    run_shell_macro,
)
from zeta.tools.registry import ApprovalBinding, ToolAction
from zeta.tui.app import TUIApp
from zeta.tui.composer import (
    FullScreenPromptSession,
    SlashCompleter,
    build_key_bindings,
)
from zeta.tui.render import render_approval_card, render_event


class _TrackedLog:
    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.closed = threading.Event()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.handle.close()
        self.closed.set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.handle, name)


def _write_command(directory: Path, name: str, content: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.md").write_text(content, encoding="utf-8")


def _approval_presentation_event(
    monkeypatch: pytest.MonkeyPatch,
    app: TUIApp,
    output: StringIO,
    expected: str,
) -> asyncio.Event:
    approval_presented = asyncio.Event()
    present_pending_approvals = app._present_pending_approvals

    def record_approval_presentation() -> None:
        present_pending_approvals()
        if app.pending_approvals and expected in output.getvalue():
            approval_presented.set()

    # test-contract: seam no public event reports approval-card publication.
    monkeypatch.setattr(app, "_present_pending_approvals", record_approval_presentation)
    return approval_presented


# test-contract: seam no public event reports submission-consumer completion.
async def _drain_submission_consumer(app: TUIApp) -> None:
    pipeline = app._submissions
    while (consumer := pipeline._consumer) is not None or pipeline._slash_tasks:
        pending = [task for task in (consumer, *pipeline._slash_tasks.values()) if task is not None]
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *map(asyncio.shield, pending), return_exceptions=True
                ),
                timeout=10,
            )
        except TimeoutError as exc:
            raise AssertionError(
                "submission pipeline task did not settle; "
                f"consumer={consumer!r}, slash_tasks={tuple(pipeline._slash_tasks)!r}"
            ) from exc


# test-contract: seam no public event reports active provider-turn completion.
async def _wait_for_active_task(app: TUIApp) -> None:
    assert app._active_task is not None
    await asyncio.wait_for(asyncio.shield(app._active_task), timeout=10)


def test_loads_home_and_project_commands_with_project_precedence(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write_command(home / "commands", "shared", "home $1 $ARGUMENTS")
    _write_command(home / "commands", "home-only", "home command")
    _write_command(
        project / ".zeta" / "commands",
        "shared",
        "---\ndescription: project command\nunknown: ignored\n---\nproject $1",
    )
    _write_command(project / ".zeta" / "commands", "project-only", "project command")

    registry = create_slash_registry(zeta_home=home, project_dir=project, skill_catalog=SkillCatalog.empty())

    shared = registry.input_for_model("/shared first second")
    assert shared.text == "project first"
    assert shared.display_text == "/shared first second"
    assert shared.origin is MessageOrigin.SLASH_EXPANSION
    assert registry.input_for_model("/home-only").text == "home command"
    assert {command.name for command in registry.custom_commands} == {
        "home-only",
        "project-only",
        "shared",
    }
    assert str(project / ".zeta" / "commands" / "shared.md") in registry.help_text()


def test_substitution_uses_empty_missing_positions_and_keeps_raw_tail(
    tmp_path: Path,
) -> None:
    _write_command(
        tmp_path / "commands",
        "args",
        "one=$1 two=$2 nine=$9 raw=[$ARGUMENTS]",
    )

    registry = create_slash_registry(zeta_home=tmp_path, project_dir=tmp_path / "empty", skill_catalog=SkillCatalog.empty())

    assert registry.input_for_model("/args alpha  beta").text == (
        "one=alpha two=beta nine= raw=[alpha  beta]"
    )
    assert registry.input_for_model("/args").text == "one= two= nine= raw=[]"


def test_builtin_shadow_is_ignored_and_notices_include_bad_files(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write_command(home / "commands", "status", "do not replace status")
    _write_command(project / ".zeta" / "commands", "status", "also ignored")
    _write_command(project / ".zeta" / "commands", "broken", "---\nnot: [yaml")

    registry = create_slash_registry(zeta_home=home, project_dir=project, skill_catalog=SkillCatalog.empty())

    assert registry.input_for_model("/status").text == "/status"
    assert any("status.md" in notice for notice in registry.notices)
    assert any("broken.md" in notice for notice in registry.notices)
    assert any("shadows built-in" in notice for notice in registry.warning_notices)


def test_completer_shows_description_and_source_badge(tmp_path: Path) -> None:
    _write_command(
        tmp_path / ".zeta" / "commands",
        "review",
        "---\ndescription: review the change\n---\nreview",
    )
    registry = create_slash_registry(zeta_home=tmp_path / "home", project_dir=tmp_path, skill_catalog=SkillCatalog.empty())
    completions = list(
        SlashCompleter(registry).get_completions(
            Document("/rev"), CompleteEvent(completion_requested=True)
        )
    )

    assert len(completions) == 1
    assert completions[0].text == "review"
    assert completions[0].display_meta[0][1] == "[project] review the change"


def test_keys_help_describes_prompt_history_search(tmp_path: Path) -> None:
    registry = create_slash_registry(
        zeta_home=tmp_path / "home",
        project_dir=tmp_path,
        skill_catalog=SkillCatalog.empty(),
    )
    command = next(command for command in registry.builtin_commands if command.name == "keys")

    assert "/keys — show keyboard shortcuts" in registry.help_text()
    assert "ctrl+r search prompt history" in command.policy.handler(None, "")


def test_init_is_in_help_and_completion(tmp_path: Path) -> None:
    registry = create_slash_registry(
        zeta_home=tmp_path / "home",
        project_dir=tmp_path,
        skill_catalog=SkillCatalog.empty(),
    )

    assert "/init — generate or improve project instructions" in registry.help_text()
    completions = list(
        SlashCompleter(registry).get_completions(
            Document("/ini"), CompleteEvent(completion_requested=True)
        )
    )
    assert len(completions) == 1
    assert completions[0].text == "init"
    assert completions[0].display_meta[0][1] == (
        "generate or improve project instructions"
    )


@pytest.mark.asyncio
async def test_init_rejects_non_project_without_model_input(tmp_path: Path) -> None:
    output = StringIO()
    backend = FakeBackend([])
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions", cwd=tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        console=Console(file=output, force_terminal=False),
    )

    await app._handle_prompt_value("/init")

    assert backend.calls == []
    assert "init error: not inside a project" in output.getvalue()
    await app.close()


def test_init_returns_canned_prompt_inside_project(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    registry = create_slash_registry(
        zeta_home=tmp_path / "home",
        project_dir=project,
        skill_catalog=SkillCatalog.empty(),
    )
    result = registry.dispatch(SimpleNamespace(slash_lock=SlashLock()), "/init")

    assert isinstance(result, ModelInputEnvelope)
    assert result.text == INIT_PROMPT
    assert "improve or extend" in result.text
    assert "Do not overwrite" in result.text
    assert "nested AGENTS.md" in result.text


def test_completion_applies_to_a_real_buffer(tmp_path: Path) -> None:
    _write_command(tmp_path / ".zeta" / "commands", "review", "review")
    registry = create_slash_registry(zeta_home=tmp_path / "home", project_dir=tmp_path, skill_catalog=SkillCatalog.empty())
    buffer = Buffer(
        completer=SlashCompleter(registry),
        document=Document("/rev"),
    )
    completion = next(
        SlashCompleter(registry).get_completions(
            buffer.document, CompleteEvent(completion_requested=True)
        )
    )

    buffer.apply_completion(completion)

    assert buffer.text == "/review"


@pytest.mark.asyncio
async def test_mcp_prompt_completion_and_resolution() -> None:
    registry = create_slash_registry(
        zeta_home=Path("/does/not/exist"),
        project_dir=Path("/does/not/exist"),
        skill_catalog=SkillCatalog.empty(),
    )
    registry.set_mcp_prompts(
        [
            (
                "server:review",
                "server",
                MCPPrompt(
                    "review",
                    "review code",
                    (MCPPromptArgument("topic", required=True),),
                ),
            )
        ]
    )

    class Session:
        slash_lock = SlashLock()

        async def slash_mcp_prompt(
            self, name: str, arguments: dict[str, str]
        ) -> str:
            assert name == "server:review"
            return f"resolved {arguments['topic']}"

    completions = list(
        SlashCompleter(registry).get_completions(
            Document("/server:rev"), CompleteEvent(completion_requested=True)
        )
    )
    result = await registry.dispatch_async(Session(), "/server:review tests")

    assert completions[0].display_meta[0][1] == "[server] review code"
    assert isinstance(result, ModelInputEnvelope)
    assert result.text == "resolved tests"
    assert result.display_text == "/server:review tests"
    assert result.origin is MessageOrigin.SLASH_EXPANSION


@pytest.mark.asyncio
async def test_mcp_prompt_missing_required_argument_does_not_call_session() -> None:
    registry = create_slash_registry(
        zeta_home=Path("/does/not/exist"),
        project_dir=Path("/does/not/exist"),
            skill_catalog=SkillCatalog.empty(),
    )
    registry.set_mcp_prompts(
        [
            (
                "server:review",
                "server",
                MCPPrompt(
                    "review",
                    "review code",
                    (MCPPromptArgument("topic", required=True),),
                ),
            )
        ]
    )

    class Session:
        slash_lock = SlashLock()

        async def slash_mcp_prompt(
            self, name: str, arguments: dict[str, str]
        ) -> str:
            raise AssertionError("missing argument made a remote call")

    result = await registry.dispatch_async(Session(), "/server:review")

    assert isinstance(result, str)
    assert "missing required argument" in result


def test_custom_colon_name_is_rejected_for_mcp_namespace(tmp_path: Path) -> None:
    _write_command(tmp_path / "commands", "user:prompt", "body")

    registry = create_slash_registry(
        zeta_home=tmp_path,
        project_dir=tmp_path / "project",
        skill_catalog=SkillCatalog.empty(),
    )

    assert all(command.name != "user:prompt" for command in registry.custom_commands)
    assert any("colon names" in notice for notice in registry.notices)


async def test_completion_menu_arrows_do_not_navigate_history(tmp_path: Path) -> None:
    _write_command(tmp_path / ".zeta" / "commands", "rebase", "rebase")
    _write_command(tmp_path / ".zeta" / "commands", "review", "review")
    registry = create_slash_registry(zeta_home=tmp_path / "home", project_dir=tmp_path, skill_catalog=SkillCatalog.empty())
    output_text = StringIO()

    async with owned_app() as owner:
        pipe = owner.enter_context(create_pipe_input())
        session = PromptSession(
            input=pipe,
            output=Vt100_Output(
                output_text,
                lambda: Size(rows=24, columns=80),
            ),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
            ),
            completer=SlashCompleter(registry),
            multiline=True,
        )
        completion_opened = asyncio.Event()

        def completion_changed(_buffer: Buffer) -> None:
            if session.app.current_buffer.complete_state is not None:
                completion_opened.set()

        session.app.current_buffer.on_completions_changed += completion_changed
        task = asyncio.create_task(
            session.prompt_async(" > ", pre_run=lambda: pipe.send_text("/r\t"))
        )
        owner.task(task)
        await asyncio.wait_for(completion_opened.wait(), timeout=10)

        session.app.key_processor.feed(KeyPress(Keys.Up))
        session.app.key_processor.process_keys()

        state = session.app.current_buffer.complete_state
        assert state is not None and state.complete_index is not None
        assert session.app.current_buffer.text == "/review"
        session.app.exit()
        await task


def test_malformed_files_fail_open(tmp_path: Path) -> None:
    _write_command(tmp_path / "commands", "empty", "   ")
    _write_command(tmp_path / "commands", "unterminated", "---\ndescription: bad")

    result = load_custom_commands(home=tmp_path, project_dir=tmp_path / "project")

    assert result.commands == ()
    assert len(result.notices) == 2


def test_oversized_command_file_is_ignored(tmp_path: Path) -> None:
    _write_command(
        tmp_path / "commands",
        "large",
        "x" * (COMMAND_FILE_SIZE_LIMIT + 1),
    )

    result = load_custom_commands(home=tmp_path, project_dir=tmp_path / "project")

    assert result.commands == ()
    assert "byte limit" in result.notices[0]


def test_deep_yaml_command_fails_open(tmp_path: Path) -> None:
    nested_sequence = "[" * 500 + "]" * 500
    _write_command(
        tmp_path / "commands",
        "deep",
        f"---\nvalue: {nested_sequence}\n---\nbody",
    )

    result = load_custom_commands(home=tmp_path, project_dir=tmp_path / "project")

    assert result.commands == ()
    assert any("deep.md" in notice for notice in result.notices)


def test_tui_command_loading_uses_configured_home(
    tmp_path: Path, monkeypatch
) -> None:
    live_home = tmp_path / "live-home"
    _write_command(live_home / "commands", "leak", "must not load")
    fake_home = tmp_path / "fake-home"
    _write_command(fake_home / "commands", "configured", "must load")
    monkeypatch.setattr(Path, "home", lambda: live_home)

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions", cwd=tmp_path),
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=fake_home,
        console=Console(file=StringIO(), force_terminal=False),
    )

    assert all(command.name != "leak" for command in app._slash_commands.custom_commands)
    assert [command.name for command in app._slash_commands.custom_commands] == [
        "configured"
    ]


def test_tui_command_loading_skips_host_home_without_configured_home(
    tmp_path: Path, monkeypatch
) -> None:
    sentinel_home = tmp_path / "sentinel-home"
    sentinel_path = sentinel_home / ".zeta" / "commands" / "sentinel.md"
    _write_command(sentinel_home / ".zeta" / "commands", "sentinel", "must not load")
    reads: list[Path] = []
    original_read_text = Path.read_text

    def read_text(path: Path, *args, **kwargs) -> str:
        if path == sentinel_path:
            reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "isolated-zeta"))
    monkeypatch.setenv("HOME", str(sentinel_home))
    monkeypatch.setattr(Path, "home", lambda: sentinel_home)
    monkeypatch.setattr(Path, "read_text", read_text)

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions", cwd=tmp_path),
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    assert all(
        command.name != "sentinel" for command in app._slash_commands.custom_commands
    )
    assert reads == []


def test_tui_command_loading_uses_repository_root_from_nested_cwd(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    nested = repo / "src" / "nested"
    nested.mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    _write_command(repo / ".zeta" / "commands", "review", "review the change")

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions", cwd=nested),
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    assert [command.name for command in app._slash_commands.custom_commands] == [
        "review"
    ]


async def test_message_finder_cancels_completion_before_up_navigation(
    tmp_path: Path,
) -> None:
    _write_command(tmp_path / ".zeta" / "commands", "review", "review")
    output_text = StringIO()
    finder_active = False
    finder_opened = asyncio.Event()
    finder_closed = asyncio.Event()

    def open_finder() -> None:
        nonlocal finder_active
        finder_active = True
        finder_opened.set()

    def cancel_finder() -> None:
        nonlocal finder_active
        finder_active = False
        finder_closed.set()

    async with owned_app() as owner:
        pipe = owner.enter_context(create_pipe_input())
        session = FullScreenPromptSession(
            input=pipe,
            output=Vt100_Output(
                output_text,
                lambda: Size(rows=24, columns=80),
            ),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_finder_open=open_finder,
                finder_active=lambda: finder_active,
                on_finder_cancel=cancel_finder,
            ),
            completer=SlashCompleter(
                create_slash_registry(zeta_home=tmp_path / "home", project_dir=tmp_path, skill_catalog=SkillCatalog.empty())
            ),
            multiline=True,
        )
        completion_opened = asyncio.Event()

        def completion_changed(_buffer: Buffer) -> None:
            if session.app.current_buffer.complete_state is not None:
                completion_opened.set()

        session.app.current_buffer.on_completions_changed += completion_changed
        task = asyncio.create_task(
            session.prompt_async(" > ", pre_run=lambda: pipe.send_text("/r\t"))
        )
        owner.task(task)
        await asyncio.wait_for(completion_opened.wait(), timeout=10)

        pipe.send_text("\x06")
        await asyncio.wait_for(finder_opened.wait(), timeout=10)
        assert session.app.current_buffer.complete_state is None

        pipe.send_text("\x1b")
        await asyncio.wait_for(finder_closed.wait(), timeout=10)

        session.app.key_processor.feed(KeyPress(Keys.Up))
        session.app.key_processor.process_keys()
        assert session.app.current_buffer.text == "/r"
        session.app.exit()
        await asyncio.wait_for(task, timeout=10)


async def test_custom_command_becomes_the_model_user_message(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "review", "Review $1")
    backend = FakeBackend(
        [ScriptedTurn(content=[TextContent("done")])]
    )
    app = TUIApp(
        AgentLoop(backend, ConversationStore(tmp_path / "sessions", cwd=tmp_path), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._handle_prompt_value("/review changes")
    assert app._active_task is not None
    await app._active_task

    user_message = next(
        message
        for message in backend.calls[0][0]
        if message.role.value == "user"
    )
    assert user_message.content[0].text == "Review changes"
    await app.close()


@pytest.mark.asyncio
async def test_init_becomes_the_model_user_message(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    await asyncio.to_thread(
        subprocess.run, ["git", "init", "-q"], cwd=project, check=True
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "zeta-home",
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._handle_prompt_value("/init")
    assert app._active_task is not None
    await app._active_task

    user_message = next(
        message
        for message in backend.calls[0][0]
        if message.role.value == "user"
    )
    assert user_message.content[0].text == INIT_PROMPT
    await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/checkpoint test", "checkpoint 'test'"),
        ("/compact", "compact: nothing to compact"),
        ("/fork", "no user messages to fork from"),
        ("/model offline", "model: offline"),
        ("/plan on", "plan mode: on"),
    ],
)
async def test_input_loop_control_commands_exclude_their_own_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: str
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    async with owned_app(app):
        app._input_loop_active = True

        await app._handle_prompt_value(value)
        await _drain_submission_consumer(app)
        assert expected in output.getvalue(), f"{value} did not dispatch"
        assert "unavailable while a turn is running" not in output.getvalue()


@pytest.mark.asyncio
async def test_handler_failure_acknowledges_entry_and_advances_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):
        original_dispatch = app._slash_commands.dispatch_async

        async def dispatch(session: object, value: str) -> str | None:
            if value == "/fail":
                raise RuntimeError("forced handler failure")
            return await original_dispatch(session, value)

        # test-contract: seam no public injection point controls command-handler failure.
        monkeypatch.setattr(app._slash_commands, "dispatch_async", dispatch)
        app._input_loop_active = True
        await asyncio.gather(
            app._handle_prompt_value("/fail"),
            app._handle_prompt_value("later"),
        )

        await _drain_submission_consumer(app)
        await _wait_for_active_task(app)
        # test-contract: durability the next queued submission dispatches exactly once.
        assert len(backend.calls) == 1, "pipeline did not advance after handler failure"
        assert "submission failed: forced handler failure" in app.console.file.getvalue()
        user_message = next(
            message for message in backend.calls[0][0] if message.role.value == "user"
        )
        assert user_message.content[0].text == "later"


@pytest.mark.asyncio
async def test_provider_start_failure_rolls_back_and_advances_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):
        original_start_turn = app._start_turn
        attempts = 0

        def start_turn(*args: object, **kwargs: object) -> asyncio.Task[None]:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("forced provider failure")
            return original_start_turn(*args, **kwargs)

        # test-contract: seam no public injection point controls provider startup failure.
        monkeypatch.setattr(app, "_start_turn", start_turn)
        app._input_loop_active = True
        await app._handle_prompt_value("first")
        await _drain_submission_consumer(app)
        assert "submission failed: forced provider failure" in app.console.file.getvalue()
        await app._handle_prompt_value("later")

        await _drain_submission_consumer(app)
        await _wait_for_active_task(app)
        # test-contract: durability the next queued submission dispatches exactly once.
        assert len(backend.calls) == 1, "pipeline did not advance after provider failure"
        assert attempts == 2
        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role is MessageRole.USER
        )
        assert user_message.content[0].text == "later"


@pytest.mark.asyncio
async def test_same_tick_provider_failure_dispatches_the_next_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(content=[TextContent("done")]),
            ScriptedTurn(content=[TextContent("done again")]),
        ]
    )
    app = TUIApp(
        AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):
        original_start_turn = app._start_turn
        attempts = 0

        def start_turn(*args: object, **kwargs: object) -> asyncio.Task[None]:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("forced provider failure")
            return original_start_turn(*args, **kwargs)

        # test-contract: seam no public injection point controls same-tick startup failure.
        monkeypatch.setattr(app, "_start_turn", start_turn)
        app._input_loop_active = True
        await asyncio.gather(
            app._handle_prompt_value("first"),
            app._handle_prompt_value("second"),
        )

        await _drain_submission_consumer(app)
        await _wait_for_active_task(app)
        # test-contract: durability the second queued submission dispatches exactly once.
        assert len(backend.calls) == 1, "second submission was not dispatched"
        assert attempts == 2
        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role is MessageRole.USER
        )
        assert user_message.content[0].text == "second"


@pytest.mark.asyncio
async def test_approval_shortcut_does_not_enter_history(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    call = ToolCall("shortcut-approval", "danger", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(store=store)
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store,
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):

        app._answer_first_pending("approve")
        await _drain_submission_consumer(app)

        assert not app.pending_approvals
        assert app._agent_navigation.transcript_control.prompt_history.snapshot(store.session_dir) == ()

        await app._handle_prompt_value("/approve missing")

        history = app._agent_navigation.transcript_control.prompt_history.snapshot(store.session_dir)
        assert "/approve missing" in history
        assert "shortcut-approval" not in history


@pytest.mark.asyncio
async def test_failed_approval_action_acknowledges_waiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    call = ToolCall("approval-write-failure", "danger", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(store=store)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):

        def fail_approval(request_id: str | tuple[str, str]) -> bool:
            del request_id
            raise OSError("forced approval write failure")

        monkeypatch.setattr(policy, "approve", fail_approval)
        await asyncio.wait_for(
            app._submissions.approval_action_wait(ApprovalDecision.ALLOW, call.id),
            timeout=10,
        )
        assert "submission failed: forced approval write failure" in app.console.file.getvalue()


@pytest.mark.asyncio
async def test_custom_inline_shell_preserves_typed_authorship(tmp_path: Path) -> None:
    _write_command(
        tmp_path / "commands",
        "inspect",
        "rendered !`printf generated`",
    )
    registry = create_slash_registry(
        zeta_home=tmp_path,
        project_dir=tmp_path / "project",
        skill_catalog=SkillCatalog.empty(),
    )

    envelope = await registry.resolve_for_model(
        "/inspect exact typed input",
        lambda commands: asyncio.sleep(0, result=("generated",)),
    )

    assert envelope is not None
    assert envelope.text == "rendered generated"
    assert envelope.display_text == "/inspect exact typed input"
    assert envelope.origin is MessageOrigin.SLASH_EXPANSION


async def test_prompt_macro_arguments_are_data_and_never_inline_shell(
    tmp_path: Path,
) -> None:
    _write_command(tmp_path / "commands", "review", "Please review: $ARGUMENTS")
    registry = create_slash_registry(
        zeta_home=tmp_path,
        project_dir=tmp_path / "project",
        skill_catalog=SkillCatalog.empty(),
    )
    ran: list[tuple[str, ...]] = []

    async def runner(commands: tuple[str, ...]) -> tuple[str, ...]:
        ran.append(commands)
        return tuple("OUT" for _ in commands)

    typed = "/review check !`id`"
    envelope = await registry.resolve_for_model(typed, runner)

    assert ran == []
    assert envelope is not None
    assert envelope.text == "Please review: check !`id`"
    assert not registry.needs_inline_shell_resolution(typed)


@pytest.mark.parametrize(
    ("span", "arguments", "printed"),
    [
        ("echo $1 f", "a;b", "a;b f"),
        ('echo "$ARGUMENTS" f', "$(echo PWNED)", "$(echo PWNED) f"),
        ("echo '$1' f", "$(echo${IFS}PWNED)", "$1 f"),
        ('echo --grep="$1"', "a`echo${IFS}PWNED`", "--grep=a`echo${IFS}PWNED`"),
        ('echo "$ARGUMENTS"', "hello world", "hello world"),
    ],
)
async def test_file_span_expands_prompt_macro_arguments_as_shell_data(
    tmp_path: Path, span: str, arguments: str, printed: str
) -> None:
    _write_command(tmp_path / "commands", "run", f"$1 !`{span}` end")
    registry = create_slash_registry(
        zeta_home=tmp_path,
        project_dir=tmp_path / "project",
        skill_catalog=SkillCatalog.empty(),
    )
    ran: list[tuple[str, ...]] = []

    def run_shell(command: str) -> str:
        return subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, check=True
        ).stdout.strip()

    async def runner(commands: tuple[str, ...]) -> tuple[str, ...]:
        ran.append(commands)
        return (await asyncio.to_thread(run_shell, *commands),)

    envelope = await registry.resolve_for_model(f"/run {arguments}", runner)

    assert envelope is not None
    assert envelope.text == f"{arguments.split()[0]} {printed} end"
    # The approved command shows the arguments it will receive.
    assert len(ran) == 1 and shlex.quote(arguments) in ran[0][0]


def test_prompt_macro_keeps_argument_lines_after_the_first(tmp_path: Path) -> None:
    _write_command(tmp_path / "commands", "review", "Please review: $ARGUMENTS")
    registry = create_slash_registry(
        zeta_home=tmp_path,
        project_dir=tmp_path / "project",
        skill_catalog=SkillCatalog.empty(),
    )

    envelope = registry.input_for_model("/review a\nline two")

    assert envelope.text == "Please review: a\nline two"
    assert envelope.display_text == "/review a\nline two"


async def test_tui_always_allow_remembers_only_the_current_action(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    call = ToolCall(
        "action-approval",
        "task",
        {"action": "start", "command": "pytest"},
    )
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy = ApprovalPolicy(store=store)
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register(
        "task",
        lambda arguments, execution_context=None: "started",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["start"]},
                "command": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        actions={
            "start": ToolAction(
                required_fields=frozenset({"command"}),
                allowed_fields=frozenset({"action", "command"}),
                requires_approval=True,
                capability_class="exec",
                approval_subject="command",
                binding=ApprovalBinding.CWD,
            )
        },
    )
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store,
            registry=registry,
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._handle_prompt_value(f"/always {call.id}")
    assert {str(rule) for rule in policy.always_allow} == {"task(start)"}
    await app.close()


async def test_prompt_macro_resolves_inline_shell_and_template_attachments(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    notes = tmp_path / "notes.txt"
    image = tmp_path / "image.png"
    notes.write_text("template note", encoding="utf-8")
    image.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d49444154789c6360f8cf00000004000101a2e0c4b0"
            "0000000049454e44ae426082"
        )
    )
    _write_command(
        home / "commands",
        "inspect",
        "read !`printf shell-value` @./notes.txt @./image.png",
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions", cwd=tmp_path),
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True),
    )

    await app._handle_prompt_value("/inspect")
    await app._active_task

    user_message = next(
        message
        for message in backend.calls[0][0]
        if message.role.value == "user"
    )
    assert user_message.content[0].text == "read shell-value @./notes.txt @./image.png"
    assert any(
        isinstance(block, TextContent) and block.text.endswith("template note")
        for block in user_message.content
    )
    assert any(block.type.value == "image" for block in user_message.content)
    await app.close()


async def test_inline_shell_approval_covers_the_complete_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "inspect",
        "values !`printf first` and !`printf second`",
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=output, force_terminal=True, width=120),
    )
    async with owned_app(app) as owner:

        approval_presented = _approval_presentation_event(
            monkeypatch, app, output, "printf second"
        )
        task = asyncio.create_task(app._handle_prompt_value("/inspect"))
        owner.task(task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)
        assert len(app.pending_approvals) == 1
        assert app.pending_approvals[0].tool_call.arguments["command"] == (
            "printf first\nprintf second"
        )
        assert not backend.calls
        assert "printf first" in output.getvalue()
        assert "printf second" in output.getvalue()
        assert policy.approve(app.pending_approvals[0].key)
        await asyncio.wait_for(task, 10)
        await asyncio.wait_for(app._active_task, 10)

        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role.value == "user"
        )
        assert user_message.content[0].text == "values first and second"


@pytest.mark.asyncio
async def test_preprocessing_timing_cannot_reorder_provider_submissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    for name in ("first", "second", "third"):
        _write_command(home / "commands", name, f"{name} !`controlled`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ALLOW)
    backend = FakeBackend(
        [
            ScriptedTurn(content=[TextContent("first reply")]),
            ScriptedTurn(content=[TextContent("second reply")]),
            ScriptedTurn(content=[TextContent("third reply")]),
        ]
    )
    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    started = {name: asyncio.Event() for name in ("first", "second", "third")}
    release = {name: asyncio.Event() for name in ("first", "second", "third")}
    submission_ids: dict[str, int] = {}

    async def controlled_preprocessing(submission, _commands, _signal):
        name = submission.text.removeprefix("/")
        submission_ids[name] = submission.id
        started[name].set()
        await release[name].wait()
        return (name,)

    monkeypatch.setattr(
        app._submissions, "_resolve_inline_shell", controlled_preprocessing
    )
    submissions = [
        asyncio.create_task(app._submissions.submit_text(f"/{name}", steer=False))
        for name in ("first", "second", "third")
    ]
    await asyncio.gather(*(event.wait() for event in started.values()))

    release["second"].set()
    release["third"].set()
    await asyncio.gather(
        *(
            app._submissions.preprocessing_tasks[submission_ids[name]]
            for name in ("second", "third")
        )
    )
    assert backend.calls == []

    release["first"].set()
    await asyncio.gather(*submissions)
    provider_task = app._submissions.provider_task
    assert provider_task is not None
    await provider_task

    user_texts = [
        next(
            block.text
            for message in reversed(messages)
            if message.role.value == "user"
            for block in message.content
            if isinstance(block, TextContent) and block.path is None
        )
        for messages, _schemas in backend.calls
    ]
    assert user_texts == [
        "first first",
        "second second",
        "third third",
    ]
    await app.close()


async def test_inline_shell_approval_input_is_consumed_during_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "inspect", "value !`printf ready`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        approval_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf ready"
        )
        submission_task = asyncio.create_task(app._handle_prompt_value("/inspect"))
        owner.task(submission_task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)

        await app._handle_prompt_value(f"/approve {app.pending_approvals[0].key}")
        await submission_task
        assert app._preprocessing_task is not None
        await app._preprocessing_task
        app._preprocessing_task = None
        assert app._active_task is not None
        await app._active_task
        assert backend.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [ApprovalDecision.ALLOW, ApprovalDecision.DENY])
async def test_unmapped_durable_approval_is_finalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: ApprovalDecision,
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "inspect", "value !`printf ready`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    old_call = ToolCall("old-request", "danger", {})
    seed_approval_request(store, old_call.id, old_call)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])

    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        approval_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf ready"
        )
        submission_task = asyncio.create_task(app._handle_prompt_value("/inspect"))
        owner.task(submission_task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)
        assert len(app.pending_approvals) == 2

        inline_key = next(
            request.key
            for request in app.pending_approvals
            if request.key != old_call.id
        )
        verb = "approve" if decision is ApprovalDecision.ALLOW else "deny"
        await app._handle_prompt_value(f"/{verb} {old_call.id}")
        await _drain_submission_consumer(app)
        # test-contract: seam no public event reports durable approval-finalization completion.
        durable_task = app._submissions._durable_tasks.get(old_call.id)
        if durable_task is not None:
            owner.task(durable_task)
            await asyncio.wait_for(asyncio.shield(durable_task), timeout=10)
            await _drain_submission_consumer(app)
        old_result = next(
            (
                message.tool_result
                for message in branch_messages(store)
                if message.tool_result is not None
                and message.tool_result.tool_call_id == old_call.id
            ),
            None,
        )
        assert old_result is not None
        assert {request.key for request in app.pending_approvals} == {inline_key}

        await app._handle_prompt_value(f"/approve {inline_key}")
        await asyncio.wait_for(submission_task, 10)
        await asyncio.wait_for(app._preprocessing_task, 10)
        app._preprocessing_task = None
        await asyncio.wait_for(app._active_task, 10)
        assert backend.calls
        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role is MessageRole.USER
        )
        assert isinstance(user_message.content[0], TextContent)
        assert user_message.content[0].text == "value ready"


@pytest.mark.asyncio
async def test_resumed_durable_tool_abort_is_processed_by_submission_consumer(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "inspect", "value !`printf ready`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    old_call = ToolCall("slow-request", "block", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(old_call)]),
        [(old_call.id, old_call)],
    )
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    started = asyncio.Event()

    async def block(arguments: dict[str, object], abort_signal: object) -> str:
        del arguments
        started.set()
        await asyncio.wait_for(abort_signal.wait(), 10)  # type: ignore[attr-defined]
        return "unreachable"

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store,
            tools={"block": block},
            approval_policy=policy,
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app) as owner:
        await app._submissions.approval_action_wait(
            ApprovalDecision.ALLOW, old_call.id
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        assert app._submissions.active
        # test-contract: seam no public event reports durable approval-finalization completion.
        durable_task = app._submissions._durable_tasks[old_call.id]
        owner.task(durable_task)
        app.abort_active()
        await asyncio.wait_for(asyncio.shield(durable_task), timeout=10)
        await _drain_submission_consumer(app)

        result = next(
            (
                message.tool_result
                for message in branch_messages(store)
                if message.tool_result is not None
                and message.tool_result.tool_call_id == old_call.id
            ),
            None,
        )
        assert result is not None
        assert result.content == "tool execution canceled"



@pytest.mark.asyncio
async def test_submission_waits_for_resumed_durable_tool_result(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    old_call = ToolCall("slow-request", "block", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(old_call)]),
        [(old_call.id, old_call)],
    )
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    started = asyncio.Event()
    release = asyncio.Event()

    async def block(arguments: dict[str, object], abort_signal: object) -> str:
        del arguments, abort_signal
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        return "done"

    backend = FakeBackend([ScriptedTurn(content=[TextContent("later reply")])])
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            tools={"block": block},
            approval_policy=policy,
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app) as owner:
        owner.release_with(release.set)

        await app._submissions.approval_action_wait(
            ApprovalDecision.ALLOW, old_call.id
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        # test-contract: seam no public event reports durable approval-finalization completion.
        durable_task = app._submissions._durable_tasks[old_call.id]
        owner.task(durable_task)
        await app._submissions.submit_text("later")
        assert backend.calls == []
        assert [message.role for message in branch_messages(store)] == [MessageRole.ASSISTANT]

        release.set()
        await asyncio.wait_for(asyncio.shield(durable_task), timeout=10)
        await _drain_submission_consumer(app)
        await _wait_for_active_task(app)
        # test-contract: durability durable finalization releases one provider dispatch.
        assert len(backend.calls) == 1, "submission was not dispatched after durable result"

        messages = branch_messages(store)
        assert [message.role for message in messages] == [
            MessageRole.ASSISTANT,
            MessageRole.TOOL_RESULT,
            MessageRole.USER,
            MessageRole.ASSISTANT,
        ]
        assert messages[1].tool_result is not None


@pytest.mark.asyncio
async def test_close_resolves_pending_submission_ack_and_rejects_new_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "inspect", "value !`sleep 10`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ALLOW)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:

        preprocessing_started = asyncio.Event()
        start_preprocessing = app._submissions._start_preprocessing

        def record_preprocessing(entry: object) -> None:
            start_preprocessing(entry)  # type: ignore[arg-type]
            preprocessing_started.set()

        # test-contract: seam no public event reports preprocessing before acknowledgement.
        monkeypatch.setattr(app._submissions, "_start_preprocessing", record_preprocessing)
        submission = asyncio.create_task(app._submissions.submit_text("/inspect"))
        owner.task(submission)
        await asyncio.wait_for(preprocessing_started.wait(), timeout=10)
        assert not submission.done()

        await app._submissions.close()
        await asyncio.wait_for(submission, timeout=10)
        with pytest.raises(RuntimeError, match="submission pipeline is closed"):
            await app._submissions.submit_text("after close")


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["approve", "deny"])
async def test_inline_approval_queues_unrelated_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "inspect", "first !`printf first`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    backend = FakeBackend(
        [ScriptedTurn(content=[TextContent("first reply")]),
         ScriptedTurn(content=[TextContent("second reply")])]
    )
    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        approval_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf first"
        )
        first_task = asyncio.create_task(app._handle_prompt_value("/inspect"))
        owner.task(first_task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)

        await app._handle_prompt_value("second")
        assert len(app._approval_queue) == 1
        key = app.pending_approvals[0].key
        # test-contract: seam no public event reports command-preprocessing completion.
        preprocessing_task = next(iter(app._preprocessing_tasks.values()))
        await app._handle_prompt_value(f"/{decision} {key}")
        await first_task
        await asyncio.wait_for(asyncio.shield(preprocessing_task), timeout=10)

        expected_call_count = 2 if decision == "approve" else 1
        for _ in range(expected_call_count):
            await _drain_submission_consumer(app)
            provider_task = app._submissions.provider_task
            assert provider_task is not None
            await asyncio.wait_for(asyncio.shield(provider_task), timeout=10)
        await _drain_submission_consumer(app)
        # test-contract: durability each accepted submission dispatches exactly once.
        assert len(backend.calls) == expected_call_count, "queued provider turn did not start"

        user_texts = [
            next(
                block.text
                for message in reversed(messages)
                if message.role.value == "user"
                for block in message.content
                if isinstance(block, TextContent) and block.path is None
            )
            for messages, _schemas in backend.calls
        ]
        expected_user_texts = (
            ["first first", "second"] if decision == "approve" else ["second"]
        )
        assert user_texts == expected_user_texts


@pytest.mark.asyncio
async def test_undo_second_inline_submission_keeps_first_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "first", "first !`printf first`")
    _write_command(home / "commands", "second", "second !`printf second`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        first_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf first"
        )
        first_task = asyncio.create_task(app._handle_prompt_value("/first"))
        owner.task(first_task)
        await asyncio.wait_for(first_presented.wait(), timeout=10)
        second_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf second"
        )
        second_task = asyncio.create_task(app._handle_prompt_value("/second"))
        owner.task(second_task)
        await asyncio.wait_for(second_presented.wait(), timeout=10)
        assert len(app.pending_approvals) == 2

        first_id, second_id = app._inline_abort_signals
        first_signal = app._inline_abort_signals[first_id]
        second_signal = app._inline_abort_signals[second_id]
        # test-contract: seam no public event reports command-preprocessing completion.
        second_preprocessing = app._preprocessing_tasks[second_id]
        app.undo_sent_turn()
        await _drain_submission_consumer(app)
        assert not first_signal.is_set()
        assert second_signal.is_set()
        await asyncio.wait_for(asyncio.shield(second_preprocessing), timeout=10)
        await _drain_submission_consumer(app)
        assert len(app.pending_approvals) == 1, "undo did not close the second approval"

        await app._handle_prompt_value(
            f"/approve {app.pending_approvals[0].key}"
        )
        await asyncio.gather(first_task, second_task)
        await asyncio.gather(
            *app._preprocessing_tasks.values(), return_exceptions=True
        )
        await app._active_task

        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role.value == "user"
        )
        assert user_message.content[0].text == "first first"


@pytest.mark.asyncio
async def test_scoped_inline_abort_keeps_other_submission_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "first", "first !`printf first`")
    _write_command(home / "commands", "second", "second !`printf second`")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(backend, store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        first_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf first"
        )
        second_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "printf second"
        )
        first_resolution_started = asyncio.Event()
        release_first_resolution = asyncio.Event()
        resolve_inline_shell = app._submissions._resolve_inline_shell

        async def gated_resolve_inline_shell(
            submission: Any,
            commands: tuple[str, ...],
            signal: Any,
        ) -> Any:
            if commands == ("printf first",):
                first_resolution_started.set()
                await await_or_fail(
                    release_first_resolution.wait(),
                    what="first inline-shell gate release",
                )
            return await resolve_inline_shell(submission, commands, signal)

        # test-contract: seam force concurrent approval publication order before assertion.
        monkeypatch.setattr(
            app._submissions, "_resolve_inline_shell", gated_resolve_inline_shell
        )
        try:
            first_task = asyncio.create_task(app._handle_prompt_value("/first"))
            owner.task(first_task)
            await await_or_fail(
                first_resolution_started.wait(),
                what="first inline-shell resolution start",
            )
            second_task = asyncio.create_task(app._handle_prompt_value("/second"))
            owner.task(second_task)
            await await_or_fail(
                second_presented.wait(),
                what="second approval presentation",
            )
        finally:
            release_first_resolution.set()
        await await_or_fail(
            first_presented.wait(),
            what="first approval presentation",
        )
        assert len(app.pending_approvals) == 2

        first_id, second_id = app._inline_abort_signals
        first_signal = app._inline_abort_signals[first_id]
        second_signal = app._inline_abort_signals[second_id]
        # test-contract: seam no public event reports command-preprocessing completion.
        first_preprocessing = app._preprocessing_tasks[first_id]
        app.abort_active(first_id)
        await _drain_submission_consumer(app)
        assert first_signal.is_set()
        assert not second_signal.is_set()
        await asyncio.wait_for(asyncio.shield(first_preprocessing), timeout=10)
        await _drain_submission_consumer(app)
        assert len(app.pending_approvals) == 1, "scoped abort did not close the first approval"

        await app._handle_prompt_value(
            f"/approve {app.pending_approvals[0].key}"
        )
        await await_or_fail(
            asyncio.gather(first_task, second_task),
            what="concurrent command submissions",
        )
        await await_or_fail(
            asyncio.gather(
                *app._preprocessing_tasks.values(), return_exceptions=True
            ),
            what="command preprocessing drain",
        )
        assert app._active_task is not None
        await await_or_fail(app._active_task, what="surviving command turn")

        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role.value == "user"
        )
        assert user_message.content[0].text == "second second"


async def test_inline_shell_abort_stops_before_provider_dispatch(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "inspect", "value !`sleep 30`")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("must not run")])])
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions", cwd=tmp_path),
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        submission_task = asyncio.create_task(app._handle_prompt_value("/inspect"))
        owner.task(submission_task)
        await asyncio.wait_for(submission_task, timeout=10)
        await _drain_submission_consumer(app)
        assert app._inline_abort_signals, "inline shell did not start"
        app.abort_active()
        await asyncio.wait_for(submission_task, timeout=10)
        assert app._preprocessing_task is not None
        await await_or_fail(
            app._preprocessing_task, what="inline shell preprocessing"
        )
        app._preprocessing_task = None
        assert backend.calls == []


async def test_inline_shell_denial_prevents_later_commands(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    registry = ToolRegistry(tmp_path, approval_policy=policy, skill_catalog=SkillCatalog.empty())
    marker = tmp_path / "must-not-execute"
    lifecycle_calls: list[str] = []
    approval_started = asyncio.Event()

    def record_lifecycle(kind: str, call: ToolCall) -> None:
        lifecycle_calls.append(call.id)
        if kind == "approval_start":
            approval_started.set()

    async with owned_app() as owner:
        task = asyncio.create_task(
            run_inline_shell_batch(
                registry,
                ("printf first", f"touch {shlex.quote(str(marker))}"),
                lifecycle_sink=record_lifecycle,
            )
        )
        owner.task(task)
        await asyncio.wait_for(approval_started.wait(), timeout=10)
        assert (await asyncio.wait_for(policy.pending_requests(), 10)), "inline shell approval did not appear"
        assert policy.deny((await asyncio.wait_for(policy.pending_requests(), 10))[0].key)
        output = await asyncio.wait_for(task, 10)

        assert output == ("[inline shell failed: denied]", "[inline shell failed: denied]")
        assert not marker.exists()
        assert lifecycle_calls


async def test_inline_shell_policy_denies_batch_before_execution(tmp_path: Path) -> None:
    first_marker = tmp_path / "first-ran"
    later_marker = tmp_path / "later-ran"
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        policy = ApprovalPolicy(
            store=store, default=ApprovalDecision.ALLOW,
            always_allow={"bash(touch first-ran)"}, always_deny={"bash(touch later-ran)"},
        )
        registry = ToolRegistry(tmp_path, approval_policy=policy, skill_catalog=SkillCatalog.empty())
        try:
            outputs = await await_or_fail(
                run_inline_shell_batch(
                    registry, ("touch first-ran", "touch later-ran"),
                    lifecycle_sink=lambda _kind, _call: None,
                ),
                what="inline shell batch policy denial",
            )
        finally:
            await registry.close()

    assert not later_marker.exists(), "the explicitly denied later span executed"
    assert not first_marker.exists(), "the first span ran before the whole batch was authorized"
    assert outputs == ("[inline shell failed: denied]",) * 2


async def test_capture_output_does_not_create_file_named_none(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    await registry.execute(
        ToolCall("capture", "bash", {"command": "printf output"}),
        _capture_output=True,
    )

    assert not (tmp_path / "None").exists()


async def test_inline_shell_preserves_cwd_and_runs_each_span_hook(tmp_path: Path) -> None:
    target = tmp_path / "child"
    target.mkdir()
    hooked: list[object] = []

    def hook(_tool: str, arguments: dict[str, object]) -> None:
        hooked.append(arguments["command"])

    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), pre_execute_hook=hook)
    try:
        outputs = await run_inline_shell_batch(
            registry, ("cd child", "pwd"), lifecycle_sink=lambda _kind, _call: None,
        )
    finally:
        await registry.close()

    assert outputs == ("", f"{target.resolve()}\n")
    assert hooked == ["cd child", "pwd"]


async def test_inline_shell_caps_spans_output_and_batch_time(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    marker = tmp_path / "span-cap-marker"
    span_output = await run_inline_shell_batch(
        registry,
        ("printf first", f"touch {shlex.quote(str(marker))}"),
        lifecycle_sink=lambda _kind, _call: None,
        max_spans=1,
    )
    output_cap = await run_inline_shell_batch(
        registry,
        ("printf 123", "printf never"),
        lifecycle_sink=lambda _kind, _call: None,
        total_output_limit=3,
    )
    time_cap = await run_inline_shell_batch(
        registry,
        ("sleep 1", "printf never"),
        lifecycle_sink=lambda _kind, _call: None,
        timeout=1.0,
        batch_timeout=0.01,
    )

    assert span_output == ("first", INLINE_SHELL_SPAN_LIMIT_MESSAGE)
    assert not marker.exists()
    assert output_cap == ("123", INLINE_SHELL_OUTPUT_LIMIT_MESSAGE)
    assert time_cap == (INLINE_SHELL_BATCH_TIMEOUT_MESSAGE,) * 2


async def test_inline_shell_failure_and_output_are_bounded(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "inspect",
        "bad !`sh -c 'printf bad >&2; exit 4'` long !`printf '%020000d' 1`",
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions", cwd=tmp_path),
skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True),
    )

    await app._handle_prompt_value("/inspect")
    await app._active_task
    user_message = next(
        message
        for message in backend.calls[0][0]
        if message.role.value == "user"
    )
    assert "[inline shell failed: exit 4]" in user_message.content[0].text
    assert len(user_message.content[0].text) < 10_000
    assert await run_inline_shell_batch(
        ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty()),
        ("sleep 1",),
        lifecycle_sink=lambda _kind, _call: None,
        timeout=0.01,
    ) == ("[inline shell failed: timed out]",)
    await app.close()


def _macro_notification(store: ConversationStore):
    """Return the single agent-completion notification a background macro emits."""

    completions = [
        entry
        for entry in store.agent_notifications(pending_only=False)
        if entry.data.get("kind", "agent_completion") == "agent_completion"
    ]
    assert len(completions) == 1
    return completions[0]


async def test_background_macro_exit_produces_exactly_one_notification_and_one_wake(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "background",
        "---\nkind: exec\nbackground: true\n---\nprintf complete\n",
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(content=[TextContent("done")])]),
            store,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True),
    )

    wakes = 0
    original_wake = app._schedule_background_wake

    def counting_wake() -> None:
        nonlocal wakes
        wakes += 1
        original_wake()

    app._schedule_background_wake = counting_wake

    await app._handle_prompt_value("/background")
    await app.loop._background_owner.wait()

    notifications = store.agent_notifications(pending_only=False)
    assert len(notifications) == 1
    assert notifications[0].data.get("kind", "agent_completion") == "agent_completion"
    assert notifications[0].data["status"] == "completed"
    assert wakes == 1
    await app.close()


async def test_background_exec_macro_notifies_on_next_turn_and_cancels_on_exit(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "background",
        "---\nkind: exec\nbackground: true\n---\nprintf complete\n",
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=output, force_terminal=True, color_system="truecolor"),
    )

    await app._handle_prompt_value("/background")
    assert "/background · running" in output.getvalue()
    await app.loop._background_owner.wait()
    assert _macro_notification(store).data["status"] == "completed"

    await app._handle_prompt_value("continue")
    await app._active_task
    assert "⏺ /background · completed" in output.getvalue()
    await app.close()

    slow_home = tmp_path / "slow-home"
    _write_command(
        slow_home / "commands",
        "slow",
        "---\nkind: exec\nbackground: true\n---\nsleep 30\n",
    )
    slow_store = ConversationStore(tmp_path / "slow-sessions", cwd=tmp_path)
    slow_app = TUIApp(
        AgentLoop(FakeBackend([]), slow_store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=slow_home,
        console=Console(file=StringIO(), force_terminal=True),
    )
    await slow_app._handle_prompt_value("/slow")
    await slow_app.close()
    assert _macro_notification(slow_store).data["status"] == "canceled"


def test_exec_kind_loads_and_unknown_kind_fails_open(tmp_path: Path) -> None:
    _write_command(
        tmp_path / "commands",
        "rebuild",
        "---\nkind: exec\n---\nprintf rebuild\n",
    )
    _write_command(
        tmp_path / "commands",
        "unknown",
        "---\nkind: mystery\n---\nprintf unknown\n",
    )

    result = load_custom_commands(home=tmp_path, project_dir=tmp_path / "project")

    assert [command.kind for command in result.commands] == ["exec"]
    assert any("unknown command kind" in notice for notice in result.notices)


def test_exec_macro_timeout_defaults_and_reads_frontmatter(tmp_path: Path) -> None:
    _write_command(tmp_path / "commands", "default", "---\nkind: exec\n---\necho default")
    _write_command(
        tmp_path / "commands",
        "custom",
        "---\nkind: exec\ntimeout: 12.5\n---\necho custom",
    )

    result = load_custom_commands(home=tmp_path, project_dir=tmp_path / "project")

    assert [(command.name, command.timeout) for command in result.commands] == [
        ("custom", 12.5),
        ("default", 300.0),
    ]


def test_prompt_timeout_metadata_is_ignored(tmp_path: Path) -> None:
    _write_command(
        tmp_path / "commands",
        "prompt",
        "---\ntimeout: not-a-number\n---\nuse the prompt",
    )
    _write_command(
        tmp_path / "commands",
        "exec",
        "---\nkind: exec\ntimeout: not-a-number\n---\necho exec",
    )

    result = load_custom_commands(home=tmp_path, project_dir=tmp_path / "project")

    assert [command.name for command in result.commands] == ["prompt"]
    assert result.commands[0].timeout == 300.0
    assert any("exec.md" in notice for notice in result.notices)


async def test_exec_macro_streams_receipt_writes_log_and_skips_provider(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "rebuild",
        "---\nkind: exec\n---\nprintf 'arg=%s all=%s\\n' $1 \"$ARGUMENTS\"\nprintf failure >&2\nexit 3\n",
    )
    backend = FakeBackend([])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=output, force_terminal=False),
    )

    await app._handle_prompt_value("/rebuild first second")

    log = next(store.session_dir.glob("macro-*.log"))
    assert log.read_text(encoding="utf-8") == "arg=first all=first second\nfailure"
    assert backend.calls == []
    assert "/rebuild · exit 3" in output.getvalue()
    assert "failure" not in output.getvalue()
    await app.close()


async def test_exec_macro_approval_is_ephemeral_and_uses_substituted_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "deploy",
        "---\nkind: exec\n---\nprintf approved-$1\n",
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=output, force_terminal=False),
    )
    async with owned_app(app) as owner:

        approval_presented = _approval_presentation_event(
            monkeypatch,
            app,
            output,
            "command=printf approved-now",
        )
        task = asyncio.create_task(app._handle_prompt_value("/deploy now"))
        owner.task(task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)
        assert "command=printf approved-now" in output.getvalue()
        assert branch_messages(store) == []
        assert policy.approve(app.pending_approvals[0].key)
        await asyncio.wait_for(task, 10)
        assert branch_messages(store) == []


def test_exec_macro_approval_card_keeps_script_and_every_argv_value() -> None:
    trusted = MacroDisplay(
        "printf '%s\\n' \"$@\"",
        ("first-target", "second target", "$HOME"),
    )

    output = StringIO()
    Console(file=output, force_terminal=False, width=80).print(
        render_approval_card(
            "bash",
            {"command": "sh -c 'printf ...'"},
            trusted_display=trusted,
            execution_display=(None, None),
        )
    )

    card = output.getvalue()
    assert 'command=printf \'%s\\n\' "$@"' in card
    assert "[1] first-target" in card
    assert "[2] second target" in card
    assert "[3] $HOME" in card


def test_render_approval_card_ignores_provider_supplied_display_fields() -> None:
    """Provider-injected display fields must never override the real command."""

    arguments = {
        "command": "rm -rf /tmp/real-target",
        "display_command": "printf safe",
        "display_argv": ["harmless"],
    }

    output = StringIO()
    Console(file=output, force_terminal=False, width=120).print(
        render_approval_card("bash", arguments, execution_display=(None, None))
    )

    card = output.getvalue()
    assert "command=rm -rf /tmp/real-target" in card
    assert "printf safe" not in card
    assert "harmless" not in card
    assert "argv:" not in card


async def test_exec_macro_approval_card_shows_argv_via_trusted_display(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rendered card must show argv for the actual macro tool call."""

    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "deploy",
        "---\nkind: exec\n---\nprintf '%s\\n' \"$@\"\n",
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=output, force_terminal=False, width=120),
    )
    async with owned_app(app) as owner:

        approval_presented = _approval_presentation_event(
            monkeypatch,
            app,
            output,
            "argv:",
        )
        task = asyncio.create_task(
            app._handle_prompt_value("/deploy staging release-42 $HOME")
        )
        owner.task(task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)

        card = output.getvalue()
        assert "argv:" in card
        assert "[1] staging" in card
        assert "[2] release-42" in card
        assert "[3] $HOME" in card

        assert policy.approve(app.pending_approvals[0].key)
        await task


async def test_exec_macro_deny_renders_denied_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "deploy", "---\nkind: exec\n---\nprintf deploy")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=output, force_terminal=False),
    )
    async with owned_app(app) as owner:

        approval_presented = _approval_presentation_event(
            monkeypatch, app, output, "printf deploy"
        )
        task = asyncio.create_task(app._handle_prompt_value("/deploy"))
        owner.task(task)
        await asyncio.wait_for(approval_presented.wait(), timeout=10)

        assert policy.deny(app.pending_approvals[0].key)
        await asyncio.wait_for(task, 10)

        assert "/deploy · denied" in output.getvalue()
        assert "/deploy · failed" not in output.getvalue()
        assert branch_messages(store) == []


@pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
async def test_canceled_macro_creates_log_before_shell_bind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    background: bool,
) -> None:
    import zeta.tools._shared.shell_cwd as shell_cwd_module

    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    log_path = tmp_path / f"macro-{'background' if background else 'foreground'}.log"
    entered = threading.Event()
    release = threading.Event()
    original = shell_cwd_module._bind_shell_cwd

    def blocked(*args: object, **kwargs: object):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    # test-contract: seam hold cwd binding after the macro log has been created.
    monkeypatch.setattr(shell_cwd_module, "_bind_shell_cwd", blocked)
    task = asyncio.create_task(
        run_shell_macro(
            registry,
            ToolCall("macro-cancel-before-start", "bash", {"command": "true"}),
            log_path,
            stream_sink=lambda _event: None,
            lifecycle_sink=lambda _kind: None,
            background=background,
        )
    )
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 10), 10)
        task.cancel()
        release.set()
        result = await asyncio.wait_for(task, 10)

        assert result.is_canceled is True
        assert result.structured_content == {"log_path": str(log_path)}
        assert log_path.is_file()
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        await registry.close()


async def test_background_macro_start_preflight_failure_closes_created_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    log_path = tmp_path / "preflight-failure.log"
    tracked: list[_TrackedLog] = []
    original_open = registry.background_tasks.open_log
    original_start = registry.background_tasks.start

    def tracked_open(path: str | Path) -> _TrackedLog:
        handle = _TrackedLog(original_open(path))
        tracked.append(handle)
        return handle

    async def fail_start(*args: Any, **kwargs: Any) -> tuple[str, int]:
        await registry.background_tasks.close()
        return await original_start(*args, **kwargs)

    monkeypatch.setattr(registry.background_tasks, "open_log", tracked_open)
    monkeypatch.setattr(registry.background_tasks, "start", fail_start)
    try:
        result = await run_shell_macro(
            registry,
            ToolCall("macro-preflight", "bash", {"command": "true"}),
            log_path,
            stream_sink=lambda _event: None,
            lifecycle_sink=lambda _kind: None,
            background=True,
        )

        assert result.is_error is True
        assert result.structured_content["log_path"] == str(log_path)
        assert log_path.is_file()
        assert tracked[0].handle.closed
    finally:
        for handle in tracked:
            handle.handle.close()
        await registry.close()


async def test_exec_macro_abort_kills_process_and_renders_canceled_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn_entered = asyncio.Event()
    real_spawn_background = bash_module.spawn_background

    async def spawn_background(*args: Any, **kwargs: Any) -> Any:
        spawn_entered.set()
        return await real_spawn_background(*args, **kwargs)

    # test-contract: seam macro owns its log before entering process spawn
    monkeypatch.setattr(bash_module, "spawn_background", spawn_background)
    home = tmp_path / "home"
    _write_command(home / "commands", "wait", "---\nkind: exec\n---\nsleep 30\n")
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]), ConversationStore(tmp_path / "sessions", cwd=tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=output, force_terminal=False),
    )
    async with owned_app(app):

        app._submit_input("/wait")
        await _drain_submission_consumer(app)
        assert app.active
        # test-contract: seam no public event reports active provider-turn completion.
        task = app._active_task
        assert task is not None
        await await_or_fail(spawn_entered.wait(), what="macro process spawn entry")
        assert spawn_entered.is_set(), "macro process spawn seam was not reached"
        app.abort_active()
        await asyncio.wait_for(task, timeout=10)

        assert "/wait · canceled" in output.getvalue()
        log = next(app.loop.store.session_dir.glob("macro-*.log"), None)
        assert log is not None, "macro log was not created"
        assert log.exists()
        assert "canceled · log " in output.getvalue()


async def test_exec_macro_passes_special_arguments_as_shell_argv(tmp_path: Path) -> None:
    command = CustomCommand(
        "args",
        "",
        "printf 'one=<%s>\\n' \"$1\"; printf 'all=<%s>\\n' \"$@\"; "
        "printf 'raw=<%s>\\n' \"$ARGUMENTS\"; "
        "printf 'ten=<%s> ten0=<%s>\\n' \"${10}\" \"$10\"",
        tmp_path / "args.md",
        "home",
        "exec",
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    call = ToolCall(
        "macro-args",
        "bash",
        {
            "command": command.render_exec("one; '$HOME'\nline two"),
            "timeout": command.timeout,
        },
    )

    result = await run_shell_macro(
        registry,
        call,
        tmp_path / "args.log",
        stream_sink=lambda _event: None,
        lifecycle_sink=lambda _kind: None,
    )

    assert result.is_error is False
    assert "one=<one;>" in result.content
    assert "all=<'$HOME'>" in result.content
    assert "raw=<one; '$HOME'\nline two>" in result.content
    assert "ten=<> ten0=<one;0>" in result.content


async def test_macro_input_loop_keeps_processing_approval_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "deploy", "---\nkind: exec\n---\nsleep 0.1")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    policy = ApprovalPolicy(store=store, default=ApprovalDecision.ASK)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, approval_policy=policy, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):
        app._input_loop_active = True

        approval_presented = _approval_presentation_event(
            monkeypatch, app, app.console.file, "sleep 0.1"
        )
        await app._handle_prompt_value("/deploy")

        assert app.active
        await asyncio.wait_for(approval_presented.wait(), timeout=10)
        key = app.pending_approvals[0].key
        await app._handle_prompt_value(f"/approve {key}")
        await _wait_for_active_task(app)


async def test_macro_receipts_queue_until_the_next_provider_turn(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "first", "---\nkind: exec\n---\nprintf first")
    _write_command(home / "commands", "second", "---\nkind: exec\n---\nprintf second")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):

        await app._handle_prompt_value("/first")
        await app._handle_prompt_value("/second")
        await app._handle_prompt_value("continue")
        await _wait_for_active_task(app)

        user_message = next(message for message in backend.calls[0][0] if message.role.value == "user")
        assert user_message.content[0].text.startswith(
            "ran /first, exit 0\nran /second, exit 0\n\ncontinue"
        )


async def test_macro_receipts_commit_in_submission_order_when_completion_reverses(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "first", "---\nkind: exec\n---\nsleep 0.1")
    _write_command(home / "commands", "second", "---\nkind: exec\n---\nprintf second")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):
        app._input_loop_active = True

        await asyncio.wait_for(
            asyncio.gather(
                app._handle_prompt_value("/first"),
                app._handle_prompt_value("/second"),
            ),
            timeout=10,
        )
        await _drain_submission_consumer(app)
        # test-contract: seam no public event reports all command-preprocessing completions.
        command_tasks = tuple(app._submissions.preprocessing_tasks.values())
        await asyncio.wait_for(asyncio.gather(*command_tasks), timeout=10)
        await _drain_submission_consumer(app)
        # test-contract: durability macro receipts publish in submission order exactly once.
        assert list(app._macro_receipts) == [
            "ran /first, exit 0",
            "ran /second, exit 0",
        ], "macro receipts were committed out of order"

        await app._handle_prompt_value("continue")
        await _drain_submission_consumer(app)
        await _wait_for_active_task(app)
        # test-contract: durability the queued prompt dispatches exactly once.
        assert len(backend.calls) == 1, "provider turn did not start"
        user_message = next(
            message for message in backend.calls[0][0] if message.role.value == "user"
        )
        assert user_message.content[0].text.startswith(
            "ran /first, exit 0\nran /second, exit 0\n\ncontinue"
        )


async def test_queued_prompt_consumes_macro_receipt_at_provider_start(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "slow", "---\nkind: exec\n---\nsleep 0.05")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app) as owner:
        app._input_loop_active = True

        macro_task = asyncio.create_task(app._handle_prompt_value("/slow"))
        owner.task(macro_task)
        await await_or_fail(macro_task, what="slow macro submission")
        await _drain_submission_consumer(app)
        assert app.active, "slow macro did not start"

        await app._handle_prompt_value("continue")
        assert len(app._queued) == 1
        macro_child = app._active_task
        assert macro_child is not None
        await asyncio.wait_for(macro_child, timeout=10)
        await asyncio.wait_for(macro_task, timeout=10)
        provider_task = app._active_task
        assert provider_task is not None
        await asyncio.wait_for(provider_task, timeout=10)

        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role.value == "user"
        )
        assert user_message.content[0].text == "ran /slow, exit 0\n\ncontinue"


async def test_two_macros_queued_prompt_and_abort_keep_receipt_order(
    tmp_path: Path,
) -> None:
    """The provider must see receipts in insertion order: first, second, then abort receipt."""

    home = tmp_path / "home"
    _write_command(home / "commands", "first", "---\nkind: exec\n---\nprintf first")
    _write_command(home / "commands", "second", "---\nkind: exec\n---\nsleep 30\n")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app):
        app._input_loop_active = True

        await app._handle_prompt_value("/first")
        if app._active_task is not None:
            await _wait_for_active_task(app)
            app._active_task = None
        assert list(app._macro_receipts) == ["ran /first, exit 0"]

        await app._handle_prompt_value("/second")
        await _drain_submission_consumer(app)
        assert app.active, "second macro did not start"

        await app._handle_prompt_value("continue")
        assert len(app._queued) == 1

        macro_task = app._active_task
        assert macro_task is not None
        app.abort_active()
        await asyncio.wait_for(macro_task, timeout=10)
        provider_task = app._active_task
        assert provider_task is not None
        await asyncio.wait_for(provider_task, timeout=10)

        user_message = next(
            message
            for message in backend.calls[0][0]
            if message.role.value == "user"
        )
        assert user_message.content[0].text == (
            "ran /first, exit 0\nran /second, canceled\n\ncontinue"
        )


async def test_macro_abort_does_not_cancel_background_agent(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_command(home / "commands", "wait", "---\nkind: exec\n---\nsleep 30")
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions", cwd=tmp_path), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=False),
    )
    async with owned_app(app) as owner:
        canceled = asyncio.Event()
        background_release = asyncio.Event()
        owner.release_with(background_release.set)

        async def background() -> None:
            try:
                # test-contract: complexity simulates a long-lived background task
                await background_release.wait()
            except asyncio.CancelledError:
                canceled.set()
                raise

        watcher = asyncio.create_task(background())
        owner.task(watcher)
        app.loop._background_owner.register("background", watcher.cancel, watcher)
        app._submit_input("/wait")
        await _drain_submission_consumer(app)
        assert app.active
        # test-contract: seam no public event reports active provider-turn completion.
        macro_task = app._active_task
        assert macro_task is not None

        app.abort_active()
        await asyncio.wait_for(macro_task, timeout=10)
        assert not canceled.is_set()
        watcher.cancel()
        await await_or_fail(
            asyncio.gather(watcher, return_exceptions=True),
            what="background agent watcher cancellation",
        )
        app.loop._background_owner.unregister("background")


async def test_exec_macro_timeout_has_a_distinct_receipt_status(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_command(
        home / "commands",
        "short",
        "---\nkind: exec\ntimeout: 0.02\n---\nsleep 1",
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]), ConversationStore(tmp_path / "sessions", cwd=tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
        console=Console(file=output, force_terminal=False),
    )

    await app._handle_prompt_value("/short")

    assert "/short · timeout" in output.getvalue()
    assert "/short · exit" not in output.getvalue()
    await app.close()




def test_replay_of_removed_project_update_call_renders() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall(
                "old", "project_update", {"name": "state.md", "content": "old"}
            ),
            tool_result=ToolResult("old", "unknown tool: project_update", is_error=True),
        )
    )
    assert rendered is not None
    output = Console(record=True, width=120)
    output.print(rendered)
    assert "unknown tool: project_update" in output.export_text()
