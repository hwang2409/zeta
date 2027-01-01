from __future__ import annotations

import ast
import asyncio
import base64
import errno
import fcntl
import gc
import io
import json
import multiprocessing
import os
import pty
import re
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import httpx
import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.application.current import create_app_session, set_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.input import PipeInput, create_pipe_input
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.key_binding.vi_state import InputMode
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import HSplit, Layout, VSplit
from prompt_toolkit.layout.controls import UIContent
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.patch_stdout import patch_stdout
from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

import zeta.accounts.session as account_session_module
import zeta.cli.main as cli_main_module
import zeta.providers.login as provider_login_module
import zeta.tui.app as tui_app_module
import zeta.tui.runtime.prompt as prompt_runtime_module
import zeta.tui.slash_handlers as slash_handlers_module
from tests.support.account_homes import build_account_home
from tests.support.account_processes import hold_provider_login_lock
from tests.support.branch_reads import (
    branch_entries,
    branch_messages,
    ends_between_turns,
    resident_entries,
)
from tests.support.completion import completion_control
from tests.support.credentials import (
    anthropic_credentials,
    codex_credentials,
    named_account_credentials,
)
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.login import reject_provider_token_exchange
from tests.support.notification_fixtures import (
    bind_notice_owner,
    notification_payloads,
    seed_completion,
    seed_completion_once,
)
from tests.support.owned import (
    await_or_fail,
    close_owned_app,
    hang_guard,
    navigate_to,
    owned_app,
)
from tests.support.processes import (
    SPAWN_DEADLINE_SECONDS,
    open_pty,
    read_pty_until,
    reap_process,
    wait_ready,
)
from tests.support.tui_render import render_full_screen as _render_full_screen
from tests.test_agent import CancelledBeforeAnswerBackend, _collect
from zeta.accounts import (
    AccountId,
    AccountStore,
    AccountUsage,
    SessionAccountContext,
)
from zeta.accounts.usage import UsageSnapshot, UsageState, UsageWindow
from zeta.agent.child_run_owner import ChildRunTransitionOwner
from zeta.attention_decisions import DecisionItem
from zeta.attention_records import AttentionRecord
from zeta.core.approval import ApprovalPolicy
from zeta.core.commands.custom_commands import CustomCommand
from zeta.core.context import ContextAssembler
from zeta.core.session import SessionManager, account_home
from zeta.core.slash import SlashStatus, budget_for_model
from zeta.core.slash import UsageSnapshot as SlashUsageSnapshot
from zeta.core.store import ConversationStore
from zeta.core.store._validation import NOTIFICATION_KINDS
from zeta.diagnostics import tui_stalls as tui_stalls_module
from zeta.mcp import MCPPrompt, MCPPromptArgument
from zeta.project_context.projection import ProjectContextHealth
from zeta.project_registry import ProjectRegistry
from zeta.providers.anthropic import (
    AnthropicBackend,
    AnthropicCredentialDriver,
    OAuthTokens,
)
from zeta.providers.codex import DEFAULT_CODEX_MODEL, CodexBackend
from zeta.providers.completion import MAX_PROVIDER_ATTEMPTS, owned_completion
from zeta.providers.ollama import OllamaBackend
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop import persistence as persistence_module
from zeta.runtime.loop.persistence import DraftPersistence
from zeta.skills import SkillCatalog
from zeta.storage_format import WriterLease, open_writer
from zeta.tools import ToolRegistry, ToolStreamPublisher
from zeta.tools._shared.process import BackgroundTaskInfo
from zeta.tui import loop_errors as loop_errors_module
from zeta.tui.agent_card import (
    MAX_CARD_COLUMNS,
    AgentCard,
    AgentNavigation,
    AgentTranscriptControl,
    read_agent_transcript,
)
from zeta.tui.app import FullScreenPromptSession, TUIApp, build_backend
from zeta.tui.bootstrap import background_notice
from zeta.tui.cards import agent_shutdown, agent_sync
from zeta.tui.cards.agent import _read_lifecycle
from zeta.tui.composer import (
    UndoCandidate,
    build_key_bindings,
    parse_input,
)
from zeta.tui.overlay_text_field import OverlayTextField
from zeta.tui.slash_handlers.accounts_picker import AccountsPicker


def render_full_screen(
    session: FullScreenPromptSession, width: int, height: int = 24
) -> Screen:
    session.app.output = SimpleNamespace(
        get_size=lambda: Size(rows=height, columns=width),
    )
    return _render_full_screen(session, width, height)


PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
)
from zeta.protocol import host_context
from zeta.protocol.types import (
    ASSISTANT_RESPONSE_ABORTED,
    ASSISTANT_RESPONSE_FAILED,
    ASSISTANT_RESPONSE_STATE,
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    CompletionBackend,
    ErrorInfo,
    ImageContent,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
    flatten_tool_content,
    harness_notice,
    with_message_origin,
)
from zeta.tui import theme
from zeta.tui.bootstrap import surface_shutdown_notifications
from zeta.tui.cards import markdown as markdown_module
from zeta.tui.cards.base import Fold, failure_status
from zeta.tui.cards.decisions import DecisionsPanel
from zeta.tui.cards.shared import MAX_CARD_LINES
from zeta.tui.cards.tasks_panel import BackgroundTasksPanel
from zeta.tui.cards.tool import TOOL_CARD_REGISTRY
from zeta.tui.checkpoints import render_replayed_message
from zeta.tui.layout import (
    QueuedPanel,
    composer_content_width,
    content_width,
    full_screen_content,
    queued_lines,
    queued_panel,
)
from zeta.tui.overlay import OverlayControl
from zeta.tui.render import (
    BACKGROUND_EVENTS_RENDERED_IMMEDIATELY,
    EVENT_ROWS,
    STREAM_EVENTS_HANDLED_ELSEWHERE,
    STREAM_EVENTS_HIDDEN,
    STREAM_EVENTS_RENDERED,
    EventRow,
    _render_tool_output,
    _scan_tool_output,
    display_state,
    event_row,
    format_status,
    format_thought,
    infer_language,
    is_retryable_error,
    render_agent_notification,
    render_agent_progress,
    render_agent_receipt,
    render_code,
    render_event,
    render_line,
    render_markdown,
    render_thought,
    render_thought_live,
    render_tool_progress,
)
from zeta.tui.theme import ACCENT, BODY, DIM, ERROR, RICH_THEME
from zeta.tui.todo import TodoWidget
from zeta.tui.transcript import TranscriptPresenter, TranscriptWidget


def _test_console(output: StringIO | None = None, *, width: int = 80) -> Console:
    return Console(
        file=output if output is not None else StringIO(),
        force_terminal=True,
        color_system="truecolor",
        no_color=False,
        width=width,
        theme=RICH_THEME,
    )


def _fixed_terminal_env(home: Path) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "COLORTERM",
        "CLICOLOR",
        "CLICOLOR_FORCE",
        "FORCE_COLOR",
        "NO_COLOR",
        "PY_COLORS",
        "TERM",
    ):
        env.pop(name, None)
    env.update(
        ZETA_HOME=str(home),
        TERM="xterm-256color",
        COLORTERM="truecolor",
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(Path(__file__).parents[1]), env.get("PYTHONPATH")))
        ),
    )
    return env


def _scripted_terminal_env(home: Path) -> dict[str, str]:
    account = (AccountId("codex", "default"),)
    build_account_home(home, account, available=account, defaults=account)
    return _fixed_terminal_env(home)


def _force_terminal_env(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    env = _fixed_terminal_env(home)
    for name in (
        "COLORTERM",
        "CLICOLOR",
        "CLICOLOR_FORCE",
        "FORCE_COLOR",
        "NO_COLOR",
        "PY_COLORS",
        "TERM",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("ZETA_HOME", "TERM", "COLORTERM"):
        monkeypatch.setenv(name, env[name])


def test_account_startup_warning_uses_warning_render_path(tmp_path: Path) -> None:
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
        startup_warnings=(
            "could not clean up account directory /secret; check its mode or ownership, then delete it or fix it",
        ),
    )

    app._present_startup_output()

    assert "/secret" in output.getvalue()
    assert "check its mode or ownership" in output.getvalue()


def _agent_list_session(
    tmp_path: Path,
    child_count: int,
    todo_items: list[dict[str, str]] | None = None,
) -> tuple[TUIApp, FullScreenPromptSession]:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, child_count + 1):
        child = ConversationStore(store.session_dir / "agents", session_id=str(number))
        child.agent_lifecycle_path.write_text(
            json.dumps({"description": f"Agent {number}", "state": "running"})
        )
    if todo_items is not None:
        store.set_todo_items(todo_items)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    return app, session


def _capture_pane(socket: Path, session: str) -> str:
    return subprocess.run(
        ["tmux", "-S", str(socket), "capture-pane", "-t", session, "-p"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _capture_until(
    socket: Path,
    session: str,
    marker: str,
    cleanup: Callable[[], None],
) -> str:
    deadline = time.monotonic() + SPAWN_DEADLINE_SECONDS
    while True:
        capture = _capture_pane(socket, session)
        if marker in capture:
            return capture
        if time.monotonic() >= deadline:
            cleanup()
            pytest.fail(
                f"timed out waiting for {marker!r}; captured output:\n{capture}"
            )
        time.sleep(0.05)


def test_app_reexports_backend_helpers() -> None:
    assert callable(build_backend)
    assert callable(background_notice)


@pytest.mark.asyncio
async def test_mcp_background_notice_is_dim_in_forced_terminal(tmp_path: Path) -> None:
    output = StringIO()
    console = _test_console(output)
    rendered: list[Text] = []

    def print_notice(value: Text) -> None:
        rendered.append(value)
        console.print(value)

    with ConversationStore(tmp_path / "sessions") as store:
        app = _test_tui_app(store, output)
        async with owned_app(app):
            app._print = print_notice
            background_notice(app, "mcp · server mounted")

    assert rendered[0].style == DIM
    assert "\x1b[" in output.getvalue()


def _tool_result(call: ToolCall, result: dict[str, object]) -> ToolResult:
    content = result.get("content")
    assert isinstance(content, list) and content
    block = content[0]
    assert isinstance(block, dict) and isinstance(block.get("text"), str)
    structured = result.get("structuredContent")
    assert structured is None or isinstance(structured, dict)
    return ToolResult(
        call.id,
        block["text"],
        is_error=result.get("isError") is True,
        structured_content=structured,
    )


async def _background_event_transcript_count(
    tmp_path: Path,
    owner: Literal["run_background", "background_macro"],
    event: Literal[
        "start",
        "natural_exit_success",
        "natural_exit_failure",
        "task_kill",
        "session_shutdown",
        "failed_process_creation",
    ],
    *,
    shutdown_output_error: type[Exception] | None = None,
    app_sink: Callable[[TUIApp], None] | None = None,
) -> tuple[int, str]:
    output = StringIO()
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(), ScriptedTurn()]),
            store,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=160),
    )
    if app_sink is not None:
        app_sink(app)
    macro_cancellations: list[asyncio.Task[object]] = []
    macro_cancellation_reached = asyncio.Event()
    release_macro_cancellation = asyncio.Event()
    if owner == "background_macro":
        kill_background_task = app.loop.tool_registry.background_tasks.kill

        async def track_macro_cancellation(
            task_id: str, *, cause: str, tui_presented: bool = False
        ) -> dict[str, object]:
            task = asyncio.current_task()
            assert task is not None
            macro_cancellations.append(task)
            result = await kill_background_task(
                task_id, cause=cause, tui_presented=tui_presented
            )
            if event == "session_shutdown":
                macro_cancellation_reached.set()
                await await_or_fail(
                    release_macro_cancellation.wait(),
                    what="release background macro cancellation",
                )
            return result

        app.loop.tool_registry.background_tasks.kill = track_macro_cancellation  # type: ignore[method-assign]
    blocked_command = (
        f"{shlex.quote(sys.executable)} -c 'import threading; threading.Event().wait()'"
    )
    command = {
        "start": blocked_command,
        "natural_exit_success": "exit 0",
        "natural_exit_failure": "exit 7",
        "task_kill": blocked_command,
        "session_shutdown": blocked_command,
        "failed_process_creation": "printf unreachable",
    }[event]
    cwd = tmp_path / "missing" if event == "failed_process_creation" else None
    launch = ToolCall(
        f"launch-{owner}-{event}",
        "run_background" if owner == "run_background" else "bash",
        {"command": command, **({"cwd": str(cwd)} if cwd is not None else {})},
    )

    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        input_ready = asyncio.Event()
        run_full_screen = app._run_full_screen

        async def run_full_screen_after_ready(*args: object) -> None:
            input_ready.set()
            await run_full_screen(*args)

        app._run_full_screen = run_full_screen_after_ready  # type: ignore[method-assign]
        running = asyncio.create_task(app.run(session))
        await asyncio.wait_for(input_ready.wait(), 10)
        if owner == "run_background":
            app._handle_tool_event(
                StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=launch)
            )
            result = await app.loop.tool_registry.execute(launch)
            app._handle_tool_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=launch,
                    tool_result=_tool_result(launch, result),
                )
            )
        else:
            macro = CustomCommand(
                "matrix",
                "",
                command,
                tmp_path / "matrix.md",
                "test",
                kind="exec",
                background=True,
            )
            await app._run_shell_macro(
                macro,
                launch,
                app.loop.tool_registry.abort_signal.registry.new_generation(),
                None,
            )
            result = {}

        structured = result.get("structuredContent") if result else None
        task_id = (
            structured.get("task_id")
            if isinstance(structured, dict)
            and isinstance(structured.get("task_id"), str)
            else None
        )
        if owner == "background_macro":
            records = app.loop.tool_registry.background_tasks.records
            task_id = records[-1].task_id if records else None

        if event.startswith("natural_exit"):
            assert task_id is not None
            await asyncio.wait_for(
                app.loop.tool_registry.background_tasks.wait(task_id), 10
            )
            if owner == "background_macro":
                await asyncio.wait_for(app.loop._background_owner.wait(), 10)
            await wait_until(lambda: not store.agent_notifications())
        elif event == "task_kill":
            assert task_id is not None
            kill = ToolCall(f"kill-{owner}", "task_kill", {"task_id": task_id})
            app._handle_tool_event(
                StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=kill)
            )
            kill_result = await app.loop.tool_registry.execute(kill)
            kill_tool_result = _tool_result(kill, kill_result)
            app._handle_tool_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=kill,
                    tool_result=kill_tool_result,
                )
            )
            if owner == "background_macro":
                await asyncio.wait_for(app.loop._background_owner.wait(), 10)
                await wait_until(lambda: not store.agent_notifications())
        elif event == "failed_process_creation" and owner == "background_macro":
            await wait_until(lambda: not store.agent_notifications())
        if event == "session_shutdown" and shutdown_output_error is not None:

            def fail_output(*args: object, **kwargs: object) -> None:
                raise shutdown_output_error("shutdown output unavailable")

            app._print = fail_output
            app._print_unit = fail_output
        app.request_exit()
        cancellation_owned_at_shutdown = True
        if owner == "background_macro" and event == "session_shutdown":
            assert task_id is not None
            await await_or_fail(
                macro_cancellation_reached.wait(),
                what="background macro cancellation cleanup",
            )
            await await_or_fail(
                app.loop.tool_registry.background_tasks.wait(task_id),
                what="background macro process exit",
            )
            checkpoint = asyncio.Event()
            asyncio.get_running_loop().call_soon(checkpoint.set)
            await await_or_fail(
                checkpoint.wait(), what="background macro watcher checkpoint"
            )
            cancellation_owned_at_shutdown = (
                app.loop._background_owner.owns_running(f"macro:{launch.id}")
            )
            release_macro_cancellation.set()
        await await_or_fail(running, what="TUI shutdown")
        if owner == "background_macro" and event == "session_shutdown":
            assert cancellation_owned_at_shutdown, (
                "background macro cancellation was unowned during session shutdown"
            )
            assert len(macro_cancellations) == 1
            assert macro_cancellations[0].done(), (
                "background macro cancellation survived session shutdown"
            )

    resumed = ""
    if event == "session_shutdown":
        reopened = ConversationStore(store.root_dir, session_id=store.session_id)
        try:
            notifications = reopened.agent_notifications()
            if owner == "background_macro":
                assert len(notifications) == 1
                assert notifications[0].data["status"] == "canceled"

            resumed_output = StringIO()
            resumed_app = TUIApp(
                AgentLoop(
                    FakeBackend([]),
                    reopened,
                    skill_catalog=SkillCatalog.empty(),
                ),
                provider="codex",
                model="offline",
                console=Console(file=resumed_output, force_terminal=False, width=160),
            )
            await resumed_app._rebuild_transcript_async()
            resumed = (
                Text.from_ansi(resumed_app._transcript.render(160)).plain
                + "\n"
                + Text.from_ansi(resumed_output.getvalue()).plain
            )
        finally:
            reopened.close()
    plain = Text.from_ansi(app._transcript.render(160)).plain
    terminal = Text.from_ansi(output.getvalue()).plain
    combined = plain + "\n" + terminal
    if event == "start":
        assert task_id is not None
        needle = (
            f"started background task {task_id}"
            if owner == "run_background"
            else "⏺ /matrix · running"
        )
    elif event.startswith("natural_exit"):
        assert task_id is not None
        code = 0 if event == "natural_exit_success" else 7
        needle = (
            f"⏺ task {task_id} exited ({code})"
            if owner == "run_background"
            else f"⏺ /matrix · {'completed' if code == 0 else 'failed'}"
        )
    elif event == "task_kill":
        assert task_id is not None
        needle = f"background task {task_id} exited"
    elif event == "session_shutdown":
        assert task_id is not None
        needle = (
            f"background tasks killed on session exit: {task_id}"
            if owner == "run_background"
            else "⏺ /matrix · canceled"
        )
    else:
        needle = (
            "could not execute command"
            if owner == "run_background"
            else "⏺ /matrix · failed"
        )
    visible = terminal + "\n" + resumed if event == "session_shutdown" else combined
    if event == "session_shutdown" and owner == "run_background":
        assert "session shutdown" in visible
    return visible.count(needle), visible


@pytest.mark.asyncio
async def test_request_exit_wakes_active_full_screen_prompt(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path),
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        ),
        provider="codex",
        model="offline",
    )

    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(input=pipe, output=DummyOutput())
        running = asyncio.create_task(app.run(session))
        await wait_until(lambda: app._input_loop_active)
        app.request_exit()
        try:
            assert session.app.future is not None and session.app.future.done()
        finally:
            if session.app.future is not None and not session.app.future.done():
                session.app.exit(exception=EOFError())
            await await_or_fail(running, what="full-screen prompt exit")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "event"),
    [
        pytest.param(owner, event, id=f"{owner}-{event}")
        for owner in ("run_background", "background_macro")
        for event in (
            "start",
            "natural_exit_success",
            "natural_exit_failure",
            "task_kill",
            "session_shutdown",
            "failed_process_creation",
        )
    ],
)
async def test_background_event_renders_exactly_once_end_to_end(
    tmp_path: Path,
    owner: Literal["run_background", "background_macro"],
    event: Literal[
        "start",
        "natural_exit_success",
        "natural_exit_failure",
        "task_kill",
        "session_shutdown",
        "failed_process_creation",
    ],
) -> None:
    count, rendered = await _background_event_transcript_count(tmp_path, owner, event)
    assert count == 1, rendered


@pytest.mark.asyncio
async def test_live_notification_presentation_survives_tui_resume(
    tmp_path: Path,
) -> None:
    output = StringIO()
    store = ConversationStore(tmp_path / "session")
    notification = seed_completion(store,
        "child-presentation",
        child_session_path="/tmp/child-presentation",
        description="child",
        status="completed",
        text="child presentation done",
    )
    loop = AgentLoop(
        FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True
    )
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=160),
    )
    flow = await loop._ensure_step_delivery()
    prepared = await flow.prepare_request("terminal_fallback", [])
    assert prepared.notification_ids == (notification.id,)
    event = loop._delivery_publication_events(flow.active_publications)[0]
    rendered = render_event(event)
    assert rendered is not None

    assert await await_or_fail(
        app._present_agent_notification(event, blank_before=True), what="present notification"
    )

    assert store.agent_notifications()
    assert store.is_agent_notification_presented_to_tui(notification.id)
    retry_event = loop._delivery_publication_events(flow.active_publications)[0]
    assert retry_event.data["tui_presented"] is True
    assert render_event(retry_event) is None
    reopened = ConversationStore(store.root_dir, session_id=store.session_id)
    resumed_output = StringIO()
    resumed_app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            reopened,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        ),
        provider="codex",
        model="offline",
        console=Console(file=resumed_output, force_terminal=False, width=160),
    )
    try:
        await resumed_app._rebuild_transcript_async()
        # Shown once live, and once by the resume from its presentation marker.
        assert output.getvalue().count("child child-presentation · completed") == 1
        assert resumed_output.getvalue().count("child child-presentation · completed") == 1
        # No agent card here shows the reply, so the stored completion keeps it.
        assert "child presentation done" in resumed_output.getvalue()
    finally:
        await resumed_app.loop.close()
        reopened.close()
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_display_only_update_prints_once_live_and_recovers_from_history(tmp_path: Path) -> None:
    from tests.support.notification_fixtures import notification_payloads

    output = StringIO()
    with ConversationStore(tmp_path) as store:
        app = _test_tui_app(store, output)
        data = {**notification_payloads()["child_idle"], "display_only": True}
        live = store._append_row("notification", {**data, "text": "live progress only"})
        event = StreamEvent(StreamEventType.AGENT_NOTIFICATION,
                            data={"notification_id": live.id, **live.data}, row_seq=live.seq)
        async with owned_app(app):
            app._handle_background_event(event)
            app._handle_background_event(event)
            await await_or_fail(app._background_drain, what="present live progress card")
            assert output.getvalue().count("live progress only") == 1
            assert store.is_agent_notification_presented_to_tui(live.id)
            assert not app.loop.schedule_notification_turn()
            lost_live = store._append_row("notification", {**data, "text": "recovered progress only"})
            assert not store.is_agent_notification_presented_to_tui(lost_live.id)
            flow = await app.loop._ensure_step_delivery()
            prepared = await flow.prepare_request("after_tools", [], include_update_digest=True)
            assert prepared.notification_ids == (live.id, lost_live.id)
            assert not (await flow.acknowledge_active()).notifications
            session_id = store.session_id

    resumed_output = StringIO()
    with ConversationStore(tmp_path, session_id=session_id) as store:
        app = _test_tui_app(store, resumed_output)
        async with owned_app(app):
            await app._rebuild_transcript_async()
            assert resumed_output.getvalue().count("live progress only") == 1
            assert resumed_output.getvalue().count("recovered progress only") == 1
            assert "Ordinary child updates" not in resumed_output.getvalue()


@pytest.mark.asyncio
async def test_a_card_presented_by_two_paths_at_once_prints_once(tmp_path: Path) -> None:
    output = StringIO()
    store = ConversationStore(tmp_path / "session")
    seed_completion(store, "child-race", child_session_path="/tmp/child-race",
                    description="child", status="completed", text="child race done")
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    app = TUIApp(loop, provider="codex", model="offline",
                 console=Console(file=output, force_terminal=False, width=160))
    async with owned_app(app):
        flow = await loop._ensure_step_delivery()
        await flow.prepare_request("terminal_fallback", [])
        event = loop._delivery_publication_events(flow.active_publications)[0]
        # The turn and the background handler both see the card before its marker exists.
        shown = await await_or_fail(
            asyncio.gather(
                app._present_agent_notification(event, blank_before=True),
                app._present_agent_notification(event, blank_before=False),
            ),
            what="both presentations",
        )
        assert sorted(shown) == [False, True]
        assert output.getvalue().count("child child-race · completed") == 1
    store.close()


@pytest.mark.asyncio
async def test_a_card_whose_marker_write_fails_still_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = StringIO()
    store = ConversationStore(tmp_path / "session")
    seed_completion(store, "child-failed-marker", child_session_path="/tmp/child-failed-marker",
                    description="child", status="completed", text="child marker done")
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    app = TUIApp(loop, provider="codex", model="offline",
                 console=Console(file=output, force_terminal=False, width=160))

    async def failed_write(notification_ids: list[str]) -> list[str]:
        raise OSError("disk full")

    # test-contract: seam fails the presentation marker write
    monkeypatch.setattr(store, "mark_agent_notifications_presented_to_tui_async", failed_write)
    async with owned_app(app):
        flow = await loop._ensure_step_delivery()
        await flow.prepare_request("terminal_fallback", [])
        event = loop._delivery_publication_events(flow.active_publications)[0]
        printed = []
        # test-contract: seam records whether the card printed as an echo or a notice
        monkeypatch.setattr(app, "_print_event_row", lambda *args, **kwargs: printed.append(kwargs))
        with pytest.raises(OSError, match="disk full"):
            await await_or_fail(
                app._present_agent_notification(event, blank_before=True), what="presentation"
            )
        # The card still prints, as a notice: no stored row echoes it.
        assert [kwargs["stored"] for kwargs in printed] == [False]
    store.close()


@pytest.mark.asyncio
async def test_canceled_live_notification_marks_presentation_before_resume(
    tmp_path: Path
) -> None:
    output = StringIO()
    store = ConversationStore(tmp_path / "session")
    notification = seed_completion(store,
        "child-canceled-presentation",
        child_session_path="/tmp/child-canceled-presentation",
        description="child",
        status="completed",
        text="child canceled presentation done",
    )
    loop = AgentLoop(
        FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True
    )
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=160),
    )
    flow = await loop._ensure_step_delivery()
    await flow.prepare_request("terminal_fallback", [])
    event = loop._delivery_publication_events(flow.active_publications)[0]
    rendered = render_event(event)
    assert rendered is not None
    await store._async_write_lock.acquire()
    presentation = asyncio.create_task(
        app._present_agent_notification(event, blank_before=True)
    )
    try:
        await asyncio.sleep(0)
        # The card prints after its marker write, so it waits on the held write.
        assert "child child-canceled-presentation" not in output.getvalue()
        presentation.cancel()
        await asyncio.sleep(0)
        store._async_write_lock.release()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(
                presentation, what="canceled notification presentation"
            )
        # The cancel still let the write finish and the card print.
        assert (
            output.getvalue().count("child child-canceled-presentation · completed")
            == 1
        )

        reopened = ConversationStore(store.root_dir, session_id=store.session_id)
        resumed_output = StringIO()
        resumed_app = TUIApp(
            AgentLoop(
                FakeBackend([]),
                reopened,
                skill_catalog=SkillCatalog.empty(),
                skip_mcp_mount=True,
            ),
            provider="codex",
            model="offline",
            console=Console(file=resumed_output, force_terminal=False, width=160),
        )
        try:
            assert reopened.is_agent_notification_presented_to_tui(notification.id)
            await resumed_app._rebuild_transcript_async()
            assert (
                resumed_output.getvalue().count("child child-canceled-presentation · completed")
                == 1
            )
        finally:
            await resumed_app.loop.close()
            reopened.close()
    finally:
        if store._async_write_lock.locked():
            store._async_write_lock.release()
        if not presentation.done():
            presentation.cancel()
            await asyncio.wait_for(
                asyncio.gather(presentation, return_exceptions=True), 10
            )
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_background_completion_is_rendered_when_exit_overtakes_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_durable_write = ConversationStore._run_committed_mutation
    loop = asyncio.get_running_loop()
    ack_committed = asyncio.Event()
    release_ack = threading.Event()
    apps: list[TUIApp] = []

    def pause_after_ack_commit(
        self, command, expected_generation, cancelled_before_write
    ):
        result = original_durable_write(
            self, command, expected_generation, cancelled_before_write
        )
        if type(command).__name__ == "_AcknowledgeStagedDeliveryCommand":
            loop.call_soon_threadsafe(ack_committed.set)
            assert release_ack.wait(timeout=30), (
                "test did not release the acknowledgement worker"
            )
        return result

    # test-contract: seam pauses after durable acknowledgement commit
    monkeypatch.setattr(
        ConversationStore, "_run_committed_mutation", pause_after_ack_commit
    )
    transcript = asyncio.create_task(
        _background_event_transcript_count(
            tmp_path,
            "background_macro",
            "natural_exit_success",
            app_sink=apps.append,
        ),
        name="background completion transcript",
    )
    try:
        await await_or_fail(
            ack_committed.wait(), what="durable delivery acknowledgement"
        )
        assert len(apps) == 1
        apps[0].request_exit()
        release_ack.set()
        count, rendered = await await_or_fail(
            transcript, what="background completion transcript"
        )
        assert count == 1, rendered
        markers = {ref.type for ref in apps[0].loop.store.branch_refs()}
        assert "notification_tui_presented" in markers
    finally:
        release_ack.set()
        if not transcript.done():
            transcript.cancel()
            await await_or_fail(
                asyncio.gather(transcript, return_exceptions=True),
                what="drain background completion transcript",
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(ValueError, id="closed-stream"),
        pytest.param(BrokenPipeError, id="broken-pipe"),
        pytest.param(OSError, id="os-error"),
    ],
)
@pytest.mark.parametrize("owner", ["run_background", "background_macro"])
async def test_shutdown_output_failure_is_deferred_to_resume(
    tmp_path: Path,
    owner: Literal["run_background", "background_macro"],
    error: type[Exception],
) -> None:
    count, rendered = await _background_event_transcript_count(
        tmp_path,
        owner,
        "session_shutdown",
        shutdown_output_error=error,
    )
    assert count == 1, rendered


def test_shutdown_does_not_surface_task_kill_notification_after_snapshot(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    entry = seed_completion(store,
        "macro:late-kill",
        child_session_path="/tmp/macro.log",
        description="/deploy",
        status="canceled",
        text="background macro /deploy canceled",
        background_metadata=("background_macro", "task_kill"),
    )
    rendered: list[object] = []
    app = SimpleNamespace(
        _print_unit=lambda value, **kwargs: rendered.append(value),
        loop=SimpleNamespace(store=store),
    )

    surface_shutdown_notifications(app, set())

    assert rendered == []
    assert not store.is_agent_notification_presented_to_tui(entry.id)
    assert store.agent_notifications() == [entry]
    store.close()


@pytest.mark.asyncio
async def test_shutdown_receipts_print_past_an_open_child_view(tmp_path: Path) -> None:
    output = StringIO()
    with ConversationStore(tmp_path / "sessions") as store:
        entry = seed_completion(store,
            "macro:zz-exit",
            child_session_path="/tmp/macro.log",
            description="/zzdeploy",
            status="canceled",
            text="background macro /zzdeploy canceled",
            background_metadata=("background_macro", "session_shutdown"),
        )
        app = _test_tui_app(store, output)
        async with owned_app(app):
            # zeta exits while a child view owns the transcript.
            app._agent_navigation.current_path = tmp_path / "child"
            assert app._agent_navigation.child_view_active

            surface_shutdown_notifications(app, set())

        assert "/zzdeploy" in Text.from_ansi(output.getvalue()).plain, output.getvalue()
        assert store.is_agent_notification_presented_to_tui(entry.id)


@pytest.mark.asyncio
async def test_other_background_notices_remain_visible(tmp_path: Path) -> None:
    output = StringIO()
    with ConversationStore(tmp_path / "sessions") as store:
        app = _test_tui_app(store, output)
        async with owned_app(app):
            background_notice(app, "background task task-1 killed")
    assert Text.from_ansi(output.getvalue()).plain.strip() == "background task task-1 killed"


@pytest.mark.asyncio
async def test_status_renders_unavailable_accounts_through_tui(
    tmp_path: Path,
) -> None:
    output = StringIO()
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions"),
        skill_catalog=SkillCatalog.empty(),
    )
    loop.account_context = SimpleNamespace(unavailable_accounts=("codex:missing",))
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    try:
        rendered = await app._slash_commands.dispatch_async(app, "/status")
        assert isinstance(rendered, str)
        app._handle_slash_output(rendered)

        assert "unavailable_accounts: codex:missing" in output.getvalue()
    finally:
        await loop.close()
        loop.store.close()


def test_mcp_slash_error_uses_error_style(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path),
            skip_mcp_mount=True,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    rendered: list[Text] = []
    app._presenter.print_unit = lambda value: rendered.append(value)

    app._print_system("mcp error: unknown MCP server: absent")

    assert rendered[0].style == ERROR


def test_background_agent_card_survives_parent_tool_completion() -> None:
    call = ToolCall(
        "background-1",
        "agent",
        {
            "prompt": "inspect",
            "description": "background research",
            "background": True,
        },
    )
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: transcript.append(renderable) if renderable else None,
    )
    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "background agent started",
                structured_content={"status": "running"},
            ),
        ),
        aborted=False,
    )
    assert presenter.has_active_agent

    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_UPDATE,
            tool_call=call,
            delta="turn 1: thinking",
        ),
        aborted=False,
    )
    assert "thinking" in Text.from_ansi(transcript.render(120)).plain

    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "child complete",
                structured_content={"status": "completed", "turns_used": 1},
            ),
        ),
        aborted=False,
    )
    assert not presenter.has_active_agent
    assert "completed" in Text.from_ansi(transcript.render(120)).plain


@pytest.mark.parametrize(
    ("call", "data", "expected"),
    [
        (
            ToolCall("macro-1", "bash", {"command": "make"}),
            {"macro": "build"},
            "/build · running · log /tmp/build.log",
        ),
        (ToolCall("mcp-1", "mcp__jobs__submit", {}), {}, "job queued"),
    ],
)
def test_non_agent_running_status_renders_result_and_closes_region(
    call: ToolCall, data: dict[str, object], expected: str
) -> None:
    output: list[object] = []
    presenter = TranscriptPresenter(
        TranscriptWidget(), _test_console(), lambda: False, output.append
    )
    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call, data=data),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "job queued",
                structured_content={"status": "running", "log_path": "/tmp/build.log"},
            ),
            data=data,
        ),
        aborted=False,
    )

    assert not presenter._background_tool_ids
    assert presenter._tool_region is None
    assert expected in "\n".join(renderable_plain(unit) for unit in output)


@pytest.mark.parametrize(
    ("lifecycle", "label"),
    [({"state": "idle"}, "fix bug :3 · idle · 0 turns"), ({}, "fix bug :3 · started")],
)
def test_replayed_background_start_shows_live_state_or_started_without_handoff_text(
    lifecycle: dict[str, object], label: str
) -> None:
    call = ToolCall("agent-1", "agent", {"prompt": "x", "description": "fix bug"})
    output: list[object] = []
    presenter = TranscriptPresenter(
        TranscriptWidget(), _test_console(), lambda: False, output.append
    )
    presenter.replay_tool_result(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "background agent started",
                structured_content={"status": "running", "child_instance_id": "abc:3"},
                lifecycle_projection=lifecycle,
            ),
        )
    )

    plain = "\n".join(renderable_plain(unit) for unit in output)
    assert label in plain
    assert "completed" not in plain
    assert "background agent started" not in plain
    if not lifecycle:
        assert "turns" not in plain


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "label"),
    [("canceled", "canceled"), ("completed", "completed"), ("error", "failed")],
)
async def test_resident_background_agent_card_shows_terminal_state_and_tail(
    tmp_path: Path, status: str, label: str
) -> None:
    from zeta.agent.receipt import receipt_tool_result
    from zeta.tools.agent import agent_result

    def write_child_tail() -> Path:
        with ConversationStore(tmp_path / "agents", session_id="1") as child:
            child.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("native child tail")])
            )
            return child.session_dir

    child_path = await asyncio.to_thread(write_child_tail)
    call = ToolCall(
        "background-1",
        "agent",
        {"prompt": "inspect", "description": "ordinary native child", "background": True},
    )
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: transcript.append(renderable) if renderable else None,
    )

    def settle(state: str, text: str) -> None:
        turns = 0 if state == "running" else 1
        payload = agent_result(
            text,
            error=state in {"error", "canceled"},
            turns_used=turns,
            child_session_path=str(child_path),
            status=state,
            stats={"turns_used": turns, "elapsed": 1.0, "tool_calls": 0},
            canceled=state == "canceled",
        )
        presenter.handle_tool_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=receipt_tool_result(call.id, payload),
                # The background terminal event carries its completion notification id.
                data={} if state == "running" else {"notification_id": "note-1"},
            ),
            aborted=False,
        )

    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call),
        aborted=False,
    )
    settle("running", "background agent started")
    pending = Text.from_ansi(transcript.render(120)).plain
    settle(status, "background child stopped by user" if status == "canceled" else "result")
    await await_or_fail(transcript.drain_final_tails(), what="final child tail")
    final = Text.from_ansi(transcript.render(120)).plain
    transcript.create_content(120, 40)
    if status == "completed":
        # A finished successful agent folds to its header line; failures stay open.
        assert len(final.splitlines()) == 1 and "native child tail" not in final
        assert transcript.toggle_fold_in_view()
        final = Text.from_ansi(transcript.render(120)).plain
    else:
        assert not transcript.toggle_fold_in_view(), "a failed or canceled agent does not fold"

    assert " · running" in pending
    assert "assistant: native child tail" in final
    header = next(line for line in final.splitlines() if "ordinary native child" in line)
    assert f" · {label}" in header
    assert " · running" not in header
    if status == "canceled":
        assert "background child stopped by user" in final


def _contains_background_sgr(value: str) -> bool:
    return any(
        parameter == "48"
        for sequence in re.findall(r"\x1b\[([0-9;]*)m", value)
        for parameter in sequence.split(";")
    )


def _codex_access_token() -> str:
    def encode(value: object) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")

    return ".".join(
        (
            encode({"alg": "none"}),
            encode(
                {
                    "exp": 4_000_000_000,
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "account-test"
                    },
                }
            ),
            encode({"signature": "fixture"}),
        )
    )


def _codex_sse(events: list[dict[str, object]]) -> str:
    return "".join(
        f"event: {value['type']}\ndata: {json.dumps(value)}\n\n" for value in events
    )


def _codex_event(event_type: str, **values: object) -> dict[str, object]:
    return {"type": event_type, **values}


def _codex_reasoning_events(items: list[tuple[str, str]]) -> list[dict[str, object]]:
    events = [_codex_event("response.created", response={"id": "response-test"})]
    for index, (summary, raw) in enumerate(items):
        item_id = f"reasoning-{index}"
        events.append(
            _codex_event(
                "response.output_item.added",
                output_index=index,
                item={"type": "reasoning", "id": item_id},
            )
        )
        if summary:
            events.extend(
                [
                    _codex_event(
                        "response.reasoning_summary_part.added",
                        output_index=index,
                        summary_index=0,
                        part={"type": "summary_text"},
                    ),
                    _codex_event(
                        "response.reasoning_summary_text.delta",
                        output_index=index,
                        summary_index=0,
                        delta=summary,
                    ),
                    _codex_event(
                        "response.reasoning_summary_text.done",
                        output_index=index,
                        summary_index=0,
                        text=summary,
                    ),
                    _codex_event(
                        "response.reasoning_summary_part.done",
                        output_index=index,
                        summary_index=0,
                        part={"type": "summary_text", "text": summary},
                    ),
                ]
            )
        if raw:
            events.extend(
                [
                    _codex_event(
                        "response.content_part.added",
                        output_index=index,
                        content_index=0,
                        part={"type": "reasoning_text"},
                    ),
                    _codex_event(
                        "response.reasoning_text.delta",
                        output_index=index,
                        content_index=0,
                        delta=raw,
                    ),
                    _codex_event(
                        "response.reasoning_text.done",
                        output_index=index,
                        content_index=0,
                        text=raw,
                    ),
                    _codex_event(
                        "response.content_part.done",
                        output_index=index,
                        content_index=0,
                        part={"type": "reasoning_text"},
                    ),
                ]
            )
        events.append(
            _codex_event(
                "response.output_item.done",
                output_index=index,
                item={
                    "type": "reasoning",
                    "id": item_id,
                    "status": "completed",
                    "summary": (
                        [{"type": "summary_text", "text": summary}] if summary else []
                    ),
                    "content": (
                        [{"type": "reasoning_text", "text": raw}] if raw else []
                    ),
                },
            )
        )
    events.append(_codex_event("response.completed"))
    return events


def _codex_text_events(text: str = "ok") -> list[dict[str, object]]:
    """A minimal Codex completion with a visible text reply (nudge recovery)."""

    return [
        _codex_event("response.created", response={"id": "response-reply"}),
        _codex_event(
            "response.output_item.added",
            output_index=0,
            item={"type": "message", "id": "message-reply", "role": "assistant"},
        ),
        _codex_event(
            "response.content_part.added",
            output_index=0,
            content_index=0,
            part={"type": "output_text"},
        ),
        _codex_event(
            "response.output_text.delta",
            output_index=0,
            content_index=0,
            delta=text,
        ),
        _codex_event(
            "response.output_text.done",
            output_index=0,
            content_index=0,
            text=text,
        ),
        _codex_event("response.content_part.done", output_index=0, content_index=0),
        _codex_event(
            "response.output_item.done",
            output_index=0,
            item={
                "type": "message",
                "id": "message-reply",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            },
        ),
        _codex_event("response.completed"),
    ]


_ANTHROPIC_TEXT_SSE = (
    'data: {"type":"message_start","message":{}}\n\n'
    'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"answer"}}\n\n'
    'data: {"type":"content_block_stop","index":0}\n\n'
    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
    'data: {"type":"message_stop"}\n'
)


class GateBackend(CompletionBackend):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[list[Message]] = []

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        index = len(self.calls)
        self.calls.append(list(messages))
        if index == 0:
            self.started.set()
            await self.release.wait()
        response = f"reply {index}\n"
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=response)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(response)]),
        )


class QueueOrderBackend(CompletionBackend):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[list[Message]] = []

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        index = len(self.calls)
        self.calls.append(list(messages))
        if index == 0:
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("| name | value |\n| --- | --- |"),
            )
            self.started.set()
            await await_or_fail(self.release.wait(), what="table response release")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(
                MessageRole.ASSISTANT,
                [
                    TextContent(
                        "| name | value |\n| --- | --- |"
                        if index == 0
                        else f"reply {index}"
                    )
                ],
            ),
        )


class ErrorBackend(CompletionBackend):
    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("| name | value |\n| --- | --- |"),
        )
        raise RuntimeError("boom")


class AbortThenSuccessBackend(CompletionBackend):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.calls = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        call = self.calls
        self.calls += 1
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if call == 0:
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("partial response"),
            )
            self.started.set()
            await await_or_fail(
                asyncio.Event().wait(), what="interrupted response cancellation"
            )
        response = "second response"
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(response),
        )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(response)]),
        )


class ErrorThenSuccessBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls = 0
        self.request_messages: list[list[Message]] = []

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        call = self.calls
        self.calls += 1
        self.request_messages.append(list(messages))
        yield StreamEvent(StreamEventType.MESSAGE_START)
        if call == 0:
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("partial response"),
            )
            raise RuntimeError("boom")
        response = "second response"
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(response),
        )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(response)]),
        )


class AlwaysErrorBackend(CompletionBackend):
    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("timeout", "provider timeout"),
            data={"retry_after": 0.0},
        )


class WaitingFailureBackend(CompletionBackend):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("partial response"),
        )
        self.started.set()
        await await_or_fail(self.release.wait(), what="failed response release")
        yield StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("transport_error", "network disconnected"),
            data={"retry_after": 0.0},
        )


class RaisedErrorBackend(CompletionBackend):
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.attempts = 0
        self.retry_waits: list[float] = []

    async def _completion_wait(self, delay: float) -> None:
        # the completion owner's backoff seam: record each retry wait, do not sleep it
        self.retry_waits.append(delay)

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.attempts += 1
        raise self.error
        yield


class GhostPreviewBackend(CompletionBackend):
    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("ghost preview"),
        )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT),
        )


class EventBackend(CompletionBackend):
    def __init__(self, event: StreamEvent) -> None:
        self.event = event
        self.attempts = 0
        self.retry_waits: list[float] = []

    async def _completion_wait(self, delay: float) -> None:
        # the completion owner's backoff seam: record each retry wait, do not sleep it
        self.retry_waits.append(delay)

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        self.attempts += 1
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("| name | value |\n| --- | --- |"),
        )
        yield self.event


class BlockingToolBackend(CompletionBackend):
    def __init__(self, call: ToolCall) -> None:
        self.call = call

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        blocks = [TextContent("using tool"), ToolUseContent(self.call)]
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[0])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class StreamingToolBackend(CompletionBackend):
    def __init__(self, call: ToolCall) -> None:
        self.call = call
        self.tool_update = asyncio.Event()
        self.allow_message_end = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ToolUseContent(self.call),
        )
        self.tool_update.set()
        await self.allow_message_end.wait()
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(self.call)],
            ),
        )


class OrderedToolBackend(CompletionBackend):
    def __init__(self, calls: list[ToolCall]) -> None:
        self.calls = calls
        self.index = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        call_index = self.index
        self.index += 1
        if call_index in {0, 2}:
            call = self.calls[call_index // 2]
            text = f"assistant {call_index // 2 + 1}\n"
            blocks = [TextContent(text), ToolUseContent(call)]
        else:
            blocks = [TextContent(f"assistant after tool {call_index}\n")]
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[0])
        if len(blocks) > 1:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[1])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class SlowSecondCompletionBackend(CompletionBackend):
    def __init__(self, call: ToolCall) -> None:
        self.call = call
        self.second_started = asyncio.Event()
        self.release_second = asyncio.Event()
        self.index = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        index = self.index
        self.index += 1
        if index == 0:
            blocks = [TextContent("before tool\n"), ToolUseContent(self.call)]
        else:
            blocks = [TextContent("after tool")]
            self.second_started.set()
            await self.release_second.wait()
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[0])
        if len(blocks) > 1:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=blocks[1])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


async def wait_until(check: Callable[[], bool]) -> None:
    try:
        async with asyncio.timeout(30):
            while not check():
                await asyncio.sleep(0.01)
    except TimeoutError as exc:
        raise AssertionError("condition did not become true") from exc


def app_session(app: TUIApp, pipe: PipeInput) -> PromptSession[str]:
    return PromptSession(
        input=pipe,
        output=DummyOutput(),
        key_bindings=build_key_bindings(
            on_history_previous=lambda _buffer: None,
            on_history_next=lambda _buffer: None,
            on_interrupt=app.abort_active,
            on_exit=app.request_exit,
        ),
        multiline=True,
    )


def fast_vi_timeouts(session: PromptSession[str]) -> None:
    session.app.ttimeoutlen = 0.02
    session.app.timeoutlen = 0.02


def paced_vi_timeouts(session: PromptSession[str]) -> None:
    session.app.ttimeoutlen = 0.02
    session.app.timeoutlen = 0.5


def _shown_by_default(renderable: object) -> object:
    if isinstance(renderable, Fold):
        return renderable.full if renderable.default_open else renderable.summary
    return renderable


def _unfolded(renderable: object) -> object:
    """The full card behind a Fold, as an open fold shows it."""
    return renderable.full if isinstance(renderable, Fold) else renderable


def renderable_plain(renderable: object) -> str:
    renderable = _shown_by_default(renderable)
    if hasattr(renderable, "plain"):
        return renderable.plain
    if hasattr(renderable, "code"):
        return renderable.code
    if isinstance(renderable, Table):
        # Tool headers are one-row grids: the tool name, its command, then any status.
        return " ".join(renderable_plain(cell) for column in renderable.columns for cell in column.cells)
    children = getattr(renderable, "renderables", None)
    if children is not None:
        return "\n".join(renderable_plain(child) for child in children)
    inner = getattr(renderable, "renderable", None)
    if inner is not None and hasattr(inner, "plain"):
        return inner.plain
    if inner is not None:
        return renderable_plain(inner)
    raise AssertionError(f"renderable has no plain text: {renderable!r}")


def renderable_spans(renderable: object) -> list[object]:
    renderable = _shown_by_default(renderable)
    spans = getattr(renderable, "spans", None)
    if spans is not None:
        return list(spans)
    if isinstance(renderable, Table):
        return [span for column in renderable.columns for cell in column.cells for span in renderable_spans(cell)]
    children = getattr(renderable, "renderables", None)
    if children is not None:
        return [span for child in children for span in renderable_spans(child)]
    inner = getattr(renderable, "renderable", None)
    return renderable_spans(inner) if inner is not None else []


def _record_prints(app: TUIApp) -> list[object]:
    """Keep every renderable the app prints, and still print it."""

    printed: list[object] = []
    show = app._print

    def record(renderable: object) -> None:
        printed.append(renderable)
        show(renderable)

    app._print = record
    return printed


def terminal_plain(renderable: object) -> str:
    output = StringIO()
    _test_console(output).print(renderable)
    return Text.from_ansi(output.getvalue()).plain.removesuffix("\n")


def _notification_payloads() -> dict[str, dict[str, object]]:
    return notification_payloads()


def test_task_safety_kill_renders_cause() -> None:
    cause = (
        "task task-safety (watch ci) killed by the task safety bound: "
        "running 3600 seconds, bound 3600 seconds"
    )
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "kind": "task_exited",
            "task_id": "task-safety",
            "exit_code": -15,
            "headline": "watch ci",
            "background_phase": "task_kill",
            "note": cause,
        },
    )

    rendered = render_agent_notification(event)

    assert rendered is not None
    assert cause in renderable_plain(rendered)


@pytest.mark.parametrize("kind", NOTIFICATION_KINDS)
def test_durable_notification_kinds_render_only_when_expected(kind: str) -> None:
    payload = _notification_payloads()[kind]
    if kind in {"child_recovered", "child_suspended", "child_question_withdrawn"}:
        assert render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=payload)) is None
    else:
        _assert_readable_notification(payload)


_COMPLETION = _notification_payloads()["agent_completion"]
_COMPLETION_STATS = {
    "elapsed": 609.074, "turns_used": 50, "tool_calls": 125,
    "error": False, "canceled": False,
}
_QUESTION = {**_notification_payloads()["child_question"], "agent_description": "worker"}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param({**_COMPLETION, "stats": _COMPLETION_STATS}, "50 turns", id="normal"),
        pytest.param({
            **_COMPLETION, "stats": _COMPLETION_STATS,
            "report_status": "done", "summary": "checks passed", "verdict": "pass",
            "head_sha": "a" * 40, "killed_task_ids": ["task-1"], "killed_task_count": 1,
        }, "summary: checks passed", id="explicit-finish"),
        pytest.param({
            **_COMPLETION, "status": "canceled", "text": "background child canceled",
            "stats": {**_COMPLETION_STATS, "canceled": True, "turns_used": 0},
        }, "reason: background child canceled", id="canceled"),
        pytest.param({
            **_COMPLETION, "status": "turn_limit", "stats": _COMPLETION_STATS,
            "handoff_path": "/sessions/root/agents/1/turn-limit-handoff.md",
        }, "handoff: /sessions/root/agents/1/turn-limit-handoff.md", id="turn-limit"),
        pytest.param({
            **_COMPLETION, "background_owner": "background_macro", "stats": _COMPLETION_STATS,
        }, "⏺ worker · completed", id="background-macro"),
        pytest.param({
            **_notification_payloads()["child_idle"],
            "text": "child root:1 notes (no reply needed; it keeps working): PR opened",
        }, "note ← worker :1 · running", id="child-note"),
        pytest.param(_QUESTION, "continue?", id="question-without-options"),
        pytest.param({**_QUESTION, "options": ["yes", "no"]}, "yes", id="question-with-options"),
        pytest.param({
            **_notification_payloads()["task_exited"], "output_tail": "ok",
            "background_owner": "run_background", "background_phase": "natural_exit",
            "log_path": "/tasks/task-1.log", "note": "all checks passed",
        }, "all checks passed", id="background-task"),
    ],
)
def test_observed_notification_shapes_render_readable_cards(
    payload: dict[str, object], expected: str,
) -> None:
    assert expected in _assert_readable_notification(payload)


def _assert_readable_notification(payload: dict[str, object]) -> str:
    rendered = render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=payload))
    assert rendered is not None
    output = StringIO()
    Console(file=output, width=120, color_system=None).print(rendered)
    plain = output.getvalue()
    assert plain.strip()
    assert "notification unavailable" not in plain
    for key in payload:
        assert f'"{key}":' not in plain
        assert f"'{key}':" not in plain
    return plain


def _tool_contract_events(name: str) -> tuple[StreamEvent, StreamEvent, StreamEvent]:
    call = ToolCall(
        f"{name}-1",
        name,
        {
            "path": "sample.txt",
            "agent": "sample",
            "command": "printf sample",
            "script": "output(\"sample\")",
            "content": "sample",
            "items": [],
            "name": "sample",
            "query": "sample",
            "prompt": "sample",
            "description": f"{name} sample",
            # agent_status without a handle is the list view, which names no child.
            **({"handle": "sample"} if name == "agent_status" else {}),
        },
    )
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    success = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "contract result"),
    )
    error = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "contract error", is_error=True),
    )
    return start, success, error


def _assert_tool_contract(name: str) -> None:
    start, success, error = _tool_contract_events(name)
    rendered = [_unfolded(render_event(event)) for event in (start, success, error)]
    assert all(item is not None for item in rendered), name
    plain = [terminal_plain(item).lower() for item in rendered]
    assert name.lower() in plain[0], name
    assert ("1 lines" if name == "code" else "sample") in plain[0], name
    assert "contract result" in plain[1] or name.lower() in plain[1], name
    assert "contract error" in plain[2], name
    assert any(marker in plain[2] for marker in ("error", "failed", "denied")), name


@pytest.mark.asyncio
async def test_default_registered_tools_render_start_and_end(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        assert registry.registered_names
        for name in registry.registered_names:
            _assert_tool_contract(name)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_every_session_mode_tool_renders_start_and_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.agent.explicit_finish import register_handoff
    from zeta.tools.ask_parent import register_ask_parent
    from zeta.tools.finish import register as register_finish
    from zeta.tools.relay import register_relay
    from zeta.tools.resolve_attention import register_fork

    # Exercise config-gated tools in the same render contract as unconditional built-ins.
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    (tmp_path / "acp.json").write_text('{"agents":{"sample":{"command":"false","args":[]}}}')
    stores = [
        ConversationStore(tmp_path, session_id=f"tool-contract-{index}")
        for index in range(5)
    ]
    top_level = ToolRegistry(
        tmp_path,
        session_store=stores[0],
        code_mode_enabled=True,
        skill_catalog=SkillCatalog.empty(),
        project_id="project-1",
        project_registry=SimpleNamespace(),
    )
    foreground_child = top_level.clone_for_session(
        stores[1],
        exclude_names={"inbox", "request_attention", "resolve_attention"},
    )
    background_child = top_level.clone_for_session(
        stores[2],
        exclude_names={"inbox", "request_attention", "resolve_attention"},
    )
    register_ask_parent(
        background_child,
        channel=SimpleNamespace(publish_question=lambda **_kwargs: None),
        child_instance_id="root:1",
    )
    explicit_child = top_level.clone_for_session(
        stores[3],
        exclude_names={"inbox", "request_attention", "resolve_attention"},
    )
    register_ask_parent(
        explicit_child,
        channel=SimpleNamespace(publish_question=lambda **_kwargs: None),
        child_instance_id="root:2",
    )
    child_loop = SimpleNamespace(
        tool_registry=explicit_child,
        store=stores[3],
        notification_wake=SimpleNamespace(
            pending_message=lambda: None,
            has_undelivered_claim=False,
            persisted_ids=frozenset(),
        ),
        _background_owner=SimpleNamespace(),
        agent_instance_id="root:2",
        _explicit_finish_report=None,
    )
    child_loop._child_run_owner = ChildRunTransitionOwner(stores[3], "test-call", explicit_finish=True)
    register_finish(explicit_child, child_loop=child_loop)
    register_handoff(child_loop)
    attention_fork = ToolRegistry(
        tmp_path,
        session_store=stores[4],
        skill_catalog=SkillCatalog.empty(),
    )
    attention_fork.unregister("request_attention")
    register_fork(attention_fork)
    register_relay(top_level, lambda: pytest.fail("tool rendering must not access relay"))
    registries = {
        "top-level": top_level,
        "serve": top_level,
        "foreground child": foreground_child,
        "background child": background_child,
        "background child with explicit finish": explicit_child,
        "attention fork": attention_fork,
    }
    try:
        runtime_names = set().union(
            *(registry.registered_names for registry in registries.values())
        )
        for mode, registry in registries.items():
            assert registry.registered_names, mode
            for name in registry.registered_names:
                _assert_tool_contract(name)

        source_names: set[str] = set()
        source_root = Path(__file__).parents[1] / "src" / "zeta"
        for path in source_root.rglob("*.py"):
            if "tests" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"register", "register_session_tool"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    source_names.add(node.args[0].value)
        assert source_names <= runtime_names
    finally:
        for registry in set(registries.values()):
            await registry.close()
        for store in stores:
            store.close()


@pytest.mark.asyncio
async def test_tool_card_registry_only_names_real_or_supported_alias_tools(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(), code_mode_enabled=True)
    try:
        assert set(TOOL_CARD_REGISTRY) <= registry.registered_names | {
            "exec",
            "finish",
            "agent_handoff",
        }
    finally:
        await registry.close()


def test_generic_tool_card_surfaces_structured_only_result() -> None:
    call = ToolCall("future-1", "future_tool", {"query": "sample"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "",
                structured_content={"answer": "structured result"},
            ),
        )
    )

    assert rendered is not None
    assert '"answer":"structured result"' in terminal_plain(_unfolded(rendered))


def test_session_controlled_serve_error_uses_generic_tui_error_render_path() -> None:
    from zeta.server.protocol import ErrorDescriptor, FrameCodec

    frame = json.loads(
        FrameCodec().error_response(
            7,
            ErrorDescriptor.SESSION_CONTROLLED,
            "session is controlled by another client",
            {"session_id": "s1"},
        )
    )
    assert frame["error"] == {
        "code": -32014,
        "message": "session is controlled by another client",
        "data": {"code": "session_controlled", "session_id": "s1"},
    }

    rendered = render_event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo(
                frame["error"]["data"]["code"],
                frame["error"]["message"],
                status_code=frame["error"]["code"],
            ),
            data=frame["error"]["data"],
        )
    )
    assert rendered is not None
    plain = terminal_plain(rendered)
    assert "session is controlled by another client" in plain
    assert "session_controlled" in plain


def test_every_stream_event_has_one_tui_owner() -> None:
    owners = (
        STREAM_EVENTS_RENDERED,
        STREAM_EVENTS_HANDLED_ELSEWHERE,
        STREAM_EVENTS_HIDDEN,
    )

    assert set().union(*owners) == set(StreamEventType)
    assert sum(len(owner) for owner in owners) == len(set(StreamEventType))


def test_every_rendered_event_row_is_an_echo_or_a_notice() -> None:
    # TURN_END (refusal) rows render outside STREAM_EVENTS_RENDERED.
    rendered = (
        STREAM_EVENTS_RENDERED
        | BACKGROUND_EVENTS_RENDERED_IMMEDIATELY
        | {StreamEventType.TURN_END}
    )
    assert set(EVENT_ROWS) == rendered
    for kind in rendered:
        for stored in (True, False):
            assert event_row(StreamEvent(kind), stored=stored) in set(EventRow), kind

    def row(event_type: StreamEventType, *, stored: bool = False, **data: object) -> EventRow:
        return event_row(StreamEvent(event_type, data=data), stored=stored)

    assert row(StreamEventType.MESSAGE_END, truncated=True) is EventRow.NOTICE
    assert row(StreamEventType.MESSAGE_END) is EventRow.ECHO
    assert row(StreamEventType.TURN_END, completion="refusal") is EventRow.NOTICE
    assert row(StreamEventType.TURN_END, completion="content_filter") is EventRow.NOTICE
    assert row(StreamEventType.TURN_END) is EventRow.ECHO
    assert row(StreamEventType.ERROR, stored=True) is EventRow.ECHO
    assert row(StreamEventType.ERROR) is EventRow.NOTICE
    assert row(StreamEventType.RETRY, kind="output_limit_recovery") is EventRow.ECHO
    assert row(StreamEventType.RETRY, kind="provider_rate_limit_hold") is EventRow.NOTICE
    assert row(StreamEventType.AGENT_NOTIFICATION, kind="harness_notice") is EventRow.ECHO
    assert row(StreamEventType.AGENT_NOTIFICATION, status="completed") is EventRow.NOTICE
    assert row(StreamEventType.CONFIG_CHANGED) is EventRow.ECHO


def test_rate_limit_hold_renders_as_waiting_text() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.RETRY,
            data={
                "kind": "provider_rate_limit_hold",
                "text": "claude rate-limited until 09:30 (provider asks 6d 1h 45m); checking again in 5m",
            },
        )
    )
    assert rendered is not None
    assert rendered.plain == (
        "claude rate-limited until 09:30 (provider asks 6d 1h 45m); checking again in 5m"
    )
    assert rendered.style == theme.DIM


def test_scrollback_stream_events_render() -> None:
    from zeta.core.session_tree_budget import _window_event_id

    window = "2026-12-14"
    warning = {"metric": "tokens", "threshold_percent": 70, "source_session_id": "root", "source_kind": "foreground"}
    call = ToolCall("contract-1", "future_tool", {"query": "sample"})
    fixtures = {
        StreamEventType.MESSAGE_END: StreamEvent(
            StreamEventType.MESSAGE_END, data={"truncated": True}
        ),
        StreamEventType.RETRY: StreamEvent(
            StreamEventType.RETRY, data={"text": "retrying"}
        ),
        StreamEventType.AGENT_NOTIFICATION: StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data=_notification_payloads()["agent_completion"],
        ),
        StreamEventType.SESSION_TREE_BUDGET_CHANGED: StreamEvent(
            StreamEventType.SESSION_TREE_BUDGET_CHANGED,
            data={
                "transition": "warning", "metric": "tokens",
                "source_session_id": "root", "source_kind": "foreground",
                "session_tree_budget": {
                    "root_session_id": "root", "state": "warning", "warning_percent": 80,
                    "limits": {"requests": 10, "tokens": 10, "provider_turns": 10},
                    "used": {"requests": 1, "tokens": 8, "provider_turns": 1},
                    "remaining": {"requests": 9, "tokens": 2, "provider_turns": 9},
                    "in_flight": 0, "exhausted": [], "updated_at": "2026-12-14T00:00:00.000000Z",
                },
            },
        ),
        StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED: StreamEvent(
            StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED,
            data={
                "transition": "warning", "window_id": window, **warning,
                "event_id": _window_event_id("root", window, "warning", warning),
                "session_tree_budget_window": {
                    "root_session_id": "root", "state": "warning", "kind": "utc_day",
                    "window_id": window, "starts_at": "2026-12-14T00:00:00Z",
                    "ends_at": "2026-12-15T00:00:00Z",
                    "warning_percents": [70, 90], "next_warning_percent": 90,
                    "limits": {"requests": 10, "tokens": 10, "provider_turns": 10},
                    "used": {"requests": 1, "tokens": 8, "provider_turns": 1},
                    "remaining": {"requests": 9, "tokens": 2, "provider_turns": 9},
                    "in_flight": 0, "exhausted": [], "updated_at": "2026-12-14T00:00:00.000000Z",
                },
            },
        ),
        StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED: StreamEvent(
            StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED,
            data={
                "change_id": "a" * 64,
                "state": "active",
                "session_tree_budget": {
                    "root_session_id": "root", "state": "warning", "warning_percent": 80,
                    "limits": {"requests": 10, "tokens": 10, "provider_turns": 10},
                    "used": {"requests": 1, "tokens": 8, "provider_turns": 1},
                    "remaining": {"requests": 9, "tokens": 2, "provider_turns": 9},
                    "in_flight": 0, "exhausted": [], "updated_at": "2026-12-14T00:00:00.000000Z",
                },
                "session_tree_budget_window": None,
            },
        ),
        StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED: StreamEvent(
            StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED,
            data={"items": [{
                "correlation_key": "request", "work": {"kind": "child_run", "id": "root:1"},
                "source": {"notification_id": "completion"},
            }]},
        ),
        StreamEventType.DELIVERY_TOOL_POLICY_CHANGED: StreamEvent(
            StreamEventType.DELIVERY_TOOL_POLICY_CHANGED,
            data={"tools": "base", "approval_mode": "ask", "revision": 1},
        ),
        StreamEventType.SESSION_SETTINGS_CHANGED: StreamEvent(
            StreamEventType.SESSION_SETTINGS_CHANGED, data={"approval_mode": "allow"}
        ),
        StreamEventType.CONFIG_CHANGED: StreamEvent(
            StreamEventType.CONFIG_CHANGED,
            data={"message": "agent profiles changed: added specialist"},
        ),
        StreamEventType.CHILD_MESSAGE_DELIVERED: StreamEvent(
            StreamEventType.CHILD_MESSAGE_DELIVERED,
            data={"agent_instance_id": "root:1", "child_label": "root:1", "preview": "check the retry"},
        ),
        StreamEventType.ACCOUNT_LIMIT: StreamEvent(
            StreamEventType.ACCOUNT_LIMIT,
            data={
                "account": "codex:work",
                "resets_at": "2026-10-27T18:31:48Z",
                "action": "accounts",
            },
        ),
        StreamEventType.ACCOUNT_STATE_UNKNOWN: StreamEvent(
            StreamEventType.ACCOUNT_STATE_UNKNOWN
        ),
        StreamEventType.MODEL_SUCCESSOR: StreamEvent(
            StreamEventType.MODEL_SUCCESSOR,
            data={
                "configured_model": "gpt-5.6-sol", "successor_model": "gpt-6.2-sol", "provider": "codex",
                "source": "settings", "account": "codex:work1",
            },
        ),
        StreamEventType.TOOL_EXECUTION_START: StreamEvent(
            StreamEventType.TOOL_EXECUTION_START, tool_call=call
        ),
        StreamEventType.TOOL_EXECUTION_UPDATE: StreamEvent(
            StreamEventType.TOOL_EXECUTION_UPDATE, delta="output"
        ),
        StreamEventType.TOOL_EXECUTION_END: StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "done"),
        ),
        StreamEventType.ERROR: StreamEvent(
            StreamEventType.ERROR, error=ErrorInfo("backend_error", "failed")
        ),
    }

    assert set(fixtures) == set(STREAM_EVENTS_RENDERED)
    for kind in STREAM_EVENTS_RENDERED:
        rendered = render_event(fixtures[kind])
        assert rendered is not None, kind
        text = terminal_plain(rendered)
        assert "unavailable" not in text.lower(), kind
        if kind is StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED:
            assert f"root budget {window} warning: tokens reached 70% (8/10)" in text
        if kind is StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED:
            assert "root budget replaced: requests 1/10, tokens 8/10, provider turns 1/10" in text


def test_render_event_compacts_tool_call_and_result() -> None:
    call = ToolCall("call-1", "read", {"path": "README.md", "extra": "x"})
    start = render_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    result = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "first line\nsecond line"),
        )
    )

    assert start is not None
    assert "read" in renderable_plain(start)
    assert "README.md" in renderable_plain(start)
    assert result is not None
    assert isinstance(_unfolded(result), Panel)
    assert "read README.md" in renderable_plain(result)


def test_agent_card_labels_staged_agent_send_as_parent_message(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="child")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("check the retry")]),
            MessageOrigin.AGENT_SEND,
        )
    )

    assert read_agent_transcript(store.session_dir) == [
        "parent message: check the retry"
    ]


@pytest.mark.asyncio
async def test_agent_card_transcript_hides_passive_harness_message(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="child")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("visible prompt")]),
            MessageOrigin.USER,
        )
    )
    store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("hidden inbox status")],
                metadata={"zeta_event": "project_inbox_sent_status"},
            ),
            MessageOrigin.HARNESS_NUDGE,
        )
    )
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("visible answer")])
    )

    transcript = read_agent_transcript(store.session_dir)
    control = AgentTranscriptControl()
    activation = control.activate(store.session_dir)
    assert activation is not None
    await await_or_fail(activation, what="child transcript activation")
    rendered = Text.from_ansi(control.transcript.render(120)).plain

    assert any("visible prompt" in line for line in transcript)
    assert any("visible answer" in line for line in transcript)
    assert all("hidden inbox status" not in line for line in transcript)
    assert "visible prompt" in rendered
    assert "visible answer" in rendered
    assert "hidden inbox status" not in rendered


def test_agent_notification_renders_one_compact_receipt_line() -> None:
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "background_owner": "background_macro",
            "description": "inspect repository",
            "status": "completed",
            "text": "full child result that belongs in the child transcript",
            "child_session_path": "/tmp/child-session",
            "stats": {"elapsed": 242.0, "turns_used": 12},
        },
    )

    rendered = render_event(event)

    assert rendered is not None
    assert rendered.plain == "⏺ inspect repository · completed · 12 turns · 4m02s"
    assert "full child result" not in rendered.plain
    assert "/tmp/child-session" not in rendered.plain


def _agent_notification_event() -> StreamEvent:
    return StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "background_owner": "background_macro",
            "description": "inspect repository",
            "status": "completed",
            "text": "ignored",
            "stats": {"elapsed": 1.0, "turns_used": 1},
        },
    )


def _render_notification_transcript(
    *, preceding_blank: bool = False, receipts: int = 1, tool_card: bool = False
) -> str:
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: transcript.append(renderable) if renderable else None,
    )
    presenter.print_unit(Text("pr link"))
    if preceding_blank:
        presenter.append_blank()
    if tool_card:
        call = ToolCall("read-1", "read", {"path": "README.md"})
        presenter.print_unit(
            render_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=call,
                    tool_result=ToolResult(call.id, "file contents"),
                )
            )
        )
    for _ in range(receipts):
        presenter.print_unit(
            render_event(_agent_notification_event()), blank_before=True
        )
    return Text.from_ansi(transcript.render(120)).plain


def test_agent_notification_adds_one_blank_line_before_receipt() -> None:
    assert _render_notification_transcript() == (
        "pr link\n\n⏺ inspect repository · completed · 1 turn · 1.0s"
    )


def test_agent_notification_does_not_double_existing_blank_line() -> None:
    assert _render_notification_transcript(preceding_blank=True) == (
        "pr link\n\n⏺ inspect repository · completed · 1 turn · 1.0s"
    )


def test_first_agent_notification_has_no_leading_blank_line() -> None:
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: transcript.append(renderable) if renderable else None,
    )

    presenter.print_unit(render_event(_agent_notification_event()), blank_before=True)

    assert Text.from_ansi(transcript.render(120)).plain == (
        "⏺ inspect repository · completed · 1 turn · 1.0s"
    )


def test_consecutive_agent_notifications_have_one_blank_line_between_receipts() -> None:
    assert _render_notification_transcript(receipts=2) == (
        "pr link\n\n"
        "⏺ inspect repository · completed · 1 turn · 1.0s\n\n"
        "⏺ inspect repository · completed · 1 turn · 1.0s"
    )


def test_tool_card_then_agent_notification_has_one_blank_line() -> None:
    rendered = _render_notification_transcript(tool_card=True)

    assert "read README.md" in rendered
    assert "\n\n⏺ inspect repository · completed · 1 turn · 1.0s" in rendered


@pytest.mark.parametrize("status", ["error", "canceled"])
def test_agent_notification_failures_show_bounded_reason(
    status: str,
) -> None:
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "background_owner": "background_macro",
            "description": "inspect repository",
            "status": status,
            "text": "reason " + "x" * 200,
            "child_session_path": "/tmp/child-session",
        },
    )

    rendered = render_event(event)

    assert rendered is not None
    # A requested cancel is not an error; only a failure is red.
    assert rendered.style == (theme.ERROR if status == "error" else theme.RECEIPT)
    assert rendered.plain.startswith(
        f"⏺ inspect repository · {'failed' if status == 'error' else status}"
    )
    assert "reason" in rendered.plain
    assert len(rendered.plain) < 150


def test_agent_notification_name_stays_on_one_terminal_row() -> None:
    event = StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "background_owner": "background_macro",
            "description": "inspect " + "repository " * 30,
            "status": "completed",
            "text": "ignored",
            "child_session_path": "/tmp/child-session",
            "stats": {"elapsed": 1.0, "turns_used": 1},
        },
    )
    rendered = render_event(event)
    assert rendered is not None

    output = StringIO()
    _test_console(output, width=80).print(rendered)
    lines = Text.from_ansi(output.getvalue()).plain.splitlines()
    assert len(lines) == 1
    assert "... · completed" in lines[0]


@pytest.mark.parametrize(
    "control",
    [
        "\x1b[31m",
        "\x1b[2J",
        "\x9b31m",
        "\x1b]8;;https://example.com\x07",
        "\x00\x07",
    ],
)
def test_agent_notification_strips_all_child_terminal_controls(control: str) -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "background_owner": "background_macro",
                "description": f"inspect {control} repository",
                "status": "error",
                "text": f"reason {control} details",
            },
        )
    )

    assert rendered is not None
    output = StringIO()
    Console(
        file=output,
        force_terminal=True,
        color_system=None,
        no_color=True,
        width=120,
    ).print(rendered)
    terminal_bytes = output.getvalue().encode()

    assert b"\x1b" not in terminal_bytes
    assert all(byte >= 0x20 or byte == 0x0A for byte in terminal_bytes)


def test_agent_notification_wide_name_reserves_status_and_stats() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "background_owner": "background_macro",
                "description": "界" * 100,
                "status": "completed",
                "text": "ignored",
                "stats": {"elapsed": 1.0, "turns_used": 2},
            },
        )
    )

    assert rendered is not None
    assert "completed · 2 turns · 1.0s" in rendered.plain
    assert cell_len(rendered.plain) <= 78


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (59.94, "59.9s"),
        (59.96, "1m00s"),
        (3599, "59m59s"),
        (3600, "1h00m"),
        (3661, "1h01m"),
    ],
)
def test_agent_notification_elapsed_normalizes_after_rounding(
    elapsed: float, expected: str
) -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "background_owner": "background_macro",
                "description": "inspect repository",
                "status": "completed",
                "text": "ignored",
                "stats": {"elapsed": elapsed, "turns_used": 1},
            },
        )
    )

    assert rendered is not None
    assert expected in rendered.plain


@pytest.mark.parametrize(
    ("status", "stats"),
    [
        ("completed", {"error": True, "canceled": False}),
        ("completed", {"error": False, "canceled": True}),
        ("error", {"error": False, "canceled": False}),
        ("canceled", {"error": False, "canceled": False}),
        ("error", {"error": True, "canceled": True}),
        ("canceled", {"error": True, "canceled": True}),
    ],
)
def test_agent_notification_conflicting_state_fails_closed(
    status: str, stats: dict[str, bool]
) -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "background_owner": "background_macro",
                "description": "inspect repository",
                "status": status,
                "text": "child reason",
                "stats": stats,
            },
        )
    )

    assert rendered is not None
    assert rendered.style == theme.ERROR
    assert rendered.plain.startswith("⏺ inspect repository · failed")
    assert "reason: conflicting completion state" in rendered.plain


def test_agent_notification_omits_missing_stats() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "background_owner": "background_macro",
                "description": "inspect repository",
                "status": "completed",
                "text": "ignored",
                "child_session_path": "/tmp/child-session",
            },
        )
    )

    assert rendered is not None
    assert rendered.plain == "⏺ inspect repository · completed"


@pytest.mark.parametrize(
    ("path", "language"),
    [("main.py", "python"), ("app.TS", "typescript"), ("notes.unknown", "text")],
)
def test_tool_card_language_inference_is_extension_owned(
    path: str, language: str
) -> None:
    assert infer_language(path) == language


def test_read_card_highlights_content_and_shows_line_range() -> None:
    call = ToolCall("read-card", "READ", {"path": "src/example.py", "offset": 4})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "def run():\n    return 1\n    pass"),
        )
    )

    assert rendered is not None
    assert "src/example.py" in renderable_plain(rendered)
    assert "lines 5-7" in renderable_plain(rendered)
    assert any(isinstance(item, Syntax) for item in _unfolded(rendered).renderable.renderables)
    output = StringIO()
    _test_console(output).print(_unfolded(rendered))
    assert not _contains_background_sgr(output.getvalue())


@pytest.mark.parametrize(
    ("path", "lexer"),
    [("src/example.py", "Python"), ("src/example.ts", "TypeScript")],
)
def test_read_card_uses_the_path_lexer(path: str, lexer: str) -> None:
    call = ToolCall("read-lexer", "read", {"path": path})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "const value = 1\nconst other = 2\nother"),
        )
    )

    assert rendered is not None
    syntax = next(
        item for item in _unfolded(rendered).renderable.renderables if isinstance(item, Syntax)
    )
    assert syntax.lexer.name == lexer


def test_read_card_uses_no_background_with_custom_code_palette() -> None:
    original = theme.active_palette()
    theme.set_active_palette(replace(original, code_bg="#123456"))
    try:
        call = ToolCall("read-palette", "read", {"path": "example.py"})
        rendered = render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(
                    call.id, "print('hi')\nprint('there')\nprint('ok')"
                ),
            )
        )
        assert rendered is not None
        output = StringIO()
        _test_console(output).print(_unfolded(rendered))
        assert not _contains_background_sgr(output.getvalue())
        assert render_code("print('hi')", "python").background_color == "#123456"
    finally:
        theme.set_active_palette(original)


def test_read_card_bounds_long_lines_before_syntax_rendering() -> None:
    call = ToolCall("read-wide", "read", {"path": "wide.py"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "x" * 100_000),
        )
    )

    assert rendered is not None
    syntax = next(
        item for item in _unfolded(rendered).renderable.renderables if isinstance(item, Syntax)
    )
    assert syntax.code == "x" * MAX_CARD_COLUMNS


def test_read_card_handles_the_builtin_image_result_shape() -> None:
    call = ToolCall("read-image", "read", {"path": "plot.png"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "filename=plot.png bytes=70 format=png",
                content_blocks=[
                    {
                        "type": "text",
                        "text": "filename=plot.png bytes=70 format=png",
                        "truncated": False,
                        "full_size": 37,
                    },
                    {
                        "type": "image",
                        "data": base64.b64encode(PNG).decode("ascii"),
                        "mimeType": "image/png",
                        "path": "plot.png",
                        "size": 70,
                    },
                ],
                structured_content={
                    "path": "plot.png",
                    "filename": "plot.png",
                    "bytes": 70,
                    "format": "png",
                },
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "filename=plot.png bytes=70 format=png" in plain
    assert "[image block]" not in plain


def test_per_tool_cards_start_folded_and_toggle_their_body() -> None:
    call = ToolCall("read-toggle", "read", {"path": "example.py"})
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    end = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "line-0\nline-1\nline-2"),
    )
    transcript = TranscriptWidget()
    transcript.start_tool(call.id, call, render_event(start))
    transcript.finish_tool(call.id, render_event(end), end)

    collapsed = Text.from_ansi(transcript.render(120)).plain
    assert collapsed == "⏺ read example.py · lines 1-3"
    transcript.create_content(120, 40)
    assert transcript.toggle_fold_in_view()
    expanded = Text.from_ansi(transcript.render(120)).plain
    assert "line-0" in expanded
    assert "expand: ctrl+x ctrl+o" not in expanded
    assert "collapse: ctrl+x ctrl+o" not in expanded
    transcript.create_content(120, 40)
    assert transcript.toggle_fold_in_view()
    assert "line-0" not in Text.from_ansi(transcript.render(120)).plain


@pytest.mark.parametrize(
    ("tool_name", "arguments", "content"),
    [
        ("bash", {"cmd": "printf output"}, "bash output"),
        ("mystery", {"value": "kept"}, "generic output"),
    ],
)
def test_bash_and_unknown_cards_start_folded_and_toggle(
    tool_name: str, arguments: dict[str, str], content: str
) -> None:
    call = ToolCall(f"{tool_name}-toggle", tool_name, arguments)
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    end = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, content),
    )
    transcript = TranscriptWidget()
    transcript.start_tool(call.id, call, render_event(start))
    transcript.finish_tool(call.id, render_event(end), end)

    collapsed = Text.from_ansi(transcript.render(120)).plain
    assert content not in collapsed
    assert len(collapsed.splitlines()) == 1
    transcript.create_content(120, 40)
    assert transcript.toggle_fold_in_view()
    expanded = Text.from_ansi(transcript.render(120)).plain
    assert content in expanded
    assert "expand: ctrl+x ctrl+o" not in expanded
    assert "collapse: ctrl+x ctrl+o" not in expanded


def test_short_read_card_toggles_to_a_highlighted_body() -> None:
    call = ToolCall("read-short-toggle", "read", {"path": "example.py"})
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    end = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "return 1\nreturn 2"),
    )
    transcript = TranscriptWidget()
    transcript.start_tool(call.id, call, render_event(start))
    transcript.finish_tool(call.id, render_event(end), end)

    assert "return 1" not in Text.from_ansi(transcript.render(120)).plain
    transcript.create_content(120, 40)
    assert transcript.toggle_fold_in_view()
    expanded = Text.from_ansi(transcript.render(120)).plain
    assert "return 1" in expanded
    unit = next(iter(transcript._card_units.values()))
    children = getattr(unit.renderable.full.renderable, "renderables", ())
    assert any(isinstance(child, Syntax) for child in children)


def test_read_card_truncates_at_the_shared_line_budget() -> None:
    call = ToolCall("read-long-card", "read", {"path": "new.py"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "\n".join(f"line-{i}" for i in range(20))),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "line-14" in plain
    assert "line-15" not in plain
    assert "… +5 lines" in plain


def test_edit_card_renders_colored_unified_diff_without_background() -> None:
    call = ToolCall(
        "edit-card",
        "EDIT",
        {"path": "src/example.py", "old_string": "return 1", "new_string": "return 2"},
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "-return 1" in plain
    assert "+return 2" in plain
    spans = renderable_spans(rendered)
    assert any(theme.DIFF_REMOVE in str(span.style) for span in spans)
    assert any(theme.DIFF_ADD in str(span.style) for span in spans)
    output = StringIO()
    _test_console(output).print(_unfolded(rendered))
    assert not _contains_background_sgr(output.getvalue())


def test_edit_card_shows_each_batch_replacement() -> None:
    call = ToolCall(
        "edit-batch-card",
        "edit",
        {
            "path": "src/example.py",
            "edits": [
                {"old_string": "alpha", "new_string": "one"},
                {"old_string": "beta", "new_string": "two"},
            ],
        },
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "replacement 1" in plain and "replacement 2" in plain
    assert "-alpha" in plain and "+one" in plain
    assert "-beta" in plain and "+two" in plain


def test_edit_card_finds_a_late_change_before_capping_the_diff() -> None:
    old = "\n".join(f"line-{index}" for index in range(30))
    new = old.replace("line-29", "changed-29")
    call = ToolCall(
        "edit-late-change",
        "edit",
        {"path": "src/example.py", "old_string": old, "new_string": new},
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "-line-29" in plain
    assert "+changed-29" in plain


@pytest.mark.parametrize("changed_line", [1, 149])
def test_edit_card_shows_no_old_string_line_numbers(changed_line: int) -> None:
    # old_string starts anywhere in the file, so its own line numbers are not file lines.
    old = "\n".join(f"line-{index}" for index in range(200))
    new_lines = old.splitlines()
    new_lines[changed_line] = "changed"
    call = ToolCall(
        f"edit-coordinate-{changed_line}",
        "edit",
        {
            "path": "src/example.py",
            "old_string": old,
            "new_string": "\n".join(new_lines),
        },
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert f"-line-{changed_line}" in plain and "+changed" in plain
    assert re.search(r"@@ -\d", plain) is None, f"the edit card shows old_string line numbers:\n{plain}"


def _edit_line_card_texts(old: str, new: str, start_line: int) -> list[str]:
    """The live folded, live open, and replayed open edit card, as plain text."""
    call = ToolCall("edit-line", "edit", {"path": "src/zeta/tui/user.py", "old_string": old, "new_string": new})
    structured = {"path": "/repo/src/zeta/tui/user.py", "bytes_before": 1, "bytes_after": 1,
                  "sha256_after": "0" * 64, "start_line": start_line}
    result = ToolResult(call.id, "edited", structured_content=structured)
    live = render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result))
    units: list[object] = []
    tool_calls: dict[str, ToolCall] = {}
    stored = [Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
              Message(MessageRole.TOOL_RESULT, [], tool_result=result)]
    for message in stored:
        render_replayed_message(Message.from_dict(message.to_dict()), presenter=SimpleNamespace(render_event=render_event),
                                print_unit=units.append, tool_calls=tool_calls, entry_id=None)
    assert live is not None and len(units) == 1
    return [renderable_plain(live), renderable_plain(_unfolded(live)), renderable_plain(_unfolded(units[0]))]


@pytest.mark.parametrize(
    ("changed", "title"),
    [
        ({3: "value_3 = compute(30)"}, "edit src/zeta/tui/user.py:120 · diff"),
        # Two hunks: the title spans the first through the last changed line.
        ({3: "value_3 = compute(30)", 11: "value_11 = compute(110)"}, "edit src/zeta/tui/user.py:120-128 · diff"),
    ],
)
def test_edit_card_title_names_the_changed_file_lines(changed: dict[int, str], title: str) -> None:
    old_lines = [f"value_{index} = compute({index})" for index in range(20)]
    new_lines = [changed.get(index, line) for index, line in enumerate(old_lines)]
    texts = _edit_line_card_texts("\n".join(old_lines), "\n".join(new_lines), start_line=117)
    for text in texts:
        rows = [row.strip("│ ") for row in text.splitlines()]
        assert title in rows, f"the edit card title has no file line range:\n{text}"
        assert not any(row.startswith(("--- ", "+++ ")) for row in rows), f"the edit card repeats the file name:\n{text}"
    assert texts[1] == texts[2], "replay renders a different edit card than the live run"


def test_edit_card_without_a_start_line_keeps_the_bare_path() -> None:
    texts = _edit_line_card_texts("a\nb", "a\nB", start_line=0)
    assert all("edit src/zeta/tui/user.py · diff" in text for text in texts)


def test_edit_card_names_the_line_before_a_deletion_at_end_of_file() -> None:
    # Deleting the last line leaves no line 6; the title names line 5, where the deletion is.
    texts = _edit_line_card_texts("x\na", "x", start_line=5)
    assert all("edit src/zeta/tui/user.py:5 · diff" in text for text in texts)


def test_edit_card_omits_identical_input_diff() -> None:
    call = ToolCall(
        "edit-identical",
        "edit",
        {"path": "src/example.py", "old_string": "same", "new_string": "same"},
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    assert " · diff" not in renderable_plain(rendered)


def test_write_card_uses_all_additions_without_rereading() -> None:
    call = ToolCall("write-card", "write", {"path": "new.py", "content": "print(1)"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "wrote new.py"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "+print(1)" in plain
    assert "new file · pre-image unavailable" in plain
    assert "--- /dev/null" in plain
    output = StringIO()
    _test_console(output).print(_unfolded(rendered))
    assert not _contains_background_sgr(output.getvalue())


def test_write_card_labels_an_overwrite_without_a_new_file_header() -> None:
    call = ToolCall("write-overwrite", "write", {"path": "old.py", "content": "print(2)"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "wrote 8 bytes to old.py",
                structured_content={"was_created": False, "was_overwritten": True},
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "+print(2)" in plain
    assert "overwritten · pre-image unavailable" in plain
    assert "new file" not in plain
    assert "/dev/null" not in plain


@pytest.mark.parametrize(
    ("old", "new", "omitted"),
    [
        ("a\nb\nc\n", "a\nB\nc\n", False),
        ("l0\nl1\nl2\nl3\nl4", "l0\nl1\nX\nl3\nl4", False),
        (
            "\n".join(f"l{i}" for i in range(20)),
            "\n".join("X" if i == 1 else f"l{i}" for i in range(20)),
            True,
        ),
    ],
)
def test_edit_card_marks_trailing_lines_only_when_omitted(
    old: str, new: str, omitted: bool
) -> None:
    call = ToolCall(
        "edit-trailing", "edit", {"path": "f.py", "old_string": old, "new_string": new}
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert " · diff" in plain
    assert ("unchanged lines omitted" in plain) is omitted


@pytest.mark.parametrize(
    "arguments",
    [
        {"old_string": "x" * 300 + "a", "new_string": "x" * 300 + "b"},
        {"old_string": "x" * 300 + "a\nq\n", "new_string": "x" * 300 + "b\nq\n"},
        {"edits": [{"old_string": "x" * 300 + "a", "new_string": "x" * 300 + "b"}]},
    ],
)
def test_edit_card_notes_a_change_past_the_column_limit(
    arguments: dict[str, object],
) -> None:
    call = ToolCall("edit-wide", "edit", {"path": "f.py", **arguments})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "edited"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert " · diff" in plain
    assert "change past column 240" in plain
    assert "unchanged lines omitted" not in plain


def test_diff_card_truncates_at_the_shared_line_budget() -> None:
    call = ToolCall(
        "write-long",
        "write",
        {"path": "new.txt", "content": "\n".join(f"line-{i}" for i in range(30))},
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "wrote new.txt"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "+line-11" in plain
    assert "+line-12" not in plain
    assert "… +18 diff lines" in plain


def test_list_attention_tool_result_renders_owner_and_age() -> None:
    call = ToolCall("attention-list", "list_attention", {})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "abc [decision, 4m] Choose a path (session-1)",
                structured_content={
                    "items": [
                        {
                            "id": "abc",
                            "kind": "decision",
                            "title": "Choose a path",
                            "age": "4m",
                            "created_at": "2026-11-16T12:00:00Z",
                            "owning_session": "session-1",
                        }
                    ],
                    "total": 1,
                },
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "Choose a path" in plain
    assert "4m" in plain
    assert "session-1" in plain


def test_unknown_tool_keeps_the_generic_fallback_card() -> None:
    call = ToolCall("unknown-card", "mystery", {"value": "kept"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "generic output"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "mystery" in plain
    assert "value=kept" in plain
    assert "generic output" in plain


def test_render_event_shows_tool_output_update() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_UPDATE,
            delta="hello\n",
            data={"stream": "stdout"},
        )
    )

    assert rendered is not None
    assert rendered.plain == "  ↳ [stdout] hello\n"


def test_transcript_follows_tail_until_scrolled_up() -> None:
    transcript = TranscriptWidget()
    for index in range(8):
        transcript.append(Text(f"line {index}"))

    transcript.create_content(80, 3)
    assert transcript.follow_tail
    tail_offset = transcript.scroll_offset

    transcript.append(Text("new tail"))
    transcript.create_content(80, 3)
    assert transcript.follow_tail
    assert transcript.scroll_offset == tail_offset + 1

    transcript.page_up()
    held_offset = transcript.scroll_offset
    assert not transcript.follow_tail
    transcript.append(Text("while scrolled"))
    transcript.create_content(80, 3)
    assert transcript.scroll_offset == held_offset
    assert not transcript.follow_tail

    transcript.page_down()
    transcript.page_down()
    transcript.create_content(80, 3)
    assert transcript.follow_tail
    assert transcript.scroll_offset == len(transcript.lines(80)) - 3


def test_transcript_search_highlights_matches_and_wraps() -> None:
    transcript = TranscriptWidget()
    transcript.append(Text("alpha target"))
    transcript.append(Text("target between"))
    transcript.append(Text("omega target"))
    transcript.create_content(80, 2)

    transcript.begin_search()
    transcript.update_search("target")
    assert transcript.search_status() == (1, 3)
    assert "target" in Text.from_ansi(transcript.render(80)).plain
    assert "\x1b[" in transcript.render(80)

    assert transcript.next_search_match()
    assert transcript.search_status() == (2, 3)
    assert transcript.next_search_match()
    assert transcript.search_status() == (3, 3)
    assert transcript.next_search_match()
    assert transcript.search_status() == (1, 3)
    assert transcript.previous_search_match()
    assert transcript.search_status() == (3, 3)

    transcript.end_search()
    assert transcript.search_status() is None
    assert "\x1b[" not in transcript.render(80)


def test_transcript_search_resize_back_refreshes_current_match_style() -> None:
    def match_styles(content: UIContent) -> tuple[str, str]:
        first, second = (
            next(
                style for style, text in content.get_line(line) if text == "t" and style
            )
            for line in (1, 2)
        )
        return first, second

    transcript = TranscriptWidget()
    transcript.append(Text("first target"))
    transcript.append(Text("second target"))
    transcript.begin_search()
    transcript.update_search("target")

    initial = transcript.create_content(60, 3)
    initial_styles = match_styles(initial)

    transcript.create_content(30, 3)
    assert transcript.next_search_match()
    assert transcript.search_status() == (2, 2)

    resized = transcript.create_content(60, 3)
    resized_styles = match_styles(resized)

    assert resized_styles == initial_styles[::-1]


def test_transcript_search_stays_anchored_at_the_tail_until_closed() -> None:
    transcript = TranscriptWidget()
    for index in range(20):
        transcript.append(Text(f"line {index}"))
    transcript.create_content(80, 3)

    transcript.begin_search()
    transcript.update_search("line 19")
    transcript.create_content(80, 3)

    assert not transcript.follow_tail
    assert transcript.position_indicator() == "line 18/20"

    transcript.append(Text("new tail"))
    transcript.create_content(80, 3)
    assert not transcript.follow_tail
    assert transcript.scroll_offset == 17

    transcript.end_search()
    assert not transcript.follow_tail


def test_transcript_membership_indexes_match_public_mutations() -> None:
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: transcript.append(renderable) if renderable else None,
    )

    def assert_indexes_match() -> None:
        assert transcript._unit_set == {
            unit for unit in transcript._units if unit is not None
        }
        assert transcript._user_unit_set == set(transcript._user_units)
        assert set(transcript._user_units) <= transcript._unit_set

    first = presenter.print_unit(Text("first"))
    assert first is not None
    assert_indexes_match()
    presenter.append_blank()
    assert_indexes_match()
    transcript.mark_user(first)
    transcript.mark_user(first)
    transcript.mark_user(None)
    assert_indexes_match()
    transcript.replace(first, Text("replaced"))
    assert_indexes_match()

    missing = first
    transcript.remove(first)
    assert_indexes_match()
    transcript.mark_user(missing)
    transcript.replace(missing, Text("replacement for missing"))
    assert_indexes_match()

    leading_blank = transcript._units[0]
    assert leading_blank is not None and leading_blank.value is None
    replacement = transcript._units[-1]
    assert replacement is not None
    transcript.remove(replacement, leading_blank=True)
    assert_indexes_match()

    duplicate = transcript.append(Text("duplicate"))
    transcript._units.append(duplicate)
    assert_indexes_match()
    transcript.remove(duplicate)
    assert duplicate in transcript._unit_set
    assert_indexes_match()
    transcript.remove(duplicate)
    assert_indexes_match()

    transcript.append(Text("prose"))
    active = ToolCall("active-index", "read", {})
    background = ToolCall("background-index", "agent", {})
    transcript.start_tool(active.id, active, Text("active"))
    active_unit = transcript._units[-1]
    assert active_unit is not None
    transcript.mark_user(active_unit)
    transcript.start_tool(background.id, background, Text("background"))
    transcript.mark_tool_background(background.id)
    assert_indexes_match()
    transcript.discard_tools()
    assert_indexes_match()
    assert Text.from_ansi(transcript.render(80)).plain == "prose\nbackground"

    surviving_user = transcript.append(Text("surviving user"))
    transcript.mark_user(surviving_user)
    assert_indexes_match()
    transcript.clear()
    assert_indexes_match()


@pytest.mark.asyncio
async def test_transcript_membership_indexes_match_replayed_app(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("persisted user")]),
            MessageOrigin.USER,
        )
    )
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("persisted assistant")])
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    def assert_indexes_match() -> None:
        transcript = app._transcript
        assert transcript._unit_set == {
            unit for unit in transcript._units if unit is not None
        }
        assert transcript._user_unit_set == set(transcript._user_units)
        assert set(transcript._user_units) <= transcript._unit_set

    try:
        async with owned_app(app):
            await app._rebuild_transcript_async()
            assert_indexes_match()
            app._presenter.print_unit(Text("reloaded"))
            assert_indexes_match()
            await app._rebuild_transcript_async()
            assert_indexes_match()
    finally:
        await app.loop.close()
        store.close()


def test_transcript_mark_user_does_not_scan_units() -> None:
    class MembershipProbe(list[object]):
        contains_calls = 0

        def __contains__(self, value: object) -> bool:
            self.contains_calls += 1
            return super().__contains__(value)

    transcript = TranscriptWidget()
    user = transcript.append(Text("user"))
    transcript.append(Text("other"))
    transcript._units = MembershipProbe(transcript._units)

    transcript.mark_user(user)

    assert transcript._units.contains_calls == 0
    assert transcript._user_units == [user]


def test_transcript_user_jumps_skip_non_user_units() -> None:
    transcript = TranscriptWidget()
    first_user = transcript.append(Text("first user"))
    transcript.mark_user(first_user)
    transcript.append(Text("tool receipt"))
    transcript.append(Text("assistant thought"))
    second_user = transcript.append(Text("second user"))
    transcript.mark_user(second_user)
    transcript.append(Text("assistant answer"))
    transcript.create_content(80, 2)
    transcript._set_scroll_offset(0)

    assert transcript.next_user_message()
    assert transcript.scroll_offset == 3
    assert transcript.previous_user_message()
    assert transcript.scroll_offset == 0
    assert not transcript.previous_user_message()


def test_transcript_user_jump_targets_only_the_start_of_each_message() -> None:
    transcript = TranscriptWidget()
    first = transcript.append(Text("first\ncontinuation\nlast"))
    transcript.mark_user(first)
    transcript.append(Text("assistant"))
    second = transcript.append(Text("second"))
    transcript.mark_user(second)
    transcript.create_content(80, 1)
    transcript._set_scroll_offset(0)

    assert transcript.next_user_message()
    assert transcript.scroll_offset == 4
    assert transcript.previous_user_message()
    assert transcript.scroll_offset == 0


def test_transcript_position_indicator_hides_at_pinned_tail() -> None:
    transcript = TranscriptWidget()
    for index in range(8):
        transcript.append(Text(f"line {index}"))
    transcript.create_content(80, 3)

    assert transcript.position_indicator() is None
    transcript._set_scroll_offset(0)
    assert transcript.position_indicator() == "line 1/8"
    transcript._set_scroll_offset(4)
    assert transcript.position_indicator() == "line 5/8"
    transcript._set_scroll_offset(5)
    assert transcript.position_indicator() is None


def test_transcript_paging_reuses_rendered_content_for_large_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript = TranscriptWidget()
    for index in range(2_000):
        transcript.append(Text(f"line {index}"))
    transcript.create_content(80, 20)

    calls = 0
    original_render = transcript.render

    def counted_render(width: int) -> str:
        nonlocal calls
        calls += 1
        return original_render(width)

    monkeypatch.setattr(transcript, "render", counted_render)
    for _ in range(100):
        transcript.page_up()
        transcript.create_content(80, 20)
    assert calls == 0


def test_transcript_paging_reuses_locations_by_width_and_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript = TranscriptWidget()
    for index in range(2_000):
        transcript.append(Text(f"line {index}"))
    transcript.create_content(80, 20)

    calls = 0
    original_compute = transcript._compute_locations

    def counted_compute(width: int) -> list[tuple[object, int]]:
        nonlocal calls
        calls += 1
        return original_compute(width)  # type: ignore[return-value]

    monkeypatch.setattr(transcript, "_compute_locations", counted_compute)
    for _ in range(100):
        transcript.page_up()
        transcript.create_content(80, 20)
    assert calls == 0

    transcript.create_content(40, 20)
    assert calls == 0
    transcript.append(Text("new line"))
    transcript.create_content(40, 20)
    assert calls == 0


def test_transcript_locations_cache_is_bounded_by_width() -> None:
    transcript = TranscriptWidget()
    transcript.append(Text("line"))

    for width in range(40, 141):
        transcript._locations(width)

    assert len(transcript._locations_cache) == 3


def test_transcript_resize_preserves_anchor_and_tail_reentry() -> None:
    transcript = TranscriptWidget()
    for index in range(8):
        transcript.append(Text(f"item-{index} abcdefgh"))

    transcript.create_content(20, 3)
    transcript.page_up()
    transcript.create_content(20, 3)
    wide_anchor = transcript._line_locations[transcript.scroll_offset][0]
    transcript.create_content(10, 3)
    assert transcript._line_locations[transcript.scroll_offset][0] is wide_anchor
    assert not transcript.follow_tail

    transcript = TranscriptWidget()
    for index in range(8):
        transcript.append(Text(f"item-{index} abcdefgh"))
    transcript.create_content(10, 3)
    transcript.page_up()
    transcript.create_content(10, 3)
    transcript.create_content(20, 3)
    assert transcript.follow_tail
    transcript.append(Text("new tail"))
    transcript.create_content(20, 3)
    assert transcript.scroll_offset == len(transcript._parsed_lines(20)) - 3


def test_transcript_resize_preserves_offset_in_long_wrapped_unit() -> None:
    source = " ".join(f"token-{index:03}" for index in range(500))
    transcript = TranscriptWidget()
    transcript.append(Text(source))

    transcript.create_content(80, 3)
    transcript.page_up()
    transcript.create_content(80, 3)
    wide_line = transcript.lines(80)[transcript.scroll_offset]
    anchor_offset = source.index(transcript._strip_padding(wide_line))

    transcript.create_content(20, 3)
    narrow_line = transcript.lines(20)[transcript.scroll_offset]
    mapped_offset = source.index(transcript._strip_padding(narrow_line))

    assert mapped_offset == anchor_offset
    assert not transcript.follow_tail


def test_transcript_resize_round_trip_preserves_canonical_token() -> None:
    source = " ".join(f"token-{index:03}" for index in range(500))
    transcript = TranscriptWidget()
    transcript.append(Text(source))
    transcript.create_content(20, 3)
    for _ in range(10):
        transcript.scroll_up()
    transcript.create_content(20, 3)
    initial_token = transcript.lines(20)[transcript.scroll_offset].strip().split()[0]

    transcript.create_content(80, 3)
    transcript.create_content(20, 3)

    round_trip_token = transcript.lines(20)[transcript.scroll_offset].strip().split()[0]
    assert round_trip_token == initial_token
    assert not transcript.follow_tail


def test_transcript_resize_cycles_have_zero_anchor_drift() -> None:
    source = " ".join(f"token-{index:03}" for index in range(500))
    transcript = TranscriptWidget()
    transcript.append(Text(source))
    transcript.create_content(20, 3)
    for _ in range(10):
        transcript.scroll_up()
    transcript.create_content(20, 3)
    initial_anchor = transcript._anchor

    for _ in range(3):
        transcript.create_content(80, 3)
        transcript.create_content(20, 3)
        assert transcript._anchor == initial_anchor
        assert transcript._line_locations[transcript.scroll_offset] == initial_anchor


def test_transcript_same_width_repaint_preserves_blank_anchor() -> None:
    transcript = TranscriptWidget()
    for index in range(20):
        transcript.append(Text(f"line-{index}"))
        transcript.append_blank()

    transcript.create_content(80, 3)
    transcript._set_scroll_offset(33)
    initial_anchor = transcript._anchor
    assert initial_anchor is not None
    assert initial_anchor[0] is not None
    assert initial_anchor[0].value is None

    transcript.create_content(80, 3)

    assert transcript.scroll_offset == 33
    assert transcript._line_locations[transcript.scroll_offset] == initial_anchor


def test_transcript_resize_cycles_preserve_blank_anchor() -> None:
    transcript = TranscriptWidget()
    for index in range(20):
        transcript.append(Text(f"line-{index} " + "x" * 40))
        transcript.append_blank()

    transcript.create_content(80, 3)
    transcript._set_scroll_offset(33)
    initial_anchor = transcript._anchor
    assert initial_anchor is not None
    assert initial_anchor[0] is not None
    assert initial_anchor[0].value is None

    for width in (20, 80, 20, 80):
        transcript.create_content(width, 3)
        assert transcript._anchor == initial_anchor
        assert transcript._line_locations[transcript.scroll_offset] == initial_anchor


def test_transcript_resize_preserves_anchor_in_unbroken_unit() -> None:
    source = "".join(f"{index:03}" for index in range(500))
    transcript = TranscriptWidget()
    transcript.append(Text(source))
    transcript.create_content(20, 3)
    for _ in range(10):
        transcript.scroll_up()
    transcript.create_content(20, 3)
    initial_anchor = transcript._anchor

    assert len(transcript.units) == 1
    assert len(transcript.lines(20)) > 10
    for width in (80, 20, 80, 20, 80, 20):
        transcript.create_content(width, 3)

    assert transcript._anchor == initial_anchor
    assert transcript._line_locations[transcript.scroll_offset] == initial_anchor


def test_transcript_completion_swap_preserves_scrolled_anchor() -> None:
    source = "\n".join(f"token-{index:03}" for index in range(200))
    transcript = TranscriptWidget()
    unit = transcript.append(Text(source))

    transcript.create_content(30, 5)
    transcript._set_scroll_offset(65)
    transcript.create_content(30, 5)
    assert (
        Text.from_ansi(transcript.lines(30)[transcript.scroll_offset]).plain
        == "token-065"
    )

    transcript.replace(unit, render_markdown(source))
    transcript.create_content(30, 5)
    visible = transcript.lines(30)[
        transcript.scroll_offset : transcript.scroll_offset + 5
    ]

    assert "token-065" in " ".join(Text.from_ansi(line).plain for line in visible)
    assert transcript._line_locations[transcript.scroll_offset][0] is unit


def _render_layout(
    session: FullScreenPromptSession, mouse_handlers: MouseHandlers
) -> None:
    """Lay the full-screen tree out over an 80x24 terminal."""

    session.layout.update_parents_relations()
    session.layout.container.write_to_screen(
        Screen(),
        mouse_handlers,
        WritePosition(xpos=0, ypos=0, width=80, height=24),
        "",
        False,
        None,
    )


def _wheel(event_type: MouseEventType, *, x: int, y: int) -> MouseEvent:
    return MouseEvent(
        position=Point(x=x, y=y),
        event_type=event_type,
        button=MouseButton.NONE,
        modifiers=frozenset(),
    )


def test_full_screen_session_enables_mouse_reporting(tmp_path: Path) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())

    session = app._make_session()

    assert isinstance(session, FullScreenPromptSession)
    assert session.app.mouse_support()


def test_mouse_reporting_leaves_out_pointer_motion(tmp_path: Path) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    written: list[str] = []
    session.app.output.write_raw = written.append

    session.app.output.enable_mouse_support()

    assert "\x1b[?1000h" in written  # clicks and the wheel
    assert "\x1b[?1006h" in written  # SGR coordinates
    assert "\x1b[?1003h" not in written  # every pointer move


async def test_wheel_scrolls_transcript_from_transcript_and_composer(
    tmp_path: Path,
) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    app._install_full_screen_layout(session)
    for index in range(120):
        app._transcript.append(Text(f"line {index}"))
    mouse_handlers = MouseHandlers()
    with set_app(session.app):
        _render_layout(session, mouse_handlers)
        over_transcript = mouse_handlers.mouse_handlers[5][10]
        over_composer = mouse_handlers.mouse_handlers[23][10]
        tail_offset = app._transcript.scroll_offset

        over_transcript(_wheel(MouseEventType.SCROLL_UP, x=10, y=5))
        assert app._transcript.scroll_offset == tail_offset - 3

        over_composer(_wheel(MouseEventType.SCROLL_UP, x=10, y=23))
        assert app._transcript.scroll_offset == tail_offset - 6

        over_composer(_wheel(MouseEventType.SCROLL_DOWN, x=10, y=23))
        assert app._transcript.scroll_offset == tail_offset - 3


async def test_transcript_left_drag_does_not_copy_or_show_notice(
    tmp_path: Path,
) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    app._install_full_screen_layout(session)
    app._transcript.append(Text("line 0"))
    app._transcript.append(Text("line 1"))
    mouse_handlers = MouseHandlers()
    with set_app(session.app):
        session.app.clipboard.set_text("unchanged")
        _render_layout(session, mouse_handlers)
        over_transcript = mouse_handlers.mouse_handlers[5][10]
        for event_type, x, y in (
            (MouseEventType.MOUSE_DOWN, 1, 5),
            (MouseEventType.MOUSE_MOVE, 4, 6),
            (MouseEventType.MOUSE_UP, 4, 6),
        ):
            over_transcript(
                MouseEvent(
                    position=Point(x=x, y=y),
                    event_type=event_type,
                    button=MouseButton.LEFT,
                    modifiers=frozenset(),
                )
            )

    assert session.app.clipboard.get_data().text == "unchanged"
    assert not hasattr(app._transcript, "copy_notice")


async def test_wheel_down_stays_at_transcript_tail(tmp_path: Path) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    app._install_full_screen_layout(session)
    for index in range(200):
        app._transcript.append(Text(f"line {index}"))
    mouse_handlers = MouseHandlers()
    with set_app(session.app):
        _render_layout(session, mouse_handlers)
        over_transcript = mouse_handlers.mouse_handlers[5][10]
        tail_offset = app._transcript.scroll_offset

        for _ in range(5):
            over_transcript(_wheel(MouseEventType.SCROLL_DOWN, x=10, y=5))
            _render_layout(session, mouse_handlers)

        assert app._transcript.scroll_offset == tail_offset
        assert app._transcript.follow_tail


async def test_composer_still_receives_non_wheel_mouse_events(tmp_path: Path) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    app._install_full_screen_layout(session)
    mouse_handlers = MouseHandlers()
    with set_app(session.app):
        _render_layout(session, mouse_handlers)
        over_composer = mouse_handlers.mouse_handlers[23][10]

        result = over_composer(_wheel(MouseEventType.MOUSE_MOVE, x=10, y=23))

    assert result is NotImplemented


@pytest.mark.asyncio
async def test_composer_mouse_maps_soft_wrap_gaps_to_the_next_word(
    tmp_path: Path,
) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    composer_window = next(
        window
        for window in session.layout.find_all_windows()
        if getattr(window.content, "buffer", None) is session.default_buffer
    )
    session.layout.current_control = composer_window.content
    session.default_buffer.set_document(Document("aa abcdef"))
    mouse_handlers = MouseHandlers()
    screen = Screen(initial_width=8, initial_height=3)

    with set_app(session.app):
        composer_window.write_to_screen(
            screen,
            mouse_handlers,
            WritePosition(xpos=0, ypos=0, width=8, height=3),
            "",
            False,
            None,
        )

        for column in (6, 7):
            session.default_buffer.cursor_position = 0
            mouse_handlers.mouse_handlers[0][column](
                MouseEvent(
                    position=Point(x=column, y=0),
                    event_type=MouseEventType.MOUSE_DOWN,
                    button=MouseButton.LEFT,
                    modifiers=frozenset(),
                )
            )
            assert session.default_buffer.cursor_position == 3

        session.default_buffer.cursor_position = 0
        mouse_handlers.mouse_handlers[0][5](
            MouseEvent(
                position=Point(x=5, y=0),
                event_type=MouseEventType.MOUSE_DOWN,
                button=MouseButton.LEFT,
                modifiers=frozenset(),
            )
        )
        assert session.default_buffer.cursor_position == 2
        mouse_handlers.mouse_handlers[0][6](
            MouseEvent(
                position=Point(x=6, y=0),
                event_type=MouseEventType.MOUSE_MOVE,
                button=MouseButton.LEFT,
                modifiers=frozenset(),
            )
        )

    assert session.default_buffer.cursor_position == 3


@pytest.mark.asyncio
async def test_composer_mouse_maps_combining_mark_wrap_gaps_to_the_next_column(
    tmp_path: Path,
) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    session = app._make_session()
    composer_window = next(
        window
        for window in session.layout.find_all_windows()
        if getattr(window.content, "buffer", None) is session.default_buffer
    )
    session.layout.current_control = composer_window.content
    session.default_buffer.set_document(Document("aa \u0301effff"))
    mouse_handlers = MouseHandlers()
    screen = Screen(initial_width=8, initial_height=3)

    with set_app(session.app):
        composer_window.write_to_screen(
            screen,
            mouse_handlers,
            WritePosition(xpos=0, ypos=0, width=8, height=3),
            "",
            False,
            None,
        )

        session.default_buffer.cursor_position = 0
        mouse_handlers.mouse_handlers[0][6](
            MouseEvent(
                position=Point(x=6, y=0),
                event_type=MouseEventType.MOUSE_DOWN,
                button=MouseButton.LEFT,
                modifiers=frozenset(),
            )
        )
        assert session.default_buffer.cursor_position == 3

        session.default_buffer.cursor_position = 0
        mouse_handlers.mouse_handlers[0][5](
            MouseEvent(
                position=Point(x=5, y=0),
                event_type=MouseEventType.MOUSE_DOWN,
                button=MouseButton.LEFT,
                modifiers=frozenset(),
            )
        )
        mouse_handlers.mouse_handlers[0][6](
            MouseEvent(
                position=Point(x=6, y=0),
                event_type=MouseEventType.MOUSE_MOVE,
                button=MouseButton.LEFT,
                modifiers=frozenset(),
            )
        )

    assert session.default_buffer.cursor_position == 3


def test_transcript_parsed_cache_is_bounded_and_revision_scoped() -> None:
    transcript = TranscriptWidget()
    transcript.append(Text("line"))

    for width in (20, 30, 40, 50):
        transcript._parsed_lines(width)
    assert len(transcript._parsed_cache) == 3

    transcript.append(Text("new line"))
    assert not transcript._parsed_cache


def test_transcript_search_cache_is_bounded_by_width() -> None:
    transcript = TranscriptWidget()
    transcript.append(Text("target"))
    transcript.begin_search()
    transcript.update_search("target")

    for width in range(40, 141):
        transcript._search_matches(width)

    assert len(transcript._search_cache) == 3


def test_transcript_cache_uses_stable_keys_after_tool_discard() -> None:
    transcript = TranscriptWidget()
    call = ToolCall("old", "read", {"path": "old.txt"})
    transcript.start_tool(call.id, call, Text("old"))
    transcript.render(80)
    old_unit = transcript._units[-1]
    assert old_unit is not None
    old_key = old_unit.key

    transcript.discard_tools()
    assert old_key not in transcript._render_cache

    replacement = ToolCall("new", "read", {"path": "new.txt"})
    transcript.start_tool(replacement.id, replacement, Text("new"))
    new_unit = transcript._units[-1]
    assert new_unit is not None
    assert new_unit.key != old_key
    assert "new" in transcript.render(80)


def test_transcript_discard_tools_handles_unhashable_renderables() -> None:
    transcript = TranscriptWidget()
    prose = Text("prose row")
    transcript.append(prose)
    call = ToolCall("active", "read", {})
    transcript.start_tool(call.id, call, Text("active tool"))

    transcript.discard_tools()

    assert transcript.units == (prose,)


def test_transcript_discard_tools_preserves_background_rows_in_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")

    transcript = TranscriptWidget()
    transcript.append(Text("prose row", style=BODY))
    active = ToolCall("active", "read", {})
    background = ToolCall("background", "agent", {})
    transcript.start_tool(active.id, active, Text("active tool"))
    transcript.start_tool(background.id, background, Text("background tool"))
    transcript.mark_tool_background(background.id)

    transcript.discard_tools()

    rendered = transcript.render(80)
    plain = Text.from_ansi(rendered).plain
    assert "prose row" in plain
    assert "active tool" not in plain
    assert "background tool" in plain
    assert active.id not in transcript._tools
    assert (None, background.id) in transcript._tools


def test_tool_output_strips_terminal_controls() -> None:
    call = ToolCall("ansi-1", "bash", {})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "a\x1b[2Jb\x1b]0;title\x07c"),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "abc" in plain
    assert "2J" not in plain
    assert "title" not in plain


def test_forced_terminal_strips_c1_sgr_osc_and_dcs() -> None:
    call = ToolCall("c1-1", "bash", {})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "a\x9b31mb\x9b0mc\x9d0;title\x9cd\x90secret\x9ce",
            ),
        )
    )
    assert rendered is not None

    output = StringIO()
    _test_console(output).print(_unfolded(rendered))

    plain = Text.from_ansi(output.getvalue()).plain
    assert "abcde" in plain
    assert "title" not in plain
    assert "secret" not in plain
    assert "\x9b" not in output.getvalue()


@pytest.mark.asyncio
async def test_streamed_tool_output_is_not_repeated_at_end(tmp_path: Path) -> None:
    call = ToolCall("call-1", "bash", {"cmd": "printf chunk"})
    app = TUIApp(
        AgentLoop(
            FakeBackend(
                [
                    ScriptedTurn(tool_calls=[call]),
                    ScriptedTurn([TextContent("done")]),
                ]
            ),
            ConversationStore(tmp_path),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    rendered: list[object] = []
    app._print = rendered.append

    await app._consume_turn("prompt")
    # the end card shows the stored run time
    stored = app.loop.store.tool_result(call.id)
    assert stored is not None and stored.started_at is not None

    expected_start = render_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    expected_end = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "stdout:\nchunk\nstderr:\n",
                structured_content={"stdout": "chunk", "stderr": "", "exit_code": 0},
                started_at=stored.started_at,
                ended_at=stored.ended_at,
            ),
        )
    )
    assert expected_start is not None
    assert expected_end is not None
    start_idx = next(
        index
        for index, item in enumerate(rendered)
        if renderable_plain(item) == renderable_plain(expected_start)
    )
    end_idx = next(
        index
        for index, item in enumerate(rendered)
        if renderable_plain(item) == renderable_plain(expected_end)
    )
    tool_region = "\n".join(
        renderable_plain(item) for item in rendered[start_idx : end_idx + 1]
    )
    assert (
        tool_region
        == f"{renderable_plain(expected_start)}\n{renderable_plain(expected_end)}"
    )
    assert "  ↳ [stdout] chunk" not in tool_region


@pytest.mark.asyncio
async def test_tui_overflow_final_render_is_authoritative(tmp_path: Path) -> None:
    call = ToolCall("burst-1", "stream", {})
    final_text = "".join(f"chunk-{index}\n" for index in range(200))

    async def stream(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: ToolStreamPublisher,
    ) -> str:
        del arguments, abort_signal
        for index in range(200):
            publisher.publish(f"chunk-{index}\n", "stdout")
        return final_text

    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(tool_calls=[call])]),
            ConversationStore(tmp_path),
            tools={"stream": stream},
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    rendered: list[object] = []
    app._print = rendered.append

    await app._consume_turn("prompt")
    # the end card shows the stored run time
    stored = app.loop.store.tool_result(call.id)
    assert stored is not None and stored.started_at is not None

    expected = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, final_text, started_at=stored.started_at, ended_at=stored.ended_at),
        )
    )
    assert expected is not None
    expected_start = render_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    assert expected_start is not None
    start_idx = next(
        index
        for index, item in enumerate(rendered)
        if renderable_plain(item) == renderable_plain(expected_start)
    )
    end_idx = next(
        index
        for index, item in enumerate(rendered)
        if renderable_plain(item) == renderable_plain(expected)
    )
    tool_region = "\n".join(
        renderable_plain(item) for item in rendered[start_idx : end_idx + 1]
    )
    assert (
        tool_region
        == f"{renderable_plain(expected_start)}\n{renderable_plain(expected)}"
    )
    for index in range(200):
        assert f"  ↳ [stdout] chunk-{index}" not in tool_region


@pytest.mark.asyncio
async def test_streamed_tool_output_paints_per_frame_with_trailing_chunk(
    tmp_path: Path,
) -> None:
    call = ToolCall("frame-1", "stream", {})
    chunks = 40
    last = f"chunk-{chunks - 1}"
    trailing_painted = asyncio.Event()
    frame_elapsed = asyncio.Event()
    paints: list[tuple[StreamEventType | None, str]] = []
    updates: list[StreamEvent] = []

    async def stream(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: ToolStreamPublisher,
    ) -> str:
        del arguments, abort_signal
        for index in range(chunks):
            publisher.publish(f"chunk-{index}\n", "stdout")
            await asyncio.sleep(0)
        # Hold the call open for one tool frame after the last chunk, so only
        # the frame timer can paint it before TOOL_EXECUTION_END does.
        await await_or_fail(frame_elapsed.wait(), what="tool frame after burst")
        return "done"

    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(tool_calls=[call])]),
            ConversationStore(tmp_path),
            tools={"stream": stream},
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._print = lambda _renderable: None
    last_event: list[StreamEvent] = []
    handle_tool_event = app._handle_tool_event

    def record_event(event: StreamEvent) -> bool:
        last_event[:] = [event]
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            updates.append(event)
        handled = handle_tool_event(event)
        if len(updates) == chunks and not frame_elapsed.is_set():
            # Release the call just after the open tool frame's own timer.
            frame = app._tool_invalidation_handle
            if frame is None:
                frame_elapsed.set()
            else:
                asyncio.get_running_loop().call_at(
                    frame.when() + 0.05, frame_elapsed.set
                )
        return handled

    def record_paint() -> None:
        kind = last_event[0].type if last_event else None
        region = app._presenter.tool_region
        text = (
            renderable_plain(app._presenter._tool_region_renderable())
            if region is not None
            else ""
        )
        paints.append((kind, text))
        if (
            kind is StreamEventType.TOOL_EXECUTION_UPDATE
            and len(updates) == chunks
            and last in text
        ):
            trailing_painted.set()

    async def no_spinner_pulse() -> None:
        return None

    # The spinner repaints every SPINNER_INTERVAL; without it, only the tool
    # frame timer can paint between the burst and TOOL_EXECUTION_END.
    app._pulse_spinner = no_spinner_pulse
    app._handle_tool_event = record_event
    app._invalidate_prompt = record_paint
    async with owned_app(app):
        await app._consume_turn("prompt")

    update_paints = [
        text for kind, text in paints if kind is StreamEventType.TOOL_EXECUTION_UPDATE
    ]
    assert len(updates) == chunks
    assert trailing_painted.is_set(), "frame timer never painted the last chunk"
    assert len(update_paints) <= 3, (
        f"{len(update_paints)} paints for {chunks} tool updates in one frame"
    )
    assert last in update_paints[-1]


@pytest.mark.asyncio
async def test_tui_cancel_replaces_streamed_region_with_canceled_render(
    tmp_path: Path,
) -> None:
    call = ToolCall("cancel-tui", "stream", {})

    async def stream(
        arguments: dict[str, object],
        abort_signal: object,
        publisher: ToolStreamPublisher,
    ) -> str:
        del arguments, abort_signal
        publisher.publish("first\n", "stdout")
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        return "unreachable"

    store = ConversationStore(tmp_path)
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(tool_calls=[call])]),
            store,
            tools={"stream": stream},
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    rendered: list[object] = []
    app._print = rendered.append
    task = asyncio.create_task(app._consume_turn("prompt"))
    app._active_task = task

    await wait_until(lambda: app._tool_region is not None)
    app.abort_active()
    await asyncio.wait_for(task, 10)

    expected = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "tool execution canceled",
                is_error=True,
                is_canceled=True,
            ),
        )
    )
    assert expected is not None
    expected_start = render_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    assert expected_start is not None
    start_idx = next(
        index
        for index, item in enumerate(rendered)
        if renderable_plain(item) == renderable_plain(expected_start)
    )
    end_idx = next(
        index
        for index, item in enumerate(rendered)
        if renderable_plain(item) == renderable_plain(expected)
    )
    tool_region = "\n".join(
        renderable_plain(item) for item in rendered[start_idx : end_idx + 1]
    )
    assert (
        tool_region
        == f"{renderable_plain(expected_start)}\n{renderable_plain(expected)}"
    )
    assert "  ↳ [stdout] first" not in tool_region
    assert app._loop_state == "interrupted"
    results = [
        message.tool_result for message in branch_messages(store) if message.tool_result
    ]
    assert len(results) == 1
    assert results[0] is not None
    assert results[0].content == "tool execution canceled"


def test_render_event_preserves_multiline_tool_result_formatting() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_result=ToolResult("call-1", "first\n\n  third"),
        )
    )

    assert rendered is not None
    assert "first" in renderable_plain(_unfolded(rendered))
    assert "third" in renderable_plain(_unfolded(rendered))


def test_bash_card_unchanged_by_stream_truncation_facts() -> None:
    call = ToolCall("bash-1", "bash", {"command": "printf output"})
    base = {
        "stdout": "output",
        "stderr": "",
        "exit_code": 0,
        "cwd_after": "/repo",
    }
    without_facts = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id, "stdout:\noutput\nstderr:\n", structured_content=base
            ),
        )
    )
    with_facts = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "stdout:\noutput\nstderr:\n",
                structured_content={
                    **base,
                    "stdout_truncated": False,
                    "stderr_truncated": True,
                },
            ),
        )
    )

    assert without_facts is not None
    assert with_facts is not None
    assert renderable_plain(with_facts) == renderable_plain(without_facts)


def test_render_event_shows_tool_result_truncation_metadata() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_result=ToolResult(
                "call-1",
                "abcd\n[truncated: 4 of 8 chars shown]",
                content_blocks=[
                    {
                        "type": "text",
                        "text": "abcd",
                        "truncated": True,
                        "full_size": 8,
                    }
                ],
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "[truncated: 4 of 8 bytes]" in plain
    assert "[truncated; full_size" not in plain


def test_render_event_shows_non_text_tool_block_placeholders() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_result=ToolResult(
                "call-1",
                "",
                content_blocks=[
                    {
                        "type": "text",
                        "text": "answer",
                        "truncated": False,
                        "full_size": 6,
                    },
                    {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
                    {
                        "type": "resource",
                        "resource": {"uri": "file:///tmp/note.txt", "text": "note"},
                    },
                ],
            ),
        )
    )

    assert rendered is not None
    rendered_text = renderable_plain(_unfolded(rendered))
    assert "answer" in rendered_text
    assert "[image block]" in rendered_text
    assert "[resource: file:///tmp/note.txt]" in rendered_text


def test_image_placeholders_use_dim_style() -> None:
    rendered = _render_tool_output(
        _scan_tool_output("[image block] media_type=image/png bytes=70\nanswer")
    )

    assert any(span.start == 0 and span.style == DIM for span in rendered.spans)


def test_render_helpers_use_the_zeta_palette() -> None:
    markdown = render_line("# heading")
    code = render_code("print('hi')", "python")
    start = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=ToolCall("call-1", "bash", {"cmd": "printf hi"}),
        )
    )

    assert markdown.style == BODY
    assert code.background_color == "default"
    assert start is not None
    assert any(ACCENT in str(span.style) for span in renderable_spans(start))


def test_command_tool_card_highlights_extracted_command() -> None:
    command = 'python3 -c "import fastapi; print(fastapi.__version__)"'
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-1", "bash", {"command": command}),
            tool_result=ToolResult("bash-1", ""),
        )
    )

    assert rendered is not None
    header = _unfolded(rendered).renderable
    [command_cell] = header.columns[1].cells
    assert isinstance(command_cell, Syntax)
    assert command_cell.code == command
    plain = renderable_plain(_unfolded(rendered))
    assert command in plain
    assert '{"command"' not in plain


@pytest.mark.parametrize("width", [80, 200])
def test_command_tool_card_keeps_header_left_aligned(width: int) -> None:
    command = "cat /tmp/example.txt"
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-1", "bash", {"cmd": command}),
            tool_result=ToolResult("bash-1", ""),
        )
    )

    assert rendered is not None
    output = StringIO()
    Console(file=output, force_terminal=False, width=width).print(_unfolded(rendered).renderable)

    assert output.getvalue().splitlines()[0] == f"bash {command}"


def test_command_syntax_has_no_background_sgr() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-3", "bash", {"command": "printf hi"}),
            tool_result=ToolResult("bash-3", ""),
        )
    )
    assert rendered is not None

    output = StringIO()
    Console(
        file=output,
        force_terminal=True,
        color_system="truecolor",
        width=100,
    ).print(_unfolded(rendered).renderable)

    assert "\x1b[48" not in output.getvalue()


def test_tool_card_renders_nested_arguments_without_json_escapes() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall(
                "tool-1",
                "custom",
                {
                    "payload": {"path": "/tmp/a\nb", "quote": "don't"},
                    "count": 3,
                },
            ),
            tool_result=ToolResult("tool-1", ""),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "count=3" in plain
    assert "path=/tmp/a b" in plain
    assert "quote=don't" in plain
    assert r"\n" not in plain


def test_tool_card_omits_empty_output_sections() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-1", "bash", {"cmd": "true"}),
            tool_result=ToolResult(
                "bash-1",
                "stdout:\nstderr:\n",
                structured_content={"exit_code": 0},
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "true" in plain
    assert "stdout:" not in plain
    assert "stderr:" not in plain


@pytest.mark.parametrize("exit_code", [0, 7])
def test_bash_card_states_exit_code_once(exit_code: int) -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-2", "bash", {"command": "false"}),
            tool_result=ToolResult(
                "bash-2",
                "stdout:\nexit_code: 3\nstderr:\nfailed",
                is_error=exit_code != 0,
                structured_content={"exit_code": exit_code},
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "failed" in plain
    assert f"· exit {exit_code}" in plain
    # Output lines that look like a receipt field are the command's own output.
    assert "stdout:\nexit_code: 3" in plain


def test_generic_tool_card_keeps_exit_code_lines() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("task-1", "task_output", {"task_id": "t1"}),
            tool_result=ToolResult(
                "task-1",
                "task_id: t1\ncursor: 5\nrunning: False\nexit_code: 3\nhello\n",
            ),
        )
    )

    assert rendered is not None
    assert "running: False\nexit_code: 3\nhello" in renderable_plain(_unfolded(rendered))


def _bash_card(exit_code: int) -> Panel:
    rendered = _unfolded(render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-x", "bash", {"command": "run"}),
            tool_result=ToolResult(
                "bash-x",
                "stdout:\nout\nstderr:\n",
                structured_content={
                    "stdout": "out",
                    "stderr": "",
                    "exit_code": exit_code,
                },
                is_error=exit_code != 0,
            ),
        )
    ))
    assert isinstance(rendered, Panel)
    return rendered


def test_failed_bash_card_keeps_success_border_and_box() -> None:
    success = _bash_card(0)
    failure = _bash_card(1)

    # No red frame: failure uses exactly the same frame as success.
    assert success.border_style == theme.CARD_BORDER
    assert failure.border_style == theme.CARD_BORDER
    assert failure.border_style != theme.ERROR
    assert failure.box == success.box
    # Failure stays visible in the card text, not the frame.
    assert "exit 1" in renderable_plain(failure)


def test_failed_read_card_keeps_success_border_and_shows_marker() -> None:
    success = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("read-ok", "read", {"path": "a.txt"}),
            tool_result=ToolResult("read-ok", "content"),
        )
    )
    failure = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("read-bad", "read", {"path": "missing.txt"}),
            tool_result=ToolResult("read-bad", "file not found", is_error=True),
        )
    )
    success, failure = _unfolded(success), _unfolded(failure)
    assert isinstance(success, Panel)
    assert isinstance(failure, Panel)

    assert failure.border_style == theme.CARD_BORDER
    assert failure.border_style != theme.ERROR
    assert failure.box == success.box
    # Failure is communicated in-text instead of with a red frame.
    assert "· error" in renderable_plain(failure)


def _generic_failed_card(result: ToolResult) -> Panel:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("gen", "fetch", {"url": "x"}),
            tool_result=result,
        )
    )
    assert isinstance(rendered, Panel), "a failed card stays open and does not fold"
    return rendered


def test_failure_status_classifies_outcomes_neutrally() -> None:
    canceled = failure_status(
        ToolResult("x", "tool execution canceled", is_error=True, is_canceled=True)
    )
    assert canceled is not None
    assert canceled.plain == "· canceled"
    assert canceled.style == theme.DIM

    denied = failure_status(
        ToolResult(
            "x",
            "tool execution denied",
            is_error=True,
            structured_content={"error": {"kind": "denied"}},
        )
    )
    assert denied is not None
    assert denied.plain == "· denied"
    assert denied.style == theme.DIM

    error = failure_status(ToolResult("x", "boom", is_error=True))
    assert error is not None
    assert error.plain == "· error"
    assert error.style == theme.ERROR

    # A canceled outcome inferred only from the typed error kind is still neutral.
    kind_canceled = failure_status(
        ToolResult(
            "x",
            "tool execution canceled",
            is_error=True,
            structured_content={"error": {"kind": "canceled"}},
        )
    )
    assert kind_canceled is not None
    assert kind_canceled.plain == "· canceled"
    assert kind_canceled.style == theme.DIM

    assert failure_status(ToolResult("x", "ok")) is None


def test_failed_generic_tool_card_keeps_its_marker_on_the_header() -> None:
    failure = _generic_failed_card(ToolResult("gen", "boom", is_error=True))
    header = renderable_plain(failure).splitlines()[0]
    assert "· error" in header


def test_canceled_tool_card_shows_single_neutral_canceled_status() -> None:
    failure = _generic_failed_card(
        ToolResult("gen", "tool execution canceled", is_error=True, is_canceled=True)
    )
    view = renderable_plain(failure)
    assert view.count("· canceled") == 1
    assert "· error" not in view
    assert "· denied" not in view


def test_denied_tool_card_shows_single_neutral_denied_status() -> None:
    failure = _generic_failed_card(
        ToolResult(
            "gen",
            "tool execution denied",
            is_error=True,
            structured_content={"error": {"kind": "denied"}},
        )
    )
    view = renderable_plain(failure)
    assert view.count("· denied") == 1
    assert "· error" not in view
    assert "· canceled" not in view


def test_real_failure_tool_card_shows_single_error_status() -> None:
    failure = _generic_failed_card(ToolResult("gen", "boom", is_error=True))
    view = renderable_plain(failure)
    assert view.count("· error") == 1
    assert "· canceled" not in view
    assert "· denied" not in view


def test_failed_bash_card_keeps_single_exit_status() -> None:
    failure = _bash_card(1)
    view = renderable_plain(failure)
    # Bash surfaces failure through its own exit status, never a second
    # generic "· error" marker.
    assert "exit 1" in view
    assert "· error" not in view
    assert "· canceled" not in view
    assert "· denied" not in view


def test_error_card_uses_normal_border() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("backend_error", "provider stopped"),
        )
    )
    assert isinstance(rendered, Panel)
    assert rendered.border_style == theme.CARD_BORDER
    assert rendered.border_style != theme.ERROR
    # The failure headline stays in the error color for visibility.
    assert "provider failure · backend_error" in renderable_plain(rendered)


def test_no_tui_card_uses_a_red_border() -> None:
    cards = [
        _bash_card(1),
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=ToolCall("read-bad", "read", {"path": "x"}),
                tool_result=ToolResult("read-bad", "nope", is_error=True),
            )
        ),
        render_event(
            StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("backend_error", "boom"),
            )
        ),
    ]
    for card in map(_unfolded, cards):
        assert isinstance(card, Panel)
        assert card.border_style != theme.ERROR
        assert card.border_style == theme.CARD_BORDER


@pytest.mark.parametrize(
    ("name", "content", "structured", "present", "absent"),
    [
        # 40 lines fit the bounded scan: the count is exact.
        ("fetch", "\n".join(f"line{i}" for i in range(40)), None, ["… +25 lines"], ["… more lines"]),
        # 500 lines exceed the scan: the total is unknown, never the scan size.
        ("fetch", "\n".join(f"line{i}" for i in range(500)), None, ["… more lines"], ["… +45 lines"]),
        (
            "bash",
            "stdout:\n" + "\n".join(f"o{i}" for i in range(100)) + "\nstderr:\nBOOM\n",
            {"exit_code": 1},
            ["stdout:\no0", "… more lines", "stderr:\nBOOM"],
            ["… +44 lines"],
        ),
        (
            "bash",
            "stdout:\n" + "\n".join(f"o{i}" for i in range(20)) + "\nstderr:\nBOOM\n",
            {"exit_code": 1},
            ["… +5 lines", "stderr:\nBOOM"],
            [],
        ),
        # Repeated label lines (for example a cat of bash spill files) stay in the last section.
        ("bash", "a\nstderr:\nb\n" * 20000, {"exit_code": 0}, ["a\n\nstderr:\nb"], []),
    ],
    ids=["generic-40", "generic-500", "bash-100-stderr", "bash-20-stderr", "bash-repeated-labels"],
)
def test_tool_card_counts_omitted_lines_from_the_whole_output(
    name: str,
    content: str,
    structured: dict[str, object] | None,
    present: list[str],
    absent: list[str],
) -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("count-1", name, {"command": "run"}),
            tool_result=ToolResult("count-1", content, structured_content=structured),
        )
    )

    plain = renderable_plain(_unfolded(rendered))
    for value in present:
        assert value in plain
    for value in absent:
        assert value not in plain
    assert plain.count("\n") < 80, "a tool card stays bounded"


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("fetch", "\n".join(f"line{i}" for i in range(30))),
        # A cut stdout before a short stderr: the flattened note stays visible at the end.
        ("bash", "stdout:\n" + "\n".join(f"o{i}" for i in range(100)) + "\nstderr:\nBOOM"),
    ],
    ids=["generic", "bash-cut-stdout"],
)
def test_tool_card_repeats_cut_truncation_note_once(name: str, text: str) -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("cut-1", name, {"command": "x"}),
            tool_result=ToolResult(
                "cut-1",
                text,
                content_blocks=[
                    {"type": "text", "text": text, "truncated": True, "full_size": 9999}
                ],
            ),
        )
    )

    plain = renderable_plain(_unfolded(rendered))
    assert plain.count("truncated") == 1, plain[-200:]
    assert plain.endswith("9999 bytes]")


def test_tool_card_renders_only_nonempty_output_sections() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("bash-2", "bash", {"cmd": "printf err >&2"}),
            tool_result=ToolResult(
                "bash-2",
                "exit_code: 0\nstdout:\nstderr:\nerr",
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "stderr:\nerr" in plain
    assert "stdout:" not in plain


def test_tool_card_renders_nonempty_result_section_without_misnesting() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("tool-2", "bash", {"command": "run"}),
            tool_result=ToolResult(
                "tool-2",
                "stdout:\nout\nstderr:\nresult:\nanswer",
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "stdout:\nout" in plain
    assert "result:\nanswer" in plain
    assert "stderr:" not in plain


def test_tool_card_preserves_timeout_preamble_before_stdout() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("tool-5", "bash", {"command": "sleep 1"}),
            tool_result=ToolResult(
                "tool-5",
                "timed out after 30s\nstdout:\npartial output",
                is_error=True,
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "timed out after 30s" in plain
    assert "stdout:\npartial output" in plain
    assert plain.index("timed out after 30s") < plain.index("stdout:")


def test_tool_card_preserves_preamble_without_sections() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("tool-6", "bash", {"command": "sleep 1"}),
            tool_result=ToolResult("tool-6", "timed out after 30s", is_error=True),
        )
    )

    assert rendered is not None
    assert "timed out after 30s" in renderable_plain(rendered)


def test_tool_card_preserves_preamble_before_multiple_sections() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("tool-7", "bash", {"command": "run"}),
            tool_result=ToolResult(
                "tool-7",
                "warning\nstdout:\nout\nstderr:\nerr",
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "warning" in plain
    assert "stdout:\nout" in plain
    assert "stderr:\nerr" in plain
    assert plain.index("warning") < plain.index("stdout:") < plain.index("stderr:")


def test_tool_card_keeps_trailing_text_in_active_section() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("tool-8", "bash", {"command": "run"}),
            tool_result=ToolResult(
                "tool-8",
                "stdout:\nout\nstderr:\nerr\ntrailing detail",
            ),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "stderr:\nerr\ntrailing detail" in plain
    assert "result:" not in plain


def test_markdown_and_tool_headers_drop_non_sgr_terminal_controls() -> None:
    evil = "hi\x1b]0;PWNED\x07 \x1b[2J\x1b]52;c;ZXZpbA==\x07 \x1b[31mred\x1b[0m end"
    renderables = [
        render_markdown(evil),
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_START,
                tool_call=ToolCall("evil-1", "bash", {"command": evil}),
            )
        ),
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=ToolCall("evil-2", "fetch", {"url": evil}),
                tool_result=ToolResult("evil-2", "line\n" * 5),
            )
        ),
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=ToolCall("evil-3", "read", {"path": evil}),
                tool_result=ToolResult("evil-3", "ok"),
            )
        ),
    ]
    for renderable in renderables:
        output = io.StringIO()
        Console(
            file=output, force_terminal=True, color_system="truecolor", width=200
        ).print(renderable)
        # The full-screen transcript converts through prompt_toolkit ANSI(), which keeps SGR.
        visible = "".join(text for _, text in to_formatted_text(ANSI(output.getvalue())))
        assert "hi" in visible and "end" in visible
        assert "PWNED" not in visible
        assert "52;c" not in visible
        assert "2J" not in visible

    # The header cuts long arguments before stripping; a cut SGR sequence leaves no visible residue.
    cut = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=ToolCall("evil-4", "fetch", {"url": "a" * 131 + "\x1b[31m" + "b" * 50}),
        )
    )
    assert "a..." in renderable_plain(cut)
    assert "[" not in renderable_plain(cut)


def test_markdown_keeps_text_after_unterminated_escape_sequences() -> None:
    # An unterminated OSC must not hide the paragraphs after it.
    plain = renderable_plain(render_markdown("see\x1b]0;x\n\nimportant paragraph\n\nmore"))
    assert "important paragraph" in plain and "more" in plain

    # Many unterminated OSC starts strip in linear time and keep their text.
    plain = renderable_plain(render_markdown("\x1b]x" * 5_000 + "\n\nthe end"))
    assert "]x]x]x" in plain and "the end" in plain


def test_tool_output_cut_inside_an_escape_shows_no_escape_tail() -> None:
    # The 181-char line cut lands inside the color sequence.
    lines, _ = _rendered_lines(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall("cut-1", "bash", {"cmd": "paint"}),
            tool_result=ToolResult("cut-1", "x" * 175 + "\x1b[38;2;255;0;0mRED\nnext"),
        ),
        width=260,
    )
    assert any("x" * 100 in line for line in lines)
    assert not any("[38" in line for line in lines), lines


def test_long_command_header_is_capped_and_folds_to_its_first_line() -> None:
    original = theme.active_palette()
    theme.set_active_palette(theme.GRUVBOX_DARK)
    try:
        heredoc = "cat <<'EOF' > notes.txt\n" + "".join(f"line {n}\n" for n in range(30)) + "EOF"
        folded = render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=ToolCall("long-1", "bash", {"cmd": heredoc}),
                tool_result=ToolResult("long-1", "ok"),
            )
        )
        assert isinstance(folded, Fold)
        assert folded.summary.plain == "⏺ bash cat <<'EOF' > notes.txt …"
        rendered = folded.full
        console = _test_console(width=120)
        expanded_lines = console.render_lines(rendered, pad=False)
        expanded_text = "\n".join("".join(segment.text for segment in line) for line in expanded_lines)
        assert len(expanded_lines) < 12
        assert "… +29 lines" in expanded_text
        assert "line 0" in expanded_text and "line 5" not in expanded_text
        assert rendered.box is box.MINIMAL
    finally:
        theme.set_active_palette(original)


def test_render_event_error_is_visible() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("backend_error", "provider stopped"),
        )
    )

    assert rendered is not None
    assert isinstance(rendered, Panel)
    assert "provider failure · backend_error" in renderable_plain(rendered)
    assert "reason: provider stopped" in renderable_plain(rendered)


def test_no_progress_loop_renders_as_named_non_retryable_error() -> None:
    message = (
        "the model was called 2 times with the same request and nothing new was "
        "saved; stopped to avoid repeat spend. Input not delivered: it is held "
        "and goes with the next message."
    )
    rendered = render_event(
        StreamEvent(StreamEventType.ERROR, error=ErrorInfo("no_progress_loop", message))
    )

    assert isinstance(rendered, Panel)
    plain = renderable_plain(rendered)
    assert "model loop stopped · no_progress_loop" in plain
    assert "goes with the next message." in plain
    assert "retry: ctrl+y" not in plain


def test_account_lock_timeout_renders_as_retryable_error() -> None:
    message = (
        "cannot access codex:work: another process holds the account lock; "
        "retry the turn"
    )
    rendered = render_event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("account_lock_timeout", message),
        )
    )

    assert isinstance(rendered, Panel)
    plain = renderable_plain(rendered)
    assert "account busy · account_lock_timeout" in plain
    assert f"reason: {message}" in plain
    assert "retry: ctrl+y" in plain


def test_secret_detected_renders_as_non_retryable_write_refusal() -> None:
    message = "document looks like it contains a secret"
    event = StreamEvent(
        StreamEventType.ERROR,
        error=ErrorInfo("secret_detected", message),
    )
    rendered = render_event(event)

    assert isinstance(rendered, Panel)
    plain = renderable_plain(rendered)
    assert "write refused · secret_detected" in plain
    assert f"reason: {message}" in plain
    assert "retry: ctrl+y" not in plain
    assert is_retryable_error(event.error) is False


def test_render_error_card_bounds_and_labels_json_payload() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("stream_error", '{"message":"' + "x" * 1_000 + '"}'),
        )
    )

    assert isinstance(rendered, Panel)
    plain = renderable_plain(rendered)
    assert "provider failure · stream_error" in plain
    assert "payload · json" in plain
    assert len(plain) < 600
    assert "retry: ctrl+y" in plain


@pytest.mark.parametrize("code", ["max_turns", "ui_error"])
def test_non_provider_errors_are_not_retryable(code: str) -> None:
    event = StreamEvent(
        StreamEventType.ERROR,
        error=ErrorInfo(code, "do not retry"),
    )

    rendered = render_event(event)

    assert rendered is not None
    plain = renderable_plain(rendered)
    assert f"error · {code}" in plain
    assert "provider failure" not in plain
    assert "retry: ctrl+y" not in plain
    assert is_retryable_error(event.error) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("full_screen", [False, True])
async def test_provider_failure_card_is_visible_in_both_modes(
    tmp_path: Path, full_screen: bool
) -> None:
    app = TUIApp(
        AgentLoop(
            ErrorBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session() if full_screen else None
    rendered: list[object] = []
    app._print = rendered.append

    await app._consume_turn("prompt")

    plain = "\n".join(renderable_plain(item) for item in rendered)
    assert "| name | value |" in plain
    assert "provider failure · backend_error" in plain
    assert "reason: boom" in plain
    assert "retry: ctrl+y" in plain


@pytest.mark.asyncio
async def test_oauth_refresh_rejection_renders_as_login_problem(tmp_path: Path) -> None:
    driver = AnthropicCredentialDriver(token_url="https://refresh.test/token")

    class RefreshFailureBackend:
        @owned_completion
        async def complete(self, messages, tool_schemas):
            del messages, tool_schemas
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda _request: httpx.Response(
                        400, json={"error": "invalid_grant"}
                    )
                )
            ) as client:
                await driver.refresh("expired-refresh", client)
            if False:
                yield

    app = TUIApp(
        AgentLoop(
            RefreshFailureBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    rendered: list[object] = []
    app._print = rendered.append

    await app._consume_turn("prompt")

    plain = "\n".join(renderable_plain(item) for item in rendered)
    assert "login required · auth_error" in plain
    assert "reason: Claude OAuth token refresh failed with HTTP 400" in plain
    await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError(
            "connect failed", request=httpx.Request("GET", "https://test.invalid")
        ),
        httpx.ReadError(
            "read failed", request=httpx.Request("GET", "https://test.invalid")
        ),
        TimeoutError("deadline exceeded"),
        ValueError("malformed provider event"),
    ],
    ids=["connect", "read", "timeout", "malformed"],
)
async def test_transport_failure_shapes_render_error_cards(
    tmp_path: Path, error: Exception
) -> None:
    backend = RaisedErrorBackend(error)
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    rendered: list[object] = []
    app._print = rendered.append

    await app._consume_turn("prompt")

    plain = "\n".join(renderable_plain(item) for item in rendered)
    assert "provider failure · " in plain
    assert str(error) in plain
    retried = not isinstance(error, ValueError)
    assert backend.attempts == (MAX_PROVIDER_ATTEMPTS if retried else 1)
    assert len(backend.retry_waits) == backend.attempts - 1
    await app.close()


@pytest.mark.asyncio
async def test_ollama_model_window_error_renders_in_tui(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    backend = OllamaBackend(
        model="local-model",
        model_context_window=10,
        token_budget=10,
    )
    assembler = ContextAssembler(
        store,
        token_budget=10,
        retained_tail=1,
        system_prompt="system prompt is much too large",
        token_counter=lambda message: (
            1
            + sum(
                len(block.text)
                for block in message.content
                if isinstance(block, TextContent)
            )
        ),
        backend=backend,
    )
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            context_assembler=assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="ollama",
        model="local-model",
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._consume_turn("prompt")

    rendered = Text.from_ansi(app.console.file.getvalue()).plain
    assert "Ollama model 'local-model' has a context window (10 tokens)" in rendered
    assert "increase num_ctx" in rendered
    assert "--token-budget" not in rendered
    await app.close()


@pytest.mark.asyncio
async def test_retry_reuses_user_message_and_keeps_partial_output(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    backend = ErrorThenSuccessBackend()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = None
    app._print_user("prompt")

    await app._consume_turn("prompt")
    assert app.retry_available()
    app.retry_failed_turn()
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    messages = branch_messages(store)
    assert [message.role for message in messages] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.ASSISTANT,
    ]
    assert sum(message.role is MessageRole.USER for message in messages) == 1
    assert [message.content[0].text for message in messages[1:]] == [
        "partial response",
        "second response",
    ]
    assert (
        sum(message.role is MessageRole.USER for message in backend.request_messages[1])
        == 1
    )


@pytest.mark.asyncio
async def test_retry_failure_renders_a_fresh_error_card(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            AlwaysErrorBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = None

    await app._consume_turn("prompt")
    app.retry_failed_turn()
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    rendered = Text.from_ansi(app.console.file.getvalue()).plain
    assert rendered.count("provider failure · timeout") == 2


@pytest.mark.asyncio
async def test_compaction_failure_renders_reason_and_retry_succeeds(
    tmp_path: Path,
) -> None:
    class CompactionBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("compaction provider disconnected")
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("old")]), MessageOrigin.USER
        )
    )
    backend = CompactionBackend()
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        system_prompt="",
        token_counter=lambda message: 60 if message.role is MessageRole.USER else 1,
        backend=backend,
    )
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            context_assembler=assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._consume_turn("new")

    rendered = Text.from_ansi(app.console.file.getvalue()).plain
    assert app.retry_available()
    assert "provider failure · backend_error" in rendered
    assert "summary completion failed" in rendered
    assert ends_between_turns(store)

    app.retry_failed_turn()
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    assert backend.calls == 3
    assert branch_messages(store)[-1].content[0].text == "done"


@pytest.mark.asyncio
async def test_compaction_error_event_aborts_and_preserves_source(
    tmp_path: Path,
) -> None:
    class PartialThenErrorBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            if self.calls == 1:
                yield StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=TextContent("half a summary"),
                )
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("stream_error", "compaction stream aborted"),
                )
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("old")]), MessageOrigin.USER
        )
    )
    baseline = [entry.id for entry in branch_entries(store)]
    backend = PartialThenErrorBackend()
    assembler = ContextAssembler(
        store,
        token_budget=100,
        retained_tail=1,
        system_prompt="",
        token_counter=lambda message: 60 if message.role is MessageRole.USER else 1,
        backend=backend,
    )
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            context_assembler=assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._consume_turn("new")

    rendered = Text.from_ansi(app.console.file.getvalue()).plain
    assert app.retry_available()
    assert "provider failure · stream_error" in rendered
    assert "compaction stream aborted" in rendered
    assert store.compaction_marker_count() == 0
    assert [entry.id for entry in branch_entries(store)][: len(baseline)] == baseline
    assert ends_between_turns(store)

    app.retry_failed_turn()
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    assert backend.calls == 3
    assert branch_messages(store)[-1].content[0].text == "done"


@pytest.mark.asyncio
async def test_resumed_failed_turn_renders_and_retries_without_duplication(
    tmp_path: Path,
) -> None:
    root = tmp_path / "sessions"
    store = ConversationStore(root)
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("prompt")]), MessageOrigin.USER
        )
    )
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("partial response")],
            metadata={
                "turn_failed": True,
                "turn_error": {"code": "backend_error", "message": "boom"},
            },
        )
    )
    store.close()
    rows = [json.loads(line) for line in store.path.read_text().splitlines()]
    user_row = next(
        row
        for row in rows
        if row["type"] == "message" and row["data"]["message"]["role"] == "user"
    )
    user_row["data"]["message"].pop("metadata")
    store.path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8"
    )
    store = ConversationStore(root, session_id=store.session_id)
    historical = branch_messages(store)[0]
    output = StringIO()
    backend = ErrorThenSuccessBackend()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    await app._rebuild_transcript_async()

    assert app.retry_available()
    rendered = Text.from_ansi(output.getvalue()).plain
    assert "partial response" in rendered
    assert "provider failure · backend_error" in rendered
    assert "retry: ctrl+y" in rendered

    app.retry_failed_turn()
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    users = [
        message for message in branch_messages(store) if message.role is MessageRole.USER
    ]
    assert users == [historical]
    assert users[0].metadata == {}
    assert [
        message.role
        for message in backend.request_messages[0]
        if message.role is not MessageRole.SYSTEM
    ] == [MessageRole.USER]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [ASSISTANT_RESPONSE_FAILED, ASSISTANT_RESPONSE_ABORTED])
async def test_resume_replays_interrupted_turn(tmp_path: Path, state: str) -> None:
    root = tmp_path / "sessions"
    store = ConversationStore(root)
    session_id = store.session_id
    try:
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("retry this prompt")]),
                MessageOrigin.USER,
            )
        )
        content = []
        metadata = {ASSISTANT_RESPONSE_STATE: state}
        if state == ASSISTANT_RESPONSE_FAILED:
            metadata[FAILED_TURN_MARKER] = True
            metadata[FAILED_TURN_ERROR] = ErrorInfo("backend_error", "boom").to_dict()
        else:
            content.append(TextContent("unfinished answer"))
        store.append_message(Message(MessageRole.ASSISTANT, content, metadata=metadata))
    finally:
        store.close()

    reopened = ConversationStore(root, session_id=session_id)
    app = _test_tui_app(reopened, StringIO())
    async with owned_app(app):
        app._full_screen_active = lambda: True
        assert await app._rebuild_transcript_async()
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        if state == ASSISTANT_RESPONSE_FAILED:
            assert rendered.count("retry this prompt") == 1
            assert "provider failure · backend_error" in rendered
            assert app.retry_available()

            app._history_finder_open(Buffer())
            await wait_until(
                lambda: (finder := app._history_finder.finder_state()) is not None
                and finder.complete and finder.total > 0
            )
            finder = app._history_finder.finder_state()
            assert finder is not None
            assert [row.excerpt for row in finder.rows] == ["retry this prompt"]
        else:
            assert "unfinished answer" in rendered
            assert "[aborted]" in rendered
            assert rendered.index("unfinished answer") < rendered.index("[aborted]")


def test_resumed_failure_followed_by_success_is_not_retryable(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("prompt")]), MessageOrigin.USER
        )
    )
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("partial")],
            metadata={
                "turn_failed": True,
                "turn_error": {"code": "backend_error", "message": "boom"},
            },
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("recovered")]))
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    app._rebuild_transcript()

    assert not app.retry_available()


def test_resumed_failure_followed_by_new_user_is_not_retryable(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("first")]), MessageOrigin.USER
        )
    )
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            metadata={
                "turn_failed": True,
                "turn_error": {"code": "backend_error", "message": "boom"},
            },
        )
    )
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("second")]), MessageOrigin.USER
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    app._rebuild_transcript()

    assert not app.retry_available()


@pytest.mark.asyncio
async def test_draft_survives_provider_failure(tmp_path: Path) -> None:
    backend = WaitingFailureBackend()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    session = app._make_session()
    app._active_session = session
    task = asyncio.create_task(app._consume_turn("prompt"))
    app._active_task = task
    await await_or_fail(backend.started.wait(), what="draft response start")
    session.app.current_buffer.insert_text("draft while streaming")
    backend.release.set()
    await await_or_fail(task, what="draft response completion")

    assert session.app.current_buffer.text == "draft while streaming"
    failed_message = branch_messages(app.loop.store)[-1]
    assert failed_message.metadata["turn_failed"] is True


@pytest.mark.asyncio
async def test_submitted_revision_does_not_clear_a_rapid_new_draft(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    draft_path = tmp_path / "draft"
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        draft_path=draft_path,
    )
    session = app._make_session()
    app._active_session = session
    session.default_buffer.insert_text("sent prompt")
    app._submit_input("sent prompt")
    session.default_buffer.reset()
    session.default_buffer.insert_text("new rapid draft")

    await app._draft.flush_pending()

    assert app._draft.load() == "new rapid draft"
    if app._active_task is not None:
        await asyncio.wait_for(app._active_task, 10)
    await app.loop.close()


@pytest.mark.asyncio
async def test_rapid_buffer_sends_keep_the_newest_persisted_draft(
    tmp_path: Path,
) -> None:
    backend = GateBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        draft_path=tmp_path / "draft",
    )
    session = app._make_session()
    app._active_session = session
    session.default_buffer.insert_text("first")
    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()
    session.default_buffer.insert_text("second")
    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()
    session.default_buffer.insert_text("third draft")
    await asyncio.sleep(0.25)

    await await_or_fail(backend.started.wait(), what="backend.started.wait()")
    backend.release.set()
    await asyncio.wait_for(app._active_task, 10)
    await wait_until(lambda: len(backend.calls) == 2)
    await asyncio.wait_for(app._active_task, 10)

    assert session.default_buffer.text == "third draft"
    assert app._draft.load() == "third draft"
    await app.loop.close()


@pytest.mark.asyncio
async def test_rapid_buffer_sends_keep_each_staged_image_owned(
    tmp_path: Path,
) -> None:
    backend = GateBackend()
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    first_image = store.session_dir / "clipboard-first.png"
    second_image = store.session_dir / "clipboard-second.png"
    first_image.write_bytes(PNG)
    second_image.write_bytes(PNG)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._active_session = session
    app._pending_attachments.append(first_image)
    app._pending_attachment_tokens["[Image #1]"] = first_image
    session.default_buffer.insert_text("first [Image #1]")
    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()
    app._pending_attachments.append(second_image)
    app._pending_attachment_tokens["[Image #1]"] = second_image
    session.default_buffer.insert_text("second [Image #1]")
    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()

    await await_or_fail(backend.started.wait(), what="backend.started.wait()")
    backend.release.set()
    await asyncio.wait_for(app._active_task, 10)
    await wait_until(lambda: len(backend.calls) == 2)
    await asyncio.wait_for(app._active_task, 10)

    assert first_image.exists()
    assert second_image.exists()
    user_messages = [
        message for message in branch_messages(store) if message.role is MessageRole.USER
    ]
    assert user_messages[0].content[1].path == str(first_image)
    assert user_messages[1].content[1].path == str(second_image)
    await app.loop.close()


def test_agent_rendering_stays_on_one_status_line() -> None:
    call = ToolCall(
        "agent-1",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "done"),
    )

    rendered = render_event(event)
    assert rendered is not None
    assert not isinstance(rendered, Panel)
    assert "task research" in renderable_plain(rendered)
    start = render_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    assert isinstance(start, Panel)
    progress = render_tool_progress(call, "task research: thinking")
    assert isinstance(progress, Panel)


def _render_overlay_at_80(lines: list[list[tuple[str, str]]]) -> list[str]:
    control = OverlayControl()
    control.set_lines(lines)
    content = control.create_content(width=72, height=30)
    return [
        "".join(fragment[1] for fragment in content.get_line(index)).rstrip()
        for index in range(content.line_count)
    ]


def test_decisions_panel_wraps_long_paths_at_a_separator() -> None:
    path = "/Users/henry/me/fun/zeta/.worktrees/wrap-word-boundary/"
    record = AttentionRecord(
        id="a" * 32,
        created_at="2026-01-01T00:00:00Z",
        session_id="1" * 32,
        project_id="p_test",
        entry_id=None,
        entry_seq=None,
        lane="orchestrator",
        title="Choose path",
        why=f"{path}verylongfilenamewithoutbreaks",
        options=(),
        recommendation=None,
        status="open",
    )
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    panel.set_items([DecisionItem(record.session_id, "p_test", "project", record)])

    rendered = _render_overlay_at_80(panel.render_lines())
    content = [line.strip("│ ") for line in rendered]

    assert f"Why: {path}" in content
    assert "verylongfilenamewithoutbreaks" in content
    assert all(cell_len(line) <= 72 for line in rendered)


def test_tasks_panel_wraps_long_commands_at_a_separator() -> None:
    path = "/Users/henry/me/fun/zeta/.worktrees/wrap-word-boundary/"
    panel = BackgroundTasksPanel()
    panel.set_tasks(
        [
            BackgroundTaskInfo(
                task_id="task-path",
                command=f"python {path}verylongfilenamewithoutbreaks",
                pid=42,
                owner="run_background",
                running=True,
                exit_code=None,
                note=None,
                terminal_phase=None,
                started_at=0.0,
                ended_at=None,
                output_bytes=0,
                output_lines=0,
            )
        ],
        now=1.0,
    )
    assert panel.open_details() is not None

    rendered = _render_overlay_at_80(panel.render_lines())
    content = [line.strip("│ ") for line in rendered]

    assert path in content
    assert "verylongfilenamewithoutbreaks" in content
    assert all(cell_len(line) <= 72 for line in rendered)


def test_idle_agent_card_reports_count_fd_floor_and_warning(tmp_path: Path) -> None:
    from zeta.tui.cards.agent_sync import AgentTranscriptTreeSnapshot

    call = ToolCall(
        "agent-idle",
        "agent",
        {"prompt": "inspect", "description": "idle tree"},
    )
    card = AgentCard(call)
    root = tmp_path / "agent"
    card.set_child_session_path(str(root))
    snapshot = AgentTranscriptTreeSnapshot(
        root,
        (),
        tuple(
            {
                "state": "idle",
                "idle_since": "2026-01-01T00:00:00+00:00",
            }
            for _ in range(17)
        ),
    )

    assert card.apply_transcript_snapshot(snapshot) is True
    rendered = card.current()
    assert rendered is not None
    plain = renderable_plain(rendered)
    assert "idle · waiting for follow-up" in plain
    assert "idle children: 17" in plain
    assert "known fd floor: 51" in plain
    assert "warning: more than 16 idle children" in plain


def test_agent_card_shows_durable_progress_age_and_unknown_for_old_records(tmp_path: Path) -> None:
    from zeta.core.agent_progress import remove_live_agent_lifecycle

    started = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    with ConversationStore(tmp_path) as parent:
        children = [ConversationStore(parent.session_dir / "agents", session_id=str(index)) for index in (1, 2)]
        try:
            for index, child in enumerate(children, 1):
                child.start_agent_lifecycle(
                    handle=f"{parent.session_id}:{index}", started_at=started,
                    depth=1, agent_type="worker", description="stalled", model="offline",
                )
            old = children[1]
            record = json.loads(old.agent_lifecycle_path.read_text(encoding="utf-8"))
            del record["last_progress_at"]
            old.agent_lifecycle_path.write_text(json.dumps(record), encoding="utf-8")
            remove_live_agent_lifecycle(old.agent_lifecycle_path)
            rendered = []
            for child in children:
                card = AgentCard(ToolCall("agent-stalled", "agent", {"prompt": "inspect", "description": "stalled"}))
                card.set_child_session_path(str(child.session_dir))
                rendered.append(renderable_plain(card.current()))
                card.release_transcript_source()
        finally:
            for child in children:
                remove_live_agent_lifecycle(child.agent_lifecycle_path)
                child.close()
    assert "last progress 5m00s ago" in rendered[0] or "last progress 5m01s ago" in rendered[0]
    assert "last progress unknown" in rendered[1]


def test_agent_running_card_counts_turns_used_like_its_receipt() -> None:
    call = ToolCall(
        "agent-running",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )

    rendered = render_agent_progress(
        call,
        'task research: turn 3: tool: read {"path":"README.md"}',
        elapsed_seconds=4.2,
    )
    # The same child canceled during turn 3 has used two turns.
    receipt = render_agent_receipt(StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id, "canceled", is_canceled=True,
            structured_content={"turns_used": 2, "status": "canceled", "child_session_path": ""},
        ),
    ))

    plain = renderable_plain(rendered)
    assert "task research · 2 turns · 4.2s" in plain
    assert "canceled · 2 turns" in renderable_plain(receipt)
    assert "tool: read" in plain
    assert "README.md" in plain


def test_agent_receipts_show_success_and_canceled_status() -> None:
    call = ToolCall(
        "agent-receipt",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    success = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "done",
            structured_content={"turns_used": 2, "child_session_path": ""},
        ),
        data={"elapsed_seconds": 1.5},
    )
    canceled = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "tool execution canceled",
            is_error=True,
            is_canceled=True,
        ),
        data={"elapsed_seconds": 0.4, "depth": 2},
    )

    assert "completed · 2 turns · 1.5s" in render_agent_receipt(success).plain
    canceled_plain = render_agent_receipt(canceled).plain
    assert "canceled · 0 turns · 0.4s" in canceled_plain
    assert "error=" not in canceled_plain
    assert "canceled=" not in canceled_plain
    assert "depth 2" in canceled_plain


def test_agent_row_and_completion_card_show_one_duration_in_one_order() -> None:
    from zeta.tools.agent import agent_result

    call = ToolCall("agent-61", "agent", {"prompt": "x", "description": "sleep child"})
    stats = {"turns_used": 2, "elapsed": 61.0, "tool_calls": 1}
    payload = agent_result(
        "PONG", error=False, turns_used=2, child_session_path="", status="completed",
        child_instance_id="root:2", description="sleep child", stats=stats,
    )
    row = render_agent_receipt(StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id, payload["content"][0]["text"], structured_content=payload["structuredContent"]
        ),
    ))
    card = render_event(StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={
            "background_owner": "background_macro",
            "description": "sleep child",
            "status": "completed",
            "text": "PONG",
            "stats": stats,
        },
    ))

    assert card is not None
    # Was "2 turns · 61.0s" on the row and "1m01s · 2 turns" on the card.
    assert "completed · 2 turns · 1m01s" in renderable_plain(row)
    assert "completed · 2 turns · 1m01s" in card.plain


_CHILD_PATH = "/home/u/.zeta/sessions/s/agents/41"
# The receipt text a background child canceled by agent_cancel stored before
# this change; resumed sessions still replay it.
_STORED_CANCEL_NOTICE = (
    "\nbackground tasks killed on child cancellation; cause: background child "
    "cancellation cleanup: task-030d184472ab (background command; archive: "
    f"{_CHILD_PATH}/background-output.archive), task-cb2f621e2b73 (background "
    f"command; archive: {_CHILD_PATH}/background-output.archive)"
)


def _background_receipt_event(
    text: str, status: str, *, notice: str | None = None
) -> StreamEvent:
    from zeta.tools.agent import agent_result

    call = ToolCall(
        "agent-bg",
        "agent",
        {"prompt": "x", "description": "relink slack", "agent_type": "worker"},
    )
    payload = agent_result(
        text,
        error=status != "completed",
        turns_used=29,
        child_session_path=_CHILD_PATH,
        agent_type="worker",
        status=status,
        child_instance_id="root:45",
        description="relink slack",
        stats={"turns_used": 29, "elapsed": 704.9, "tool_calls": 30},
        canceled=status == "canceled",
        notice=notice,
    )
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            payload["content"][0]["text"],
            is_error=bool(payload.get("isError")),
            is_canceled=status == "canceled",
            structured_content=payload.get("structuredContent"),
        ),
    )


def _rendered_lines(event: StreamEvent, width: int = 160) -> tuple[list[str], set]:
    console = _test_console(width=width)
    segments = list(console.render(_unfolded(render_event(event))))
    plain = "".join(segment.text for segment in segments)
    styles = {segment.style for segment in segments if segment.text.strip()}
    return plain.rstrip("\n").split("\n"), styles


def _killed_notice(kind: str) -> str:
    if kind == "stored":
        return _STORED_CANCEL_NOTICE
    from zeta.agent.receipt import killed_task_notice

    return killed_task_notice(
        "child cancellation", ["task-030d184472ab", "task-cb2f621e2b73"], _CHILD_PATH
    )


@pytest.mark.parametrize("notice_kind", ["stored", "current"])
def test_requested_child_cancel_renders_neutral_one_line_body(notice_kind: str) -> None:
    lines, styles = _rendered_lines(
        _background_receipt_event(
            "background child canceled", "canceled", notice=_killed_notice(notice_kind)
        )
    )

    assert _test_console().get_style(ERROR) not in styles
    assert lines[1:] == ["background child canceled; stopped 2 background commands"]
    assert lines[0].startswith("worker · relink slack :45 · canceled · 29 turns")
    assert "depth 1" not in lines[0]


def test_failed_child_receipt_stays_error_styled() -> None:
    _, styles = _rendered_lines(
        _background_receipt_event("agent error: boom", "failed")
    )

    assert _test_console().get_style(ERROR) in styles


def test_long_child_completion_report_collapses() -> None:
    report = "\n\n".join(f"paragraph {index}" for index in range(30))
    lines, _ = _rendered_lines(_background_receipt_event(report, "completed"))

    assert len(lines) <= 10, lines
    assert lines[1] == "paragraph 0"
    assert lines[-1].startswith("… +")
    assert "paragraph 29" not in "\n".join(lines)


def test_child_todo_event_does_not_change_parent_widget_state(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.set_todo_items([{"content": "parent work", "status": "pending"}])
    output = StringIO()
    app = _test_tui_app(store, output)
    call = ToolCall(
        "child-todo",
        "todo",
        {"items": [{"content": "child work", "status": "pending"}]},
    )

    assert not app._handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=call,
            data={"agent_instance_id": "root:1"},
        )
    )
    assert not app._handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "todo list: 1 pending, 0 in_progress, 0 completed, 0 canceled",
                structured_content={
                    "items": [{"content": "child work", "status": "pending"}],
                },
            ),
            data={"agent_instance_id": "root:1"},
        )
    )

    assert store.todo_items() == [{"content": "parent work", "status": "pending"}]
    assert app._todo_widget.visible


def test_unstructured_agent_error_renders_as_error() -> None:
    call = ToolCall(
        "agent-error",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "setup exploded", is_error=True),
    )

    rendered = render_agent_receipt(event)

    assert "failed" in rendered.plain
    assert "error=" not in rendered.plain
    assert "canceled=" not in rendered.plain


def test_background_start_event_reaches_presenter_with_depth(tmp_path: Path) -> None:
    output = StringIO()
    app = _test_tui_app(ConversationStore(tmp_path), output)
    call = ToolCall(
        "background-nested",
        "agent",
        {"prompt": "inspect", "description": "nested research"},
    )

    app._handle_background_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=call,
            data={"depth": 2},
        )
    )

    assert "depth 2" in output.getvalue()


@pytest.mark.asyncio
async def test_approval_and_resumed_tool_end_leave_an_idle_root_idle(
    tmp_path: Path,
) -> None:
    call = ToolCall("child-approval", "bash", {"command": "ls"})
    resumed = ToolCall("resumed", "bash", {"command": "ls"})
    with ConversationStore(tmp_path) as store:
        app = _test_tui_app(store, StringIO())
        async with owned_app(app):
            for event_type in (
                StreamEventType.TOOL_APPROVAL_START,
                StreamEventType.TOOL_APPROVAL_END,
            ):
                app._handle_background_event(
                    StreamEvent(
                        event_type,
                        tool_call=call,
                        data={"child_instance_id": "root:1"},
                    )
                )
            assert display_state(app._loop_state) == "idle", "child approval end left the root streaming"

            app._handle_tool_event(
                StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=resumed)
            )
            app._handle_tool_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=resumed,
                    tool_result=ToolResult(resumed.id, "ok"),
                )
            )
            assert display_state(app._loop_state) == "idle", "resumed tool end left the root streaming"


def test_child_message_delivered_background_event_renders_parent_receipt(
    tmp_path: Path,
) -> None:
    output = StringIO()
    app = _test_tui_app(ConversationStore(tmp_path), output)

    app._handle_background_event(
        StreamEvent(
            StreamEventType.CHILD_MESSAGE_DELIVERED,
            data={
                "agent_instance_id": "root:1",
                "child_label": "root:1",
                "preview": "check the retry",
            },
        )
    )

    assert "delivered to child :1: check the retry" in output.getvalue()


def test_nested_stalled_idle_background_event_renders_last_message(
    tmp_path: Path,
) -> None:
    output = StringIO()
    app = _test_tui_app(ConversationStore(tmp_path), output)

    app._handle_background_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "kind": "child_idle",
                "child_instance_id": "root:1:1",
                "description": "nested verifier",
                "status": "child_idle",
                "text": "nested verifier is waiting for review",
            },
        )
    )

    rendered = output.getvalue()
    assert "nested verifier" in rendered
    assert "nested verifier is waiting for review" in rendered


@pytest.mark.parametrize(
    ("text", "header", "body", "display_only"),
    [
        (
            "child root:1 notes (no reply needed; it keeps working): PR opened #1",
            "note ← worker :1 · running",
            "PR opened #1", True,
        ),
        ("child root:1 needs a decision (it keeps working): choose A or B",
         "decision ← worker :1 · running", "choose A or B", False),
        ("child root:1 reports a blocker (it keeps working): access denied",
         "blocker ← worker :1 · running", "access denied", False),
        ("waiting for review", "idle ← worker :1 · idle", "waiting for review", True),
    ],
    ids=["note", "decision", "blocker", "idle"],
)
def test_child_idle_card_names_a_note_as_note(
    text: str, header: str, body: str, display_only: bool,
) -> None:
    card = render_event(
        StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={
                "kind": "child_idle",
                "child_instance_id": "root:1",
                "description": "worker",
                "status": "child_idle",
                "text": text,
                **({"display_only": True} if display_only else {}),
            },
        ),
    )
    assert card is not None
    output = StringIO()
    Console(file=output, width=100, color_system=None).print(card)
    rendered = output.getvalue()
    assert header in rendered, rendered
    assert body in rendered, rendered


@pytest.mark.asyncio
async def test_held_input_notice_stays_durable_without_root_scrollback(tmp_path: Path) -> None:
    output = StringIO()
    app = _test_tui_app(ConversationStore(tmp_path / "root"), output)
    child_store = ConversationStore(tmp_path / "child")
    child_store.start_agent_lifecycle(
        model="offline", handle="root:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="stopped worker",
    )
    seed_completion(child_store,
        "root:notice",
        child_session_path=str(child_store.session_dir),
        description="held input",
        status="completed",
        text="held input",
    )
    backend = CancelledBeforeAnswerBackend()
    child_loop = AgentLoop(
        backend,
        child_store,
        skill_catalog=SkillCatalog.empty(),
        background_owner=app.loop._background_owner,
        agent_instance_id="root:1",
        agent_depth=1,
    )
    bind_notice_owner(app.loop._background_owner, child_store, "root:1")
    child_loop.set_background_event_sink(app.loop._publish_background_event)
    try:
        flow = await await_or_fail(
            child_loop._ensure_step_delivery(), what="child flow"
        )
        flow.initialize_resident_edges()
        assert child_store.agent_notifications()
        assert flow.has_pending_edge
        for _ in range(2):
            run = asyncio.create_task(
                _collect(child_loop.run_notification_turn())
            )
            await await_or_fail(backend.started.wait(), what="provider call started")
            run.cancel()
            await await_or_fail(
                asyncio.gather(run, return_exceptions=True),
                what="cancelled notification turn",
            )
            backend.started.clear()
        [event async for event in child_loop.run_notification_turn()]

        assert "Input not delivered" not in output.getvalue()
        receipts = app.loop.store.agent_notifications(pending_only=False)
        assert any(
            entry.data.get("kind") == "child_idle"
            and entry.data.get("display_only") is True
            and entry.data.get("child_instance_id") == "root:1"
            and "Input not delivered" in entry.data["text"]
            for entry in receipts
        )
        assert backend.calls == 2
    finally:
        await await_or_fail(child_loop.close(), what="child loop close")
        child_store.close()
        await await_or_fail(app.close(), what="tui app close")


def test_agent_card_reads_process_local_progress(tmp_path: Path) -> None:
    child = ConversationStore(tmp_path, session_id="child")
    child.start_agent_lifecycle(
        model="offline", handle="parent:child",
        started_at="2026-10-12T00:00:00+00:00",
        depth=1,
        agent_type="general",
        description="child",
    )
    child.update_agent_lifecycle(
        current_step="turn 2: using read", turns_used=2, tool_calls=1
    )

    lifecycle = _read_lifecycle(str(child.session_dir))

    assert lifecycle["current_step"] == "turn 2: using read"
    assert lifecycle["turns_used"] == 2
    assert lifecycle["tool_calls"] == 1
    durable = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    assert durable["current_step"] == "starting"


def test_typed_agent_cards_and_receipts_show_type() -> None:
    call = ToolCall(
        "typed-agent",
        "agent",
        {
            "prompt": "inspect",
            "description": "task research",
            "agent_type": "explore",
        },
    )
    progress = AgentCard.render_progress(call, "turn 1: thinking")
    assert progress is not None
    assert "explore · task research" in renderable_plain(progress)

    receipt = AgentCard.render_receipt(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "done",
                structured_content={
                    "turns_used": 1,
                    "child_session_path": "",
                    "agent_type": "explore",
                },
            ),
        )
    )
    assert receipt is not None
    assert "explore · task research" in receipt.plain


@pytest.mark.parametrize(("lifecycle", "lead"), [
    # the card reads the same stored harness field the completion notification badges
    ({"harness": "agy", "model": "gemini-4-neon-low"}, "task research :3 (agy) · completed"),
    ({"model": "gpt-5"}, "task research :3 · completed"),
    ({"harness": "other"}, "task research :3 · completed"),
])
def test_agent_card_receipt_shows_external_harness_badge(lifecycle, lead) -> None:
    call = ToolCall("agy-agent", "agent", {"prompt": "inspect", "description": "task research"})
    receipt = AgentCard.render_receipt(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id, "done", structured_content={"turns_used": 1, "child_instance_id": "root:3"},
            ),
        ),
        lifecycle=lifecycle,
    )
    assert receipt is not None
    assert renderable_plain(receipt).startswith(lead), renderable_plain(receipt)


def test_nested_agent_card_shows_depth_and_reaches_grandchild_tail(
    tmp_path: Path,
) -> None:
    grandchild = ConversationStore(tmp_path / "agents", session_id="1")
    grandchild.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("grandchild receipt")])
    )
    child = ConversationStore(tmp_path / "agents", session_id="child")
    nested = ToolCall(
        "grandchild-call",
        "agent",
        {"prompt": "inspect", "description": "grandchild"},
    )
    child.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(nested)]))
    child.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("grandchild complete")],
            tool_result=ToolResult(
                nested.id,
                "grandchild complete",
                structured_content={
                    "turns_used": 1,
                    "child_session_path": str(grandchild.session_dir),
                    "depth": 2,
                },
            ),
        )
    )
    call = ToolCall(
        "child-call",
        "agent",
        {"prompt": "inspect", "description": "child"},
    )
    rendered = AgentCard.render_expanded(
        call,
        elapsed_seconds=1.0,
        turns_used=1,
        depth=2,
        child_session_path=str(child.session_dir),
    )

    assert rendered is not None
    plain = Text.from_ansi(renderable_plain(rendered)).plain
    assert "depth 2" in plain
    assert "grandchild receipt" in plain


@pytest.mark.asyncio
async def test_nested_agent_lifecycle_reaches_tui_with_depth(
    tmp_path: Path,
) -> None:
    nested = ToolCall(
        "grandchild-call",
        "agent",
        {"prompt": "inspect", "description": "grandchild"},
    )
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "child-call",
                        "agent",
                        {"prompt": "inspect", "description": "child"},
                    )
                ]
            ),
            ScriptedTurn(tool_calls=[nested]),
            ScriptedTurn([TextContent("grandchild complete")]),
            ScriptedTurn([TextContent("child complete")]),
        ]
    )
    events = [
        event
        async for event in AgentLoop(
            backend,
            ConversationStore(tmp_path),
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ).run_turn("start", origin=MessageOrigin.USER)
    ]

    starts = [
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_START
        and event.tool_call is not None
        and event.tool_call.id == nested.id
    ]
    ends = [
        event
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END
        and event.tool_call is not None
        and event.tool_call.id == nested.id
    ]
    assert len(starts) == 1
    assert len(ends) == 1
    assert starts[0].data["depth"] == 2
    assert ends[0].tool_result is not None
    assert ends[0].tool_result.structured_content is not None
    assert ends[0].tool_result.structured_content["depth"] == 2
    rendered = AgentCard.render_start(starts[0])
    assert rendered is not None
    assert "depth 2" in renderable_plain(rendered)


def test_nested_lifecycle_keys_keep_identical_foreground_and_background_ids() -> None:
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: None,
    )
    foreground = ToolCall(
        "same-id",
        "agent",
        {"prompt": "inspect", "description": "foreground"},
    )
    background = ToolCall(
        "same-id",
        "agent",
        {"prompt": "inspect", "description": "background"},
    )
    foreground_scope = "root:foreground"
    background_scope = "root:background"

    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=foreground,
            data={"agent_instance_id": foreground_scope},
        ),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=background,
            data={"agent_instance_id": background_scope},
        ),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=background,
            tool_result=ToolResult(
                background.id,
                "background agent started",
                structured_content={
                    "status": "running",
                    "child_session_path": "/tmp/background",
                },
            ),
            data={"agent_instance_id": background_scope},
        ),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=foreground,
            tool_result=ToolResult(foreground.id, "foreground complete"),
            data={"agent_instance_id": foreground_scope},
        ),
        aborted=False,
    )

    assert (background_scope, background.id) in transcript._tools
    assert (foreground_scope, foreground.id) not in transcript._tools
    assert presenter.has_active_agent

    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=background,
            tool_result=ToolResult(background.id, "background complete"),
            data={"agent_instance_id": background_scope},
        ),
        aborted=False,
    )

    assert not transcript._tools
    assert not presenter.has_active_agent


def test_typed_agent_receipt_keeps_type_on_transcript_replay(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall(
        "replayed-agent",
        "agent",
        {
            "prompt": "inspect",
            "description": "task research",
            "agent_type": "plan",
        },
    )
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(
                call.id,
                "done",
                structured_content={
                    "turns_used": 2,
                    "child_session_path": "",
                    "agent_type": "plan",
                },
            ),
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._rebuild_transcript()

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "plan · task research" in rendered


def test_tool_approval_origin_does_not_change_tui_rendering() -> None:
    call = ToolCall("read-1", "read", {"path": "file.txt"})
    plain = render_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    with_origin = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=call,
            data={"approval_origin": "automatic"},
        )
    )

    assert with_origin == plain


def test_agent_card_expansion_reads_bounded_child_tail(tmp_path: Path) -> None:
    child = ConversationStore(tmp_path / "agents", session_id="1")
    for index in range(25):
        child.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"child line {index}")])
        )
    call = ToolCall(
        "agent-expand",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "done",
            structured_content={
                "turns_used": 3,
                "child_session_path": str(child.session_dir),
            },
        ),
    )
    transcript = TranscriptWidget()
    transcript.start_tool(
        call.id,
        call,
        render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)),
    )
    transcript.finish_tool(call.id, render_event(event), event)

    rendered = Text.from_ansi(transcript.render(120)).plain
    assert "child line 5" not in rendered
    assert "… +6 lines" in rendered
    assert "child line 6" in rendered
    assert "child line 24" in rendered
    assert rendered.count("child line ") == 19


def test_agent_cards_remain_in_sequential_order() -> None:
    transcript = TranscriptWidget()
    for index in range(2):
        call = ToolCall(
            f"agent-{index}",
            "agent",
            {"prompt": "inspect", "description": f"task {index}"},
        )
        event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "done",
                structured_content={"turns_used": index + 1, "child_session_path": ""},
            ),
        )
        transcript.start_tool(
            call.id,
            call,
            render_event(
                StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
            ),
        )
        transcript.finish_tool(call.id, render_event(event), event)

    rendered = Text.from_ansi(transcript.render(120)).plain
    assert rendered.index("task 0") < rendered.index("task 1")
    assert len(transcript._card_units) == 2


def test_non_full_screen_agent_cards_keep_interleaved_child_streams() -> None:
    calls = [
        ToolCall(
            f"agent-{index}",
            "agent",
            {"prompt": "inspect", "description": f"task {index}"},
        )
        for index in (1, 2)
    ]
    output: list[object] = []
    presenter = TranscriptPresenter(
        TranscriptWidget(),
        _test_console(),
        lambda: False,
        output.append,
    )
    for call in calls:
        presenter.handle_tool_event(
            StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call),
            aborted=False,
        )
    for index, call in enumerate(calls, start=1):
        presenter.handle_tool_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_UPDATE,
                tool_call=call,
                delta=f"step-{index}",
                data={"child_session_path": f"/tmp/child-{index}"},
            ),
            aborted=False,
        )

    units = presenter._tool_region_units
    assert units[(None, "agent-1")].card._child_session_path == "/tmp/child-1"
    assert units[(None, "agent-2")].card._child_session_path == "/tmp/child-2"
    assert "step-1" in units[(None, "agent-1")].output
    assert "step-2" in units[(None, "agent-2")].output

    for index, call in enumerate(calls, start=1):
        presenter.handle_tool_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(
                    call.id,
                    f"done-{index}",
                    structured_content={
                        "turns_used": index,
                        "child_session_path": f"/tmp/child-{index}",
                    },
                ),
            ),
            aborted=False,
        )
    rendered = "\n".join(renderable_plain(item) for item in output)
    assert "task 1" in rendered
    assert "task 2" in rendered


def test_running_agent_card_can_expand_and_read_live_tail(tmp_path: Path) -> None:
    child = ConversationStore(tmp_path / "agents", session_id="1")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("live tail")]))
    call = ToolCall(
        "agent-running-expand",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    update = StreamEvent(
        StreamEventType.TOOL_EXECUTION_UPDATE,
        tool_call=call,
        delta="turn 1: thinking",
        data={"stream": "stdout", "child_session_path": str(child.session_dir)},
    )
    transcript = TranscriptWidget()
    transcript.start_tool(call.id, call, render_event(start))
    transcript.update_tool(call.id, Text(update.delta), update)

    rendered = Text.from_ansi(transcript.render(120)).plain
    assert "live tail" in rendered
    assert "task research" in rendered
    assert "0 turns" not in rendered


def test_background_agent_card_stores_path_at_start_and_expands(
    tmp_path: Path,
) -> None:
    child = ConversationStore(tmp_path / "agents", session_id="1")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("live tail")]))
    call = ToolCall(
        "agent-background-expand",
        "agent",
        {
            "prompt": "inspect",
            "description": "background research",
            "background": True,
        },
    )
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: None,
    )

    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "background agent started",
                structured_content={
                    "status": "running",
                    "child_session_path": str(child.session_dir),
                },
            ),
        ),
        aborted=False,
    )

    rendered = Text.from_ansi(transcript.render(120)).plain
    assert "live tail" in rendered


def test_presenter_refreshes_live_agent_cards_in_full_screen() -> None:
    call = ToolCall(
        "agent-refresh",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    transcript = TranscriptWidget()
    transcript.start_tool(
        call.id,
        call,
        render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)),
    )
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: None,
    )

    presenter.refresh_active_agents()

    assert transcript._tools[(None, call.id)].revision == 1


def test_background_agent_refresh_invalidates_transcript_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ToolCall(
        "agent-background-refresh",
        "agent",
        {"prompt": "inspect", "description": "background research"},
    )
    transcript = TranscriptWidget()
    presenter = TranscriptPresenter(
        transcript,
        _test_console(),
        lambda: True,
        lambda renderable: None,
    )
    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call),
        aborted=False,
    )
    presenter.handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "background agent started",
                structured_content={"status": "running"},
            ),
        ),
        aborted=False,
    )
    transcript.begin_search()
    transcript.update_search("fresh target")
    assert transcript.search_status() == (0, 0)

    unit = transcript._tools[(None, call.id)]
    monkeypatch.setattr(unit.card, "refresh", lambda: Text("fresh target"))
    presenter.refresh_active_agents()

    assert transcript.search_status() == (1, 1)


def test_agent_card_toggle_is_symmetric_during_and_after_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.tui.cards import agent as agent_card_module

    # The card times itself with time.monotonic; a fixed clock keeps the text exact on slow runners.
    now = [100.0]
    monkeypatch.setattr(agent_card_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    child = ConversationStore(tmp_path / "agents", session_id="1")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("live tail")]))
    call = ToolCall(
        "agent-toggle",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    update = StreamEvent(
        StreamEventType.TOOL_EXECUTION_UPDATE,
        tool_call=call,
        delta="turn 1: thinking",
        data={"child_session_path": str(child.session_dir)},
    )
    transcript = TranscriptWidget()
    transcript.start_tool(call.id, call, render_event(start))
    transcript.update_tool(call.id, Text(update.delta), update)

    assert "live tail" in transcript.render(120)
    assert "collapse: ctrl+x ctrl+o" not in transcript.render(120)
    assert "expand: ctrl+x ctrl+o" not in transcript.render(120)
    transcript.create_content(120, 40)
    assert transcript.toggle_fold_in_view()
    assert "live tail" not in transcript.render(120)
    assert "collapse: ctrl+x ctrl+o" not in transcript.render(120)
    assert "expand: ctrl+x ctrl+o" not in transcript.render(120)

    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "done",
            structured_content={
                "turns_used": 1,
                "child_session_path": str(child.session_dir),
            },
        ),
    )
    now[0] += 0.1
    transcript.finish_tool(call.id, render_event(event), event)
    assert "completed · 1 turn · 0.1s" in Text.from_ansi(transcript.render(120)).plain
    transcript.create_content(120, 40)
    assert transcript.toggle_fold_in_view()
    rendered = Text.from_ansi(transcript.render(120)).plain
    assert "expand: ctrl+x ctrl+o" not in rendered
    assert "collapse: ctrl+x ctrl+o" not in rendered
    assert "live tail" in rendered


def test_canceled_agent_card_can_expand_with_persisted_child_tail(
    tmp_path: Path,
) -> None:
    child = ConversationStore(tmp_path / "agents", session_id="1")
    child.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("cancelled task")]),
            MessageOrigin.USER,
        )
    )
    call = ToolCall(
        "agent-canceled-expand",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "tool execution canceled",
            is_error=True,
            structured_content={
                "turns_used": 1,
                "child_session_path": str(child.session_dir),
            },
        ),
    )
    transcript = TranscriptWidget()
    transcript.start_tool(
        call.id,
        call,
        render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)),
    )
    transcript.finish_tool(call.id, render_event(event), event)

    assert "cancelled task" in Text.from_ansi(transcript.render(120)).plain


@pytest.mark.asyncio
async def test_recovered_canceled_agent_card_expands_with_child_tail(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="parent")
    call = ToolCall(
        "agent-recovered",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    child = ConversationStore(
        store.session_dir / "agents", session_id="1", cwd=store.cwd
    )
    child.mark_agent_parent(call.id)
    child.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("saved child tail")])
    )
    store.allocate_agent_index()
    store.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description="task research",
        turns_used=2,
    )
    child.close()

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    await loop.activate()
    result = next(
        message.tool_result for message in branch_messages(store) if message.tool_result
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=result,
    )

    def render_transcript() -> str:
        transcript = TranscriptWidget()
        transcript.start_tool(
            call.id,
            call,
            render_event(
                StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
            ),
        )
        transcript.finish_tool(call.id, render_event(event), event)
        return Text.from_ansi(transcript.render(120)).plain

    rendered = await asyncio.to_thread(render_transcript)
    assert "saved child tail" in rendered
    assert "2 turns" in rendered


def test_finished_agent_card_keeps_elapsed_time_after_clock_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.tui import agent_card

    clock = iter((100.0, 105.0, 205.0))
    monkeypatch.setattr(agent_card.time, "monotonic", lambda: next(clock))
    call = ToolCall(
        "agent-clock",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    child = ConversationStore(tmp_path / "agents", session_id="1")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("done")]))
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "done",
            structured_content={
                "turns_used": 1,
                "child_session_path": str(child.session_dir),
            },
        ),
    )
    transcript = TranscriptWidget()
    transcript.start_tool(
        call.id,
        call,
        render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)),
    )
    transcript.finish_tool(call.id, render_event(event), event)
    rendered = Text.from_ansi(transcript.render(120)).plain
    assert "5.0s" in rendered
    assert "105.0s" not in rendered
    child.close()


def test_agent_rendering_dispatch_stays_in_agent_card_seam() -> None:
    root = Path(__file__).parents[1] / "src" / "zeta" / "tui"
    allowed_paths = {
        Path("tui") / "agent_card.py",
        Path("tui") / "cards" / "agent.py",
    }
    violations: list[str] = []

    def docstring_constants(tree: ast.Module) -> set[ast.Constant]:
        return {
            node.body[0].value
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }

    for path in root.rglob("*.py"):
        if path.relative_to(root.parent) in allowed_paths:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        ignored = docstring_constants(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and node.value == "agent"
                and node not in ignored
            ):
                violations.append(f"{path}:{node.lineno}")

    assert violations == []


def test_sigint_key_uses_tui_interrupt_binding() -> None:
    interrupted = []
    bindings = build_key_bindings(
        on_history_previous=lambda _buffer: None,
        on_history_next=lambda _buffer: None,
        on_interrupt=lambda: interrupted.append(True),
        on_exit=lambda: None,
    )
    binding = bindings.get_bindings_for_keys((Keys.SIGINT,))[-1]
    event = Mock()
    event.current_buffer.reset = Mock()
    binding.handler(event)
    assert interrupted == [True]
    event.current_buffer.reset.assert_called_once_with()


@pytest.mark.asyncio
async def test_mcp_mount_notice_is_suppressed_after_terminal_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skip_mcp_mount=True,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    notices: list[object] = []
    app._handle_background_notice = notices.append

    with create_pipe_input() as pipe:
        session = _display_session(app, pipe, True)
        original_restore = session.restore_terminal

        def restore_terminal() -> None:
            original_restore()
            sink = app.loop._mcp_notice_sink
            if sink is not None:
                sink("late mount notice")

        monkeypatch.setattr(session, "restore_terminal", restore_terminal)
        run_task = asyncio.create_task(app.run(session))
        await wait_until(lambda: app._input_loop_active)
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="run_task")

    assert notices == []


@pytest.mark.asyncio
async def test_mcp_notices_suppressed_while_suspended_for_fork_and_rendered_after_resume(
    tmp_path: Path,
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skip_mcp_mount=True,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    notices: list[object] = []
    app._handle_background_notice = notices.append

    with create_pipe_input() as pipe:
        first = _display_session(app, pipe, True)
        first_task = asyncio.create_task(app.run(first))
        await wait_until(lambda: app._input_loop_active)
        app.request_open_fork("discussion")
        await await_or_fail(first_task, what="first_task")
        sink = app.loop._mcp_notice_sink
        assert sink is None
        if sink is not None:
            sink("while suspended")
        assert notices == []
        app.take_open_fork()

        resumed = _display_session(app, pipe, True)
        resumed_task = asyncio.create_task(app.run(resumed, resume_ui=True))
        await wait_until(lambda: app._input_loop_active)
        assert app.loop._mcp_notice_sink is not None
        app.loop._mcp_notice_sink("after resume")
        assert notices == ["after resume"]
        pipe.send_text("\x04")
        await await_or_fail(resumed_task, what="resumed_task")


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True], ids=["live", "resume"])
async def test_code_cell_shortcut_reveals_source(tmp_path: Path, resume: bool) -> None:
    store = ConversationStore(tmp_path / "sessions")
    script = 'const pointer = await tools.read({path: "pointer"});'
    outer = ToolCall("cell", "code", {"script": script})
    steps = (
        (ToolCall("cell:code:1", "read", {"path": "pointer"}), "target-name"),
        (ToolCall("cell:code:2", "grep", {"pattern": "needle"}), "matching-line"),
    )
    output = ToolResult(outer.id, "done", structured_content={"code_mode": {
        "version": 1,
        "state": "completed",
        "calls": [
            {"id": call.id, "name": call.name, "summary": content, "state": "completed"}
            for call, content in steps
        ],
    }})
    if resume:
        # Approval audit rows retain the full read; the other call is in the projection only.
        inner, content = steps[0]
        try:
            store.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent("run code cell")]), MessageOrigin.USER,
            ))
            store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(outer)]))
            store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(inner)]))
            store.append_message(Message(
                MessageRole.TOOL_RESULT, tool_result=ToolResult(inner.id, content),
            ))
            store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=output))
        finally:
            store.close()
        store = ConversationStore(store.root_dir, session_id=store.session_id)

    app = _test_tui_app(store, StringIO())
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        session = app._make_session()
        running = asyncio.create_task(app.run(session))
        try:
            await wait_until(lambda: app._input_loop_active and app.interaction_ready())
            if not resume:
                app._handle_tool_event(
                    StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=outer)
                )
                for index, (inner, content) in enumerate(steps, start=1):
                    data = {"code_parent_id": outer.id, "code_call_index": index}
                    app._handle_tool_event(StreamEvent(
                        StreamEventType.TOOL_EXECUTION_START, tool_call=inner, data=data,
                    ))
                    app._handle_tool_event(StreamEvent(
                        StreamEventType.TOOL_EXECUTION_END, tool_call=inner, data=data,
                        tool_result=ToolResult(inner.id, content),
                    ))
                app._handle_tool_event(StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END, tool_call=outer, tool_result=output,
                ))
            before = Text.from_ansi(app._transcript.render(120)).plain
            assert "code · 2 calls" in before
            # The nested calls are finished cards too: each folds to its one line.
            for label in ("read pointer · lines 1-1", "grep"):
                assert label in before
            assert "target-name" not in before
            assert script not in before, "code cell source must start collapsed"
            def nested_receipts_painted() -> bool:
                screen = session.app.renderer.last_rendered_screen
                if screen is None:
                    return False
                rows = [
                    "".join(cell.char for _, cell in sorted(row.items()))
                    for row in screen.data_buffer.values()
                ]
                return all(any(label in row for row in rows) for label in ("read pointer", "⏺ grep"))

            session.app.invalidate()
            await wait_until(nested_receipts_painted)
            # The following character confirms the key processor consumed the chord.
            pipe.send_text("\x18\x0fx")
            await wait_until(lambda: session.default_buffer.text == "x")
            after = Text.from_ansi(app._transcript.render(120)).plain
            assert script in after, "Ctrl-X Ctrl-O did not reveal the code cell source"
            for label in ("read pointer", "grep"):
                assert label in after
        finally:
            app.request_exit()
            await asyncio.wait_for(running, timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True], ids=["live", "resume"])
async def test_code_cell_renders_nested_agent_send_card(tmp_path: Path, resume: bool) -> None:
    store = ConversationStore(tmp_path / "sessions")
    outer = ToolCall("cell", "code", {"script": "await tools.agent_send(answer);"})
    inner = ToolCall("cell:code:1", "agent_send", {"child_instance_id": "root:1", "message": "Re q-7f2a: approved"})
    sent = ToolResult(inner.id, "queued a follow-up for root:1", structured_content={"child_instance_id": "root:1"})
    output = ToolResult(outer.id, "done", structured_content={"code_mode": {
        "version": 1, "state": "completed",
        "calls": [{"id": inner.id, "name": inner.name, "summary": sent.content, "state": "completed"}],
    }})
    if resume:
        try:
            store.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent("answer the child")]), MessageOrigin.USER,
            ))
            for message in (
                Message(MessageRole.ASSISTANT, [ToolUseContent(outer)]),
                Message(MessageRole.ASSISTANT, [ToolUseContent(inner)]),
                Message(MessageRole.TOOL_RESULT, tool_result=sent),
                Message(MessageRole.TOOL_RESULT, tool_result=output),
            ):
                store.append_message(message)
        finally:
            store.close()
        store = ConversationStore(store.root_dir, session_id=store.session_id)

    app = _test_tui_app(store, StringIO())
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        running = asyncio.create_task(app.run(app._make_session()))
        try:
            await wait_until(lambda: app._input_loop_active and app.interaction_ready())
            if not resume:
                data = {"code_parent_id": outer.id, "code_call_index": 1}
                for event in (
                    StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=outer),
                    StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=inner, data=data),
                    StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=inner, data=data, tool_result=sent),
                    StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=outer, tool_result=output),
                ):
                    app._handle_tool_event(event)
            rendered = Text.from_ansi(app._transcript.render(120)).plain
            # The nested send keeps its own agent card, as at top level.
            for line in ("code · 1 call", "send → child :1 · answer to q-7f2a · queued", "Re q-7f2a: approved"):
                assert line in rendered, rendered
        finally:
            app.request_exit()
            await await_or_fail(running, what="TUI exits")


def test_agent_card_binding_preserves_native_ctrl_o_in_both_edit_modes() -> None:
    bindings = build_key_bindings(
        on_history_previous=lambda _buffer: None,
        on_history_next=lambda _buffer: None,
        on_interrupt=lambda: None,
        on_exit=lambda: None,
        on_toggle_agent=lambda: None,
    )
    # The navigation Keys.Any binding takes printable keys only, never ctrl+o.
    def own(found: list) -> list:
        return [binding for binding in found if binding.keys != (Keys.Any,)]

    assert not own(bindings.get_bindings_for_keys((Keys.ControlO,)))
    assert bindings.get_bindings_for_keys((Keys.ControlX, Keys.ControlO))
    for mode in (EditingMode.EMACS, EditingMode.VI):
        session = PromptSession(key_bindings=bindings, editing_mode=mode)
        assert not own(session.app.key_bindings.get_bindings_for_keys((Keys.ControlO,)))


def test_transcript_navigation_bindings_are_full_screen_only() -> None:
    bindings = build_key_bindings(
        on_history_previous=lambda _buffer: None,
        on_history_next=lambda _buffer: None,
        on_interrupt=lambda: None,
        on_exit=lambda: None,
        on_finder_open=lambda: None,
        finder_active=lambda: False,
        search_active=lambda: False,
        on_search_end=lambda: None,
        on_previous_user=lambda: None,
        on_next_user=lambda: None,
    )

    assert bindings.get_bindings_for_keys((Keys.ControlF,))
    assert bindings.get_bindings_for_keys((Keys.ControlUp,))
    assert bindings.get_bindings_for_keys((Keys.ControlDown,))
    inline = PromptSession(key_bindings=bindings)
    with set_app(inline.app):
        assert not bindings.get_bindings_for_keys((Keys.ControlF,))[-1].filter()


@pytest.mark.asyncio
async def test_finder_captures_typed_text_and_navigation_keys() -> None:
    active = False
    values: list[str] = []
    moves: list[int] = []
    accepts = 0

    def open_finder() -> None:
        nonlocal active
        active = True
        session.app.layout.focus(finder_field.window)

    def accept() -> None:
        nonlocal active, accepts
        active = False
        accepts += 1

    finder_field = OverlayTextField("TEST_FINDER", on_text_changed=values.append)
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_finder_open=open_finder,
                finder_active=lambda: active,
                on_finder_move=moves.append,
                on_finder_accept=accept,
                on_finder_cancel=lambda: None,
            ),
        )
        session.app.layout = Layout(
            HSplit([session.app.layout.container, finder_field.window]),
            focused_element=session.default_buffer,
        )
        task = asyncio.create_task(session.prompt_async(" > "))
        await asyncio.sleep(0.05)
        session.app.full_screen = True
        pipe.send_text("\x06")  # Ctrl-F opens the finder.
        await wait_until(lambda: active)
        # Letters that also drive navigation elsewhere are plain query text.
        pipe.send_text("nN")
        await wait_until(lambda: values == ["n", "nN"])
        pipe.send_text("\x0e\x10")  # Ctrl-N / Ctrl-P move the selection.
        await wait_until(lambda: moves == [1, -1])
        pipe.send_text("\r")  # Enter accepts and closes the finder.
        await wait_until(lambda: accepts == 1 and not active)
        session.app.exit()
        await asyncio.wait_for(task, timeout=10)


@pytest.mark.asyncio
async def test_finder_cancel_keys_close_in_vi_and_emacs() -> None:
    # Regression for #1205: finder_cancel compared the pressed key against a
    # nonexistent Keys.ESCAPE, so esc/ctrl+c/ctrl+g in a finder raised
    # AttributeError and the finder could not be closed. This drives every
    # finder_cancel key through the real binding path in both editing modes.
    active = False
    cancels = 0

    def open_finder() -> None:
        nonlocal active
        active = True

    def cancel() -> None:
        nonlocal active, cancels
        active = False
        cancels += 1

    def make_session(pipe: PipeInput, mode: EditingMode) -> PromptSession[str]:
        field = OverlayTextField("TEST_FINDER")
        session: PromptSession[str] = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=mode,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_finder_open=open_finder,
                finder_active=lambda: active,
                on_finder_cancel=cancel,
            ),
        )
        session.app.layout = Layout(
            HSplit([session.app.layout.container, field.window]),
            focused_element=session.default_buffer,
        )
        session.app.ttimeoutlen = 0.02
        session.app.timeoutlen = 0.02
        return session

    with create_pipe_input() as pipe:
        session = make_session(pipe, EditingMode.VI)
        task = asyncio.create_task(session.prompt_async(" > "))
        await wait_until(lambda: session.app.is_running)
        session.app.full_screen = True

        pipe.send_text("\x06")  # Ctrl-F opens the finder.
        await wait_until(lambda: active)
        assert session.app.vi_state.input_mode is InputMode.INSERT

        # Esc in vi insert switches to navigation mode without cancelling.
        pipe.send_text("\x1b")
        await wait_until(
            lambda: session.app.vi_state.input_mode is InputMode.NAVIGATION
        )
        assert active and cancels == 0

        # Esc again (now in navigation) cancels the finder.
        pipe.send_text("\x1b")
        await wait_until(lambda: cancels == 1 and not active)

        # Ctrl-C in vi insert cancels.
        session.app.vi_state.input_mode = InputMode.INSERT
        open_finder()
        await wait_until(lambda: active)
        pipe.send_text("\x03")
        await wait_until(lambda: cancels == 2 and not active)

        # Ctrl-G in vi insert cancels.
        session.app.vi_state.input_mode = InputMode.INSERT
        open_finder()
        await wait_until(lambda: active)
        pipe.send_text("\x07")
        await wait_until(lambda: cancels == 3 and not active)

        session.app.exit()
        await asyncio.wait_for(task, timeout=10)

    with create_pipe_input() as pipe:
        session = make_session(pipe, EditingMode.EMACS)
        task = asyncio.create_task(session.prompt_async(" > "))
        await wait_until(lambda: session.app.is_running)
        session.app.full_screen = True

        open_finder()
        await wait_until(lambda: active)
        pipe.send_text("\x1b")  # Esc in emacs cancels directly.
        await wait_until(lambda: cancels == 4 and not active)

        session.app.exit()
        await asyncio.wait_for(task, timeout=10)


def test_long_single_line_read_uses_a_cropped_card() -> None:
    call = ToolCall("read-long", "read", {"path": "README.md"})
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "x" * 240),
    )

    rendered = render_event(event)
    assert rendered is not None
    assert "x" * 240 in renderable_plain(_unfolded(rendered))


def test_errors_stay_open_and_non_text_results_fold_to_their_card() -> None:
    call = ToolCall("read-special", "read", {"path": "missing.txt"})
    error = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "permission denied", is_error=True),
    )
    mixed = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            "answer\n[image block]",
            content_blocks=[
                {"type": "text", "text": "answer", "truncated": False, "full_size": 6},
                {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
            ],
        ),
    )

    assert not isinstance(render_event(error), Fold)
    assert "permission denied" in renderable_plain(render_event(error))
    assert "[image block]" in renderable_plain(_unfolded(render_event(mixed)))


def _completed_tool(
    name: str,
    arguments: dict[str, object],
    content: str,
    *,
    blocks: list[dict[str, object]] | None = None,
    structured: dict[str, object] | None = None,
    is_error: bool = False,
    is_canceled: bool = False,
) -> StreamEvent:
    call = ToolCall(f"{name}-1", name, arguments)
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            call.id,
            content,
            is_error=is_error,
            content_blocks=blocks,
            structured_content=structured,
            is_canceled=is_canceled,
        ),
    )


def _screen_lines(renderable: object) -> list[str]:
    console = Console(width=100, record=True, color_system=None, file=StringIO())
    console.print(renderable)
    return [line.strip(" │╭╮╰╯─") for line in console.export_text().splitlines()]


@pytest.mark.parametrize(
    ("payload", "blocks", "expected"),
    [
        # one long JSON answer line used to force the generic card
        (
            {"backend": "codex", "answer": "word " * 80, "sources": [{"url": "https://x"}]},
            None,
            '⏺ websearch "q" · codex · 1 results',
        ),
        # a truncated payload is not valid JSON and used to fall into the grep receipt
        (
            {"backend": "duckduckgo", "results": [{"title": "t", "url": "u"}] * 30},
            "truncated",
            '⏺ websearch "q" · duckduckgo · 30 results',
        ),
    ],
)
def test_websearch_receipt_uses_structured_content(payload, blocks, expected) -> None:
    text = json.dumps(payload, indent=2)
    if blocks == "truncated":
        blocks = [{"type": "text", "text": text[:400], "truncated": True, "full_size": len(text)}]
        text = flatten_tool_content(blocks)
    event = _completed_tool("websearch", {"query": "q"}, text, blocks=blocks, structured=payload)

    rendered = render_event(event)

    assert isinstance(rendered, Fold)
    assert rendered.summary.plain == expected


def test_read_card_header_and_truncation_footer() -> None:
    empty = _completed_tool("read", {"path": "e.txt"}, "", structured={"path": "e.txt", "line_count": 0})
    image_blocks = [
        {"type": "text", "text": "filename=p.png original=10x20", "truncated": False, "full_size": 29},
        {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
    ]
    image = _completed_tool(
        "read",
        {"path": "p.png"},
        "filename=p.png original=10x20\n[image]",
        blocks=image_blocks,
        structured={"path": "p.png", "format": "png", "original": {"width": 10, "height": 20}},
    )
    truncated_blocks = [{"type": "text", "text": "l1\nl2\nl3", "truncated": True, "full_size": 99999}]
    truncated = _completed_tool(
        "read",
        {"path": "t.py"},
        flatten_tool_content(truncated_blocks),
        blocks=truncated_blocks,
        structured={"path": "t.py", "line_count": 3},
    )

    assert _screen_lines(_unfolded(render_event(empty)))[1] == "read e.txt · empty"
    assert _screen_lines(_unfolded(render_event(image)))[1] == "read p.png · image 10x20"
    rendered = render_event(truncated)
    assert _screen_lines(_unfolded(rendered))[1:6] == [
        "read t.py · lines 1-3", "l1", "l2", "l3", "[truncated: 8 of 99999 bytes]",
    ]
    _header, body = _unfolded(rendered).renderable.renderables
    assert isinstance(body.renderables[0], Syntax) and body.renderables[0].code == "l1\nl2\nl3"


def test_handoff_code_and_todo_cards_show_status() -> None:
    handoff = _completed_tool(
        "agent_handoff", {"reason": "r", "outputs": "o"}, "handoff refused", is_error=True
    )
    code = _completed_tool(
        "code", {"script": "a\n" * 200}, "tool execution canceled", is_error=True, is_canceled=True
    )
    todo = _completed_tool(
        "todo",
        {"items": []},
        "todo list: 5 pending",
        structured={
            "counts": {"pending": 5, "in_progress": 0, "completed": 0},
            "items": [{"content": "x", "status": "pending"}] * 5,
        },
    )

    assert _screen_lines(render_event(handoff))[1].endswith("· error")
    code_lines = _screen_lines(_unfolded(render_event(code)))
    assert code_lines[1] == "code · 200 lines · canceled"
    assert len(code_lines) < 25 and "… +185 lines" in code_lines
    assert _screen_lines(_unfolded(render_event(todo)))[1] == "todo · 0 active · 5 pending · 0 done"


def test_tool_card_truncates_at_fifteen_lines() -> None:
    call = ToolCall("long-1", "bash", {"cmd": "seq 30"})
    rendered = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "\n".join(f"line-{i}" for i in range(20))),
        )
    )

    assert rendered is not None
    plain = renderable_plain(_unfolded(rendered))
    assert "line-0" in plain and "line-14" in plain
    assert "line-15" not in plain
    assert "… +5 lines" in plain


def test_live_tool_preview_shows_the_latest_raw_output() -> None:
    call = ToolCall("live-1", "bash", {"cmd": "seq 30"})
    transcript = TranscriptWidget()
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    transcript.start_tool(call.id, call, render_event(start), start)
    # Pipe chunks are not line aligned: one line arrives split across two chunks.
    for delta in ["a1\na2\n", "b1 part", "ial\n", *(f"L{i}\n" for i in range(3))]:
        update = StreamEvent(
            StreamEventType.TOOL_EXECUTION_UPDATE,
            tool_call=call,
            delta=delta,
            data={"stream": "stdout"},
        )
        transcript.update_tool(call.id, render_event(update), update)
    unit = transcript._tools[(None, call.id)]
    assert renderable_plain(unit.renderable).splitlines()[-6:] == [
        "a1", "a2", "b1 partial", "L0", "L1", "L2",
    ]

    for index in range(3, 30):
        update = StreamEvent(
            StreamEventType.TOOL_EXECUTION_UPDATE,
            tool_call=call,
            delta=f"L{index}\n",
            data={"stream": "stdout"},
        )
        transcript.update_tool(call.id, render_event(update), update)
    plain = renderable_plain(unit.renderable)
    assert "L29" in plain and "L15" in plain
    assert "L14" not in plain
    assert "… earlier lines" in plain


def test_thought_folds_to_its_header_and_opens_to_the_full_trace() -> None:
    rendered = render_thought("Plan first.\nHide the rest.", 2.7, key="t")

    assert isinstance(rendered, Fold) and not rendered.default_open
    assert terminal_plain(rendered) == "✱ thought · 2.7s"
    assert rendered.full.plain == "✱ thought · 2.7s\nPlan first.\nHide the rest."
    assert all("italic" in span.style for span in rendered.full.spans)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("**headline**", "headline"),
        ("**headline**\nbody", "headline\nbody"),
        ("**", "**"),
        ("**a", "**a"),
        ("**a __b__ c**", "a b c"),
        ("before `**not bold**` after", "before `**not bold**` after"),
        ("**a**b**", "ab**"),
        ("**✨ thought ✨**", "✨ thought ✨"),
        ("plain thought", "plain thought"),
    ],
)
def test_thought_rendering_strips_only_paired_markers_outside_code(
    value: str, expected: str
) -> None:
    rendered = render_thought(value, provider="codex", key="t")

    assert terminal_plain(rendered.full) == f"✱ thought\n{expected}"


def test_live_thought_rendering_strips_matched_markers() -> None:
    rendered = render_thought_live("__headline__\nbody", provider="codex")

    assert terminal_plain(rendered) == "headline\nbody"


def test_anthropic_thought_rendering_preserves_model_markers() -> None:
    value = "**claude thought**"

    rendered = render_thought(value, provider="claude", key="t")
    live = render_thought_live(value, provider="claude")

    assert terminal_plain(rendered.full) == f"✱ thought\n{value}"
    assert terminal_plain(live) == value


def test_empty_thought_rendering_keeps_empty_trace() -> None:
    rendered = render_thought("", provider="codex", key="t")

    assert terminal_plain(rendered.full) == "✱ thought\n"


def test_thought_header_has_duration_only() -> None:
    assert format_thought(2.7).plain == "✱ thought · 2.7s"


@pytest.mark.asyncio
async def test_anthropic_redacted_thinking_reaches_tui_stream(tmp_path: Path) -> None:
    stream = "\n".join(  # noqa: FLY002 - construct the SSE fixture clearly
        [
            'data: {"type":"message_start","message":{}}',
            "",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"opaque"}}',
            "",
            'data: {"type":"content_block_stop","index":0}',
            "",
            'data: {"type":"message_stop"}',
            "",
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=stream,
            request=request,
        )

    credentials = anthropic_credentials(tmp_path / "zeta.json")
    credentials.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AnthropicBackend(
        client=client,
        token_store=credentials,
        base_url="https://test.invalid/v1/messages",
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="anthropic",
        model="claude-sonnet-4-6",
        console=Console(file=output, force_terminal=False),
    )

    await app._consume_turn("hello")
    await client.aclose()

    rendered = output.getvalue()
    assert "✱ thought · redacted" in rendered
    assert "no response" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["output-items", "summary-and-raw"])
async def test_codex_thought_blocks_reach_tui_as_separate_units(
    tmp_path: Path, case: str
) -> None:
    if case == "output-items":
        events = _codex_reasoning_events([("first", ""), ("second", "")])
        expected = ("first", "second")
        expected_thought_rows = 2
    else:
        events = _codex_reasoning_events([("summary", "raw")])
        expected = ("summary",)
        expected_thought_rows = 1

    async def handler(request: httpx.Request) -> httpx.Response:
        body = (
            _codex_sse(events)
            if not handler.served
            else _codex_sse(_codex_text_events())
        )
        handler.served = True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=body,
            request=request,
        )

    handler.served = False

    credentials = codex_credentials(tmp_path / "codex.json")
    credentials.save(
        OAuthTokens(_codex_access_token(), "refresh-fixture", 4_000_000_000)
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            CodexBackend(
                client=client,
                token_store=credentials,
                base_url="https://test.invalid/codex/responses",
            ),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model=DEFAULT_CODEX_MODEL,
        console=Console(file=output, force_terminal=False),
    )
    printed = _record_prints(app)

    await app._consume_turn("hello")
    await client.aclose()

    rendered = output.getvalue()
    assert rendered.count("✱ thought ·") == expected_thought_rows
    traces = "\n".join(terminal_plain(row.full) for row in printed if isinstance(row, Fold))
    assert all(text in traces for text in expected)
    if case == "summary-and-raw":
        assert "raw" not in traces


@pytest.mark.asyncio
@pytest.mark.parametrize("redacted_first", [True, False])
async def test_anthropic_mixed_thinking_blocks_reach_tui_as_separate_lines(
    tmp_path: Path, redacted_first: bool
) -> None:
    blocks = (
        [("redacted_thinking", '"data":"opaque"'), ("thinking", '"thinking":"plan"')]
        if redacted_first
        else [
            ("thinking", '"thinking":"plan"'),
            ("redacted_thinking", '"data":"opaque"'),
        ]
    )
    lines = [
        'data: {"type":"message_start","message":{}}',
        "",
    ]
    for index, (kind, value) in enumerate(blocks):
        lines.extend(
            [
                f'data: {{"type":"content_block_start","index":{index},"content_block":{{"type":"{kind}",{value}}}}}',
                "",
            ]
        )
        if kind == "thinking":
            lines.extend(
                [
                    f'data: {{"type":"content_block_delta","index":{index},"delta":{{"type":"thinking_delta","thinking":"plan"}}}}',
                    "",
                    f'data: {{"type":"content_block_delta","index":{index},"delta":{{"type":"signature_delta","signature":"sig-{index}"}}}}',
                    "",
                ]
            )
        lines.extend(
            [
                f'data: {{"type":"content_block_stop","index":{index}}}',
                "",
            ]
        )
    lines.extend(['data: {"type":"message_stop"}', ""])

    async def handler(request: httpx.Request) -> httpx.Response:
        body = "\n".join(lines) if not handler.served else _ANTHROPIC_TEXT_SSE
        handler.served = True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=body,
            request=request,
        )

    handler.served = False

    credentials = anthropic_credentials(tmp_path / "zeta.json")
    credentials.save(OAuthTokens("access-test", "refresh-test", 4_000_000_000))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = AnthropicBackend(
        client=client,
        token_store=credentials,
        base_url="https://test.invalid/v1/messages",
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="anthropic",
        model="claude-sonnet-4-6",
        console=Console(file=output, force_terminal=False),
    )
    printed = _record_prints(app)

    await app._consume_turn("hello")
    await client.aclose()

    rendered = output.getvalue()
    assert rendered.count("✱ thought · redacted") == 1
    assert rendered.count("✱ thought ·") == 2
    traces = [terminal_plain(row.full) for row in printed if isinstance(row, Fold)]
    assert [trace.splitlines()[1:] for trace in traces] == [["plan"]]


def test_status_card_output_fixture_uses_shared_status_text() -> None:
    status = SlashStatus(
        session_id="status-fixture",
        provider="codex",
        model="gpt-5.6-luna",
        retained_tail=6,
        tokens_used_this_session=150,
        tokens_in_current_context=120,
        compaction_marker_count=1,
        pending_approvals=("approval-1 (bash)",),
        checkpoint_count=2,
        cache_read_input_tokens=60,
        cache_creation_input_tokens=30,
        uncached_input_tokens=10,
        output_tokens_this_session=50,
        context_files=("/repo/AGENTS.md",),
        hooks=("stop: true",),
        usage_history=(
            SlashUsageSnapshot(
                turn=1,
                input_tokens=10,
                output_tokens=50,
                cache_read_input_tokens=60,
                cache_creation_input_tokens=30,
                model="gpt-5.6-luna",
                estimated_cost_usd=0.000123,
            ),
        ),
        usage_cost_by_model=(
            SlashUsageSnapshot(
                turn=0,
                input_tokens=10,
                output_tokens=50,
                cache_read_input_tokens=60,
                cache_creation_input_tokens=30,
                model="gpt-5.6-luna",
                estimated_cost_usd=0.000123,
            ),
        ),
        model_window=1_050_000,
        mcp_summary="mcp: 1 mounted, 0 failed",
        explicit_finish=True,
    )

    rendered = "\n".join(
        "".join(text for _style, text in line)
        for line in tui_app_module._status_card_lines(status)
    )

    assert "unavailable_accounts: none\n" in rendered
    rendered = rendered.replace("unavailable_accounts: none\n", "")

    assert rendered == (
        "Status\n\0overlay-rule\0\n"
        "session_id: status-fixture\nprovider: codex\nmodel: gpt-5.6-luna\n"
        "otel: off\n"
        "completion_client_setups: none\n"
        "vim_mode: on\nplan_mode: off\nexplicit_finish: on\nmax_agent_depth: 3\n"
        "retained_tail: 6\ntokens_used_this_session: 150\n"
        "tokens_in_current_context: 120\ncompaction_marker_count: 1\n"
        "checkpoint_count: 2\napproval_mode: ask\napproval_policy_lock: off\n"
        "live_pending_approvals: 1 (approval-1 (bash))\n"
        "mcp: 1 mounted, 0 failed\nusage:\n  input_tokens: 10\n"
        "  output_tokens: 50\n  cache_read_tokens: 60\n  cache_write_tokens: 30\n"
        "  cache_hit_rate: 60.0%\n"
        "  cache_hit_trend: 1:60%\n  estimated_cost_usd: $0.000123\n"
        "context:\n  window: 120 / 1050000\n"
        "  fill: [--------------------] 0%\ncompaction_history:\n  none\n"
        "context_files: /repo/AGENTS.md\n"
        "hooks: stop: true\nautomatic_memory: off\nidle_compaction: off\n"
        "transcript_index_failure: none\nproject_context_health: healthy\n"
        "relay_assignment_senders: none\n"
        "\0overlay-rule\0\n"
        "↑/↓ or j/k scroll · pgup/pgdn page · home/end jump · esc close"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [40, 80, 160])
async def test_status_card_wraps_complete_project_context_health(
    tmp_path: Path, width: int
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    project_id = "p_004e3eba882987ad117afcb5a15c30ef"
    app.loop.project_context_health = ProjectContextHealth(
        "malformed_project",
        project_id,
        "project.json",
        "project metadata is malformed",
    )

    try:
        await asyncio.wait_for(app._slash_commands.dispatch_async(app, "/status"), 10)
        screen = render_full_screen(session, width, height=60)
        with set_app(session.app):
            screen.draw_all_floats()
        app._status_card.bottom()
        screen = render_full_screen(session, width, height=60)
        with set_app(session.app):
            screen.draw_all_floats()
        rendered_lines = [
            "".join(
                screen.data_buffer[row][column].char for column in range(width)
            ).rstrip()
            for row in range(60)
        ]
        rendered = "\n".join(rendered_lines)
        compact = "".join(rendered.replace("│", "").split())
        expected = (
            f"project_context_health:malformed_project({project_id}/project.json):"
            "projectmetadataismalformed"
        )

        assert expected in compact
        assert all(cell_len(line) <= width for line in rendered_lines)
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_status_names_a_fresh_home_without_the_registry_error_code(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    # A fresh zeta home has no projects directory yet: a normal state, not an error.
    registry_root = tmp_path / "fresh-home" / "projects"
    projection = await await_or_fail(
        asyncio.to_thread(lambda: ProjectRegistry(registry_root).project_context_projection(None)),
        what="fresh-home project projection",
    )
    app.loop.project_context_health = projection.health

    try:
        await await_or_fail(app._slash_commands.dispatch_async(app, "/status"), what="/status")
        screen = render_full_screen(session, 80, height=60)
        with set_app(session.app):
            screen.draw_all_floats()
        app._status_card.bottom()
        screen = render_full_screen(session, 80, height=60)
        with set_app(session.app):
            screen.draw_all_floats()
        rows = [
            "".join(screen.data_buffer[row][column].char for column in range(80)).strip(" │")
            for row in range(60)
        ]

        assert "project_context_health: no project registry yet" in rows
        assert not any("project_registry_unavailable" in row for row in rows)
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_status_card_wraps_long_path_at_separator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    width = 40
    app._active_session = session
    app._install_full_screen_layout(session)
    path = "/Users/henry/zeta/wrap-word-boundary/long-token"
    status = SlashStatus(
        session_id="status-wrap",
        provider="codex",
        model="offline",
        retained_tail=0,
        tokens_used_this_session=0,
        tokens_in_current_context=None,
        compaction_marker_count=0,
        pending_approvals=(),
        context_files=(path,),
    )
    try:
        app.open_status_card(status)
        screen = render_full_screen(session, width, height=60)
        with set_app(session.app):
            screen.draw_all_floats()
        rendered_lines = [
            "".join(screen.data_buffer[row][column].char for column in range(width)).rstrip()
            for row in range(60)
        ]
        path_lines = [
            line.strip(" │")
            for line in rendered_lines
            if "INSERT" not in line
            and any(part in line for part in ("Users", "wrap-word-boundary", "long-token"))
        ]

        assert path_lines
        assert "long-token" in "".join(path_lines)
        if width == 40:
            assert path_lines[0] == "context_files: /Users/henry/zeta/"
        else:
            assert path_lines == [f"context_files: {path}"]
        assert all(cell_len(line) <= width for line in rendered_lines)
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_status_card_renders_viewed_session_transcript_index_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    viewed = app._agent_navigation.root_path / "child-session"
    app._agent_navigation.current_path = viewed
    requested: list[str] = []

    def failure(session_id: str) -> str:
        requested.append(session_id)
        return "disk full; pending changes will retry"

    monkeypatch.setattr(app.loop, "transcript_index_failure", failure, raising=False)
    app.loop.project_context_health = SimpleNamespace(
        summary="malformed_memory (p_root/memory/state.md): project memory is malformed"
    )
    vars(app.loop._background_owner)["project_context_loops"] = {
        "child-session": SimpleNamespace(
            project_context_health=SimpleNamespace(
                summary=(
                    "malformed_memory (p_child/memory/brief.md): "
                    "project memory is malformed"
                )
            )
        )
    }
    monkeypatch.setattr(
        AgentLoop,
        "connection_setup_counts",
        lambda _loop: ({"provider": "codex", "model": "gpt-test", "count": 1},),
        raising=False,
    )

    try:
        lines = tui_app_module._status_card_lines(app.slash_status())
        rendered = "\n".join("".join(text for _style, text in line) for line in lines)

        assert requested == ["child-session"]
        assert (
            "transcript_index_failure: disk full; pending changes will retry"
            in rendered
        )
        assert (
            "project_context_health:malformed_memory"
            "(p_child/memory/brief.md):projectmemoryismalformed"
            in "".join(rendered.split())
        )
        assert "completion_client_setups: codex/gpt-test=1" in rendered

        app._agent_navigation.current_path = app._agent_navigation.root_path
        lines = tui_app_module._status_card_lines(app.slash_status())
        rendered = "\n".join("".join(text for _style, text in line) for line in lines)
        assert (
            "project_context_health:malformed_memory"
            "(p_root/memory/state.md):projectmemoryismalformed"
            in "".join(rendered.split())
        )
    finally:
        await app.close()


@pytest.mark.parametrize(
    "state", ["streaming", "tool-running", "idle", "interrupted", "compacting"]
)
def test_status_bar_supports_all_session_states(state: str) -> None:
    rendered = format_status(
        "fake",
        "offline",
        state,
        session_id="abcdef123456",
        token_count=12,
        width=120,
    )

    # idle is the resting state, so the bar leaves it out.
    assert (state in rendered.plain) is (state != "idle")
    assert "abcdef12" in rendered.plain


@pytest.mark.parametrize("state", ["tool-running", "interrupted", "compacting"])
def test_special_status_states_override_spinner(state: str) -> None:
    rendered = format_status(
        "fake",
        "offline",
        state,
        streaming=True,
        spinner_active=True,
        spinner_frame=2,
    )

    if state == "tool-running":
        assert rendered.plain.startswith("● tool-running")
    else:
        assert rendered.plain.startswith(state)
    assert "esc interrupt" not in rendered.plain


def test_truncated_response_notice_is_dim() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            data={"truncated": True},
        )
    )

    assert isinstance(rendered, Text)
    assert rendered.plain == "response truncated (stream ended early)"
    assert rendered.style == DIM

    transcript = TranscriptWidget()
    transcript.append(rendered)
    for width in (40, 80):
        lines = transcript.lines(width)
        assert sum(line.count(rendered.plain) for line in lines) == 1
        assert all(cell_len(Text.from_ansi(line).plain) <= width for line in lines)

    output = StringIO()
    Console(
        file=output,
        force_terminal=True,
        color_system="truecolor",
        width=40,
        theme=RICH_THEME,
    ).print(rendered)
    escaped = output.getvalue()
    assert escaped.count(rendered.plain) == 1
    assert not _contains_background_sgr(escaped)


def test_turn_end_completion_classification_is_visible() -> None:
    for completion, expected in (
        ("refusal", "model refused to answer"),
        ("content_filter", "model response blocked by content filter"),
    ):
        rendered = render_event(
            StreamEvent(StreamEventType.TURN_END, data={"completion": completion})
        )
        assert rendered is not None
        assert expected in rendered.plain
    assert (
        render_event(StreamEvent(StreamEventType.TURN_END, data={"completion": "empty"}))
        is None
    )


def test_retry_notice_is_dim() -> None:
    rendered = render_event(
        StreamEvent(
            StreamEventType.RETRY,
            data={"text": "retrying (1/3) in 1s — 503 server error"},
        )
    )

    assert isinstance(rendered, Text)
    assert rendered.plain == "retrying (1/3) in 1s — 503 server error"
    assert rendered.style == DIM


def test_tool_output_limit_recovery_and_error_render_in_scrollback() -> None:
    notice = render_event(
        StreamEvent(
            StreamEventType.RETRY,
            data={
                "kind": "output_limit_recovery",
                "reason": "max_tokens",
                "text": "output token limit reached while writing a <write> call",
            },
        )
    )
    error = render_event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo(
                "max_tokens",
                "the model reached its output-token limit while thinking and did not produce a reply",
            ),
        )
    )

    assert isinstance(notice, Text)
    assert notice.plain == "output token limit reached while writing a <write> call"
    assert error is not None
    rendered_error = terminal_plain(error)
    assert "max_tokens" in rendered_error
    assert "output-token limit" in rendered_error


@pytest.mark.asyncio
async def test_early_close_retry_drops_inline_partial_from_scrollback(
    tmp_path: Path,
) -> None:
    """A discarded assistant partial must not leak into inline scrollback."""

    class EarlyCloseRetryBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0
            self.retry_waits: list[float] = []

        async def _completion_wait(self, delay: float) -> None:
            self.retry_waits.append(delay)

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_START)
            if self.calls == 1:
                yield StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=TextContent("pre-close partial"),
                )
                yield StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    tool_call=ToolCall("partial-call", "read", {"path": "discard-me"}),
                    data={"tool_call_delta": '{"path":"discard-me'},
                )
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent("post-retry reply"),
            )
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(
                    MessageRole.ASSISTANT, [TextContent("post-retry reply")]
                ),
            )

    output = StringIO()
    backend = EarlyCloseRetryBackend()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            tool_schemas=[],
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=_test_console(output),
    )

    await app._consume_turn("hi")

    plain = Text.from_ansi(output.getvalue()).plain
    assert "provider error (stream_error), retry scheduled" in plain
    assert "post-retry reply" in plain
    assert "pre-close partial" not in plain
    assert "discard-me" not in plain
    assert backend.calls == 2
    assert len(backend.retry_waits) == 1


@pytest.mark.asyncio
async def test_truncated_response_notice_is_printed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda *_args: 0.0
    )

    class TruncatedBackend(CompletionBackend):
        def __init__(self) -> None:
            self.calls = 0

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            yield StreamEvent(StreamEventType.MESSAGE_START)
            if self.calls == 1:
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT),
                    data={"truncated": True},
                )
                return
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    output = StringIO()
    app = TUIApp(
        AgentLoop(
            TruncatedBackend(),
            ConversationStore(tmp_path / "sessions"),
            tool_schemas=[],
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    await app._consume_turn("hello")

    assert output.getvalue().count("response truncated (stream ended early)") == 1
    assert "no response" not in output.getvalue()


def test_stream_kind_switch_keeps_partial_assistant_transient(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    rendered = []
    app._print = rendered.append

    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("| name | value |\n| --- | --- |"),
        )
    )
    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent("plan\n"),
        )
    )
    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("after\n"),
        )
    )

    assert isinstance(rendered[0], Fold)
    assert rendered[0].full.plain.startswith("✱ thought · ")
    assert rendered[0].full.plain.endswith("\nplan\n")
    assert all("| name | value |" not in terminal_plain(item) for item in rendered)


def test_thought_stream_is_visible_before_completion(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent("first\n"),
        )
    )
    assert [Text.from_ansi(line).plain for line in app._transcript.lines(120)] == [
        "first"
    ]

    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent("second"),
        )
    )
    assert [Text.from_ansi(line).plain for line in app._transcript.lines(120)] == [
        "first",
        "second",
    ]

    app._flush_pending_stream()
    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert len(rendered) == 1 and rendered[0].startswith("✱ thought · ")
    assert app._transcript.toggle_all_folds()
    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert rendered[1:] == ["first", "second"]


def test_adjacent_signed_thought_blocks_keep_separate_units(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    for content in (
        ThinkingContent("block-one", "sig-1"),
        ThinkingContent("block-two", "sig-2"),
    ):
        app._consume_text(StreamEvent(StreamEventType.MESSAGE_UPDATE, content=content))
    app._flush_pending_stream()

    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert sum(line.startswith("✱ thought ·") for line in rendered) == 2
    assert app._transcript.toggle_all_folds()
    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert rendered.count("block-one") == 1
    assert rendered.count("block-two") == 1


def test_thought_commit_keeps_logical_lines_for_resize(tmp_path: Path) -> None:
    source = "logical-line-that-reflows"
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent(source),
        )
    )
    app._flush_pending_stream()

    assert any(
        isinstance(unit, Fold) and source in unit.full.plain for unit in app._transcript.units
    )
    assert app._transcript.toggle_all_folds()
    narrow = [Text.from_ansi(line).plain for line in app._transcript.lines(18)]
    wide = [Text.from_ansi(line).plain for line in app._transcript.lines(80)]
    assert len([line for line in narrow if line]) > len(wide)
    assert wide[-1] == source


def test_thought_updates_keep_active_unit_after_interleaved_output(
    tmp_path: Path,
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._presenter.start_thinking(render_thought_live("partial"))
    app._transcript.append(Text("tool output"))
    app._presenter.update_thinking(render_thought_live("complete"))
    app._presenter.finish_thinking(render_thought("complete", 1.0, key="t"))
    assert app._transcript.toggle_all_folds()

    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert sum(line.startswith("✱ thought ·") for line in rendered) == 1
    assert rendered.count("complete") == 1
    assert "partial" not in rendered
    assert "tool output" in rendered


def test_thought_duration_survives_unrelated_background_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter((10.0, 10.25))
    monkeypatch.setattr("zeta.tui.runtime.stream.time.monotonic", lambda: next(ticks))
    output = StringIO()
    app = _test_tui_app(ConversationStore(tmp_path), output)
    app._active_session = app._make_session()

    try:
        app._consume_text(
            StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=ThinkingContent("plan"),
            )
        )
        app._handle_background_event(
            StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data={
                    "kind": "task_exited",
                    "task_id": "background-task",
                    "headline": "finished",
                    "exit_code": 0,
                },
            )
        )
        app._flush_pending_stream()
        assert app._transcript.toggle_all_folds()

        rendered = "\n".join(
            Text.from_ansi(line).plain for line in app._transcript.lines(120)
        )
        assert "✱ thought · 0.2s" in rendered
        assert "plan" in rendered
    finally:
        monkeypatch.undo()
        asyncio.run(app.close())


def test_thought_duration_uses_local_monotonic_lifecycle_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter((10.0, 10.25))
    monkeypatch.setattr("zeta.tui.runtime.stream.time.monotonic", lambda: next(ticks))
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent("plan"),
        )
    )
    app._flush_pending_stream()

    rendered = "\n".join(
        line.strip() for line in Text.from_ansi(output.getvalue()).plain.splitlines()
    )
    # Printed outside the full-screen view, a thought shows its folded line.
    assert "✱ thought · 0.2s" in rendered
    assert "plan" not in rendered
    monkeypatch.undo()
    asyncio.run(app.close())


def test_assistant_renderables_share_one_logical_unit(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )

    app._active_session = app._make_session()
    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(
                "first paragraph\nsecond paragraph\n```python\nprint('hi')\n```"
            ),
        )
    )
    app._finish_message(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(
                MessageRole.ASSISTANT,
                [
                    TextContent(
                        "first paragraph\nsecond paragraph\n```python\nprint('hi')\n```"
                    )
                ],
            ),
        )
    )
    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert rendered[:2] == ["first paragraph second paragraph", ""]
    assert "print('hi')" in "\n".join(rendered)


@pytest.mark.asyncio
async def test_error_flushes_assistant_before_error(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            ErrorBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session()
    rendered = []

    def capture(renderable: object | None) -> None:
        if renderable is not None:
            rendered.append(renderable)

    app._print = capture

    await app._consume_turn("prompt")

    line_index = next(
        index
        for index, item in enumerate(rendered)
        if getattr(item, "plain", "").startswith("| name | value |")
    )
    error_index = next(
        index
        for index, item in enumerate(rendered)
        if "provider failure · backend_error" in renderable_plain(item)
    )
    assert line_index < error_index
    await app.close()


@pytest.mark.asyncio
async def test_verbose_error_flushes_before_raw_error(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            ErrorBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        verbose=True,
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session()
    rendered = []

    def capture(renderable: object | None) -> None:
        if renderable is not None:
            rendered.append(renderable)

    app._print = capture

    await app._consume_turn("prompt")

    line_index = next(
        index
        for index, item in enumerate(rendered)
        if getattr(item, "plain", "").startswith("| name | value |")
    )
    raw_error_index = next(
        index
        for index, item in enumerate(rendered)
        if '"type": "error"' in getattr(item, "plain", "")
    )
    pretty_error_index = next(
        index
        for index, item in enumerate(rendered)
        if "provider failure · backend_error" in renderable_plain(item)
    )
    assert line_index < raw_error_index < pretty_error_index
    await app.close()


@pytest.mark.parametrize(
    ("event", "raw_marker"),
    [
        (
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_START,
                tool_call=ToolCall("call-1", "read", {}),
            ),
            "tool_execution_start",
        ),
        (
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=ToolCall("call-1", "read", {}),
                tool_result=ToolResult("call-1", "done"),
            ),
            "tool_execution_end",
        ),
        (
            StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=ThinkingContent("plan\n"),
            ),
            "plan",
        ),
    ],
)
@pytest.mark.asyncio
async def test_verbose_transition_flushes_before_raw_event(
    tmp_path: Path,
    event: StreamEvent,
    raw_marker: str,
) -> None:
    backend = EventBackend(event)
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        verbose=True,
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session()
    rendered = []

    def capture(renderable: object | None) -> None:
        if renderable is not None:
            rendered.append(renderable)

    app._print = capture

    await app._consume_turn("prompt")

    line_index = next(
        index
        for index, item in enumerate(rendered)
        if getattr(item, "plain", "").startswith("| name | value |")
    )
    raw_index = next(
        index
        for index, item in enumerate(rendered)
        if getattr(item, "plain", "").startswith("{") and raw_marker in item.plain
    )
    assert line_index < raw_index
    # a thinking-only stream ends early and retries; tool events end the turn at once
    retried = event.type is StreamEventType.MESSAGE_UPDATE
    assert backend.attempts == (MAX_PROVIDER_ATTEMPTS if retried else 1)
    assert len(backend.retry_waits) == backend.attempts - 1
    await app.close()


def _panel(app: TUIApp) -> QueuedPanel:
    return queued_panel(app._agent_navigation, app.queued_messages)


def _panel_text(app: TUIApp) -> str:
    return "".join(text for _style, text in queued_lines(_panel(app), 80))


@pytest.mark.asyncio
async def test_queued_panel_follows_the_viewed_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    child = child_store.session_dir
    child_store.agent_lifecycle_path.write_text(
        json.dumps(
            {
                "description": "Worker",
                "agent_type": "worker",
                "state": "running",
                "handle": "root:worker",
            }
        )
    )
    prompt = await asyncio.to_thread(
        child_store.pending_prompt_queue.append, "child one"
    )
    monkeypatch.setattr(
        TUIApp, "queued_messages", property(lambda _self: ("main one", "main two"))
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    navigation = app._agent_navigation

    assert _panel(app) == QueuedPanel("main", ("main one", "main two"))
    assert "queued · main · 2" in _panel_text(app)
    assert "child one" not in _panel_text(app)

    navigation.refresh(force=True)
    navigation.selected_index = next(
        index for index, entry in enumerate(navigation.entries) if entry.path == child
    )
    navigation.open_selected()
    await wait_until(lambda: _panel(app).messages == ("child one",))
    assert _panel(app) == QueuedPanel("root:worker", ("child one",), 2)
    text = _panel_text(app)
    assert "queued · root:worker · 1" in text
    assert "main · 2 queued" in text
    assert "main one" not in text

    await asyncio.to_thread(child_store.pending_prompt_queue.acknowledge, prompt.id)
    navigation.refresh(force=True)
    await wait_until(lambda: _panel(app).messages == ())
    assert _panel_text(app).strip() == "main · 2 queued"

    navigation.back_to_parent()
    await navigation.wait_for_publication()
    assert _panel(app) == QueuedPanel("main", ("main one", "main two"))
    child_store.close()
    await app.close()


@pytest.mark.asyncio
async def test_queued_user_output_waits_for_assistant_flush(tmp_path: Path) -> None:
    backend = QueueOrderBackend()
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    with create_pipe_input() as pipe:
        run_task = asyncio.create_task(app.run(app_session(app, pipe)))
        pipe.send_text("first\r")
        await await_or_fail(backend.started.wait(), what="first turn start")
        pipe.send_text("second\r")
        await wait_until(lambda: app.queued_messages == ("second",))
        assert "› second" in "".join(
            text for _style, text in queued_lines(_panel(app), 80)
        )
        backend.release.set()
        await wait_until(lambda: len(backend.calls) == 2)
        assert app.queued_messages == ()
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="app exit")

    rendered = output.getvalue()
    assert rendered.index("name") < rendered.index("second")


@pytest.mark.asyncio
async def test_failed_steer_presentation_keeps_follow_up_behind_active_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = GateBackend()
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    loop = asyncio.get_running_loop()
    after_failure = loop.create_future()
    presented: list[str] = []
    print_user = app._print_user

    def fail_once(message: Message) -> None:
        text = next(
            block.text for block in message.content if isinstance(block, TextContent)
        )
        presented.append(text)
        if text == "broken" and presented.count("broken") == 1:
            loop.call_soon(lambda: after_failure.set_result(presented.copy()))
            raise RuntimeError("failed to present steer")
        print_user(message)

    # test-contract: seam inject a presentation exception before provider admission
    monkeypatch.setattr(app, "_print_user", fail_once)
    try:
        app._submit_input("first")
        await await_or_fail(backend.started.wait(), what="first turn start")
        app._submit_input("broken", steer=True)
        app._submit_input("follow-up")

        assert await await_or_fail(after_failure, what="steer presentation") == [
            "first",
            "broken",
        ]
        backend.release.set()
        await wait_until(lambda: "reply 1" in output.getvalue())
        assert presented == ["first", "broken", "follow-up"]
        assert output.getvalue().index("reply 0") < output.getvalue().index("follow-up")
    finally:
        backend.release.set()
        await app.close()


@pytest.mark.asyncio
async def test_ctrl_d_resets_cursor_before_prompt_toolkit_exit() -> None:
    stream = StringIO()
    output = Vt100_Output(stream, lambda: Size(rows=24, columns=80))
    original_quit = output.quit_alternate_screen

    def quit_alternate_screen_with_forced_flush() -> None:
        original_quit()
        output.flush()
        rendered = stream.getvalue().encode()
        assert b"\x1b[0 q" in rendered
        assert rendered.index(b"\x1b[0 q") < rendered.index(b"\x1b[?1049l")

    output.quit_alternate_screen = quit_alternate_screen_with_forced_flush  # type: ignore[method-assign]
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=output,
            key_bindings=build_key_bindings(
                on_interrupt=lambda: None,
                on_exit=lambda: session.app.exit(exception=EOFError()),
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
            ),
            multiline=True,
            editing_mode=EditingMode.VI,
        )
        prompt = asyncio.create_task(session.prompt_async())
        pipe.send_text("\x04")
        with pytest.raises(EOFError):
            await asyncio.wait_for(prompt, 10)



@pytest.mark.asyncio
async def test_modify_other_keys_is_on_only_while_zeta_owns_the_terminal() -> None:
    stream = StringIO()
    output = Vt100_Output(stream, lambda: Size(rows=24, columns=80))
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=output,
            key_bindings=build_key_bindings(
                on_interrupt=lambda: None,
                on_exit=lambda: session.app.exit(exception=EOFError()),
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
            ),
            multiline=True,
        )
        ready = asyncio.Event()
        prompt = asyncio.create_task(session.prompt_async(pre_run=ready.set))
        await await_or_fail(ready.wait(), what="prompt start")
        await wait_until(lambda: "\x1b[>4;1m" in stream.getvalue())
        # Ctrl+Z and $EDITOR hand the terminal over through run_in_terminal.
        await await_or_fail(
            run_in_terminal(lambda: stream.write("<other program>")),
            what="run_in_terminal",
        )
        await wait_until(lambda: stream.getvalue().count("\x1b[>4;1m") == 2)
        pipe.send_text("\x04")
        with pytest.raises(EOFError):
            await await_or_fail(prompt, what="prompt exit")
        session.restore_terminal()

    written = stream.getvalue()
    before, after = written.split("<other program>")
    switch = r"\x1b\[>4(;1)?m"
    # On for zeta, off for the other program, on again, then off at exit and
    # again in restore_terminal.
    assert re.findall(switch, before) == [";1", ""]
    assert re.findall(switch, after) == [";1", "", ""]


def test_main_exits_on_ctrl_d_at_empty_prompt(tmp_path: Path) -> None:
    with open_pty() as (master_fd, slave_fd):
        env = _scripted_terminal_env(tmp_path / "zeta-home")
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.support.scripted_tui",
                "--provider",
                "codex",
            ],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            close_fds=True,
        )
        try:
            output = bytearray()
            read_pty_until(master_fd, b" \xe2\x80\xba ", process=process, output=output)

            os.write(master_fd, b"\x04")
            read_pty_until(master_fd, b"\x1b[?1049l", process=process, output=output)
            reap_process(process, timeout=10)
            # The child has exited, so the rest of its output is already queued.
            while select.select([master_fd], [], [], 0)[0]:
                output.extend(os.read(master_fd, 4096))
            assert process.returncode == 0
            assert b"\x1b[?1049h" in output
            assert b"\x1b[?1049l" in output
            assert b"\x1b[0 q" in output
            assert output.index(b"\x1b[0 q") < output.index(b"\x1b[?1049l")
            assert output.count(b"\x1b[?1049h") == 1
        finally:
            if process.poll() is None:
                process.kill()
                reap_process(process, timeout=10)


def test_main_pty_emits_vim_cursor_shapes_and_resets_on_toggle(
    tmp_path: Path,
) -> None:
    master_fd, slave_fd = pty.openpty()
    env = _scripted_terminal_env(tmp_path / "zeta-home")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.support.scripted_tui",
            "--provider",
            "codex",
        ],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)
    output = bytearray()

    def read_until(needle: bytes, start: int = 0) -> None:
        read_pty_until(master_fd, needle, process=process, output=output, start=start)

    try:
        read_until(b" \xe2\x80\xba ")
        read_until(b"\x1b[6 q")

        os.write(master_fd, b"\x1b")
        read_until(b"\x1b[2 q")

        start = len(output)
        os.write(master_fd, b"i")
        read_until(b"\x1b[6 q", start)

        start = len(output)
        os.write(master_fd, b"/vim off\r")
        read_until(b"vim mode: off", start)
        read_until(b"\x1b[0 q", start)

        os.write(master_fd, b"\x04")
        read_until(b"\x1b[?1049l")
        reap_process(process, timeout=10)
        assert process.returncode == 0
    finally:
        if process.poll() is None:
            process.kill()
            reap_process(process, timeout=10)
        os.close(master_fd)


def test_main_pty_normal_command_then_queued_enter_submits(
    tmp_path: Path,
) -> None:
    with open_pty() as (master_fd, slave_fd):
        env = _scripted_terminal_env(tmp_path / "zeta-home")
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.support.scripted_tui",
                "--provider",
                "codex",
            ],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            close_fds=True,
        )
        output = bytearray()

        def read_until(needle: bytes, start: int = 0) -> None:
            read_pty_until(master_fd, needle, process=process, output=output, start=start)

        try:
            read_until(b" \xe2\x80\xba ")
            start = len(output)
            os.write(master_fd, b"abc\x1bx\r")
            read_until(b"the scripted test backend", start)
            assert b"you said: ab" in output[start:]
        finally:
            if process.poll() is None:
                os.write(master_fd, b"\x04")
                read_pty_until(master_fd, b"\x1b[?1049l", process=process, output=output)
                reap_process(process, timeout=10)
            assert process.returncode == 0


def test_main_import_compatibility() -> None:
    from zeta.cli.main import main as cli_main
    from zeta.tui import main as tui_main
    from zeta.tui.app import main as app_main

    assert tui_main is cli_main
    assert app_main is cli_main


def test_tui_import_does_not_load_cli() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import zeta.tui; raise SystemExit('zeta.cli' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_completed_markdown_fixture_renders_the_capability_set() -> None:
    source = dedent(
        """
        # heading

        **bold** *italic* ***both*** ~~strike~~ `code` [link](https://example.com)

        - [x] done
          - nested
        1. ordered
        2. second

        > quote
        >
        > > nested quote

        | left | center | right |
        | :--- | :----: | ----: |
        | one | two | 3 |

        ```python
        print("python")
        ```

        ```ts
        const value = 1
        ```

        ```diff
        - old
        + new
        ```

        ---

        escaped \\*literal\\* and a hard break\\
        next line
        """
    ).strip()
    output = StringIO()
    rendered_console = _test_console(output, width=72)
    rendered_console.print(render_markdown(source))
    rendered = output.getvalue()
    plain = Text.from_ansi(rendered).plain

    assert "heading" in plain
    assert "bold" in plain and "italic" in plain and "both" in plain
    assert "strike" in plain and "code" in plain
    assert "link (https://example.com)" in plain
    assert "[x] done" in plain and "nested" in plain
    assert "│ quote" in plain and "│ │ nested quote" in plain
    assert "left" in plain and "center" in plain and "right" in plain
    assert 'print("python")' in plain and "const value = 1" in plain
    assert "old" in plain and "new" in plain
    assert "literal*" in plain and "hard break\nnext line" in plain
    assert "\x1b[9m" in rendered
    assert not _contains_background_sgr(rendered)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("<div>raw html</div>", "<div>raw html</div>"),
        ("    indented code", "indented code"),
    ],
)
def test_completed_markdown_keeps_visible_literal_blocks(
    source: str, expected: str
) -> None:
    output = StringIO()
    _test_console(output).print(render_markdown(source))

    assert expected in Text.from_ansi(output.getvalue()).plain


def test_completed_message_replaces_streaming_unit_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    source = "# completed\n\n- item"
    calls: list[str] = []
    real_renderer = render_markdown

    def spy(value: str):
        calls.append(value)
        return real_renderer(value)

    monkeypatch.setattr("zeta.tui.runtime.stream.render_markdown", spy)
    app._consume_text(
        StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent(source))
    )
    unit = app._transcript._units[0]
    assert getattr(unit.value, "plain", None) == source

    app._finish_message(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(source)]),
        )
    )

    assert calls == [source]
    assert app._transcript._units[0] is unit
    assert type(unit.value).__name__ == "MarkdownDocument"
    assert "completed" in "\n".join(app._transcript.lines(80))


@pytest.mark.parametrize(
    ("source", "sentinel"),
    [
        ("- item\n\n  > blockquote-sentinel", "blockquote-sentinel"),
        ("- item\n\n  ```text\n  fenced-sentinel\n  ```", "fenced-sentinel"),
        (
            "- item\n\n  | name |\n  | --- |\n  | table-sentinel |",
            "table-sentinel",
        ),
        ("- item\n\n  # heading-sentinel", "heading-sentinel"),
        ("- item\n  - nested-list-sentinel", "nested-list-sentinel"),
    ],
)
@pytest.mark.asyncio
async def test_assistant_preserves_blocks_nested_in_list_items(
    tmp_path: Path, source: str, sentinel: str
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        app._consume_text(
            StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=TextContent(source),
            )
        )
        streaming = "\n".join(
            Text.from_ansi(line).plain for line in app._transcript.lines(80)
        )
        assert sentinel in streaming

        app._finish_message(
            StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent(source)]),
            )
        )

        completed = "\n".join(
            Text.from_ansi(line).plain for line in app._transcript.lines(80)
        )
        assert sentinel in completed


def test_mixed_assistant_tool_transcript_commits_each_text_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ToolCall("mixed-1", "read", {"path": "README.md"})
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    calls: list[str] = []
    real_renderer = render_markdown

    def spy(value: str):
        calls.append(value)
        return real_renderer(value)

    monkeypatch.setattr("zeta.tui.runtime.stream.render_markdown", spy)
    before = "**before tool**"
    after = "**after tool**"
    events = [
        StreamEvent(StreamEventType.MESSAGE_START),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(before),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ToolUseContent(call),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(
                MessageRole.ASSISTANT,
                [TextContent(before), ToolUseContent(call)],
            ),
        ),
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call),
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "tool result"),
        ),
        StreamEvent(StreamEventType.MESSAGE_START),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(after),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(after)]),
        ),
    ]
    for event in events:
        app._prepare_stream_event(event)
        app._handle_tool_event(event)
        if event.type is StreamEventType.MESSAGE_UPDATE:
            app._consume_text(event)
        elif event.type is StreamEventType.MESSAGE_END:
            app._finish_message(event)

    plain = "\n".join(Text.from_ansi(line).plain for line in app._transcript.lines(80))
    assert plain.count("before tool") == 1
    assert plain.count("after tool") == 1
    assert calls == [before, after]
    assert type(app._transcript.units[0]).__name__ == "MarkdownDocument"
    before_line = next(
        line for line in app._transcript.lines(80) if "before tool" in line
    )
    assert "\x1b[1;" in before_line


def test_hostile_markdown_falls_back_after_parse_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "\n".join(
        [
            "*" * 10000,
            "`" * 10000,
            *(f"- item {index}" for index in range(10000)),
            ">" * 500 + " tail",
        ]
    )
    parse = Mock(wraps=markdown_module._MARKDOWN.parse)
    monkeypatch.setattr(markdown_module._MARKDOWN, "parse", parse)
    monkeypatch.setattr(markdown_module, "_MAX_MARKDOWN_SECONDS", -1)

    document = render_markdown(source)
    output = StringIO()
    _test_console(output, width=80).print(document)

    assert document.nodes is None
    parse.assert_called_once_with(source)


def test_large_markdown_table_falls_back_within_render_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(markdown_module, "_MAX_MARKDOWN_SECONDS", float("inf"))
    source = "| name | value |\n| --- | --- |\n" + "\n".join(
        f"| row-{index} | value |" for index in range(10_000)
    )
    output = StringIO()
    _test_console(output).print(render_markdown(source))

    # The fallback path prints the raw source literally, so the pipe
    # syntax survives; a real Rich table would replace it with box glyphs.
    # That literal presence is the real invariant this test enforces —
    # fallback engaged instead of walking every cell.
    plain = Text.from_ansi(output.getvalue()).plain
    assert "| row-9999 | value |" in plain


def test_full_stream_preserves_inline_literals(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    source = "foo_bar_baz\n\\*literal\\*\n`a_b_c`\n**bold** mid _text_\n"

    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(source),
        )
    )
    app._finish_message(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(source)]),
        )
    )

    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert rendered == ["foo_bar_baz *literal* a_b_c bold mid text"]


def test_markdown_stream_preserves_model_line_structure(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    source = [
        "pick what sounds fun:",
        "",
        "1. **take a walk** — get some air.",
        "2. **read a book** — settle in.",
        "3. **make a meal** — try a recipe.",
        "4. **play a game** — choose one.",
        "5. **call a friend** — catch up.",
    ]

    app._print_committed(source)
    app._flush_markdown()

    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert rendered == [
        "pick what sounds fun:",
        "",
        "1. take a walk — get some air.",
        "2. read a book — settle in.",
        "3. make a meal — try a recipe.",
        "4. play a game — choose one.",
        "5. call a friend — catch up.",
    ]


def test_completed_message_renders_final_message_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    source = (
        "1. **Round 2 (parallel):** use **four** workers, then **single `fallback`**."
    )
    partial = source[: source.index("`fallback`") + 1]
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent(partial),
        )
    )
    app._finish_message(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(source)]),
        )
    )

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert rendered == (
        "1. Round 2 (parallel): use four workers, then single fallback."
    )
    assert "**" not in rendered


def test_completed_message_rerenders_text_split_by_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    events = [
        StreamEvent(StreamEventType.MESSAGE_START),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("before **"),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ThinkingContent("plan"),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("bold** after"),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(
                MessageRole.ASSISTANT,
                [
                    TextContent("before **"),
                    ThinkingContent("plan"),
                    TextContent("bold** after"),
                ],
            ),
        ),
    ]
    for event in events:
        app._prepare_stream_event(event)
        if event.type is StreamEventType.MESSAGE_UPDATE:
            app._consume_text(event)
        elif event.type is StreamEventType.MESSAGE_END:
            app._finish_message(event)

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "**" not in rendered
    assert "before bold after" in rendered


def test_completed_message_rerenders_text_split_by_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    call = ToolCall("split-1", "read", {"path": "README.md"})
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    events = [
        StreamEvent(StreamEventType.MESSAGE_START),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("before **"),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=ToolUseContent(call),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("bold** after"),
        ),
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(
                MessageRole.ASSISTANT,
                [
                    TextContent("before **"),
                    ToolUseContent(call),
                    TextContent("bold** after"),
                ],
            ),
        ),
    ]
    for event in events:
        app._prepare_stream_event(event)
        if event.type is StreamEventType.MESSAGE_UPDATE:
            app._consume_text(event)
        elif event.type is StreamEventType.MESSAGE_END:
            app._finish_message(event)

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "**" not in rendered
    assert "before bold after" in rendered


@pytest.mark.asyncio
async def test_full_screen_startup_replay_requests_redraw_without_input(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("remembered")]),
            MessageOrigin.USER,
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    invalidations: list[str] = []

    async def stop_full_screen(
        session: FullScreenPromptSession, prompt_task: asyncio.Task[object] | None
    ) -> None:
        del session, prompt_task
        app.request_exit()

    app._run_full_screen = stop_full_screen  # type: ignore[method-assign]
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        original_invalidate = session.app.invalidate

        def spy_invalidate() -> None:
            invalidations.append(Text.from_ansi(app._transcript.render(120)).plain)
            original_invalidate()

        session.app.invalidate = spy_invalidate
        run_task = asyncio.create_task(app.run(session))
        await run_task
        assert any("remembered" in rendered for rendered in invalidations)
        assert "remembered" in Text.from_ansi(app._transcript.render(120)).plain


@pytest.mark.asyncio
async def test_startup_replay_rejects_actions_and_defers_runtime_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("remembered")]), MessageOrigin.USER
        )
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()
    handled_events: list[StreamEvent] = []

    async def delayed_replay(*, batch_size: int = 1) -> bool:
        del batch_size
        app._presenter.clear()
        app._print_system("remembered transcript")
        replay_started.set()
        await release_replay.wait()
        return True

    monkeypatch.setattr(app, "_rebuild_transcript_async", delayed_replay)
    monkeypatch.setattr(app, "_handle_background_event_now", handled_events.append)
    with create_pipe_input() as pipe:
        session = app_session(app, pipe)
        run_task = asyncio.create_task(app.run(session))
        await replay_started.wait()

        app._submit_input("new message")
        app._submit_input("/checkpoint during-load")
        app.undo_sent_turn()
        event = StreamEvent(StreamEventType.TOOL_EXECUTION_START)
        app._handle_background_event(event)
        app._handle_background_notice("runtime notice")

        assert app._loop_state == "loading"
        assert app.queued_messages == ()
        assert handled_events == []
        assert "during-load" not in app._transcript.render(120)

        release_replay.set()
        await wait_until(lambda: handled_events == [event])
        pipe.send_text("\x04")
        await run_task

    rendered = Text.from_ansi(output.getvalue()).plain
    assert rendered.index("remembered transcript") < rendered.index("runtime notice")
    assert rendered.index("runtime notice") < rendered.index(
        "unavailable while transcript is loading"
    )
    assert rendered.count("unavailable while transcript is loading") == 3


@pytest.mark.asyncio
async def test_startup_submissions_keep_order_through_mcp_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    replay_started = asyncio.Event()
    replay_release = asyncio.Event()
    mcp_started = asyncio.Event()
    mcp_release = asyncio.Event()
    submitted: list[str] = []
    submit_input = app._submit_input

    async def delayed_replay(*, batch_size: int = 1) -> bool:
        del batch_size
        replay_started.set()
        await await_or_fail(replay_release.wait(), what="replay release")
        return True

    async def delayed_mcp() -> None:
        mcp_started.set()
        await await_or_fail(mcp_release.wait(), what="mcp release")

    def observed_submit(
        value: str, *, internal: bool = False, steer: bool = False
    ) -> bool:
        if app._startup_replay_active and app._input_loop_active:
            return submit_input(value, internal=internal, steer=steer)
        submitted.append(value)
        return True

    monkeypatch.setattr(app, "_rebuild_transcript_async", delayed_replay)
    monkeypatch.setattr(app.loop, "ensure_mcp_servers", delayed_mcp)
    monkeypatch.setattr(app, "_submit_input", observed_submit)
    app._input_loop_active = True
    app._begin_startup_replay()

    preparation = asyncio.create_task(app._prepare_prompt(resume_ui=False))
    await await_or_fail(replay_started.wait(), what="replay start")
    app._submit_input("first")
    replay_release.set()
    await await_or_fail(mcp_started.wait(), what="mcp start")
    app._submit_input("second")
    assert submitted == [], "startup input reached the pipeline before setup completed"
    mcp_release.set()
    assert await await_or_fail(preparation, what="prompt preparation")

    assert submitted == ["first", "second"], "startup input order changed"
    await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ["replay", "mcp"])
async def test_startup_failure_restores_accepted_input_to_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_phase: str
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._active_session = session
    app._attach_draft(session)
    failure_ready = asyncio.Event()
    release_failure = asyncio.Event()

    async def replay(*, batch_size: int = 1) -> bool:
        del batch_size
        if failure_phase == "replay":
            failure_ready.set()
            await release_failure.wait()
            raise RuntimeError("replay failed")
        return True

    async def ensure_mcp() -> None:
        if failure_phase == "mcp":
            failure_ready.set()
            await release_failure.wait()
            raise RuntimeError("mcp failed")

    monkeypatch.setattr(app, "_rebuild_transcript_async", replay)
    monkeypatch.setattr(app.loop, "ensure_mcp_servers", ensure_mcp)
    app._input_loop_active = True
    app._begin_startup_replay()
    preparation = asyncio.create_task(app._prepare_prompt(resume_ui=False))
    await failure_ready.wait()

    assert app._submit_input("do not lose me")
    session.default_buffer.reset()
    release_failure.set()
    with pytest.raises(RuntimeError, match=f"{failure_phase} failed"):
        await preparation

    assert session.default_buffer.text == "do not lose me", (
        "accepted startup input was not restored after startup failed"
    )
    await app.close()
    assert DraftPersistence(app._draft.path).load() == "do not lose me"


@pytest.mark.asyncio
async def test_exit_during_activation_keeps_accepted_input_in_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    activation_started = asyncio.Event()

    async def blocked_activation() -> None:
        activation_started.set()
        await await_or_fail(asyncio.Event().wait(), what="activation cancellation")

    async def type_then_exit(session: FullScreenPromptSession, owner: object) -> object:
        del session, owner
        await await_or_fail(activation_started.wait(), what="activation start")
        assert app._submit_input("do not lose me")
        app.request_exit()
        return None

    monkeypatch.setattr(app.loop, "activate", blocked_activation)
    monkeypatch.setattr(prompt_runtime_module, "run_prompt_toolkit", type_then_exit)
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        await asyncio.wait_for(app.run(session), timeout=10)
    await app.close()

    assert DraftPersistence(app._draft.path).load() == "do not lose me", (
        "input accepted during activation was lost when the user exited"
    )


@pytest.mark.asyncio
async def test_prompt_crash_during_activation_keeps_accepted_input_in_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    activation_started = asyncio.Event()

    async def blocked_activation() -> None:
        activation_started.set()
        await await_or_fail(asyncio.Event().wait(), what="activation cancellation")

    async def type_then_crash(
        session: FullScreenPromptSession, owner: object
    ) -> object:
        del session, owner
        await await_or_fail(activation_started.wait(), what="activation start")
        assert app._submit_input("queued before render crash")
        raise RuntimeError("render crash")

    monkeypatch.setattr(app.loop, "activate", blocked_activation)
    monkeypatch.setattr(prompt_runtime_module, "run_prompt_toolkit", type_then_crash)
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        with pytest.raises(RuntimeError, match="render crash"):
            await asyncio.wait_for(app.run(session), timeout=10)

    assert DraftPersistence(app._draft.path).load() == "queued before render crash", (
        "input accepted during activation was lost when the prompt crashed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", ["outer_run", "prompt_itself"])
async def test_full_screen_run_cancel_propagates_only_from_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: str
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    if cancel == "prompt_itself":
        # The prompt ends canceled on its own (no outer cancel): run absorbs it.
        async def self_canceled_prompt(session: object, owner: object) -> object:
            del session, owner
            raise asyncio.CancelledError

        monkeypatch.setattr(prompt_runtime_module, "run_prompt_toolkit", self_canceled_prompt)
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        input_ready = asyncio.Event()
        run_full_screen = app._run_full_screen

        async def run_full_screen_after_ready(*args: object) -> None:
            input_ready.set()
            await run_full_screen(*args)

        app._run_full_screen = run_full_screen_after_ready  # type: ignore[method-assign]
        run = asyncio.create_task(app.run(session))
        try:
            if cancel == "prompt_itself":
                await await_or_fail(run, what="run after the prompt's own cancel")
                assert not run.cancelled()
                return
            await await_or_fail(input_ready.wait(), what="full-screen input loop")
            await asyncio.sleep(0)
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(run, what="canceled full-screen run")
            assert run.cancelled(), "full-screen run swallowed an outer cancel"
        finally:
            if not run.done():
                run.cancel()
            await await_or_fail(
                asyncio.gather(run, return_exceptions=True), what="run cleanup"
            )
            await app.close()


@pytest.mark.asyncio
async def test_cancel_run_during_activation_stops_prompt_and_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    activation_started = asyncio.Event()
    prompt_started = asyncio.Event()
    activation_cancelled = asyncio.Event()
    prompt_cancelled = asyncio.Event()

    async def blocked_activation() -> None:
        activation_started.set()
        try:
            await await_or_fail(asyncio.Event().wait(), what="activation cancellation")
        except asyncio.CancelledError:
            activation_cancelled.set()
            raise

    async def waiting_prompt(session: FullScreenPromptSession, owner: object) -> object:
        del session, owner
        prompt_started.set()
        try:
            await await_or_fail(asyncio.Event().wait(), what="prompt cancellation")
        except asyncio.CancelledError:
            prompt_cancelled.set()
            raise
        return None

    monkeypatch.setattr(app.loop, "activate", blocked_activation)
    monkeypatch.setattr(prompt_runtime_module, "run_prompt_toolkit", waiting_prompt)
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        run = asyncio.create_task(app.run(session))
        await asyncio.wait_for(activation_started.wait(), timeout=5)
        await asyncio.wait_for(prompt_started.wait(), timeout=5)
        assert app._submit_input("accepted before cancel")
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, 10)

    assert prompt_cancelled.is_set(), "prompt task outlived the cancelled run"
    assert activation_cancelled.is_set(), "activation task outlived the cancelled run"
    assert app._input_loop_active is False
    assert DraftPersistence(app._draft.path).load() == "accepted before cancel"


@pytest.mark.asyncio
async def test_ctrl_v_paste_waits_for_startup_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()
    staged = store.session_dir / "clipboard-test.png"

    async def delayed_replay(*, batch_size: int = 1) -> bool:
        del batch_size
        replay_started.set()
        await release_replay.wait()
        return True

    def paste_image(*args: object, **kwargs: object) -> Path:
        del args, kwargs
        staged.write_bytes(PNG)
        return staged

    monkeypatch.setattr(app, "_rebuild_transcript_async", delayed_replay)
    monkeypatch.setattr("zeta.tui.paste_runtime.paste_image", paste_image)
    with create_pipe_input() as pipe:
        session = app._make_session()
        session.app.input = pipe
        run_task = asyncio.create_task(app.run(session))
        await replay_started.wait()

        pipe.send_text("\x16")
        await asyncio.sleep(0.1)
        app._paste_from_keybinding()
        assert not staged.exists()
        assert app._pending_attachments == []

        release_replay.set()
        await wait_until(lambda: not app._startup_replay_active)
        pipe.send_text("\x16")
        await wait_until(lambda: app._pending_attachments == [staged])
        pipe.send_text("\x04")
        await run_task


def test_startup_replay_discards_child_streaming_events(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._begin_startup_replay()

    for index in range(1_000):
        app._handle_background_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_UPDATE,
                delta=str(index),
                data={"agent_instance_id": "root:child"},
            )
        )

    assert app._startup_runtime_events == []
    app.loop.store.close()


def test_startup_replay_coalesces_tool_updates_without_reordering_boundaries(
    tmp_path: Path,
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    call = ToolCall("call-1", "bash", {"command": "echo hello"})
    app._begin_startup_replay()
    app._handle_background_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    )
    for index in range(1_000):
        app._handle_background_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_UPDATE,
                tool_call=call,
                delta=str(index),
            )
        )
    app._handle_background_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "done"),
        )
    )

    queued = [
        payload for kind, payload in app._startup_runtime_events if kind == "event"
    ]
    assert [event.type for event in queued] == [
        StreamEventType.TOOL_EXECUTION_START,
        StreamEventType.TOOL_EXECUTION_UPDATE,
        StreamEventType.TOOL_EXECUTION_END,
    ]
    assert queued[1].delta == "999"
    app.loop.store.close()


@pytest.mark.asyncio
async def test_startup_replay_shows_root_notices_after_replay(tmp_path: Path) -> None:
    output = StringIO()
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), output)
    async with owned_app(app):
        app._begin_startup_replay()
        for event in (
            StreamEvent(StreamEventType.ERROR, error=ErrorInfo("auth_error", "login expired")),
            StreamEvent(
                StreamEventType.CHILD_MESSAGE_DELIVERED,
                data={
                    "agent_instance_id": "root:1",
                    "child_label": "worker",
                    "preview": "check the retry",
                },
            ),
            StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data={
                    "kind": "child_idle",
                    "child_instance_id": "root:2",
                    "description": "verifier",
                    "status": "child_idle",
                    "text": "verifier is waiting for review",
                },
            ),
        ):
            app._handle_background_event(event)
        assert output.getvalue() == ""

        app._finish_startup_replay(completed=True)

        rendered = output.getvalue()
        assert "login expired" in rendered
        assert "delivered to child :1: check the retry" in rendered
        assert "verifier is waiting for review" in rendered


@pytest.mark.asyncio
async def test_exit_during_committed_recovery_persists_child_completion_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.agent.background_lifecycle
    import zeta.tui.runtime.prompt as prompt_runtime_module

    root = ConversationStore(tmp_path / "sessions")
    for number in range(1, 4):
        child = ConversationStore(root.session_dir / "agents", session_id=str(number))
        call = ToolCall(
            f"agent-{number}",
            "agent",
            {"prompt": "work", "description": "worker", "background": True},
        )
        child.mark_agent_parent(call.id, agent_type="worker")
        child.start_agent_lifecycle(
            model="offline", handle=f"{root.session_id}:{number}",
            started_at="2026-01-01T00:00:00+00:00",
            depth=1,
            agent_type="worker",
            description="work",
        )
        root.register_agent_child(
            call,
            child_session_path=str(child.session_dir),
            description="worker",
            agent_type="worker",
            background=True,
            child_instance_id=f"{root.session_id}:{number}",
            accepts_follow_ups=True,
            explicit_finish=True,
        )
        child.close()

    recovery_mutated = threading.Event()
    recovery_release = threading.Event()
    activation_cancelled = asyncio.Event()
    recover_agent_children = zeta.agent.background_lifecycle._recover_agent_children
    cancel_activation = prompt_runtime_module.cancel_activation

    async def observed_cancel_activation(task: asyncio.Task[None]) -> None:
        activation_cancelled.set()
        await cancel_activation(task)

    monkeypatch.setattr(prompt_runtime_module, "cancel_activation", observed_cancel_activation)

    recovery_steps = 0
    gated_once = False

    def gated_recovery(loop: AgentLoop, home_epoch: int, **kwargs: object) -> object:
        nonlocal gated_once, recovery_steps
        children_before = len(loop.store.agent_children())
        should_stop = kwargs.get("should_stop")
        stop_checks = 0

        def observed_stop() -> bool:
            nonlocal gated_once, stop_checks
            stop_checks += 1
            if not gated_once and stop_checks == 2:
                gated_once = True
                recovery_mutated.set()
                assert recovery_release.wait(timeout=5)
                assert callable(should_stop)
                deadline = time.monotonic() + 5
                while not should_stop() and time.monotonic() < deadline:
                    time.sleep(0.01)
            return bool(should_stop and should_stop())

        bounds = recover_agent_children(loop, home_epoch, should_stop=observed_stop)
        recovery_steps += children_before - len(loop.store.agent_children())
        return bounds

    # test-contract: seam recovery must stop while the TUI is shutting down.
    monkeypatch.setattr(zeta.agent.background_lifecycle, "_recover_agent_children", gated_recovery)
    app = TUIApp(
        AgentLoop(FakeBackend([]), root, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    monkeypatch.setattr(
        "zeta.tui.runtime.prompt.start_tui_stall_watchdog", lambda *args, **kwargs: None
    )

    watcher_started = asyncio.Event()
    watcher = None
    watch_proxy_status = app._watch_proxy_status

    async def observe_proxy_status():
        nonlocal watcher
        watcher = asyncio.current_task()
        watcher_started.set()
        await watch_proxy_status()

    # test-contract: seam capture the real watcher's lifetime with the watchdog disabled.
    monkeypatch.setattr(app, "_watch_proxy_status", observe_proxy_status)
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(input=pipe, output=DummyOutput())
        run_task = asyncio.create_task(app.run(session))
        assert await asyncio.to_thread(recovery_mutated.wait, 5)
        assert app._input_loop_active, (
            "TUI input did not start during activation recovery"
        )
        try:
            await await_or_fail(watcher_started.wait(), what="proxy status watcher started")
            app.request_exit()
            await asyncio.wait_for(activation_cancelled.wait(), 10)
            recovery_release.set()
            await asyncio.wait_for(run_task, 10)
            assert watcher is not None and watcher.done(), "proxy status watcher outlived TUI run"
        finally:
            if watcher is not None and not watcher.done():
                watcher.cancel()
                await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="join proxy status watcher")
            recovery_release.set()
            if not run_task.done():
                run_task.cancel()
            try:
                await asyncio.wait_for(run_task, 10)
            except asyncio.CancelledError:
                pass

    interrupted_store = ConversationStore(
        tmp_path / "sessions", session_id=root.session_id
    )
    assert len(interrupted_store.agent_children()) == 2, (
        "exit recovered more than the current child-atomic step"
    )
    interrupted_store.close()
    assert recovery_steps == 1, "exit did not stop between child-atomic recovery steps"

    resumed_store = ConversationStore(tmp_path / "sessions", session_id=root.session_id)
    resumed_loop = AgentLoop(
        FakeBackend([]), resumed_store, skill_catalog=SkillCatalog.empty()
    )
    await resumed_loop.activate()
    completions = [
        entry
        for entry in resumed_store.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "agent_completion"
    ]
    assert recovery_steps == 3, "next resume did not recover each remaining child once"
    assert sorted(entry.data["child_instance_id"] for entry in completions) == [
        f"{root.session_id}:1",
        f"{root.session_id}:2",
        f"{root.session_id}:3",
    ], "recovery completion was lost or duplicated across resume"
    await resumed_loop.close()


@pytest.mark.asyncio
async def test_empty_session_activation_does_not_construct_recovery_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.agent import recovery_lease

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    constructions = 0
    store_type = recovery_lease.ConversationStore

    def counted_store(*args: object, **kwargs: object) -> ConversationStore:
        nonlocal constructions
        constructions += 1
        return store_type(*args, **kwargs)

    monkeypatch.setattr(recovery_lease, "ConversationStore", counted_store)

    with create_pipe_input() as pipe:
        session = app._make_session()
        session.app.input = pipe
        run_task = asyncio.create_task(app.run(session))
        for _ in range(20):
            await asyncio.sleep(0)
            if app._input_loop_active:
                break
        app.request_exit()
        await run_task

    assert constructions == 0, "empty recovery constructed a detached full store"


@pytest.mark.asyncio
async def test_exit_aborts_startup_replay_before_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    for index in range(100):
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(str(index))]), MessageOrigin.USER
            )
        )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    mcp_calls: list[None] = []
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()
    source_page = app._history_source.page

    async def ensure_mcp() -> None:
        mcp_calls.append(None)

    async def observed_page(*args: object, **kwargs: object) -> object:
        page = await source_page(*args, **kwargs)
        replay_started.set()
        await await_or_fail(release_replay.wait(), what="release startup replay")
        return page

    monkeypatch.setattr(app.loop, "ensure_mcp_servers", ensure_mcp)
    # test-contract: seam Pause after the bounded page read, before TUI paint.
    monkeypatch.setattr(app._history_source, "page", observed_page)

    with create_pipe_input() as pipe:
        run_task = asyncio.create_task(app.run(app_session(app, pipe)))
        try:
            await await_or_fail(replay_started.wait(), what="startup replay")
            app.request_exit()
            release_replay.set()
            await asyncio.wait_for(run_task, timeout=10)
        finally:
            release_replay.set()
            if not run_task.done():
                run_task.cancel()
                await asyncio.wait_for(
                    asyncio.gather(run_task, return_exceptions=True), 10
                )

    assert "99" not in Text.from_ansi(app._transcript.render(120)).plain
    assert mcp_calls == []


@pytest.mark.asyncio
async def test_exit_during_replay_cleans_up_full_screen_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("remembered")]), MessageOrigin.USER
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()
    terminal_restored = asyncio.Event()

    async def delayed_replay(*, batch_size: int = 1) -> bool:
        del batch_size
        replay_started.set()
        await await_or_fail(release_replay.wait(), what="release startup replay")
        return False

    monkeypatch.setattr(app, "_rebuild_transcript_async", delayed_replay)
    with create_pipe_input() as pipe:
        session = app._make_session()
        session.app.input = pipe
        restored: list[None] = []
        original_restore = session.restore_terminal

        def restore_terminal() -> None:
            restored.append(None)
            original_restore()
            terminal_restored.set()

        monkeypatch.setattr(session, "restore_terminal", restore_terminal)
        run_task = asyncio.create_task(app.run(session), name="full-screen replay exit")
        try:
            await await_or_fail(replay_started.wait(), what="startup replay entry")
            app.request_exit()
            release_replay.set()
            await await_or_fail(
                terminal_restored.wait(), what="full-screen terminal restore"
            )
            await await_or_fail(
                run_task, what="full-screen session close after terminal restore"
            )
            await asyncio.sleep(0)
        finally:
            release_replay.set()
            run_task.cancel()
            await await_or_fail(
                asyncio.gather(run_task, return_exceptions=True),
                what="drain full-screen replay exit task",
            )

    prompt_toolkit_tasks = [
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task()
        and not task.done()
        and "prompt_toolkit" in repr(task.get_coro())
    ]
    assert prompt_toolkit_tasks == []
    assert restored == [None]
    assert app._active_session is None
    assert app._closed
    assert store.directory_fd == -1


def test_tui_heap_policy_freezes_full_collection_survivors_and_bounds_frozen_garbage() -> None:
    # A subprocess keeps the frozen generation out of the pytest process.
    script = """
import gc, sys, weakref
from zeta.core.gc_policy import tui_heap_policy

class Node:
    pass

callbacks = len(gc.callbacks)
with tui_heap_policy():
    node = Node()
    node.cycle = node
    ref = weakref.ref(node)
    gc.collect()
    baseline = gc.get_freeze_count()
    assert baseline > 0, "survivors of a full collection are frozen"
    del node
    gc.collect()
    assert ref() is not None, "a frozen cycle waits for the rescan"
    grown = [[] for _ in range(sys.getallocatedblocks())]
    gc.collect()
    gc.collect()
    assert gc.get_freeze_count() == 0, "heap growth past the bound starts a rescan"
    gc.collect()
    assert ref() is None, "the rescan reclaims cycles that died while frozen"
    assert gc.get_freeze_count() > 0
assert gc.get_freeze_count() == 0 and len(gc.callbacks) == callbacks
"""
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_tui_heap_policy_does_not_rescan_for_frozen_survivors_that_were_freed() -> None:
    # ZETA-466: survivors frozen by one full collection and freed afterwards are
    # not heap growth; counting them made the policy rescan the whole heap often.
    script = """
import gc
from zeta.core.gc_policy import tui_heap_policy

whole_heap_scans = []
def watch(phase, info):
    if phase == "start" and info["generation"] == 2:
        whole_heap_scans.append(gc.get_freeze_count() == 0)

with tui_heap_policy():
    gc.collect()
    baseline = gc.get_freeze_count()
    gc.callbacks.insert(0, watch)
    for _ in range(6):
        churn = [[] for _ in range(baseline // 3)]
        gc.collect()
        del churn
    gc.callbacks.remove(watch)
    assert not any(whole_heap_scans), f"whole-heap rescans: {whole_heap_scans}"
"""
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_tui_heap_policy_frees_dead_frozen_cycles_whose_payload_adds_no_blocks() -> None:
    # A dead cycle that holds a large bytes payload adds almost no pymalloc
    # blocks, so heap growth alone never starts a rescan; the backstop must.
    script = """
import gc, sys, weakref
from zeta.core.gc_policy import tui_heap_policy

class Node:
    pass

with tui_heap_policy():
    gc.collect()
    baseline = gc.get_freeze_count()
    blocks = sys.getallocatedblocks()
    refs = []
    for _ in range(12):
        node = Node()
        node.cycle = node
        node.payload = bytes(200_000)
        refs.append(weakref.ref(node))
        churn = [[] for _ in range(baseline // 3)]
        gc.collect()
        del churn, node
    assert sys.getallocatedblocks() < blocks * 1.5, "the block count stays flat"
    assert refs[0]() is None, "dead frozen payload cycles are freed within a bounded number of checks"
"""
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_rebuild_transcript_matches_character_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    source_parts = [
        TextContent("before **"),
        ThinkingContent(""),
        TextContent("bold** after"),
    ]
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(content=source_parts)]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    app._print_user("prompt")

    await app._consume_turn("prompt")

    live = app._transcript.render(120)
    await app._rebuild_transcript_async()
    replayed = app._transcript.render(120)
    assert replayed == live


@pytest.mark.asyncio
@pytest.mark.parametrize("full_screen", [False, True])
async def test_run_replays_resumed_transcript_before_prompt(
    tmp_path: Path, full_screen: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("remembered user")]),
            MessageOrigin.USER,
        )
    )
    call = ToolCall("resume-read", "read", {"path": "README.md"})
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("remembered assistant"), ToolUseContent(call)],
        )
    )
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(call.id, "remembered tool output"),
        )
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=True, color_system="truecolor"),
    )
    replay_done = asyncio.Event()
    rebuild_transcript = app._rebuild_transcript_async

    async def tracked_rebuild(*, batch_size: int = 1) -> bool:
        try:
            return await rebuild_transcript(batch_size=batch_size)
        finally:
            replay_done.set()

    monkeypatch.setattr(app, "_rebuild_transcript_async", tracked_rebuild)

    with create_pipe_input() as pipe:
        if full_screen:
            session = FullScreenPromptSession(
                input=pipe,
                output=DummyOutput(),
                key_bindings=build_key_bindings(
                    on_history_previous=lambda _buffer: None,
                    on_history_next=lambda _buffer: None,
                    on_interrupt=app.abort_active,
                    on_exit=app.request_exit,
                ),
                multiline=True,
            )
        else:
            session = app_session(app, pipe)
        run_task = asyncio.create_task(app.run(session))
        await asyncio.wait_for(replay_done.wait(), timeout=10)
        pipe.send_text("\x04")
        await run_task

    rendered = (
        app._transcript.render(120)
        if full_screen
        else Text.from_ansi(output.getvalue()).plain
    )
    rendered = Text.from_ansi(rendered).plain
    assert "remembered user" in rendered
    assert "remembered assistant" in rendered
    assert "read" in rendered
    assert "README.md" in rendered


@pytest.mark.asyncio
async def test_run_keeps_mcp_startup_notice_after_transcript_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skip_mcp_mount=True,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )

    startup_ready = asyncio.Event()
    rebuild_finished = asyncio.Event()
    notice_emitted = asyncio.Event()
    rebuild_transcript = app._rebuild_transcript_async
    finish_startup_replay = app._finish_startup_replay

    async def tracked_rebuild(*, batch_size: int = 1) -> bool:
        try:
            return await rebuild_transcript(batch_size=batch_size)
        finally:
            rebuild_finished.set()

    async def ensure_mcp_servers() -> None:
        await asyncio.wait_for(rebuild_finished.wait(), timeout=5)
        assert app.loop._mcp_notice_sink is not None
        app.loop._mcp_notice_sink("mcp · prompts unavailable")
        notice_emitted.set()

    def tracked_finish_startup_replay(*, completed: bool) -> None:
        finish_startup_replay(completed=completed)
        if completed and rebuild_finished.is_set() and notice_emitted.is_set():
            startup_ready.set()

    monkeypatch.setattr(app, "_rebuild_transcript_async", tracked_rebuild)
    monkeypatch.setattr(app, "_finish_startup_replay", tracked_finish_startup_replay)
    monkeypatch.setattr(app.loop, "ensure_mcp_servers", ensure_mcp_servers)
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        run_task = asyncio.create_task(app.run(session))
        await asyncio.wait_for(startup_ready.wait(), timeout=10)
        pipe.send_text("\x04")
        await asyncio.wait_for(run_task, timeout=10)

    assert "prompts unavailable" in Text.from_ansi(app._transcript.render(120)).plain


@pytest.mark.asyncio
async def test_history_page_renders_closed_turn_end_reasons(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    replay = tuple(
        SimpleNamespace(
            type="turn_end", data={"turn_id": "0" * 32, "reason": reason}, id=reason
        )
        for reason in ("user_stop", "completed", "error", "disconnect")
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        list(app._render_history_entries(replay, []))
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        assert "turn stopped by the user" in rendered
        assert "turn ended with an error" in rendered
        assert "turn ended when the controller disconnected" in rendered
        assert "completed" not in rendered


def test_rebuild_renders_transcript_recovery_warning(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    store = ConversationStore(sessions)
    with store.path.open("ab") as stream:
        stream.write(b'{"torn"')
    with pytest.warns(RuntimeWarning, match="torn"):
        recovered = ConversationStore(sessions, session_id=store.session_id)
    app = TUIApp(
        AgentLoop(FakeBackend([]), recovered, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._rebuild_transcript()

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "transcript recovered; preserved corrupt bytes in quarantine" in rendered
    assert resident_entries(recovered)[-1].data["quarantine_id"] in rendered


def test_rebuild_renders_compaction_marker_as_chrome(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("old user")]), MessageOrigin.USER
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("old reply")]))
    store.append_compaction_marker("provider summary", 1, 2)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._rebuild_transcript()

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "compacted entries 1–2" in rendered
    assert "provider summary" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("full_screen", [False, True])
async def test_run_keeps_empty_resumed_transcript_blank(
    tmp_path: Path, full_screen: bool
) -> None:
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=True, color_system="truecolor"),
    )

    with create_pipe_input() as pipe:
        session = (
            FullScreenPromptSession(
                input=pipe,
                output=DummyOutput(),
                key_bindings=build_key_bindings(
                    on_history_previous=lambda _buffer: None,
                    on_history_next=lambda _buffer: None,
                    on_interrupt=app.abort_active,
                    on_exit=app.request_exit,
                ),
                multiline=True,
            )
            if full_screen
            else app_session(app, pipe)
        )
        run_task = asyncio.create_task(app.run(session))
        await wait_until(lambda: app._input_loop_active)
        pipe.send_text("\x04")
        await run_task

    assert app._transcript.units == ()
    assert "[error]" not in output.getvalue()


def _representative_fork_store(tmp_path: Path) -> ConversationStore:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [
                    TextContent("inspect notes.txt and [Image #1]"),
                    TextContent(
                        "[file: /tmp/notes.txt · 12 bytes]\nsecret contents",
                        "/tmp/notes.txt",
                        12,
                    ),
                    ImageContent(
                        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                        "image/png",
                        "/tmp/image.png",
                        68,
                    ),
                ],
            ),
            MessageOrigin.USER,
        )
    )
    read_call = ToolCall("resume-read", "read", {"path": "README.md"})
    agent_call = ToolCall(
        "resume-agent",
        "agent",
        {"prompt": "inspect", "description": "task research"},
    )
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                TextContent("kept reply"),
                ToolUseContent(read_call),
                ToolUseContent(agent_call),
            ],
        )
    )
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(read_call.id, "stdout:\nread output"),
        )
    )
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child result")]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(
                agent_call.id,
                "done",
                structured_content={
                    "turns_used": 2,
                    "child_session_path": str(child.session_dir),
                },
            ),
        )
    )
    store.append_compaction_marker("provider summary", 1, 4)
    store._append_row("warning", {"message": "filtered warning"})
    checkpoint = store.append_checkpoint("base")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("abandoned branch")]),
            MessageOrigin.USER,
        )
    )
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("abandoned reply")])
    )
    store.append_fork(str(checkpoint.seq))
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("new branch")]), MessageOrigin.USER
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("new reply")]))
    store.append_checkpoint("saved")
    return store


def _display_session(
    app: TUIApp, pipe: PipeInput, full_screen: bool
) -> PromptSession[str]:
    if not full_screen:
        return app_session(app, pipe)
    return FullScreenPromptSession(
        input=pipe,
        output=DummyOutput(),
        key_bindings=build_key_bindings(
            on_history_previous=lambda _buffer: None,
            on_history_next=lambda _buffer: None,
            on_interrupt=app.abort_active,
            on_exit=app.request_exit,
        ),
        multiline=True,
    )


def _rendered_display(app: TUIApp, output: StringIO, full_screen: bool) -> str:
    return app._transcript.render(120) if full_screen else output.getvalue()


def _test_tui_app(store: ConversationStore, output: StringIO) -> TUIApp:
    return TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(
            file=output,
            force_terminal=True,
            color_system="truecolor",
        ),
    )


async def _run_reopened_session(store: ConversationStore, full_screen: bool) -> str:
    reopened = ConversationStore(store.root_dir, session_id=store.session_id)
    output = StringIO()
    app = _test_tui_app(reopened, output)
    with create_pipe_input() as pipe:
        session = _display_session(app, pipe, full_screen)
        run_task = asyncio.create_task(app.run(session))
        await asyncio.sleep(0)
        await wait_until(lambda: not app._startup_replay_active)
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="run_task")
    return _rendered_display(app, output, full_screen)


@pytest.mark.asyncio
@pytest.mark.parametrize("full_screen", [False, True])
async def test_resume_replay_matches_slash_fork_render(
    tmp_path: Path, full_screen: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    store = _representative_fork_store(tmp_path)
    fork_output = StringIO()
    fork_app = _test_tui_app(store, fork_output)
    with create_pipe_input() as pipe:
        fork_app._active_session = _display_session(fork_app, pipe, full_screen)
        assert await fork_app.slash_fork("saved") == (
            "forked to checkpoint 'saved' at seq 13"
        )
        forked = _rendered_display(fork_app, fork_output, full_screen)

    await close_owned_app(fork_app)
    resumed = await _run_reopened_session(store, full_screen)
    assert resumed == forked


@pytest.mark.asyncio
@pytest.mark.parametrize("full_screen", [False, True])
async def test_resume_replays_only_the_forked_branch(
    tmp_path: Path, full_screen: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    store = _representative_fork_store(tmp_path)
    fork_output = StringIO()
    fork_app = _test_tui_app(store, fork_output)
    with create_pipe_input() as pipe:
        fork_app._active_session = _display_session(fork_app, pipe, full_screen)
        assert await fork_app.slash_fork("saved") == (
            "forked to checkpoint 'saved' at seq 13"
        )

    await close_owned_app(fork_app)
    rendered = Text.from_ansi(await _run_reopened_session(store, full_screen)).plain
    assert "kept reply" in rendered
    assert "new branch" in rendered
    assert "abandoned branch" not in rendered
    assert "filtered warning" not in rendered
    assert "compacted entries 1–4" in rendered
    assert "checkpoint 'saved'" in rendered
    assert "forked to checkpoint 'saved'" in rendered
    assert "task research · completed · 2 turns" in rendered
    assert "read" in rendered


@pytest.mark.asyncio
async def test_aborted_turn_does_not_reorder_the_next_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    backend = AbortThenSuccessBackend()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    app._print_user("first prompt")
    first_turn = asyncio.create_task(app._consume_turn("first prompt"))
    app._active_task = first_turn
    await backend.started.wait()

    app.abort_active()
    await asyncio.gather(first_turn, return_exceptions=True)
    app._print_user("second prompt")
    await app._consume_turn("second prompt")

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    markers = [
        rendered.index("first prompt"),
        rendered.index("partial response"),
        rendered.index("[aborted]"),
        rendered.index("second prompt"),
        rendered.index("second response"),
    ]
    assert markers == sorted(markers)


@pytest.mark.asyncio
async def test_failed_turn_does_not_reorder_the_next_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    app = TUIApp(
        AgentLoop(
            ErrorThenSuccessBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    app._print_user("first prompt")
    await app._consume_turn("first prompt")
    app._print_user("second prompt")
    await app._consume_turn("second prompt")

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    markers = [
        rendered.index("first prompt"),
        rendered.index("partial response"),
        rendered.index("provider failure · backend_error"),
        rendered.index("second prompt"),
        rendered.index("second response"),
    ]
    assert markers == sorted(markers)


def test_empty_final_message_removes_streamed_assistant_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    app._prepare_stream_event(StreamEvent(StreamEventType.MESSAGE_START))
    app._consume_text(
        StreamEvent(
            StreamEventType.MESSAGE_UPDATE,
            content=TextContent("ghost **text**"),
        )
    )
    app._finish_message(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT),
        )
    )

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "ghost" not in rendered
    assert "text" not in rendered


@pytest.mark.parametrize("boundary", ["thinking", "tool"])
def test_inline_message_commits_canonical_text_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    call = ToolCall("inline-split", "read", {"path": "README.md"})
    middle = ThinkingContent("plan") if boundary == "thinking" else ToolUseContent(call)
    message = Message(
        MessageRole.ASSISTANT,
        [TextContent("before **"), middle, TextContent("bold** after")],
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    app._prepare_stream_event(StreamEvent(StreamEventType.MESSAGE_START))
    for block in message.content:
        event = StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        app._prepare_stream_event(event)
        app._consume_text(event)
    app._finish_message(StreamEvent(StreamEventType.MESSAGE_END, message=message))

    plain = Text.from_ansi(output.getvalue()).plain
    assert plain.count("before bold after") == 1
    assert "**" not in plain
    if boundary == "thinking":
        assert plain.count("✱ thought") == 1


def test_rebuild_user_attachment_hides_file_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [
                    TextContent("inspect @notes.txt"),
                    TextContent(
                        "[file: /tmp/notes.txt · 12 bytes]\nsecret contents",
                        "/tmp/notes.txt",
                        12,
                    ),
                ],
            ),
            MessageOrigin.USER,
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    app._rebuild_transcript()

    rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "inspect @notes.txt" in rendered
    assert "file · /tmp/notes.txt · 12 bytes" in rendered
    assert "secret contents" not in rendered


@pytest.mark.asyncio
async def test_rebuild_user_message_shows_host_context_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    store = ConversationStore(tmp_path / "sessions")
    context = host_context.validate({"label": "NM-174 · ticket", "data": {"title": "fix sync"}})
    store.append_message(
        host_context.attach(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("what blocks this?")]),
                MessageOrigin.USER,
            ),
            context,
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    async with owned_app(app):
        app._active_session = app._make_session()
        await app._rebuild_transcript_async()

        rendered = Text.from_ansi(app._transcript.render(120)).plain
    assert "what blocks this?" in rendered
    assert f"context · NM-174 · ticket · {host_context.size(context)} bytes" in rendered
    assert "fix sync" not in rendered


def test_markdown_stream_keeps_model_blank_lines_without_inserting_more(
    tmp_path: Path,
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    source = ["intro", "", "1. first", "", "", "2. second", "after"]

    app._print_committed(source)
    app._flush_markdown()

    rendered = [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    assert rendered == ["intro", "", "1. first", "", "2. second after"]


@pytest.mark.parametrize(
    "value", ["*unclosed", "**unclosed", "_unclosed", "__unclosed"]
)
def test_render_line_keeps_unmatched_emphasis_literal(value: str) -> None:
    rendered = render_line(value)

    assert rendered.plain == value


def test_render_line_keeps_emphasis_markers_literal() -> None:
    rendered = render_line("1. **bold** and *italic* foo_bar_baz")

    assert rendered.plain == "1. bold and italic foo_bar_baz"


def test_render_line_styles_code_span() -> None:
    rendered = render_line("`code_span`")

    assert rendered.plain == "code_span"
    assert rendered.spans


def test_render_line_keeps_unmatched_backtick_literal() -> None:
    rendered = render_line("before `unmatched")

    assert rendered.plain == "before `unmatched"


def test_full_stream_hostile_inline_markers_finish_within_timeout() -> None:
    script = dedent(
        """
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from tests.support.fake_backend import FakeBackend
        from zeta.runtime.loop import AgentLoop
        from zeta.core.store import ConversationStore
        from zeta.skills import SkillCatalog
        from zeta.tui.app import TUIApp
        from zeta.protocol.types import StreamEvent, StreamEventType, TextContent

        with TemporaryDirectory() as directory:
            app = TUIApp(
                AgentLoop(
                    FakeBackend([]),
                    ConversationStore(Path(directory).resolve() / "home" / "sessions"),
                    skill_catalog=SkillCatalog.empty(),
                ),
                provider="codex",
                model="offline",
            )
            app._active_session = app._make_session()
            app._consume_text(
                StreamEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    content=TextContent(
                        "\\n".join(
                            [
                                "*unclosed",
                                "**unclosed",
                                "_unclosed",
                                "__unclosed",
                                "before `unmatched",
                            ]
                        )
                    ),
                )
            )
            app._flush_pending_stream()
        print("finished")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        # Catch the historical infinite loop without treating cold TUI imports
        # and scheduling on a busy CI worker as a five-second rendering budget.
        timeout=30,
        check=True,
    )

    assert result.stdout.strip() == "finished"


def test_status_includes_provider_state_and_usage() -> None:
    status = format_status(
        "fake", "offline", "streaming", {"input_tokens": 2}, "partial"
    )

    assert "streaming" in status.plain
    assert "2 (0%)" in status.plain


def test_status_keeps_the_thousands_unit_on_whole_context_sizes() -> None:
    status = format_status("openai", "gpt-5.4", "idle", token_count=4_000, model_window=200_000)

    assert status.plain == "4K (2%)"


@pytest.mark.parametrize(
    ("kwargs", "shown", "hidden"),
    [
        ({"approval_mode": "ask"}, ("claude-haiku-4-5",), ("ask", "claude/", "idle", "(0%)")),
        ({"approval_mode": "allow"}, ("allow",), ()),
        ({"approval_mode": "ask", "plan_state": "PLAN"}, ("PLAN",), ("ask",)),
        ({"approval_mode": "ask", "token_count": 4_000}, ("4K (2%)",), ()),
    ],
)
def test_quiet_status_bar_hides_only_defaults(
    kwargs: dict[str, Any], shown: tuple[str, ...], hidden: tuple[str, ...]
) -> None:
    status = format_status(
        "claude", "claude-haiku-4-5", "idle", session_id="abcdef12", cwd="/w", width=100, **kwargs
    )

    assert all(value in status.plain for value in (*shown, "abcdef12"))
    assert all(value not in status.plain for value in hidden)
    if "allow" in shown:
        start = status.plain.index("allow")
        assert status.spans[0].style == theme.WARNING
        assert (status.spans[0].start, status.spans[0].end) == (start, start + 5)


def test_footer_builder_formats_context_usage_and_hints() -> None:
    footer = format_status(
        "openai",
        "gpt-5.4",
        "idle",
        token_count=18_600,
        model_window=200_000,
        session_id="abcdef12",
    )

    assert footer.plain == ("18.6K (9%)  abcdef12")
    assert "ctrl+u undo" not in footer.plain

    undo_footer = format_status(
        "openai",
        "gpt-5.4",
        "streaming",
        token_count=18_600,
        model_window=200_000,
        session_id="abcdef12",
        undo_available=True,
    )
    assert "ctrl+u undo" in undo_footer.plain


def test_footer_shows_transcript_navigation_and_search_state() -> None:
    footer = format_status(
        "fake",
        "offline",
        "idle",
        token_count=18,
        transcript_search="target",
        transcript_match=(2, 5),
        transcript_position="line 14/80",
    )

    assert 'find "target" 2/5' in footer.plain
    assert "line 14/80" in footer.plain
    assert "ctrl+f find" not in footer.plain
    assert "enter/n next" in footer.plain
    assert "N prev" in footer.plain
    assert "esc close" in footer.plain

    narrow = format_status(
        "fake",
        "offline",
        "idle",
        token_count=18,
        width=50,
        transcript_search="target",
        transcript_match=(2, 5),
        transcript_position="line 14/80",
    )
    assert 'find "target" 2/5' in narrow.plain
    assert "line 14/80" in narrow.plain


def test_narrow_footer_search_survives_a_tail_anchored_transcript() -> None:
    """position_indicator() is None while the viewport follows the tail."""

    narrow = format_status(
        "fake",
        "offline",
        "idle",
        token_count=18,
        width=50,
        transcript_search="target",
        transcript_match=(2, 5),
        transcript_position=None,
    )
    assert 'find "target" 2/5' in narrow.plain


def test_footer_shows_vim_state_and_degrades_as_a_whole_segment() -> None:
    footer = format_status(
        "fake",
        "offline",
        "idle",
        token_count=14,
        session_id="abcdef12",
        width=80,
        vim_state="NORMAL",
    )
    assert footer.plain.startswith("NORMAL  14 (0%)")

    narrow = format_status(
        "fake",
        "offline",
        "idle",
        token_count=14,
        session_id="abcdef12",
        width=20,
        vim_state="NORMAL",
    )
    assert "NORMAL" not in narrow.plain
    assert "14 (0%)" in narrow.plain


def test_status_bar_includes_session_context_and_streaming_indicator() -> None:
    status = format_status(
        "codex",
        "gpt-5.4",
        "streaming",
        {"input_tokens": 5, "output_tokens": 121},
        session_id="abc12345",
        token_count=42,
        retained_tail=8,
        streaming=True,
        width=120,
        spinner_frame=1,
    )

    assert len(status.plain) <= 120
    assert "42 (0%)" in status.plain
    assert "abc12345" in status.plain
    assert "ctrl+c interrupt" not in status.plain
    assert "ctrl+d quit" not in status.plain


def test_status_bar_drops_whole_segments_at_narrow_widths() -> None:
    for width in range(10, 81):
        status = format_status(
            "fake",
            "offline",
            "idle",
            token_count=14,
            session_id="abcdef12",
            width=width,
        )

        assert cell_len(status.plain) <= width
        assert "abcdef1" not in status.plain or "abcdef12" in status.plain


def test_status_bar_fits_segments_and_pulses() -> None:
    statuses = [
        format_status(
            "codex",
            "gpt-5.4",
            "streaming",
            {"input_tokens": 5, "output_tokens": 121},
            session_id="abc12345",
            retained_tail=8,
            streaming=True,
            width=width,
            spinner_frame=frame,
        )
        for width, frame in ((80, 0), (120, 1), (200, 2))
    ]

    assert all(
        len(status.plain) <= width for status, width in zip(statuses, (80, 120, 200))
    )
    assert all("5 (0%)" in status.plain for status in statuses)
    assert all(
        marker in statuses[index].plain for index, marker in enumerate(("·", "•", "●"))
    )
    assert "abc12345" in statuses[1].plain
    assert "abc12345" in statuses[2].plain

    narrow = format_status(
        "provider-with-a-long-name",
        "model-with-a-long-name-that-does-not-fit",
        "streaming",
        {"input_tokens": 5, "output_tokens": 121},
        session_id="abcdef1234567890",
        retained_tail=8,
        streaming=True,
        width=80,
    )
    assert len(narrow.plain) <= 80
    assert "5 (0%)" in narrow.plain

    cleared = format_status(
        "codex",
        "gpt-5.4",
        "idle",
        session_id="abc12345",
        retained_tail=8,
        streaming=False,
        width=80,
    )
    assert cleared.plain.strip() == "abc12345"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "palette",
    [pytest.param(theme.DARK, id="dark"), pytest.param(theme.LIGHT, id="light")],
)
@pytest.mark.parametrize(
    "input_text",
    [
        pytest.param("short", id="single-line"),
        pytest.param("first line\nsecond line", id="multiline"),
        pytest.param("wrapped input " * 8, id="wrapped"),
    ],
)
async def test_composer_screen_fill_is_scoped_to_multiline_input(
    tmp_path: Path, palette: theme.Palette, input_text: str
) -> None:
    original_palette = theme.active_palette()
    theme.set_active_palette(palette)
    try:
        app = TUIApp(
            AgentLoop(
                GateBackend(),
                ConversationStore(tmp_path / "sessions"),
                skill_catalog=SkillCatalog.empty(),
            ),
            provider="codex",
            model="offline",
        )
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        screen = Screen(initial_width=40, initial_height=24)
        handlers = MouseHandlers()
        with set_app(session.app):
            session.default_buffer.set_document(Document(input_text))
            app._append_transcript(Text("you said: prior transcript"))
            session.layout.update_parents_relations()
            session.layout.container.write_to_screen(
                screen,
                handlers,
                WritePosition(0, 0, 40, 24),
                "",
                False,
                None,
            )

        cells = [screen.data_buffer[y][x] for y in range(24) for x in range(40)]
        composer_cells = [cell for cell in cells if "class:text-area" in cell.style]
        assert composer_cells
        assert all(
            app._prompt_style().get_attrs_for_style_str(cell.style).bgcolor
            == palette.composer_fill.lstrip("#")
            for cell in composer_cells
        )
        assert all(
            not app._prompt_style().get_attrs_for_style_str(cell.style).bgcolor
            for cell in cells
            if "class:text-area" not in cell.style
        )
        input_rows = {
            y
            for y in range(24)
            if any(
                screen.data_buffer[y][x].char.strip()
                and "class:text-area" in screen.data_buffer[y][x].style
                for x in range(40)
            )
        }
        expected_input_rows = 1 if input_text == "short" else 2
        assert len(input_rows) >= expected_input_rows
        composer_rows = {
            y
            for y in range(24)
            if any(
                "class:text-area" in screen.data_buffer[y][x].style for x in range(40)
            )
        }
        composer_top = min(composer_rows)
        spacer_row = composer_top - 1
        assert spacer_row >= 0
        assert "prior transcript" in "".join(
            screen.data_buffer[spacer_row - 1][x].char for x in range(40)
        )
        assert all(
            "class:text-area" not in screen.data_buffer[spacer_row][x].style
            and not app._prompt_style()
            .get_attrs_for_style_str(screen.data_buffer[spacer_row][x].style)
            .bgcolor
            for x in range(40)
        )
    finally:
        theme.set_active_palette(original_palette)


def test_composer_meta_line_includes_model_approval_and_home_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = Path.home()
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions", cwd=cwd),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=ApprovalPolicy(default="allow"),
    )
    output = SimpleNamespace(get_size=lambda: Size(rows=24, columns=160))
    monkeypatch.setattr("zeta.tui.app.get_app", lambda: SimpleNamespace(output=output))
    monkeypatch.setattr(
        "zeta.tui.composer.get_app", lambda: SimpleNamespace(output=output)
    )

    meta = "".join(value for _, value in app._status_toolbar())

    assert "codex/offline" in meta
    assert "allow" in meta
    assert "~" in meta
    assert "INSERT" in meta


@pytest.mark.parametrize(
    ("terminal_width", "required", "omitted"),
    [
        pytest.param(
            40,
            ("tool-running", "1.2K", "bg 1"),
            ("claude-opus-4-1", "ask", "…/"),
            id="composer-width-38",
        ),
        pytest.param(
            80,
            (
                "tool-running",
                "1.2K",
                "bg 1",
                "claude-opus-4-1",
                "INSERT",
            ),
            ("claude/", "ask"),
            id="composer-width-78",
        ),
    ],
)
def test_status_toolbar_preserves_live_state_at_production_widths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_width: int,
    required: tuple[str, ...],
    omitted: tuple[str, ...],
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(
                tmp_path / "sessions",
                cwd=Path(__file__).parents[1],
            ),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-opus-4-1",
        approval_policy=ApprovalPolicy(default="ask"),
    )
    app._active_session = app._make_session()
    app._loop_state = "tool-running"
    app._usage["input_tokens"] = 1_234
    app.loop.tool_registry.background_tasks._records["test"] = SimpleNamespace(
        running=True
    )
    output = SimpleNamespace(
        get_size=lambda: Size(rows=24, columns=terminal_width),
    )
    stub_app = lambda: SimpleNamespace(output=output)
    monkeypatch.setattr("zeta.tui.app.get_app", stub_app)
    monkeypatch.setattr("zeta.tui.composer.get_app", stub_app)

    meta = "".join(value for _, value in app._status_toolbar())

    assert cell_len(meta) <= composer_content_width(terminal_width)
    assert all(value in meta for value in required)
    assert all(value not in meta for value in omitted)
    assert not meta.rstrip().endswith("·"), "footer ends in a dangling separator"


def test_full_screen_layout_pins_composer_and_footer(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    session = app._make_session()
    app._install_full_screen_layout(session)

    root = session.layout.container
    assert len(root.children) == 1
    # The command menu floats over the whole screen; the transcript keeps its
    # content inset while the composer chrome reaches both terminal edges.
    float_container = root.children[0]
    assert float_container.__class__.__name__ == "FloatContainer"
    content = float_container.content
    assert content.__class__.__name__ == "HSplit"
    transcript = content.children[0]
    assert transcript.__class__.__name__ == "TranscriptMargins"
    assert transcript.children[0].__class__.__name__ == "Window"
    wheel_router = content.children[1]
    assert wheel_router.__class__.__name__ == "WheelRouter"
    spacer = wheel_router.content.children[0]
    assert spacer.__class__.__name__ == "Window"
    assert spacer.height == 1
    bottom = wheel_router.content
    assert bottom.__class__.__name__ == "HSplit"
    footer = bottom.children[-1]
    assert isinstance(footer, VSplit)
    assert footer.children[0].__class__.__name__ == "Window"
    assert footer.children[1].__class__.__name__ == "ConditionalContainer"


def test_full_screen_layout_keeps_transcript_inset_through_agent_view(
    tmp_path: Path,
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._install_full_screen_layout(session)

    content = session.layout.container.children[0].content
    transcript_content = content.children[0]
    main_transcript = transcript_content.children[1]
    navigation = app._agent_navigation

    navigation.current_path = navigation.root_path / "child"
    navigation._switch_transcript()
    assert transcript_content.children[1] is navigation.view_container

    navigation.current_path = navigation.root_path
    navigation._switch_transcript()
    assert transcript_content.children[1] is main_transcript


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("child_count", "height", "expected_list_rows"),
    [(4, 10, 5), (5, 11, 6)],
)
async def test_agent_list_rows_fit_short_full_screen_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_count: int,
    height: int,
    expected_list_rows: int,
) -> None:
    _force_terminal_env(monkeypatch, tmp_path / "zeta-home")
    _, session = _agent_list_session(tmp_path, child_count)

    screen = render_full_screen(session, 80, height)
    rendered_rows = [
        row
        for row in range(height)
        if any(
            "agent-list" in screen.data_buffer[row][column].style
            for column in range(80)
        )
    ]

    assert len(rendered_rows) == expected_list_rows
    if child_count == 5:
        assert "page 1/2 · 6 agents" in "".join(
            screen.data_buffer[rendered_rows[-1]][column].char for column in range(80)
        )


@pytest.mark.asyncio
async def test_agent_list_highlight_tracks_focus_in_full_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _force_terminal_env(monkeypatch, tmp_path / "zeta-home")
    app, session = _agent_list_session(tmp_path, 2)
    navigation = app._agent_navigation
    navigation.bind_layout(session.layout, session.default_buffer)

    navigation.focus_list()
    navigation.move_selection(1)
    focused = render_full_screen(session, 80, 12)
    focused_list_styles = [
        focused.data_buffer[row][column].style
        for row in range(12)
        for column in range(80)
        if "agent-list" in focused.data_buffer[row][column].style
    ]
    focused_text = "\n".join(
        "".join(focused.data_buffer[row][column].char for column in range(80))
        for row in range(12)
        if any(
            "agent-list" in focused.data_buffer[row][column].style
            for column in range(80)
        )
    )
    assert any("agent-list.selected" in style for style in focused_list_styles)
    assert "> Agent 2" in focused_text

    navigation.focus_composer()
    unfocused = render_full_screen(session, 80, 12)
    unfocused_list_styles = [
        unfocused.data_buffer[row][column].style
        for row in range(12)
        for column in range(80)
        if "agent-list" in unfocused.data_buffer[row][column].style
    ]
    unfocused_text = "\n".join(
        "".join(unfocused.data_buffer[row][column].char for column in range(80))
        for row in range(12)
        if any(
            "agent-list" in unfocused.data_buffer[row][column].style
            for column in range(80)
        )
    )
    assert navigation.selected_index == 2
    assert all("agent-list.selected" not in style for style in unfocused_list_styles)
    assert "> Agent 2" not in unfocused_text

    # Down from the composer lands on the first child again.
    navigation.focus_list()
    refocused = render_full_screen(session, 80, 12)
    refocused_text = "\n".join(
        "".join(refocused.data_buffer[row][column].char for column in range(80))
        for row in range(12)
        if any(
            "agent-list" in refocused.data_buffer[row][column].style
            for column in range(80)
        )
    )
    assert "> Agent 1" in refocused_text


@pytest.mark.asyncio
async def test_agent_list_up_and_down_stop_at_the_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _force_terminal_env(monkeypatch, tmp_path / "zeta-home")
    app, session = _agent_list_session(tmp_path, 2)
    navigation = app._agent_navigation
    navigation.bind_layout(session.layout, session.default_buffer)

    def press(key: Keys) -> str:
        with set_app(session.app):
            session.app.key_processor.feed(KeyPress(key))
            session.app.key_processor.process_keys()
        return navigation.entries[navigation.selected_index].label

    try:
        press(Keys.Down)
        assert navigation.list_focused()
        # main, Agent 1, Agent 2: Up on the first row and Down on the last row do not wrap.
        assert [press(Keys.Up), press(Keys.Up)] == ["main", "main"]
        assert [press(Keys.Down), press(Keys.Down), press(Keys.Down)] == [
            "Agent 1",
            "Agent 2",
            "Agent 2",
        ]
        assert navigation.list_focused()
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_short_layout_prioritizes_composer_over_agent_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_terminal_env(monkeypatch, tmp_path / "zeta-home")
    _, session = _agent_list_session(tmp_path, 5)

    screen = render_full_screen(session, 80, 9)
    rendered_list_rows = [
        row
        for row in range(9)
        if any(
            "agent-list" in screen.data_buffer[row][column].style
            for column in range(80)
        )
    ]
    composer_rows = [
        row
        for row in range(9)
        if any(
            "class:text-area" in screen.data_buffer[row][column].style
            for column in range(80)
        )
    ]

    assert rendered_list_rows == []
    assert composer_rows


@pytest.mark.asyncio
async def test_pending_todo_keeps_priority_over_agent_list_across_short_heights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_terminal_env(monkeypatch, tmp_path / "zeta-home")
    _, session = _agent_list_session(
        tmp_path,
        5,
        todo_items=[{"content": "pending task", "status": "pending"}],
    )

    panels_by_height: dict[int, tuple[bool, bool]] = {}
    for height in range(8, 15):
        screen = render_full_screen(session, 80, height)
        list_visible = any(
            "agent-list" in screen.data_buffer[row][column].style
            for row in range(height)
            for column in range(80)
        )
        todo_visible = any(
            "[ ]"
            in "".join(screen.data_buffer[row][column].char for column in range(80))
            for row in range(height)
        )
        panels_by_height[height] = (todo_visible, list_visible)

    assert panels_by_height == {height: (True, height >= 13) for height in range(8, 15)}
    for height in range(8, 14):
        for panel in range(2):
            assert (
                not panels_by_height[height][panel]
                or panels_by_height[height + 1][panel]
            )


@pytest.mark.asyncio
async def test_pruned_agent_list_returns_focus_to_composer(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.agent_lifecycle_path.write_text(
        json.dumps({"description": "Explore", "state": "running"})
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("root ready")]))
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )

    with create_pipe_input() as pipe:
        session = app._make_session()
        session.app.input = pipe
        session.app.editing_mode = EditingMode.EMACS
        run_task = asyncio.create_task(app.run(session))
        await wait_until(lambda: app._active_session is not None)
        await wait_until(lambda: bool(app._transcript.units))
        assert app._active_session is session
        navigation = app._agent_navigation
        navigation.focus_list()
        await wait_until(navigation.list_focused)

        child.agent_lifecycle_path.write_text(
            json.dumps({"description": "Explore", "state": "completed"})
        )
        navigation.refresh(force=True)
        await navigation.wait_for_publication()
        await wait_until(lambda: session.layout.has_focus(session.default_buffer))

        session.default_buffer.insert_text("draft")
        assert session.default_buffer.text == "draft"
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="pruned agent list TUI shutdown")


@pytest.mark.parametrize(
    ("terminal_width", "right_segments"),
    [
        (120, ("abcdef12",)),
        (80, ()),
        (40, ()),
    ],
)
def test_full_screen_footer_fits_content_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_width: int,
    right_segments: tuple[str, ...],
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(
                tmp_path / "sessions",
                session_id="abcdef123456",
                cwd=Path.home(),
            ),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    output = SimpleNamespace(
        get_size=lambda: Size(rows=24, columns=terminal_width),
    )
    monkeypatch.setattr("zeta.tui.app.get_app", lambda: SimpleNamespace(output=output))

    footer = "".join(value for _, value in app._status_toolbar())
    content_width = composer_content_width(terminal_width)

    assert cell_len(footer) <= content_width
    assert all(segment in footer for segment in right_segments)
    if terminal_width == 40:
        assert "/status" not in footer


def test_rich_rendering_does_not_paint_terminal_background() -> None:
    output = StringIO()
    console = _test_console(output)
    console.print(render_line("# heading\n\n`inline`"))
    console.print(render_code("print('hi')", "python"))
    console.print(
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_START,
                tool_call=ToolCall("call-1", "bash", {"cmd": "pwd"}),
            )
        )
    )

    assert not _contains_background_sgr(output.getvalue())


def test_test_console_forces_truecolor_output() -> None:
    output = StringIO()
    console = _test_console(output)

    console.print(Text("probe", style=ACCENT))

    assert console.is_terminal
    assert console.color_system == "truecolor"
    assert not console.no_color
    assert "\x1b[" in output.getvalue()


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
@pytest.mark.parametrize(("columns", "rows"), [(200, 45), (80, 24)])
def test_full_screen_pty_keeps_padded_margins_clean(
    tmp_path: Path, columns: int, rows: int
) -> None:
    session = f"zeta-pty-{uuid.uuid4().hex[:10]}"
    socket_dir = Path(tempfile.mkdtemp(prefix="zeta-tmux-", dir="/tmp"))
    socket = socket_dir / "sock"
    env = _scripted_terminal_env(tmp_path / "zeta-home")

    def cleanup() -> None:
        subprocess.run(["tmux", "-S", str(socket), "kill-server"], check=False)

    try:
        subprocess.run(
            [
                "tmux",
                "-S",
                str(socket),
                "new-session",
                "-d",
                "-s",
                session,
                "-x",
                str(columns),
                "-y",
                str(rows),
                "sh",
                "-c",
                (
                    "exec env -u NO_COLOR -u FORCE_COLOR -u CLICOLOR "
                    '-u CLICOLOR_FORCE -u PY_COLORS ZETA_HOME="$1" TERM="$2" '
                    'COLORTERM="$3" "$4" -m tests.support.scripted_tui --provider codex'
                ),
                "zeta-pane",
                str(tmp_path / "zeta-home"),
                "xterm-256color",
                "truecolor",
                sys.executable,
            ],
            cwd=Path(__file__).parents[1],
            env=env,
            check=True,
        )
        _capture_until(socket, session, " › type a message...", cleanup)

        subprocess.run(
            [
                "tmux",
                "-S",
                str(socket),
                "send-keys",
                "-t",
                session,
                "hello",
                "Enter",
            ],
            check=True,
        )
        _capture_until(socket, session, "you said: hello", cleanup)

        plain = subprocess.run(
            ["tmux", "-S", str(socket), "capture-pane", "-t", session, "-p"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        escaped = subprocess.run(
            [
                "tmux",
                "-S",
                str(socket),
                "capture-pane",
                "-e",
                "-t",
                session,
                "-p",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        # The sent band's text starts in the transcript's text column.
        assert any(line.startswith("  hello") for line in plain)
        assert all(
            not line[:2].strip()
            for line in plain
            if not line.lstrip().startswith(("›", "INSERT"))
        )
        assert _contains_background_sgr(escaped)
        reply_lines = [
            line for line in escaped.splitlines() if "you said: hello" in line
        ]
        assert reply_lines
        assert all(not _contains_background_sgr(line) for line in reply_lines)
        # The sent band starts its filled top row at the terminal's first
        # column; tmux carries that background through the text row.
        assert re.search(r"\x1b\[48;[0-9;]*m\n  hello\n", escaped)
        assert list((tmp_path / "zeta-home" / "sessions").iterdir())
    finally:
        cleanup()
        shutil.rmtree(socket_dir)


@pytest.mark.parametrize(("width", "height"), [(120, 40), (80, 24), (40, 12)])
def test_transcript_visual_snapshot_is_compact_and_bottom_aligned(
    width: int, height: int
) -> None:
    transcript = TranscriptWidget()
    call = ToolCall("visual", "bash", {"cmd": "pwd"})
    transcript.append(Text.assemble(("", ACCENT), ("inspect the session", BODY)))
    transcript.append_blank()
    transcript.append(render_line("## result\n\n1. first item\n2. second item"))
    transcript.append_blank()
    transcript.append(
        render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call))
    )
    transcript.append_blank()
    transcript.append(
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(call.id, "done"),
            )
        )
    )
    transcript.append_blank()
    transcript.append(
        Text(
            "[approval pending] request-1: bash; type /approve request-1 or /deny request-1",
            style=ACCENT,
        )
    )

    lines = transcript.lines(width)
    plain_lines = [Text.from_ansi(line).plain for line in lines]
    assert all(line == line.rstrip() for line in plain_lines)
    assert all(len(line) <= width for line in plain_lines)
    assert all(line.strip() != "|" for line in plain_lines)

    content = transcript.create_content(width, height)
    visible = [
        "".join(fragment[1] for fragment in content.get_line(index))
        for index in range(content.line_count)
    ]
    parsed = transcript._parsed_lines(width)
    prefix = max(0, height - len(parsed))
    assert visible[prefix:] == [
        "".join(fragment[1] for fragment in line) for line in parsed
    ]
    assert all(not line for line in visible[:prefix])
    assert "request-1" in visible[-1]


def test_full_screen_transcript_preserves_markdown_list_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=_test_console(),
    )
    app._active_session = app._make_session()
    output = SimpleNamespace(get_size=lambda: Size(rows=24, columns=40))
    monkeypatch.setattr("zeta.tui.app.get_app", lambda: SimpleNamespace(output=output))

    app._append_transcript(render_line("1. first item"))

    assert app._transcript_lines
    assert Text.from_ansi(app._transcript_lines[0]).plain.strip() == "1. first item"


def test_full_screen_transcript_reflows_logical_text_at_narrow_widths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    columns = 40
    output = SimpleNamespace(get_size=lambda: Size(rows=12, columns=columns))
    monkeypatch.setattr("zeta.tui.app.get_app", lambda: SimpleNamespace(output=output))

    app._append_transcript(Text("abcdefghijk"))
    wide_lines = app._transcript_lines
    columns = 8
    narrow_lines = app._transcript_lines

    assert wide_lines
    assert narrow_lines
    plain = (
        Text.from_ansi("\n".join(narrow_lines)).plain.replace(" ", "").replace("\n", "")
    )
    assert "abcdefghijk" in plain


def test_app_status_prefers_latest_provider_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = SimpleNamespace(get_size=lambda: Size(rows=24, columns=160))
    monkeypatch.setattr("zeta.tui.app.get_app", lambda: SimpleNamespace(output=output))
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._update_usage(
        StreamEvent(
            StreamEventType.MESSAGE_END,
            data={"usage": {"input_tokens": 5, "output_tokens": 121}},
        )
    )

    toolbar = app._status_toolbar()
    plain = "".join(value for _, value in toolbar)
    assert "5 (0%)" in plain
    assert "codex/offline" in plain
    assert app.loop.store.session_id[:8] in plain
    assert "\n" not in plain


def test_status_toolbar_preserves_vim_state_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    output = SimpleNamespace(get_size=lambda: Size(rows=24, columns=80))
    monkeypatch.setattr(
        "zeta.tui.app.get_app",
        lambda: SimpleNamespace(output=output),
    )
    monkeypatch.setattr(
        "zeta.tui.composer.get_app",
        lambda: SimpleNamespace(output=output),
    )

    toolbar = app._status_toolbar()

    assert any(
        text == "INSERT" and "bold" in style and "#ff8a1f" in style
        for style, text in toolbar
    )


def test_status_toolbar_does_not_advance_spinner_frame(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._spinner_frame = 0
    app._streaming = False
    app._status_toolbar()
    assert app._spinner_frame == 0

    app._streaming = True
    app._status_toolbar()
    assert app._spinner_frame == 0


@pytest.mark.asyncio
async def test_spinner_pulses_on_timer(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._streaming = True
    app._spinner_active = True
    task = asyncio.create_task(app._pulse_spinner())
    try:
        await wait_until(lambda: app._spinner_frame >= 2)
    finally:
        app._streaming = False
        app._spinner_active = False
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert app._spinner_frame >= 2
    await app.close()


@pytest.mark.asyncio
async def test_spinner_restarts_for_completion_after_tool(tmp_path: Path) -> None:
    call = ToolCall("call-1", "read", {})
    backend = SlowSecondCompletionBackend(call)
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def slow_tool(_: dict[str, object]) -> str:
        tool_started.set()
        await release_tool.wait()
        return "tool result"

    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            tools={"read": slow_tool},
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )

    turn = asyncio.create_task(app._consume_turn("prompt"))

    await asyncio.wait_for(tool_started.wait(), timeout=2.0)
    assert app._spinner_active
    # A sentinel the ticker cannot reach from zero: only a reset at the second
    # completion's TURN_START brings the frame back below it.
    app._spinner_frame = 1000
    release_tool.set()

    await asyncio.wait_for(backend.second_started.wait(), timeout=2.0)
    assert app._spinner_active
    assert app._spinner_frame < 1000

    backend.release_second.set()
    await turn
    assert app._streaming is False


@pytest.mark.asyncio
async def test_app_abort_enters_interrupted_state(tmp_path: Path) -> None:
    backend = GateBackend()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    states: list[str] = []
    app._invalidate_prompt = lambda: states.append(app._loop_state)
    turn = asyncio.create_task(app._consume_turn("prompt"))
    app._active_task = turn
    await backend.started.wait()

    app.abort_active()
    await asyncio.gather(turn, return_exceptions=True)

    assert "interrupted" in states
    assert app._loop_state == "interrupted"
    assert (
        "interrupted"
        in format_status(
            app.provider,
            app.model,
            app._loop_state,
            session_id="session",
        ).plain
    )


@pytest.mark.asyncio
async def test_app_surfaces_compacting_state_before_provider_output(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    assembler = app.loop.context_assembler
    assemble = assembler.assemble
    states: list[str] = []

    async def compacted_assemble(*args: object, **kwargs: object) -> list[Message]:
        messages = await assemble(*args, **kwargs)
        assert assembler.last_context is not None
        assembler.last_context = replace(assembler.last_context, compacted=True)
        return messages

    assembler.assemble = compacted_assemble  # type: ignore[method-assign]
    async def prepare_context(**kwargs: object) -> bool:
        return True

    assembler.prepare_context = prepare_context  # type: ignore[method-assign]
    app._invalidate_prompt = lambda: states.append(app._loop_state)

    await app._consume_turn("prompt")

    assert "compacting" in states
    compacting_index = states.index("compacting")
    assert "streaming" in states[compacting_index + 1 :]


@pytest.mark.asyncio
# stored: a resumed session already holds the marker, so a compacting step that writes none prints no row.
@pytest.mark.parametrize("stored", [False, True], ids=["live-marker", "stored-marker"])
async def test_compaction_row_matches_live_and_rebuild(tmp_path: Path, stored: bool) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(Message(MessageRole.USER, [TextContent("old user")]), MessageOrigin.USER)
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("old reply")]))
    if stored:
        store.append_compaction_marker("provider summary", 1, 2)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("one")]), ScriptedTurn(content=[TextContent("two")])])
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    assembler = app.loop.context_assembler
    assemble = assembler.assemble

    async def compacted_assemble(*args: object, **kwargs: object) -> list[Message]:
        messages = await assemble(*args, **kwargs)
        if store.compaction_marker_count() == 0:
            store.append_compaction_marker("provider summary", 1, 2)
        # Every later step reports a compacted context, as the loop does after one compaction.
        assembler.last_context = replace(assembler.last_context, compacted=True)
        return messages

    async def prepare_context(**kwargs: object) -> bool:
        return True

    # test-contract: seam force one compaction marker without a summary model call.
    assembler.assemble = compacted_assemble  # type: ignore[method-assign]
    # test-contract: seam skip the warm-up so the turn reaches assemble.
    assembler.prepare_context = prepare_context  # type: ignore[method-assign]
    app._active_session = app._make_session()

    def compaction_rows() -> list[str]:
        plain = Text.from_ansi(app._transcript.render(120)).plain
        return [line.strip() for line in plain.splitlines() if "compact" in line]

    try:
        if stored:
            assert await app._rebuild_transcript_async()
        await app._consume_turn("first")
        await app._consume_turn("second")
        live = compaction_rows()
        assert await app._rebuild_transcript_async()
        assert live == compaction_rows() == ["system · compacted entries 1–2"]
    finally:
        await close_owned_app(app)


@pytest.mark.asyncio
async def test_empty_max_tokens_completion_does_not_print_neutral_fallback(
    tmp_path: Path,
) -> None:
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend(
                [
                    ScriptedTurn([], stop_reason="max_tokens"),
                    ScriptedTurn([], stop_reason="max_tokens"),
                ]
            ),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    await app._consume_turn("prompt")

    rendered = Text.from_ansi(output.getvalue()).plain
    # The first limit stop is retried once and shown; the second ends the turn.
    assert rendered.count("output token limit reached while thinking") == 1
    assert rendered.count("error · max_tokens") == 1
    assert "no response" not in rendered


@pytest.mark.asyncio
async def test_empty_completion_prints_neutral_fallback(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(), ScriptedTurn()]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._print_user("empty turn")
    await app._consume_turn("empty turn")

    rendered = app.console.file.getvalue()
    assert "empty turn" in rendered
    assert "no response" in rendered


@pytest.mark.asyncio
async def test_empty_completion_removes_preview_region_before_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    app = TUIApp(
        AgentLoop(
            GhostPreviewBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session()
    app._print_user("prompt")

    await app._consume_turn("prompt")

    assert [
        Text.from_ansi(line).plain.strip() for line in app._transcript.lines(120)
    ] == [
        "",
        "prompt",
        "",
        "",
        "no response",
    ]


@pytest.mark.asyncio
async def test_full_screen_separates_user_and_assistant_units(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn([TextContent("answer")])]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session()

    app._print_user("prompt")
    await app._consume_turn("prompt")

    units = app._transcript.units
    assert len(units) == 3
    assert units[0] is not None
    assert units[1] is None
    assert units[2] is not None
    assert renderable_plain(units[0]) == "prompt"
    rendered = app._transcript.render(80)
    assert "answer" in Text.from_ansi(rendered).plain


@pytest.mark.asyncio
async def test_full_session_preserves_assistant_tool_user_order(tmp_path: Path) -> None:
    calls = [ToolCall("call-1", "read", {}), ToolCall("call-2", "read", {})]
    backend = OrderedToolBackend(calls)
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            tools={"read": lambda _: "tool result"},
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    app._print_user("first user")
    await app._consume_turn("first user")
    app._print_user("second user")
    await app._consume_turn("second user")

    rendered = output.getvalue()
    first_result = rendered.index("⏺ read")
    second_result = rendered.rindex("⏺ read")
    markers = [
        rendered.index("first user"),
        rendered.index("assistant 1"),
        first_result,
        rendered.index("assistant after tool 1"),
        rendered.index("second user"),
        rendered.index("assistant 2"),
        second_result,
    ]
    assert markers == sorted(markers)


@pytest.mark.asyncio
async def test_visual_snapshot_fake_turn_has_cards_receipt_and_thought(
    tmp_path: Path,
) -> None:
    bash = ToolCall("bash-visual", "bash", {"cmd": "seq 24"})
    read = ToolCall("read-visual", "read", {"path": "README.md", "limit": 120})
    backend = FakeBackend(
        [
            ScriptedTurn(
                content=[
                    ThinkingContent(
                        "Plan the inspection.\nMore reasoning stays visible."
                    )
                ],
                tool_calls=[bash],
            ),
            ScriptedTurn(tool_calls=[read]),
            ScriptedTurn(content=[TextContent("finished")]),
        ]
    )
    from zeta.runtime.foreground_events import ForegroundEventPublisher

    publisher = ForegroundEventPublisher()
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            tools={
                "bash": lambda _: "\n".join(f"line-{i}" for i in range(24)),
                "read": lambda _: "title\nbody",
            },
            skill_catalog=SkillCatalog.empty(),
        ),
        foreground_event_publisher=publisher,
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=72),
    )

    app._print_user("inspect the session")
    subscription = publisher.subscribe()
    try:
        await app._consume_turn("inspect the session")
        async with asyncio.timeout(10):
            async for event in subscription:
                assert isinstance(event, StreamEvent)
                if event.type is StreamEventType.AGENT_END:
                    break
    finally:
        publisher.unsubscribe(subscription)
    snapshot = "\n".join(
        line.rstrip() for line in output.getvalue().splitlines()
    ).strip()
    lines = snapshot.splitlines()
    panel_lines = [line for line in lines if line.startswith(("  ╭", "  │", "  ╰"))]
    assert "inspect the session" in snapshot
    assert "✱ thought ·" in snapshot
    assert "Plan the inspection." not in snapshot
    assert any(re.fullmatch(r"  ⏺ bash seq 24 \d+\.\ds", line) for line in lines), "a timed card shows its run time"
    assert any(re.fullmatch(r"  ⏺ read README.md · lines 1-2 \d+\.\ds", line) for line in lines)
    assert "line-0" not in snapshot, "finished successful cards fold to one line"
    assert "finished" in snapshot
    assert len(panel_lines) == 4, "only the running bash card draws a box"
    assert all(cell_len(line) <= 72 for line in panel_lines)
    assert all(
        cell_len(line) == 70 for line in panel_lines if line.startswith(("  ╭", "  ╰"))
    )
    await app.close()


@pytest.mark.parametrize("terminal_width", [200, 120, 80, 40])
def test_transcript_units_share_the_padded_content_edges(terminal_width: int) -> None:
    width = content_width(terminal_width)
    transcript = TranscriptWidget()
    call = ToolCall("visual", "bash", {"cmd": "printf output"})
    transcript.append(Text("assistant prose that wraps at the shared edge."))
    transcript.append(Text('> quoted markdown\n\n```python\nprint("hello")\n```'))
    transcript.append(
        render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call))
    )
    transcript.append(
        render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(call.id, "done"),
            )
        )
    )
    transcript.append(
        Text(
            "[approval pending] request-1: bash; type /approve request-1 or /deny request-1",
            style=ACCENT,
        )
    )

    lines = [Text.from_ansi(line).plain for line in transcript.lines(width)]
    assert all(cell_len(line) <= width for line in lines)
    panel_lines = [line for line in lines if line.startswith(("╭", "│", "╰"))]
    assert panel_lines
    assert all(cell_len(line) == width for line in panel_lines)
    assert any(line.startswith("╭") and line.endswith("╮") for line in panel_lines)
    assert any(line.startswith("╰") and line.endswith("╯") for line in panel_lines)


@pytest.mark.asyncio
async def test_run_delivers_queued_follow_up_after_current_turn(tmp_path: Path) -> None:
    backend = GateBackend()
    store = ConversationStore(tmp_path / "sessions")
    with create_pipe_input() as pipe:
        app = TUIApp(
            AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
            provider="codex",
            model="offline",
            console=Console(file=StringIO(), force_terminal=False),
        )
        run_task = asyncio.create_task(app.run(app_session(app, pipe)))
        pipe.send_text("first\r")
        await await_or_fail(backend.started.wait(), what="queued response start")
        pipe.send_text("second\r")
        backend.release.set()
        await wait_until(lambda: len(branch_messages(store)) == 4)
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="queued TUI run")

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["first", "second"]
    assert [message.role for message in branch_messages(store)] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/checkpoint", "checkpoint_count"),
        ("/compact", "compact: nothing to compact"),
        ("/fork", "no user messages to fork from"),
        ("/model offline", "model: offline"),
        ("/plan on", "plan mode: on"),
    ],
)
async def test_control_command_does_not_reject_rapid_follow_up(
    tmp_path: Path, command: str, expected: str
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    app._submit_input(command)
    app._submit_input("probe")
    await wait_until(lambda: len(backend.calls) == 1)
    await asyncio.wait_for(app._active_task, 10)

    if expected == "checkpoint_count":
        assert store.checkpoint_count() == 1
    else:
        assert expected in output.getvalue()
    await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["approve the plan", "deny"])
async def test_plain_approve_word_is_sent_to_model_from_composer(
    tmp_path: Path, text: str
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    app._submit_input(text)
    # test-contract: latency ui task startup is the product readiness contract
    await asyncio.sleep(0.05)
    if app._active_task is not None:
        await asyncio.wait_for(app._active_task, 10)

    assert [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ] == [text]
    assert "[approval]" not in output.getvalue()
    await app.loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["approve the plan", "deny"])
async def test_plain_approve_word_is_sent_to_model_from_prompt_session(
    tmp_path: Path, text: str
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    with create_pipe_input() as pipe:
        run_task = asyncio.create_task(app.run(app_session(app, pipe)))
        pipe.send_text(f"{text}\r")
        await asyncio.sleep(0.05)
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="submitted TUI run")

    assert [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ] == [text]
    assert "[approval]" not in output.getvalue()


@pytest.mark.asyncio
async def test_plain_approve_word_with_pending_approval_is_not_an_approval(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    call = ToolCall("pending-call", "bash", {"command": "danger"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._active_session = app._make_session()
    app._present_pending_approvals()
    assert len(app._approval_units) == 1

    app._submit_input("approve the plan")
    # The pipeline consumer starts the turn task on its next loop step.
    await asyncio.sleep(0)
    assert app._active_task is not None
    await await_or_fail(app._active_task, what="prompt turn")

    # The words reach the model as a prompt. The new turn closes the open
    # request of the turn that is over, as an abort, never as an approval.
    assert store.approval_state_now(call.id) == (call, "abort")
    assert app.pending_approvals == ()
    assert app._approval_units == {}
    assert (
        "system · approval for pending-call closed: its turn ended before an answer"
        in [Text.from_ansi(line).plain for line in app._transcript.lines(120)]
    )
    assert [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ] == ["approve the plan"]
    await app.loop.close()


@pytest.mark.asyncio
async def test_submission_queue_preserves_rapid_enter_order(tmp_path: Path) -> None:
    backend = GateBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    app._submit_input("first")
    app._submit_input("second")
    await await_or_fail(backend.started.wait(), what="backend.started.wait()")

    backend.release.set()
    await asyncio.wait_for(app._active_task, 10)
    await wait_until(lambda: len(backend.calls) == 2)
    await asyncio.wait_for(app._active_task, 10)

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["first", "second"]
    await app.loop.close()


@pytest.mark.asyncio
async def test_submission_undo_cancels_only_the_exact_rapid_enter(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )

    app._submit_input("same")
    app.undo_sent_turn()
    app._submit_input("same")
    await asyncio.sleep(0)
    await await_or_fail(asyncio.gather(app._active_task, return_exceptions=True), what="asyncio.gather(app._active_task, return_exceptions=True)")
    await asyncio.sleep(0)
    if app._active_task is not None:
        await asyncio.wait_for(app._active_task, 10)

    user_texts = [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert user_texts == ["same"]
    await app.loop.close()


@pytest.mark.asyncio
async def test_undo_restores_double_slash_source_text(tmp_path: Path) -> None:
    backend = GateBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    session = app._make_session()
    app._active_session = session

    raw = "  //status  \n"
    await app._handle_prompt_value(raw)
    await await_or_fail(backend.started.wait(), what="backend.started.wait()")
    app.undo_sent_turn()
    await await_or_fail(asyncio.gather(app._active_task, return_exceptions=True), what="asyncio.gather(app._active_task, return_exceptions=True)")

    assert session.app.current_buffer.text == raw
    await app._handle_prompt_value(raw)
    await asyncio.wait_for(app._active_task, 10)

    assert len(backend.calls) == 2
    resent = [
        block.text
        for message in backend.calls[-1]
        if message.role is MessageRole.USER
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert resent[-1] == "/status"
    await app.loop.close()


@pytest.mark.asyncio
async def test_run_abort_persists_cancelled_tool_result(tmp_path: Path) -> None:
    tool_started = asyncio.Event()
    call = ToolCall("call-1", "block", {})
    backend = BlockingToolBackend(call)

    async def block(arguments: dict[str, object]) -> str:
        tool_started.set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        return "unreachable"

    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        backend, store, tools={"block": block}, skill_catalog=SkillCatalog.empty()
    )
    with create_pipe_input() as pipe:
        app = TUIApp(
            loop,
            provider="codex",
            model="offline",
            console=Console(file=StringIO(), force_terminal=False),
        )
        run_task = asyncio.create_task(app.run(app_session(app, pipe)))
        pipe.send_text("run\r")
        await asyncio.wait_for(tool_started.wait(), 10)
        pipe.send_text("\x03")
        await wait_until(
            lambda: (
                len(branch_messages(store)) == 3
                and branch_messages(store)[-1].tool_result is not None
            )
        )
        pipe.send_text("draft")
        pipe.send_text("\x04")
        await asyncio.wait_for(run_task, 10)

    result = branch_messages(store)[-1].tool_result
    assert result is not None
    assert result.tool_call_id == call.id
    assert result.content == "tool execution canceled"
    assert result.is_error


@pytest.mark.asyncio
async def test_run_abort_during_streamed_tool_call_pairs_result(tmp_path: Path) -> None:
    call = ToolCall("partial-call", "block", {})
    backend = StreamingToolBackend(call)
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(
        backend,
        store,
        tools={"block": lambda _: "unused"},
        skill_catalog=SkillCatalog.empty(),
    )
    with create_pipe_input() as pipe:
        app = TUIApp(
            loop,
            provider="codex",
            model="offline",
            console=Console(file=StringIO(), force_terminal=False),
        )
        run_task = asyncio.create_task(app.run(app_session(app, pipe)))
        pipe.send_text("run\r")
        await asyncio.wait_for(backend.tool_update.wait(), 10)
        pipe.send_text("\x03")
        await wait_until(
            lambda: (
                len(branch_messages(store)) == 3
                and branch_messages(store)[-1].tool_result is not None
            )
        )
        pipe.send_text("\x04")
        await asyncio.wait_for(run_task, 10)

    messages = branch_messages(store)
    calls = [
        block.tool_call
        for block in messages[1].content
        if isinstance(block, ToolUseContent)
    ]
    results = [message.tool_result for message in messages if message.tool_result]
    assert [call.id for call in calls] == [result.tool_call_id for result in results]
    assert all(result.content == "tool execution canceled" for result in results)


@pytest.mark.asyncio
async def test_composer_submits_enter_and_keeps_ctrl_j_multiline() -> None:
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
            ),
            multiline=True,
        )
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("line one")
        pipe.send_text("\x0a")
        pipe.send_text("line two")
        pipe.send_text("\r")
        assert await task == "line one\nline two"


@pytest.mark.asyncio
async def test_vi_composer_motions_move_and_delete_the_current_line() -> None:
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
            ),
            multiline=True,
        )
        fast_vi_timeouts(session)
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("hello")
        await wait_until(lambda: session.app.current_buffer.text == "hello")
        pipe.send_text("\x1b")
        await wait_until(
            lambda: session.app.vi_state.input_mode.value == "vi-navigation"
        )
        pipe.send_text("0")
        await wait_until(lambda: session.app.current_buffer.cursor_position == 0)
        pipe.send_text("$")
        await wait_until(lambda: session.app.current_buffer.cursor_position == 4)
        pipe.send_text("dd")
        await wait_until(lambda: session.app.current_buffer.text == "")
        session.app.exit()
        await task


@pytest.mark.asyncio
async def test_vi_composer_normal_enter_submits_without_losing_buffer() -> None:
    submitted: list[str] = []
    with create_pipe_input() as pipe:
        session: PromptSession[str] | None = None

        def submit(value: str, _steer: bool) -> None:
            submitted.append(value)
            assert session is not None
            session.app.exit()

        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_submit=submit,
            ),
            multiline=True,
        )
        fast_vi_timeouts(session)
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("keep this buffer")
        await wait_until(
            lambda: (
                session is not None
                and session.app.current_buffer.text == "keep this buffer"
            )
        )
        pipe.send_text("\x1b")
        await wait_until(
            lambda: (
                session is not None
                and session.app.vi_state.input_mode.value == "vi-navigation"
            )
        )
        pipe.send_text("\r")
        await await_or_fail(task, what="submit")

    assert submitted == ["keep this buffer"]


@pytest.mark.asyncio
async def test_full_screen_emacs_escape_dismisses_only_slash_popup(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        vim_mode=False,
    )
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with owned_app(app) as owner:
            session = app._make_session()
            buffer = session.default_buffer
            owner.task(asyncio.create_task(session.prompt_async()))
            await wait_until(lambda: session.app.is_running)
            pipe.send_text("/")
            await wait_until(lambda: buffer.complete_state is not None)
            assert buffer.complete_state is not None
            assert any(item.display_text == "/status" for item in buffer.complete_state.completions)
            before = buffer.document

            key_processed = asyncio.Event()
            session.app.key_processor.after_key_press += lambda _: key_processed.set()
            pipe.send_text("\x1b")
            await await_or_fail(key_processed.wait(), what="composer Esc key")

            assert buffer.complete_state is None, "Esc should close the slash popup"
            assert buffer.document == before

            pipe.send_text("sta")
            await wait_until(lambda: buffer.text == "/sta" and buffer.complete_state is not None)
            key_processed.clear()
            pipe.send_text("\x1bb")
            await await_or_fail(key_processed.wait(), what="composer Alt+b chord")
            assert buffer.text == "/sta", "Alt+b should move the cursor, not insert b"
            assert buffer.cursor_position == 1


@pytest.mark.asyncio
async def test_full_screen_vi_escape_enter_chord_keeps_insert_mode() -> None:
    submitted: list[str] = []
    with create_pipe_input() as pipe:
        session: FullScreenPromptSession | None = None

        def submit(value: str, _steer: bool) -> None:
            submitted.append(value)
            assert session is not None
            session.app.exit()

        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_submit=submit,
            ),
            multiline=True,
        )
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("line one\x1b\rline two\r")
        await await_or_fail(task, what="submit")

    assert submitted == ["line one\nline two"]


@pytest.mark.asyncio
async def test_full_screen_vi_escape_enters_normal_mode_with_low_latency() -> None:
    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
            ),
            multiline=True,
        )
        assert session.app.ttimeoutlen <= 0.1
        assert session.app.timeoutlen >= 0.5
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        try:
            await wait_until(lambda: session.app.is_running)
            modes_after_key: list[str] = []
            session.app.key_processor.after_key_press += lambda _: (
                modes_after_key.append(session.app.vi_state.input_mode.value)
            )
            pipe.send_text("\x1b")
            await wait_until(lambda: bool(modes_after_key))
            # Escape must enter navigation during key processing, before the
            # key-chord timeout. Deferring Escape records insert mode here,
            # regardless of scheduler delays or when the poll resumes.
            assert modes_after_key == ["vi-navigation"]
            assert session.app.vi_state.input_mode.value == "vi-navigation"
        finally:
            session.app.exit()
            await task


@pytest.mark.asyncio
async def test_vi_composer_paced_dd_and_gg_commands() -> None:
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
            ),
            multiline=True,
        )
        paced_vi_timeouts(session)
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("first line\nsecond line")
        await wait_until(
            lambda: session.app.current_buffer.text == "first line\nsecond line"
        )
        pipe.send_text("\x1b")
        await wait_until(
            lambda: session.app.vi_state.input_mode.value == "vi-navigation"
        )
        pipe.send_text("d")
        await asyncio.sleep(0.1)
        pipe.send_text("d")
        await wait_until(lambda: session.app.current_buffer.text == "first line")
        pipe.send_text("g")
        await asyncio.sleep(0.1)
        pipe.send_text("g")
        await wait_until(lambda: session.app.current_buffer.cursor_position == 0)
        session.app.exit()
        await task


@pytest.mark.asyncio
async def test_vi_composer_ctrl_c_interrupts_in_insert_and_normal_modes() -> None:
    interrupts: list[None] = []
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: interrupts.append(None),
                on_exit=lambda: None,
            ),
            multiline=True,
        )
        fast_vi_timeouts(session)
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("draft")
        await wait_until(lambda: session.app.current_buffer.text == "draft")
        pipe.send_text("\x03")
        await wait_until(lambda: len(interrupts) == 1)
        assert session.app.current_buffer.text == ""
        pipe.send_text("draft")
        await wait_until(lambda: session.app.current_buffer.text == "draft")
        pipe.send_text("\x1b")
        await wait_until(
            lambda: session.app.vi_state.input_mode.value == "vi-navigation"
        )
        pipe.send_text("\x03")
        await wait_until(lambda: len(interrupts) == 2)
        assert session.app.current_buffer.text == ""
        session.app.exit()
        await task


@pytest.mark.asyncio
async def test_vi_composer_paste_in_insert_mode_and_wrapped_multiline_submission() -> (
    None
):
    submitted: list[str] = []
    long_line = "wrapped " + "x" * 160
    with create_pipe_input() as pipe:
        session: PromptSession[str] | None = None

        def submit(value: str, _steer: bool) -> None:
            submitted.append(value)
            assert session is not None
            session.app.exit()

        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_submit=submit,
            ),
            multiline=True,
        )
        fast_vi_timeouts(session)
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("\x1b[200~pasted line 1\npasted line 2\x1b[201~")
        await wait_until(
            lambda: (
                session is not None
                and session.app.current_buffer.text == "pasted line 1\npasted line 2"
            )
        )
        pipe.send_text("\x1b[200~\n" + long_line + "\x1b[201~\r")
        await await_or_fail(task, what="submit")

    assert submitted == ["pasted line 1\npasted line 2\n" + long_line]


@pytest.mark.asyncio
async def test_vim_slash_command_toggles_both_directions(tmp_path: Path) -> None:
    session = PromptSession()
    app = TUIApp(
        AgentLoop(
            GateBackend(),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        session=session,
        vim_mode=True,
    )
    app._invalidate_prompt = lambda: None
    session.editing_mode = EditingMode.VI

    assert await app.slash_vim("off") == "vim mode: off"
    assert app.vim_mode is False
    assert session.editing_mode is EditingMode.EMACS
    assert await app.slash_vim("on") == "vim mode: on"
    assert app.vim_mode is True
    assert session.editing_mode is EditingMode.VI


@pytest.mark.asyncio
async def test_vi_composer_can_show_approval_prompt_while_in_normal_mode(
    tmp_path: Path,
) -> None:
    call = ToolCall("approval-1", "danger", {})
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    app = TUIApp(
        AgentLoop(
            BlockingToolBackend(call),
            store,
            tools={"danger": lambda _: "done"},
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=StringIO(), force_terminal=False),
    )
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        fast_vi_timeouts(session)
        run_task = asyncio.create_task(app.run(session))
        pipe.send_text("run\r")
        await wait_until(lambda: bool(app.pending_approvals))
        pipe.send_text("\x1b")
        await wait_until(
            lambda: session.app.vi_state.input_mode.value == "vi-navigation"
        )
        assert app.pending_approvals[0].request_id == "approval-1"
        pipe.send_text("\x04")
        await run_task


@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\x1b\r", "\x0a"])
async def test_vi_composer_modified_enter_inserts_newline(newline: str) -> None:
    assert await _vi_composer_submissions(f"line one{newline}line two\r") == [
        ("line one\nline two", False)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("vim_mode", [False, True], ids=["emacs", "vi"])
async def test_full_screen_alt_enter_inserts_newline_and_keeps_tui_running(
    tmp_path: Path, vim_mode: bool
) -> None:
    app = _test_tui_app(ConversationStore(tmp_path / "sessions"), StringIO())
    app.vim_mode = vim_mode
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        session = app._make_session()
        running = asyncio.create_task(app.run(session))
        try:
            await wait_until(lambda: app._input_loop_active and app.interaction_ready())
            # A terminal sends Alt+Enter as Escape and CR in one read.
            pipe.send_text("a\x1b\rb")
            await wait_until(
                lambda: running.done() or session.default_buffer.text.endswith("b")
            )
            assert not running.done(), "Alt+Enter ended the TUI"
            assert session.default_buffer.text == "a\nb"
        finally:
            app.request_exit()
            await await_or_fail(running, what="TUI exits")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enter", "steer"),
    [
        ("\r", False),
        ("\x1b[27;2;13~", True),  # Shift+Enter
        ("\x1b[27;5;13~", True),  # Ctrl+Enter
        ("\x1b[27;6;13~", True),  # Ctrl+Shift+Enter
    ],
)
async def test_vi_composer_modified_enter_submits_as_steer(
    enter: str, steer: bool
) -> None:
    assert await _vi_composer_submissions(f"go{enter}") == [("go", steer)]


async def _vi_composer_submissions(keys: str) -> list[tuple[str, bool]]:
    with create_pipe_input() as pipe:
        session: PromptSession[str] | None = None
        submitted: list[tuple[str, bool]] = []

        def submit(value: str, steer: bool) -> None:
            submitted.append((value, steer))
            assert session is not None
            session.app.exit()

        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_submit=submit,
            ),
            multiline=True,
        )
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text(keys)
        await await_or_fail(task, what="submit")
    return submitted


@pytest.mark.asyncio
async def test_vi_composer_escape_and_insert_update_native_state() -> None:
    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            editing_mode=EditingMode.VI,
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
            ),
            multiline=True,
        )
        task = asyncio.create_task(session.prompt_async(" ❯ "))
        await asyncio.sleep(0)
        pipe.send_text("\x1b")
        for _ in range(300):
            if session.app.vi_state.input_mode.value == "vi-navigation":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("vi escape did not enter navigation mode")
        pipe.send_text("i")
        for _ in range(100):
            if session.app.vi_state.input_mode.value == "vi-insert":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("vi insert key did not enter insert mode")
        session.app.exit()
        await task


@pytest.mark.asyncio
async def test_approval_shortcuts_only_fire_on_an_empty_composer() -> None:
    answered: list[str] = []

    def bindings() -> object:
        return build_key_bindings(
            on_history_previous=lambda _buffer: None,
            on_history_next=lambda _buffer: None,
            on_interrupt=lambda: None,
            on_exit=lambda: None,
            on_approve=lambda: answered.append("approve"),
            on_deny=lambda: answered.append("deny"),
            approval_active=lambda: True,
        )

    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=bindings(),
            multiline=True,
        )
        task = asyncio.create_task(session.prompt_async(" > "))
        await asyncio.sleep(0)
        pipe.send_text("deny 3")
        await asyncio.sleep(0.05)

        assert session.default_buffer.text == "deny 3"
        assert answered == []

        session.default_buffer.reset()
        pipe.send_text("y")
        await asyncio.sleep(0.05)

        assert answered == ["approve"]
        assert session.default_buffer.text == ""
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _fd_count() -> int:
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(directory))
        except OSError:
            continue
    pytest.skip("file descriptor directory is unavailable")


@pytest.mark.asyncio
async def test_tui_close_hands_off_blocked_todo_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.agent_lifecycle_path.write_text(
        json.dumps(
            {"description": "Explore", "agent_type": "general", "state": "running"}
        )
    )
    child.close()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    baseline = _fd_count()
    control = app._agent_navigation._todo_control
    control.request(child.session_dir)
    assert control._task is not None
    await await_or_fail(control._task, what="todo source first refresh")
    source = control._source
    assert source is not None
    entered = threading.Event()
    published = threading.Event()
    closed = threading.Event()
    original_refresh = source.refresh
    original_close = source.close

    def blocked_refresh():
        entered.set()
        return original_refresh()

    def close_and_signal() -> None:
        try:
            original_close()
        finally:
            closed.set()

    # test-contract: seam no public todo-refresh readiness event exists
    monkeypatch.setattr(source, "refresh", blocked_refresh)
    # test-contract: seam no public todo-source closed event exists
    monkeypatch.setattr(source, "close", close_and_signal)
    # test-contract: seam no public shutdown-budget injection exists
    monkeypatch.setattr(agent_shutdown, "SHUTDOWN_BUDGET_SECONDS", 0)
    late_cleanup_before = set(agent_shutdown._LATE_CLEANUP_TASKS)
    # test-contract: seam no public todo-refresh lock seam exists
    source._lock.acquire()
    try:
        control.request(child.session_dir, published.set)
        assert await asyncio.to_thread(entered.wait, 10)
        await asyncio.wait_for(app.close(), timeout=10)
        assert not source._closed
        # test-contract: durability shutdown retains one late todo cleanup
        assert len(agent_shutdown._LATE_CLEANUP_TASKS - late_cleanup_before) == 1
    finally:
        source._lock.release()

    assert await asyncio.to_thread(closed.wait, 10)
    assert source._closed
    assert source._snapshot is None
    assert control._snapshot is None
    assert not published.is_set()
    assert _fd_count() <= baseline


@pytest.mark.asyncio
async def test_tui_close_closes_todo_when_transcript_close_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    todo_closed = False

    async def fail_transcript_close(*args, **kwargs) -> None:
        raise RuntimeError("transcript close failed")

    async def close_todo(*args, **kwargs) -> None:
        nonlocal todo_closed
        todo_closed = True

    monkeypatch.setattr(
        app._agent_navigation.transcript_control, "close", fail_transcript_close
    )
    monkeypatch.setattr(app._agent_navigation._todo_control, "close", close_todo)

    with pytest.raises(RuntimeError, match="transcript close failed"):
        await app.close()

    assert todo_closed


@pytest.mark.asyncio
async def test_transcript_source_close_runs_off_event_loop() -> None:
    control = AgentTranscriptControl()
    loop_thread = threading.get_ident()
    lock_threads: list[int] = []
    store_threads: list[int] = []

    class RecordingLock:
        def __enter__(self):
            lock_threads.append(threading.get_ident())

        def __exit__(self, *args: object) -> None:
            return None

    class RecordingStore:
        def close(self) -> None:
            store_threads.append(threading.get_ident())

    class RecordingSource:
        path = Path("child")

        def close(self) -> None:
            with RecordingLock():
                RecordingStore().close()

    control._source = RecordingSource()
    await control.close()
    await control.close()

    assert lock_threads and all(thread != loop_thread for thread in lock_threads)
    assert store_threads == lock_threads


@pytest.mark.asyncio
async def test_repeated_child_navigation_tui_close_restores_fd_count(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.agent_lifecycle_path.write_text(
        json.dumps(
            {"description": "Explore", "agent_type": "general", "state": "running"}
        )
    )
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child")]))
    child.close()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    baseline = _fd_count()
    navigation = app._agent_navigation

    for _ in range(8):
        navigation.selected_index = 1
        navigation.open_selected()
        assert app._agent_navigation.transcript_control._load_task is not None
        await await_or_fail(app._agent_navigation.transcript_control._load_task, what="focused child load")
        navigation.exit_navigation()
        assert app._agent_navigation.transcript_control._load_task is not None
        await await_or_fail(app._agent_navigation.transcript_control._load_task, what="root history restore")

    await asyncio.wait_for(app.close(), 10)

    assert navigation.transcript_control._closed
    assert navigation.transcript_control._source is None
    assert _fd_count() <= baseline


@pytest.mark.asyncio
async def test_recursive_agent_navigation_keys_drive_real_controls(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.agent_lifecycle_path.write_text(
        json.dumps(
            {"description": "Explore", "agent_type": "general", "state": "running"}
        )
    )
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    grandchild.agent_lifecycle_path.write_text(
        json.dumps({"description": "Inspect", "agent_type": "code", "state": "running"})
    )
    child.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                TextContent(
                    "child marker  \n"
                    + "  \n".join(f"child line {i}" for i in range(100))
                )
            ],
        )
    )
    grandchild.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                TextContent(
                    "grandchild marker  \n"
                    + "  \n".join(f"grandchild line {i}" for i in range(100))
                )
            ],
        )
    )
    navigation = AgentNavigation(store)
    transcript = TranscriptWidget()
    todo = TodoWidget(store)

    with create_pipe_input() as pipe:
        session = FullScreenPromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_agent_list_down=navigation.focus_list,
                agent_list_active=navigation.list_focused,
                on_agent_list_move=navigation.move_selection,
                on_agent_list_open=navigation.open_selected,
                on_agent_list_back=navigation.list_back,
                on_agent_navigation_exit=navigation.exit_navigation,
                child_view_focused=navigation.child_view_focused,
                on_child_view_back=navigation.back_to_parent,
                on_child_view_down=navigation.focus_child_list,
                child_view_has_list=lambda: navigation.list_visible,
                on_child_view_scroll=navigation.child_scroll,
                on_child_view_half_page=navigation.child_half_page,
                on_child_view_top=navigation.child_top,
                on_child_view_bottom=navigation.child_bottom,
                composer_agent_navigation_ready=lambda: (
                    navigation.list_visible
                    and session.default_buffer.document.cursor_position_row
                    >= session.default_buffer.document.line_count - 1
                ),
            ),
            multiline=True,
        )
        layout = session.layout
        root = layout.container
        composer_rows = list(root.children)
        footer = composer_rows.pop()
        root.children[:] = [
            full_screen_content(
                transcript.window(),
                composer_rows,
                footer,
                todo,
                agent_navigation=navigation,
                on_scroll_up=transcript.scroll_up,
                on_scroll_down=transcript.scroll_down,
            )
        ]
        navigation.bind_layout(session.layout, session.default_buffer)

        task = asyncio.create_task(session.prompt_async(" > "))
        await asyncio.sleep(0)
        assert session.layout.has_focus(session.default_buffer)

        pipe.send_text("draft")
        await wait_until(lambda: session.default_buffer.text == "draft")
        pipe.send_text("j")
        await wait_until(lambda: session.default_buffer.text == "draftj")
        pipe.send_text("\x1b[B")
        await wait_until(navigation.list_focused)
        assert session.layout.has_focus(navigation.list_window)

        pipe.send_text("\r")
        await wait_until(
            lambda: (
                navigation.current_path == child.session_dir
                and navigation.child_view_focused()
            )
        )
        await wait_until(
            lambda: (
                navigation.transcript_control._path == child.session_dir
                and "child marker" in Text.from_ansi(
                    navigation.transcript_control.transcript.render(120)
                ).plain
            )
        )
        assert session.layout.has_focus(navigation.transcript_window)

        pipe.send_text("g")
        await wait_until(
            lambda: (
                navigation.transcript_window.render_info is not None
                and navigation.transcript_window.render_info.vertical_scroll == 0
            )
        )
        before_scroll = navigation.transcript_window.render_info.vertical_scroll
        pipe.send_text("j")
        await wait_until(
            lambda: (
                navigation.transcript_window.render_info is not None
                and navigation.transcript_window.render_info.vertical_scroll
                > before_scroll
            )
        )
        assert navigation.transcript_window.render_info is not None
        assert (
            navigation.transcript_window.render_info.vertical_scroll
            == navigation.transcript_control.offset
        )

        pipe.send_text("\x1b[B")
        await wait_until(navigation.list_focused)
        pipe.send_text("\r")
        await wait_until(
            lambda: (
                navigation.current_path == grandchild.session_dir
                and navigation.child_view_focused()
            )
        )
        await wait_until(
            lambda: (
                navigation.transcript_control._path == grandchild.session_dir
                and "grandchild marker" in Text.from_ansi(
                    navigation.transcript_control.transcript.render(120)
                ).plain
            )
        )
        assert navigation.list_visible
        assert navigation.entries[0].label == "main"
        pipe.send_text("\x1b[B")
        await wait_until(navigation.list_focused)
        assert navigation.list_focused()

        pipe.send_text("h")
        await wait_until(
            lambda: (
                navigation.current_path == child.session_dir
                and navigation.child_view_focused()
            )
        )
        await wait_until(
            lambda: (
                navigation.transcript_control._path == child.session_dir
                and "child marker" in Text.from_ansi(
                    navigation.transcript_control.transcript.render(120)
                ).plain
            )
        )
        child_text = Text.from_ansi(
            navigation.transcript_control.transcript.render(120)
        ).plain
        assert "child marker" in child_text
        assert "grandchild marker" not in child_text

        pipe.send_text("h")
        await wait_until(lambda: session.layout.has_focus(session.default_buffer))
        assert navigation.current_path == store.session_dir
        pipe.send_text("j")
        await wait_until(lambda: session.default_buffer.text == "draftjj")

        pipe.send_text("\x1b[B")
        await wait_until(navigation.list_focused)
        pipe.send_text("\r")
        await wait_until(
            lambda: (
                navigation.current_path == child.session_dir
                and navigation.child_view_focused()
            )
        )
        pipe.send_text("\x1b")
        await wait_until(lambda: session.layout.has_focus(session.default_buffer))
        assert navigation.current_path == store.session_dir
        pipe.send_text("j")
        await wait_until(lambda: session.default_buffer.text == "draftjjj")

        session.app.exit()
        await await_or_fail(task, what="recursive navigation prompt")

    await asyncio.wait_for(navigation.close(), 10)
    assert navigation.transcript_control._source is None
    grandchild.close()
    child.close()
    store.close()


@pytest.mark.parametrize("value", ["", "  \n  "])
def test_parse_input_rejects_blank_turns(value: str) -> None:
    assert parse_input(value) is None


@pytest.mark.asyncio
async def test_writer_processes_submission_racing_retirement_once_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = persistence_module._OrderedFileWriter("retirement race")
    deciding = threading.Event()
    release = threading.Event()
    submitted = threading.Event()
    processed: list[str] = []
    original_empty = writer._queue.empty

    def gated_empty() -> bool:
        deciding.set()
        release.wait()
        return original_empty()

    monkeypatch.setattr(writer._queue, "empty", gated_empty)
    writer.submit(lambda: processed.append("first"))
    assert await asyncio.to_thread(deciding.wait, 1)

    def submit_second() -> None:
        writer.submit(lambda: processed.append("second"))
        submitted.set()

    submitter = threading.Thread(target=submit_second)
    submitter.start()
    release.set()
    assert await asyncio.to_thread(submitted.wait, 1)
    submitter.join()

    assert submitted.is_set()
    await writer.flush(timeout=1)
    assert processed == ["first", "second"]


@pytest.mark.asyncio
async def test_many_flushed_writers_leave_no_live_threads() -> None:
    threads: list[threading.Thread] = []
    for index in range(20):
        writer = persistence_module._OrderedFileWriter(f"retiring writer {index}")
        writer.submit(lambda: None)
        thread = writer._thread
        assert thread is not None
        await writer.flush(timeout=1)
        threads.append(thread)

    for thread in threads:
        await asyncio.to_thread(thread.join, 1)
    assert not [thread for thread in threads if thread.is_alive()]


def _patch_draft_publish(
    monkeypatch: pytest.MonkeyPatch, write: Callable[..., None]
) -> None:
    monkeypatch.setattr(persistence_module, "write_json_file", write)
    original_publish = WriterLease.publish_json

    def publish(
        lease: WriterLease,
        directory_fd: int,
        name: str,
        mutations: object,
        publisher: Callable[[int, str, bytes], None],
        *,
        initial: object | None = None,
    ) -> object:
        if name == "draft":
            write(directory_fd, name, b"")
        return original_publish(
            lease,
            directory_fd,
            name,
            mutations,
            publisher,
            initial=initial,
        )

    monkeypatch.setattr(WriterLease, "publish_json", publish)


@pytest.mark.asyncio
async def test_draft_write_runs_off_loop_and_flushes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persistence = DraftPersistence(tmp_path / "draft", delay=0)
    loop_thread = threading.get_ident()
    write_threads: list[int] = []
    original = persistence_module.write_json_file

    def record_thread(*args, **kwargs) -> None:
        write_threads.append(threading.get_ident())
        original(*args, **kwargs)

    monkeypatch.setattr(persistence_module, "write_json_file", record_thread)
    persistence.schedule("draft")
    await asyncio.sleep(0.01)

    assert write_threads and write_threads[0] != loop_thread
    await persistence.flush_pending()
    assert persistence.load() == "draft"


@pytest.mark.asyncio
async def test_failed_draft_write_keeps_pending_text_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persistence = DraftPersistence(tmp_path / "draft", delay=0)
    persistence.schedule("old draft")
    await persistence.flush_pending()

    original = persistence_module.write_json_file
    failures = 2
    writes = 0

    def write(directory_fd: int, *args, **kwargs) -> None:
        nonlocal failures, writes
        writes += 1
        if failures:
            failures -= 1
            raise OSError(errno.ENOSPC, "disk full")
        original(directory_fd, *args, **kwargs)

    monkeypatch.setattr(persistence_module, "write_json_file", write)
    persistence.schedule("new draft")
    with pytest.raises(OSError, match="disk full"):
        await persistence.flush_pending()
    with pytest.raises(OSError, match="disk full"):
        await persistence.shutdown_pending()
    assert persistence.load() == "old draft"
    assert persistence._pending_text == "new draft"

    await persistence.flush_pending()
    assert persistence.load() == "new draft"
    assert writes == 3


@pytest.mark.asyncio
async def test_failed_shutdown_retry_queued_before_worker_retires_still_commits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory_fd = os.open(tmp_path, os.O_RDONLY)
    storage_lease = await asyncio.to_thread(open_writer, tmp_path.parent)
    persistence = DraftPersistence(
        tmp_path / "draft",
        directory_fd=directory_fd,
        storage_lease=storage_lease,
        delay=0,
    )
    baseline = _fd_count()
    stop_delivered = threading.Event()
    release_worker = threading.Event()
    original_deliver = persistence._writer._deliver
    writes = 0
    original_write = WriterLease.publish_json

    def write(lease: WriterLease, *args: object, **kwargs: object) -> None:
        nonlocal writes
        writes += 1
        if writes == 1:
            raise OSError(errno.ENOSPC, "disk full")
        original_write(lease, *args, **kwargs)

    def gated_deliver(
        item: persistence_module._FileAction,
        result: object | None,
        failure: BaseException | None,
    ) -> None:
        original_deliver(item, result, failure)
        if item.stop:
            stop_delivered.set()
            assert release_worker.wait(10)

    monkeypatch.setattr(WriterLease, "publish_json", write)
    monkeypatch.setattr(persistence._writer, "_deliver", gated_deliver)
    persistence.schedule("new draft")
    shutdown = asyncio.create_task(persistence.shutdown_pending())
    assert await asyncio.to_thread(stop_delivered.wait, 10)
    with pytest.raises(OSError, match="disk full"):
        await shutdown

    persistence.flush()
    assert persistence._writer._queue.qsize() == 1
    release_worker.set()
    await persistence._writer.flush(timeout=10)

    try:
        assert persistence.load() == "new draft"
        assert writes == 2
        assert _fd_count() <= baseline
    finally:
        release_worker.set()
        os.close(directory_fd)
        storage_lease.close()


@pytest.mark.asyncio
async def test_later_successful_snapshot_clears_earlier_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persistence = DraftPersistence(tmp_path / "draft", delay=0)
    first_finished = threading.Event()
    writes = 0
    original_write = persistence_module.write_json_file
    original_mark_persisted = persistence._mark_persisted
    mark_started = asyncio.Event()
    release_mark = asyncio.Event()
    mark_finished = asyncio.Event()
    mark_task: asyncio.Task[None] | None = None

    async def finish_mark(revision: int) -> None:
        await asyncio.wait_for(release_mark.wait(), 10)
        original_mark_persisted(revision)
        mark_finished.set()

    def gated_mark_persisted(revision: int) -> None:
        nonlocal mark_task
        mark_started.set()
        mark_task = asyncio.create_task(finish_mark(revision))

    # test-contract: seam no public event reports that pending draft state was cleared
    monkeypatch.setattr(persistence, "_mark_persisted", gated_mark_persisted)

    def write(*args: object, **kwargs: object) -> None:
        nonlocal writes
        writes += 1
        try:
            if writes == 1:
                raise OSError(errno.ENOSPC, "disk full")
            original_write(*args, **kwargs)
        finally:
            first_finished.set()

    monkeypatch.setattr(persistence_module, "write_json_file", write)
    try:
        persistence.schedule("first")
        assert await asyncio.to_thread(first_finished.wait, 10)
        persistence.schedule("second")
        error: OSError | None = None
        try:
            await persistence.flush_pending()
        except OSError as exc:
            error = exc

        assert error is None, (
            "a successful newer snapshot retained the earlier write failure"
        )
        await asyncio.wait_for(mark_started.wait(), 10)
        assert persistence.load() == "second"
        release_mark.set()
        await asyncio.wait_for(mark_finished.wait(), 10)
        assert persistence.pending_text is None
    finally:
        release_mark.set()
        if mark_task is not None:
            await asyncio.wait_for(mark_task, 10)


@pytest.mark.asyncio
async def test_runtime_close_draft_writer_owns_its_directory_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    started = threading.Event()
    release = threading.Event()
    used_fds: list[int] = []
    original = persistence_module.write_session_file

    def blocked_write(directory_fd: int, *args, **kwargs) -> None:
        used_fds.append(directory_fd)
        started.set()
        release.wait(1)
        original(directory_fd, *args, **kwargs)

    monkeypatch.setattr(persistence_module, "PERSISTENCE_FLUSH_TIMEOUT", 0.05)
    monkeypatch.setattr(persistence_module, "write_session_file", blocked_write)
    borrowed_fd = store.directory_fd
    app._draft.schedule("safe draft")
    while not started.is_set():
        await asyncio.sleep(0.001)

    await app.close()
    reused_fds: list[int] = []
    try:
        for _ in range(64):
            reused_fds.append(os.open(tmp_path, os.O_RDONLY))
            if borrowed_fd in reused_fds:
                break
        assert borrowed_fd in reused_fds
        release.set()
        for _ in range(1000):
            if app._draft.path.exists():
                break
            await asyncio.sleep(0.001)
        assert used_fds and used_fds[0] != borrowed_fd
        assert DraftPersistence(app._draft.path).load() == "safe draft"
    finally:
        release.set()
        for reused_fd in reused_fds:
            os.close(reused_fd)


@pytest.mark.asyncio
async def test_dup_failure_is_reported_not_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    directory_fd = os.open(tmp_path, os.O_RDONLY)
    storage_lease = await asyncio.to_thread(open_writer, tmp_path.parent)
    persistence = DraftPersistence(
        tmp_path / "draft",
        directory_fd=directory_fd,
        storage_lease=storage_lease,
        delay=0,
    )
    original_dup = persistence_module.os.dup
    fail_dup = True

    def dup(fd: int) -> int:
        if fail_dup and fd == directory_fd:
            raise OSError(errno.EMFILE, "Too many open files")
        return original_dup(fd)

    monkeypatch.setattr(persistence_module.os, "dup", dup)
    loop = asyncio.get_running_loop()
    exceptions: list[dict[str, object]] = []
    loop.set_exception_handler(lambda _loop, context: exceptions.append(context))
    try:
        persistence.schedule("first")
        with pytest.raises(OSError, match="Too many open files"):
            await persistence.flush_pending()
        assert DraftPersistence(tmp_path / "draft").load() == ""
        assert persistence.pending_text == "first"
        fail_dup = False
        await persistence.flush_pending()
        persistence.schedule("first")
    finally:
        try:
            await persistence.shutdown_pending()
        finally:
            os.close(directory_fd)
            storage_lease.close()

    assert exceptions == []
    assert (
        caplog.messages.count(
            "failed to persist composer draft: [Errno 24] Too many open files"
        )
        == 1
    )
    assert DraftPersistence(tmp_path / "draft").load() == "first"


def test_exit_with_failed_draft_save_exits_cleanly_and_prints_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        ),
        provider="codex",
        model="offline",
    )
    errors: list[BaseException] = []

    def fail_write(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "disk full")

    async def run_tui(_app: object, _args: object) -> tuple[bool, bool]:
        app._draft.schedule("copy this unsaved draft")
        try:
            await app.close()
        except BaseException as exc:  # noqa: BLE001 - behavior probe
            errors.append(exc)
        return False, False

    _patch_draft_publish(monkeypatch, fail_write)
    # test-contract: seam Run the CLI against the controlled application.
    # test-contract: seam Patch the CLI TUI application lifecycle seam.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", lambda *_args: app)
    # test-contract: seam Run the CLI through a controlled TUI boundary.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    monkeypatch.setattr(
        cli_main_module, "patch_stdout", lambda **_kwargs: nullcontext()
    )

    assert cli_main_module.main([]) == 0
    stderr = capsys.readouterr().err
    assert errors == [], "normal exit leaked the draft persistence error"
    assert "unsaved composer draft:" in stderr
    assert "copy this unsaved draft" in stderr


def test_new_session_continues_after_failed_draft_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    names = iter(("old", "new"))
    old_app: weakref.ReferenceType[TUIApp] | None = None
    old_session_id = ""
    runs = 0
    errors: list[BaseException] = []

    def create(_args: object) -> TUIApp:
        nonlocal old_app, old_session_id
        name = next(names)
        app = TUIApp(
            AgentLoop(
                FakeBackend([]),
                ConversationStore(tmp_path / name),
                skill_catalog=SkillCatalog.empty(),
                skip_mcp_mount=True,
            ),
            provider="codex",
            model="offline",
        )
        if name == "old":
            old_app = weakref.ref(app)
            old_session_id = app.loop.store.session_id
        return app

    def fail_write(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "disk full")

    async def run_tui(app: TUIApp, _args: object) -> tuple[bool, bool]:
        nonlocal runs
        runs += 1
        if runs == 1:
            app._new_session_requested = True
            app._pending_attachments.append(tmp_path / "diagram.png")
            app._draft.schedule("old session draft")
        try:
            await app.close()
        except BaseException as exc:  # noqa: BLE001 - behavior probe
            errors.append(exc)
        return False, False

    _patch_draft_publish(monkeypatch, fail_write)
    # Pytest's log record would retain the failure traceback and the old app.
    monkeypatch.setattr(persistence_module._LOGGER, "warning", lambda *_args: None)
    # test-contract: seam Patch the CLI TUI application lifecycle seam.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", lambda args: create(args))
    # test-contract: seam Run the CLI through a controlled TUI boundary.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    monkeypatch.setattr(
        cli_main_module, "patch_stdout", lambda **_kwargs: nullcontext()
    )

    assert cli_main_module.main([]) == 0
    stderr = capsys.readouterr().err
    assert errors == [], "new-session transition leaked the draft persistence error"
    assert runs == 2
    assert "unsaved composer draft:" in stderr
    assert old_session_id in stderr
    assert "old session draft" in stderr
    assert "diagram.png" in stderr
    gc.collect()
    assert old_app is not None and old_app() is None


@pytest.mark.parametrize(
    ("exit_kind", "with_replaced_draft", "expected_status"),
    (
        ("render_error", False, 1),
        ("restart", False, 0),
        ("keyboard_interrupt", False, None),
        ("unexpected_error", False, 1),
        ("render_error", True, 1),
        ("restart", True, 0),
    ),
)
def test_failed_active_draft_is_printed_on_every_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exit_kind: str,
    with_replaced_draft: bool,
    expected_status: int | None,
) -> None:
    names = iter(("old", "new")) if with_replaced_draft else iter(("active",))
    runs = 0
    write_failed = threading.Event()
    restart_called = threading.Event()
    stderr_before_restart = ""

    def create(_args: object) -> TUIApp:
        return TUIApp(
            AgentLoop(
                FakeBackend([]),
                ConversationStore(tmp_path / next(names)),
                skill_catalog=SkillCatalog.empty(),
                skip_mcp_mount=True,
            ),
            provider="codex",
            model="offline",
        )

    def fail_write(*_args: object, **_kwargs: object) -> None:
        write_failed.set()
        raise OSError(errno.ENOSPC, "disk full")

    async def run_tui(app: TUIApp, _args: object) -> tuple[bool, bool]:
        nonlocal runs
        runs += 1
        if with_replaced_draft and runs == 1:
            app._new_session_requested = True
            app._draft.schedule("old draft payload")
            await app.close()
            assert write_failed.is_set()
            write_failed.clear()
            return False, False
        app._draft.schedule("active draft payload")
        await app.close()
        assert write_failed.is_set()
        if exit_kind == "render_error":
            raise cli_main_module.TerminalRenderError("render broke")
        if exit_kind == "keyboard_interrupt":
            raise KeyboardInterrupt
        if exit_kind == "unexpected_error":
            raise RuntimeError("unexpected failure")
        return True, False

    def exec_restart(*_args: object) -> int:
        nonlocal stderr_before_restart
        stderr_before_restart = capsys.readouterr().err
        assert "unsaved composer draft:" in stderr_before_restart
        restart_called.set()
        return 0

    _patch_draft_publish(monkeypatch, fail_write)
    monkeypatch.setattr(persistence_module._LOGGER, "warning", lambda *_args: None)
    # test-contract: seam Patch the CLI TUI application lifecycle seam.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", lambda args: create(args))
    # test-contract: seam Run the CLI through a controlled TUI boundary.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    # test-contract: seam Observe the CLI restart boundary without replacing the process.
    monkeypatch.setattr(cli_main_module, "_exec_restart", exec_restart)
    monkeypatch.setattr(
        cli_main_module, "patch_stdout", lambda **_kwargs: nullcontext()
    )

    if exit_kind == "keyboard_interrupt":
        with pytest.raises(KeyboardInterrupt):
            cli_main_module.main([])
    else:
        assert cli_main_module.main([]) == expected_status
    stderr = stderr_before_restart + capsys.readouterr().err
    assert ("zeta: crashed; details in" in stderr) is (exit_kind == "unexpected_error")
    assert "unexpected failure" not in stderr
    if exit_kind == "unexpected_error":
        log = Path(os.environ["ZETA_HOME"]) / "logs" / "tui-errors.jsonl"
        assert "RuntimeError: unexpected failure" in log.read_text()
    expected_drafts = 2 if with_replaced_draft else 1
    assert "unsaved composer draft:" in stderr
    assert stderr.count("unsaved composer draft:") == expected_drafts
    assert stderr.count("active draft payload") == 1
    assert stderr.count("old draft payload") == int(with_replaced_draft)
    assert restart_called.is_set() is (exit_kind == "restart")


@pytest.mark.parametrize(
    ("exit_kind", "expected_status"),
    (("render_error", 1), ("restart", 0), ("unexpected_error", 1)),
)
def test_failed_draft_is_printed_when_replacement_session_does_not_exit_normally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exit_kind: str,
    expected_status: int,
) -> None:
    names = iter(("old", "new"))
    runs = 0
    write_failed = threading.Event()
    restart_called = threading.Event()
    stderr_before_restart = ""

    def create(_args: object) -> TUIApp:
        return TUIApp(
            AgentLoop(
                FakeBackend([]),
                ConversationStore(tmp_path / next(names)),
                skill_catalog=SkillCatalog.empty(),
                skip_mcp_mount=True,
            ),
            provider="codex",
            model="offline",
        )

    def fail_write(*_args: object, **_kwargs: object) -> None:
        write_failed.set()
        raise OSError(errno.ENOSPC, "disk full")

    async def run_tui(app: TUIApp, _args: object) -> tuple[bool, bool]:
        nonlocal runs
        runs += 1
        if runs == 1:
            app._new_session_requested = True
            app._draft.schedule("draft one")
            await app.close()
            assert write_failed.is_set()
            return False, False
        await app.close()
        if exit_kind == "render_error":
            raise cli_main_module.TerminalRenderError("render broke")
        if exit_kind == "unexpected_error":
            raise RuntimeError("unexpected failure")
        return True, False

    def exec_restart(*_args: object) -> int:
        nonlocal stderr_before_restart
        stderr_before_restart = capsys.readouterr().err
        assert "unsaved composer draft:" in stderr_before_restart
        restart_called.set()
        return 0

    _patch_draft_publish(monkeypatch, fail_write)
    monkeypatch.setattr(persistence_module._LOGGER, "warning", lambda *_args: None)
    # test-contract: seam Patch the CLI TUI application lifecycle seam.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", lambda args: create(args))
    # test-contract: seam Run the CLI through a controlled TUI boundary.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    # test-contract: seam Observe the CLI restart boundary without replacing the process.
    monkeypatch.setattr(cli_main_module, "_exec_restart", exec_restart)
    monkeypatch.setattr(
        cli_main_module, "patch_stdout", lambda **_kwargs: nullcontext()
    )

    assert cli_main_module.main([]) == expected_status
    stderr = stderr_before_restart + capsys.readouterr().err
    assert ("zeta: crashed; details in" in stderr) is (exit_kind == "unexpected_error")
    assert "unsaved composer draft:" in stderr
    assert stderr.count("unsaved composer draft:") == 1
    assert "draft one" in stderr
    assert restart_called.is_set() is (exit_kind == "restart")


def test_new_session_with_successful_draft_prints_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    names = iter(("old", "new"))
    runs = 0

    def create(_args: object) -> TUIApp:
        return TUIApp(
            AgentLoop(
                FakeBackend([]),
                ConversationStore(tmp_path / next(names)),
                skill_catalog=SkillCatalog.empty(),
                skip_mcp_mount=True,
            ),
            provider="codex",
            model="offline",
        )

    async def run_tui(app: TUIApp, _args: object) -> tuple[bool, bool]:
        nonlocal runs
        runs += 1
        if runs == 1:
            app._new_session_requested = True
            app._draft.schedule("saved draft")
        await app.close()
        return False, False

    # test-contract: seam Run the CLI against controlled session applications.
    # test-contract: seam Patch the CLI TUI application lifecycle seam.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", lambda args: create(args))
    # test-contract: seam Run the CLI through a controlled TUI boundary.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    monkeypatch.setattr(
        cli_main_module, "patch_stdout", lambda **_kwargs: nullcontext()
    )

    assert cli_main_module.main([]) == 0
    assert runs == 2
    assert "unsaved composer draft:" not in capsys.readouterr().err


@pytest.mark.asyncio
async def test_loop_error_notice_does_not_wait_for_diagnostic_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, session = _agent_list_session(tmp_path, 0)
    zeta_home = tmp_path / "zeta-home"
    log_path = zeta_home / "logs" / "tui-errors.jsonl"
    lock_path = log_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True)
    lock = lock_path.open("a+b")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))

    write_started = threading.Event()
    write_finished = threading.Event()
    write_diagnostic = loop_errors_module.write_tui_diagnostic

    def gated_write(path: Path, record: dict[str, object]) -> None:
        write_started.set()
        try:
            write_diagnostic(path, record)
        finally:
            write_finished.set()

    monkeypatch.setattr(loop_errors_module, "write_tui_diagnostic", gated_write)

    async def run_async(**_kwargs: object) -> None:
        async def fail() -> None:
            raise RuntimeError("background failed")

        asyncio.create_task(fail())
        await asyncio.sleep(0)
        await asyncio.to_thread(write_started.wait)

    monkeypatch.setattr(session.app, "run_async", run_async)
    try:
        with patch_stdout(raw=True):
            await app._run_full_screen(session)
        assert not any("background failed" in line for line in app._transcript_lines)
        assert any("RuntimeError" in line for line in app._transcript_lines)
        assert not log_path.exists()
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()

    await asyncio.to_thread(write_finished.wait)
    records = log_path.read_text().splitlines()
    assert len(records) == 1
    assert "background failed" in json.loads(records[0])["traceback"]
    await app.close()


@pytest.mark.asyncio
async def test_unhandled_loop_exception_shows_ui_error_without_leaking_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, session = _agent_list_session(tmp_path, 0)
    terminal_calls: list[str] = []
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))
    monkeypatch.setattr(
        "prompt_toolkit.application.run_in_terminal",
        lambda *_args, **_kwargs: terminal_calls.append("run_in_terminal"),
    )
    monkeypatch.setattr(
        "prompt_toolkit.application.in_terminal",
        lambda: terminal_calls.append("in_terminal"),
    )
    monkeypatch.setattr(
        "prompt_toolkit.patch_stdout.run_in_terminal",
        lambda *_args, **_kwargs: terminal_calls.append("run_in_terminal"),
    )

    async def run_async(**_kwargs: object) -> None:
        async def fail() -> None:
            raise RuntimeError("sk-test-SECRET123")

        asyncio.create_task(fail())
        await asyncio.sleep(0)

    monkeypatch.setattr(session.app, "run_async", run_async)
    with patch_stdout(raw=True):
        await app._run_full_screen(session)

    assert not any("sk-test-SECRET123" in line for line in app._transcript_lines)
    assert any("RuntimeError" in line for line in app._transcript_lines)
    # The log path wraps inside the card on long tmp paths (macOS); compare
    # the text without ANSI codes, card borders, and line breaks.
    flat = re.sub(r"\x1b\[[0-9;]*m|[│\s]", "", "".join(app._transcript_lines))
    assert "tui-errors.jsonl" in flat
    assert terminal_calls == []
    log_path = tmp_path / "zeta-home" / "logs" / "tui-errors.jsonl"
    deadline = time.monotonic() + 1
    records: list[str] = []
    while time.monotonic() < deadline:
        if log_path.exists():
            records = log_path.read_text().splitlines()
            if records:
                break
        await asyncio.sleep(0.01)
    assert len(records) == 1
    record = json.loads(records[0])
    assert "sk-test-SECRET123" in record["traceback"]
    assert record["session_id"] == app.loop.store.session_id
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z", record["time"]), record
    assert os.stat(log_path).st_mode & 0o777 == 0o600
    assert os.stat(log_path.parent).st_mode & 0o777 == 0o700
    await app.close()


def test_tui_diagnostic_record_is_not_visible_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = {"traceback": "probe"}
    path = tmp_path / "logs" / "tui-errors.jsonl"
    write_started = threading.Event()
    release_write = threading.Event()
    real_write = tui_stalls_module.os.write

    def delayed_write(fd: int, data: bytes) -> int:
        write_started.set()
        assert release_write.wait(1)
        return real_write(fd, data)

    monkeypatch.setattr(tui_stalls_module.os, "write", delayed_write)
    worker = threading.Thread(
        target=tui_stalls_module.write_tui_diagnostic, args=(path, record)
    )
    worker.start()
    assert write_started.wait(1)
    assert not path.exists()
    release_write.set()
    worker.join(1)
    assert not worker.is_alive()
    assert json.loads(path.read_text())["traceback"] == "probe"


def test_tui_diagnostic_write_ignores_fd_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_open(*_args: object, **_kwargs: object) -> int:
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(tui_stalls_module.os, "open", fail_open)
    tui_stalls_module.write_tui_diagnostic(
        tmp_path / "logs" / "tui-errors.jsonl", {"traceback": "failure"}
    )


@pytest.mark.asyncio
async def test_slow_successful_draft_flush_does_not_report_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[str] = []
    write_started = threading.Event()
    release_write = threading.Event()
    persistence = DraftPersistence(
        tmp_path / "draft",
        delay=0,
        notice_sink=notices.append,
    )
    original_write = persistence_module.write_json_file

    def slow_write(*args: object, **kwargs: object) -> None:
        write_started.set()
        assert release_write.wait(10)
        original_write(*args, **kwargs)

    monkeypatch.setattr(persistence_module, "write_json_file", slow_write)
    monkeypatch.setattr(persistence_module, "PERSISTENCE_FLUSH_TIMEOUT", 0.01)
    persistence.schedule("slow draft")
    flush = asyncio.create_task(persistence.flush_pending())
    try:
        assert await asyncio.to_thread(write_started.wait, 10)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(flush, 10)
        assert notices == []
    finally:
        release_write.set()
    await persistence._writer.flush(timeout=10)
    await asyncio.sleep(0)
    assert persistence.load() == "slow draft"


@pytest.mark.asyncio
async def test_draft_failure_notice_runs_on_loop_thread_after_late_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[tuple[str, int]] = []
    notice_delivered = asyncio.Event()

    def notice_sink(message: str) -> None:
        notices.append((message, threading.get_ident()))
        notice_delivered.set()

    persistence = DraftPersistence(
        tmp_path / "draft",
        delay=0,
        notice_sink=notice_sink,
    )
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    call_soon_threadsafe = loop.call_soon_threadsafe
    late_notice: tuple[Callable[..., object], tuple[object, ...]] | None = None

    def capture_late_notice(
        callback: Callable[..., object],
        *args: object,
        context: object = None,
    ) -> object:
        nonlocal late_notice
        if callback is notice_sink:
            late_notice = (callback, args)
            return None
        return call_soon_threadsafe(callback, *args, context=context)

    monkeypatch.setattr(loop, "call_soon_threadsafe", capture_late_notice)

    def fail(*_args, **_kwargs) -> None:
        raise OSError("disk unavailable")

    _patch_draft_publish(monkeypatch, fail)
    notice_handle: asyncio.Handle | None = None
    try:
        persistence.schedule("first")
        with pytest.raises(OSError, match="disk unavailable"):
            await persistence.flush_pending()

        assert late_notice is not None
        callback, args = late_notice
        notice_handle = loop.call_soon(callback, *args)
        await asyncio.wait_for(notice_delivered.wait(), 10)
    finally:
        if notice_handle is not None and not notice_delivered.is_set():
            notice_handle.cancel()
        if late_notice is not None and not notice_delivered.is_set():
            callback, args = late_notice
            callback(*args)

    assert notices == [
        (
            "composer draft was not saved; your text remains unsaved. copy it before exiting.",
            loop_thread,
        )
    ]


@pytest.mark.asyncio
async def test_failed_final_draft_flush_is_visible_during_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _session = _agent_list_session(tmp_path, 0)

    def fail(*_args, **_kwargs) -> None:
        raise OSError("disk unavailable")

    _patch_draft_publish(monkeypatch, fail)
    app._draft.schedule("must not disappear")
    await app.close()
    await asyncio.sleep(0)

    rendered = Text.from_ansi("".join(app._transcript_lines)).plain
    assert "composer draft was not saved" in rendered
    assert "your text remains unsaved" in rendered
    assert "copy it before exiting" in rendered
    app.loop.store.close()


@pytest.mark.asyncio
async def test_draft_write_failure_is_reported_once_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    persistence = DraftPersistence(tmp_path / "draft", delay=0)

    def fail(*_args, **_kwargs) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(persistence_module, "write_json_file", fail)
    persistence.schedule("first")
    with pytest.raises(OSError, match="disk unavailable"):
        await persistence.flush_pending()
    persistence.schedule("second")
    with pytest.raises(OSError, match="disk unavailable"):
        await persistence.flush_pending()

    assert (
        caplog.messages.count("failed to persist composer draft: disk unavailable") == 1
    )
    assert persistence._pending_text == "second"


@pytest.mark.asyncio
async def test_draft_persistence_round_trip_and_clear(tmp_path: Path) -> None:
    persistence = DraftPersistence(tmp_path / "draft", delay=0.01)
    persistence.schedule("line one\nline two")
    await persistence.flush_pending()
    assert persistence.load() == "line one\nline two"

    persistence.clear()
    await persistence.flush_pending()
    assert not (tmp_path / "draft").exists()


@pytest.mark.asyncio
async def test_submission_during_a_running_draft_write_leaves_no_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A slow command can outlast the draft debounce: the idle write of the
    # submitted text is still running when the submission clears the draft.
    persistence = DraftPersistence(tmp_path / "draft", delay=0)
    started = threading.Event()
    release = threading.Event()
    original_write = persistence_module.write_json_file

    def gated_write(*args: object, **kwargs: object) -> None:
        started.set()
        assert release.wait(hang_guard(10))
        original_write(*args, **kwargs)

    monkeypatch.setattr(persistence_module, "write_json_file", gated_write)
    try:
        persistence.schedule("/checkpoint before-fleet")
        persistence.flush()
        assert await asyncio.to_thread(started.wait, hang_guard(10))
        persistence.clear_submitted(persistence.mark_submitted())
        release.set()
        await persistence.flush_pending()

        assert persistence.load() == "", "the submitted text came back as the saved draft"
    finally:
        release.set()
        await persistence.shutdown_pending()


def test_draft_persistence_restores_attachment_metadata(tmp_path: Path) -> None:
    staged = tmp_path / "clipboard-image.png"
    persistence = DraftPersistence(tmp_path / "draft")
    persistence.schedule(
        "inspect [Image #1]",
        attachment_tokens={"[Image #1]": staged},
        next_image_token=2,
    )
    persistence.flush()

    state = DraftPersistence(tmp_path / "draft").load_state()

    assert state.text == "inspect [Image #1]"
    assert state.attachment_tokens == (("[Image #1]", staged),)
    assert state.next_image_token == 2


@pytest.mark.asyncio
async def test_mcp_prompt_result_does_not_activate_attachment_syntax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("must not be sent", encoding="utf-8")
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn([TextContent("done")])]),
            store,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._slash_commands.set_mcp_prompts([("fake:review", "fake", MCPPrompt("review"))])

    async def resolve(_name: str, _arguments: dict[str, str]) -> str:
        return f"@./{secret.name} $ARGUMENTS !`echo unsafe`"

    async def ensure_mcp_servers() -> None:
        return None

    monkeypatch.setattr(app.loop, "ensure_mcp_servers", ensure_mcp_servers)
    monkeypatch.setattr(app.loop, "slash_mcp_prompt", resolve)
    await app._handle_prompt_value("/fake:review")
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    message = branch_messages(store)[0]
    assert message.content == [
        TextContent(f"@./{secret.name} $ARGUMENTS !`echo unsafe`")
    ]
    await app.loop.close()


@pytest.mark.asyncio
async def test_mcp_prompt_error_restores_draft_and_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = tmp_path / "clipboard-prompt.png"
    staged.write_bytes(PNG)
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._active_session = session
    app._slash_commands.set_mcp_prompts(
        [
            (
                "fake:review",
                "fake",
                MCPPrompt(
                    "review",
                    arguments=(MCPPromptArgument("topic", required=True),),
                ),
            )
        ]
    )
    rendered: list[Text] = []
    app._print_unit = lambda value, **_kwargs: rendered.append(value)

    async def fail(_name: str, _arguments: dict[str, str]) -> str:
        raise RuntimeError("prompt unavailable")

    async def ensure_mcp_servers() -> None:
        return None

    monkeypatch.setattr(app.loop, "ensure_mcp_servers", ensure_mcp_servers)
    monkeypatch.setattr(app.loop, "slash_mcp_prompt", fail)
    raw = "/fake:review topic"
    session.default_buffer.insert_text(raw)
    app._pending_attachments.append(staged)
    app._pending_attachment_tokens["[Image #1]"] = staged
    app._next_image_token = 2
    app._submit_input(raw)
    session.default_buffer.reset()

    await app._handle_prompt_value(raw)

    assert session.default_buffer.text == raw
    assert app._pending_attachments == [staged]
    assert app._pending_attachment_tokens == {"[Image #1]": staged}
    assert rendered and rendered[-1].style == ERROR
    assert "prompt unavailable" in rendered[-1].plain
    await app.loop.close()


@pytest.mark.asyncio
async def test_undo_restores_submission_before_turn_creation(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    session = app._make_session()
    app._active_session = session
    session.default_buffer.insert_text("sent too early")
    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()

    app.undo_sent_turn()
    await asyncio.sleep(0)

    assert session.default_buffer.text == "sent too early"
    assert app._active_task is None
    await app.loop.close()


@pytest.mark.asyncio
async def test_pending_undo_keeps_a_new_buffer_draft(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    session = app._make_session()
    app._active_session = session
    session.default_buffer.insert_text("sent")
    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()
    session.default_buffer.insert_text("new draft")

    app.undo_sent_turn()
    await asyncio.sleep(0)
    if app._active_task is not None:
        await asyncio.gather(app._active_task, return_exceptions=True)

    assert session.default_buffer.text == "new draft"
    await app.loop.close()


@pytest.mark.asyncio
async def test_undo_restores_text_and_aborts_streaming_turn(tmp_path: Path) -> None:
    backend = AbortThenSuccessBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    session = app._make_session()
    app._active_session = session
    task = asyncio.create_task(app._consume_turn("sent message"))
    app._active_task = task
    await await_or_fail(backend.started.wait(), what="undo response start")

    app._undo_candidate = UndoCandidate("sent message")
    app.undo_sent_turn()
    await await_or_fail(
        asyncio.gather(task, return_exceptions=True), what="undo response cleanup"
    )

    assert session.app.current_buffer.text == "sent message"
    assert app._loop_state == "interrupted"
    app.undo_sent_turn()
    assert session.app.current_buffer.text == "sent message"
    assert "undo unavailable" in "\n".join(app._transcript.lines(120))


@pytest.mark.asyncio
async def test_undo_keeps_a_draft_typed_during_streaming(tmp_path: Path) -> None:
    backend = AbortThenSuccessBackend()
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    session = app._make_session()
    app._active_session = session
    task = asyncio.create_task(app._consume_turn("sent message"))
    app._active_task = task
    await await_or_fail(backend.started.wait(), what="undo backend start")
    session.default_buffer.insert_text("new draft")
    app._undo_candidate = UndoCandidate("sent message")

    app.undo_sent_turn()
    await await_or_fail(
        asyncio.gather(task, return_exceptions=True), what="undo turn cancellation"
    )
    await app._draft.flush_pending()

    assert session.app.current_buffer.text == "new draft"
    assert app._draft.load() == "new draft"
    assert "sent text: sent message" in "\n".join(app._transcript.lines(120))
    await app.loop.close()


@pytest.mark.asyncio
async def test_undo_restores_staged_image_for_resubmission(tmp_path: Path) -> None:
    backend = AbortThenSuccessBackend()
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    staged = store.session_dir / "clipboard-image.png"
    staged.write_bytes(PNG)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._pending_attachments.append(staged)
    app._pending_attachment_tokens["[Image #1]"] = staged
    await app._handle_prompt_value("inspect [Image #1]")
    assert app._active_task is not None
    await await_or_fail(backend.started.wait(), what="backend.started.wait()")

    app.undo_sent_turn()
    await await_or_fail(asyncio.gather(app._active_task, return_exceptions=True), what="asyncio.gather(app._active_task, return_exceptions=True)")

    assert app._pending_attachment_tokens == {"[Image #1]": staged}
    assert app._pending_attachments == [staged]
    await app._handle_prompt_value("inspect [Image #1]")
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    user_messages = [
        message for message in branch_messages(store) if message.role is MessageRole.USER
    ]
    assert isinstance(user_messages[-1].content[1], ImageContent)
    assert user_messages[-1].content[1].data == base64.b64encode(PNG).decode()
    await app.loop.close()


@pytest.mark.asyncio
async def test_undo_restores_next_image_token_after_deleted_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    pasted = tmp_path / "pasted.png"
    first.write_bytes(PNG)
    second.write_bytes(PNG)
    pasted.write_bytes(PNG)
    backend = AbortThenSuccessBackend()
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app._pending_attachments[:] = [first, second]
    app._pending_attachment_tokens.update({"[Image #1]": first, "[Image #2]": second})
    app._next_image_token = 3

    await app._handle_prompt_value("inspect [Image #2]")
    await await_or_fail(backend.started.wait(), what="image undo backend start")
    app.undo_sent_turn()
    await await_or_fail(
        asyncio.gather(app._active_task, return_exceptions=True),
        what="image undo turn cancellation",
    )

    monkeypatch.setattr(
        "zeta.tui.paste_runtime.paste_image", lambda _, **kwargs: pasted
    )
    assert await app.slash_paste("") == "[Image #3]"
    assert app._pending_attachment_tokens == {
        "[Image #2]": second,
        "[Image #3]": pasted,
    }
    await app.loop.close()


@pytest.mark.parametrize(
    ("text", "hint"),
    [
        ("/quit", None),
        ("/modle x", "/model?"),
        ("/statu", "/status?"),
    ],
)
@pytest.mark.asyncio
async def test_unknown_slash_command_is_rendered_without_model_request(
    tmp_path: Path, text: str, hint: str | None
) -> None:
    output = StringIO()
    backend = FakeBackend([])
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )
    try:
        app._submissions.wake()
        app._submissions.submit(text, steer=False)
        await wait_until(lambda: not app._submissions.active)

        assert backend.calls == []
        assert f"unknown command {text.split(maxsplit=1)[0]}" in output.getvalue()
        if hint is None:
            assert "did you mean" not in output.getvalue()
        else:
            assert "did you mean" in output.getvalue()
            assert hint in output.getvalue()
    finally:
        await app._submissions.close()
        await app.loop.close()
        store.close()


@pytest.mark.asyncio
async def test_unknown_slash_command_clears_the_composer_so_the_next_command_is_not_merged(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([])
    with ConversationStore(tmp_path / "sessions") as store:
        app = TUIApp(
            AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
            provider="codex",
            model="offline",
            console=Console(file=StringIO(), force_terminal=False),
        )
        async with owned_app(app):
            session = app._make_session()
            app._active_session = session
            rendered: list[str] = []
            app._print_system = rendered.append
            for text in ("/exit", "/quit", "/exti"):
                await app._handle_prompt_value(text)

                assert session.default_buffer.text == "", "rejected command stayed in the composer"
                assert rendered[-1] == (
                    f"unknown command {text}. ctrl+d exits. type // to send it as text."
                )
            assert backend.calls == []


@pytest.mark.parametrize(
    ("text", "model_text"),
    [
        ("/tmp", "/tmp"),
        ("/tmp is full", "/tmp is full"),
        ("/Users/henry/x.py is broken", "/Users/henry/x.py is broken"),
        ("/this is pasted prose\nsecond line", "/this is pasted prose\nsecond line"),
        ("//foo", "/foo"),
    ],
)
@pytest.mark.asyncio
async def test_slash_like_model_text_reaches_model(
    tmp_path: Path, text: str, model_text: str
) -> None:
    backend = FakeBackend([ScriptedTurn()])
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    try:
        app._submissions.wake()
        app._submissions.submit(text, steer=False)
        await wait_until(lambda: not app._submissions.active)

        assert any(
            any(
                getattr(block, "text", None) == model_text
                for message in messages
                for block in message.content
            )
            for messages, _ in backend.calls
        )
    finally:
        await app._submissions.close()
        await app.loop.close()
        store.close()


@pytest.mark.asyncio
async def test_background_wake_and_submission_share_one_provider_consumer(
    tmp_path: Path,
) -> None:
    class SerialBackend(CompletionBackend):
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.calls = 0
            self.release_first = asyncio.Event()

        @owned_completion
        async def complete(
            self,
            messages: Sequence[Message],
            tool_schemas: Sequence[ToolSchema],
        ) -> AsyncIterator[StreamEvent]:
            del messages, tool_schemas
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                if self.calls == 1:
                    await asyncio.wait_for(self.release_first.wait(), 10)
                yield StreamEvent(StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(
                        MessageRole.ASSISTANT,
                        [TextContent(f"response {self.calls}")],
                    ),
                )
            finally:
                self.active -= 1

    backend = SerialBackend()
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )

    try:
        app._submissions.wake()
        app._submissions.submit("user submission", steer=False)
        await wait_until(lambda: backend.calls >= 1)
        backend.release_first.set()
        await wait_until(
            lambda: backend.calls == 2 and not app._submissions.active
        )

        assert backend.calls == 2
        assert backend.max_active == 1
    finally:
        await app._submissions.close()
        await app.loop.close()
        store.close()


@pytest.mark.asyncio
async def test_nudge_shown_as_zeta_notice_in_tui(tmp_path: Path) -> None:
    from zeta.runtime.loop.empty_turn import build_nudge_message

    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("do the thing")]),
            MessageOrigin.USER,
        )
    )
    store.append_message(
        Message(MessageRole.ASSISTANT, [ThinkingContent("planning", "sig-1")])
    )
    nudge = build_nudge_message()
    assert nudge.role is MessageRole.SYSTEM
    assert nudge.content[0].text.startswith("[zeta] empty-turn recovery:")
    store.append_message(nudge)
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("continuing")]))
    store.append_message(
        harness_notice(
            "shell cwd",
            "/removed/worktree was removed; continuing in /survivor",
            event="shell_cwd_recovered",
        )
    )
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("here is the answer")])
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    try:
        await app._rebuild_transcript_async()

        rendered = Text.from_ansi(output.getvalue()).plain
        assert "here is the answer" in rendered
        assert "[zeta] empty-turn recovery:" in rendered
        assert (
            "[zeta] shell cwd: /removed/worktree was removed; continuing in"
            in rendered
        )
        assert "/survivor" in rendered
        assert rendered.count("do the thing") == 1
    finally:
        await app.loop.close()


@pytest.mark.asyncio
async def test_notification_turn_empty_reply_is_silent(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("working")]))
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn([])]),
            store,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    try:
        await app._consume_turn("", notification=True)

        rendered = Text.from_ansi(output.getvalue()).plain
        assert "turn started by" not in rendered
        assert "complete ← child child-1 · completed" in rendered
        assert "model returned an empty response" not in rendered
        assert "no response" not in rendered

        output.truncate(0)
        output.seek(0)
        await app._rebuild_transcript_async()
        replayed = Text.from_ansi(output.getvalue()).plain
        assert "turn started by" not in replayed
        assert replayed.count("complete ← child child-1 · completed") == 1
    finally:
        await app.loop.close()
        store.close()


@pytest.mark.asyncio
async def test_user_turn_still_shows_no_response_after_failed_nudge(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn([]), ScriptedTurn([])])
    store = ConversationStore(tmp_path / "sessions")
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False),
    )

    await app._consume_turn("hi")

    # The nudge ran a second completion and still came back empty.
    assert len(backend.calls) == 2
    rendered = Text.from_ansi(output.getvalue()).plain
    assert "model returned an empty response" not in rendered
    assert rendered.count("no response") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_model", "start_budget", "model", "expected_budget"),
    [
        ("big-model", 1_000_000, "small-model", 8_192),
        ("small-model", 8_192, "big-model", 1_000_000),
    ],
)
async def test_tui_ollama_model_switch_keeps_budget_equal_everywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_model: str,
    start_budget: int,
    model: str,
    expected_budget: int,
) -> None:
    from zeta.core.slash import MODEL_CONTEXT_WINDOWS

    monkeypatch.setitem(
        MODEL_CONTEXT_WINDOWS,
        "ollama",
        {"big-model": 1_000_000, "small-model": 8_192},
    )
    manager = SessionManager(tmp_path / "home")
    opened = await asyncio.to_thread(
        manager.create,
        provider="ollama",
        model=start_model,
        cwd=tmp_path,
        compaction_budget=start_budget,
        budget_pinned=False,
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        token_budget=start_budget,
    )
    backend = OllamaBackend(model=start_model, token_budget=start_budget)
    loop.backend = backend
    loop.context_assembler.update_backend(backend)

    context = SessionAccountContext.load(manager.home, manager, opened.metadata)
    loop.account_context = context

    async def persist_model_and_effective_budget(selected: str):
        def prepare(metadata):
            budget = budget_for_model("ollama", selected)
            return manager._apply_session_settings(
                metadata,
                model=selected,
                approval_mode=metadata.approval_mode or "ask",
                budget=budget,
                provider="ollama",
                model_fallback=metadata.model_fallback,
            )

        return await context.switch_model(
            loop,
            prepare=prepare,
            build_backend=lambda metadata: OllamaBackend(
                model=metadata.model, token_budget=metadata.compaction_budget
            ),
        )

    app = TUIApp(
        loop,
        provider="ollama",
        model=start_model,
        on_model_change=persist_model_and_effective_budget,
        console=Console(file=StringIO(), force_terminal=False),
    )
    try:
        assert (await app.slash_model(model)).startswith(f"model: {model}")
        backend = loop.backend
        assert isinstance(backend, OllamaBackend)
        payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payloads.append(json.loads(request.content))
            return httpx.Response(
                200,
                content=(
                    json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"
                ).encode(),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            probe = OllamaBackend(
                model=backend.model,
                base_url=backend.base_url,
                client=client,
                token_budget=expected_budget,
            )
            [event async for event in probe.complete([], [], control=completion_control())]
        persisted = manager.read_metadata(opened.metadata.session_id)
        assert persisted.compaction_budget == expected_budget
        assert loop.context_assembler.token_budget == expected_budget
        assert loop.context_assembler.trigger_token_budget == int(expected_budget * 0.9)
        expected_allowance = 512 if expected_budget == 8_192 else 8_192
        assert loop.context_assembler.delivery_notification_budget == expected_allowance
        assert payloads[0]["options"]["num_ctx"] == expected_budget
        seed_completion_once(loop.store,
            "pending-child",
            child_session_path="/tmp/child",
            description="pending",
            status="completed",
            text="done",
        )
        flow = await loop._ensure_step_delivery()
        prepared = await flow.prepare_request("after_tools", [])
        assert prepared.notification_ids
    finally:
        await loop.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_model_command_respects_unknown_fence_and_uses_transition(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="gpt-5.6-luna", cwd=tmp_path
    )
    context = SessionAccountContext.load(
        manager.home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    calls = 0
    transition = SessionAccountContext.switch_model

    async def switch_model(selected: str):
        nonlocal calls
        calls += 1

        def prepare(metadata):
            return manager._apply_session_settings(
                metadata,
                model=selected,
                approval_mode=metadata.approval_mode or "ask",
                budget=metadata.compaction_budget,
                provider="codex",
                model_fallback=metadata.model_fallback,
            )

        return await transition(
            context,
            loop,
            prepare=prepare,
            build_backend=lambda _metadata: FakeBackend([]),
        )

    app = TUIApp(
        loop,
        provider="codex",
        model="gpt-5.6-luna",
        on_model_change=switch_model,
        console=Console(file=StringIO(), force_terminal=False),
    )
    context._mark_unknown(lambda _metadata: FakeBackend([]))

    output = await app._slash_commands.dispatch_async(app, "/model gpt-5.4")

    assert calls == 1
    assert output is not None and str(output).startswith("model unchanged:")
    assert app.model == "gpt-5.6-luna"
    assert manager.read_metadata(opened.metadata.session_id).model == "gpt-5.6-luna"
    await loop.close()
    opened.store.close()


@pytest.mark.asyncio
async def test_tui_model_command_does_no_lock_work_on_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path / "home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="gpt-5.6-luna", cwd=tmp_path
    )
    context = SessionAccountContext.load(
        manager.home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context

    async def switch_model(selected: str):
        def prepare(metadata):
            return manager._apply_session_settings(
                metadata,
                model=selected,
                approval_mode=metadata.approval_mode or "ask",
                budget=metadata.compaction_budget,
                provider="codex",
                model_fallback=metadata.model_fallback,
            )

        return await context.switch_model(
            loop,
            prepare=prepare,
            build_backend=lambda _metadata: FakeBackend([]),
        )

    app = TUIApp(
        loop,
        provider="codex",
        model="gpt-5.6-luna",
        on_model_change=switch_model,
        console=Console(file=StringIO(), force_terminal=False),
    )
    owner_thread = threading.get_ident()
    lock_threads: list[int] = []
    metadata_lock = manager._metadata_lock

    def observed_metadata_lock(*args: object, **kwargs: object):
        lock_threads.append(threading.get_ident())
        return metadata_lock(*args, **kwargs)

    # test-contract: seam observe lock ownership because no public seam exists.
    monkeypatch.setattr(manager, "_metadata_lock", observed_metadata_lock)
    output = await app._slash_commands.dispatch_async(app, "/model gpt-5.4")

    assert output is not None and str(output).startswith("model: gpt-5.4")
    assert lock_threads
    assert owner_thread not in lock_threads
    await loop.close()
    opened.store.close()


@pytest.mark.asyncio
async def test_tui_accounts_slash_marks_missing_credentials_unavailable(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    current = AccountId("codex", "current")
    missing = AccountId("codex", "missing")
    for account in (current, missing):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    AccountStore(home).credential_path(missing).unlink()
    await asyncio.to_thread(AccountStore(home).set_default, current)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        output = StringIO()
        Console(file=output, force_terminal=False, width=80).print(app._picker_card())
        assert (
            "codex:missing  unavailable: credentials missing"
            in Text.from_ansi(output.getvalue()).plain
        )
    finally:
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_accounts_open_and_session_switch_run_store_calls_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "first").save,
        OAuthTokens("first", "refresh", 9_999_999_999),
    )
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "second").save,
        OAuthTokens("second", "refresh", 9_999_999_999),
    )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    resolver = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    # Composition pins the active account right after load.
    await asyncio.to_thread(resolver.resolve, "codex")
    backend = FakeBackend([])
    loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = resolver
    loop.tool_registry.account_context = resolver
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    list_display = AccountStore.list_display
    off_loop_calls: list[str] = []

    def checked_list_display(store: AccountStore):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        off_loop_calls.append("list")
        return list_display(store)

    monkeypatch.setattr(AccountStore, "list_display", checked_list_display)

    assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
    output = StringIO()
    Console(file=output, force_terminal=False, width=80).print(app._picker_card())
    plain = Text.from_ansi(output.getvalue()).plain
    assert "codex:first" in plain
    assert "current" in plain
    assert "default" in plain
    assert "codex:second" in plain

    app.accounts_picker_move(1)
    task = app.accounts_picker_select()
    assert task is not None
    await asyncio.wait_for(task, 10)

    assert off_loop_calls == ["list", "list"]
    assert await asyncio.to_thread(resolver.resolve, "codex") == second
    assert loop.account_context.snapshot()["codex"] == second
    assert AccountStore(home).default("codex") == first
    assert manager.read_metadata(opened.metadata.session_id).selected_accounts == {
        "codex": "codex:second"
    }
    opened.store.close()


@pytest.mark.asyncio
async def test_accounts_picker_is_view_only_during_turn_then_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    loop.tool_registry.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    busy = True
    monkeypatch.setattr(TUIApp, "active", property(lambda _app: busy))

    assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
    assert app.accounts_picker_active
    output = StringIO()
    Console(file=output, force_terminal=False, width=80).print(app._picker_card())
    plain = Text.from_ansi(output.getvalue()).plain
    assert "codex:first" in plain
    assert "codex:second" in plain
    assert "usage" in plain
    assert "view only · switching waits until the turn ends" in plain
    assert "↑/↓ · r refresh · esc" in plain

    app.accounts_picker_move(1)
    assert app.accounts_picker_select() is None
    assert app.accounts_picker_default() is None
    app.accounts_picker_login()
    assert app.accounts_picker_logout() is None
    app.accounts_picker_rename()
    assert await asyncio.to_thread(context.resolve, "codex") == first
    assert app.accounts_picker_active
    assert app._accounts_picker.switching_unavailable == (
        "switching waits until the turn ends"
    )

    busy = False
    switched = app.accounts_picker_select()
    assert switched is not None
    await asyncio.wait_for(switched, 10)
    assert await asyncio.to_thread(context.resolve, "codex") == second
    await app.close()
    opened.store.close()


@pytest.mark.asyncio
async def test_accounts_switch_keeps_background_child_account_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    parent_backend = FakeBackend([])
    loop = AgentLoop(parent_backend, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    loop.tool_registry.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = lambda _renderable: None
    monkeypatch.setattr(
        type(loop), "background_children_running", property(lambda _loop: True)
    )
    child_context = await asyncio.to_thread(context.child_snapshot, "codex")
    child_store = ConversationStore(tmp_path / "child")
    child_backend = FakeBackend(
        [
            ScriptedTurn(content=[TextContent("first")], delay=0.2),
            ScriptedTurn(content=[TextContent("second")]),
        ]
    )
    child_loop = AgentLoop(child_backend, child_store, skill_catalog=SkillCatalog.empty())
    child_loop.account_context = child_context
    child_loop.tool_registry.account_context = child_context
    child_turn = asyncio.create_task(
        _collect(child_loop.run_turn("child request", origin=MessageOrigin.USER))
    )
    try:
        await wait_until(lambda: len(child_backend.calls) == 1)
        assert await asyncio.to_thread(child_context.resolve, "codex") == first

        monkeypatch.setattr(
            "zeta.tui.slash_handlers.build_backend",
            lambda *_args, **_kwargs: (parent_backend, "codex"),
        )
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        assert app._accounts_picker is not None
        assert app._accounts_picker.background_notice == "running children keep their account"
        app.accounts_picker_move(1)
        switch_task = app.accounts_picker_select()
        assert switch_task is not None
        await asyncio.wait_for(switch_task, 10)
        assert await asyncio.to_thread(context.resolve, "codex") == second
        assert await asyncio.to_thread(child_context.resolve, "codex") == first

        await asyncio.wait_for(child_turn, 10)
        await asyncio.wait_for(
            _collect(child_loop.run_turn("child follow-up", origin=MessageOrigin.USER)), 10
        )
        assert await asyncio.to_thread(child_context.resolve, "codex") == first
        assert await asyncio.to_thread(context.resolve, "codex") == second
    finally:
        await app.close()
        await child_loop.close()
        child_store.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_account_picker_ignores_repeat_select_while_switching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    resolver = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = resolver
    loop.tool_registry.account_context = resolver
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = lambda _renderable: None
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def held_switch(*_args: object, **_kwargs: object) -> None:
        nonlocal calls
        calls += 1
        entered.set()
        await asyncio.wait_for(release.wait(), 10)

    monkeypatch.setattr(SessionAccountContext, "switch_active", held_switch)
    assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
    app.accounts_picker_move(1)

    first_task = app.accounts_picker_select()
    assert first_task is not None
    await asyncio.wait_for(entered.wait(), 10)
    assert app.accounts_picker_select() is None
    assert calls == 1
    release.set()
    await asyncio.wait_for(first_task, 10)
    opened.store.close()


@pytest.mark.asyncio
async def test_account_switch_serializes_real_prompt_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    initial_backend = FakeBackend([])
    switched_backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    loop = AgentLoop(initial_backend, opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    loop.tool_registry.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._active_session = app._make_session()
    app._presenter.print_unit = lambda _renderable, **_kwargs: None
    entered = asyncio.Event()
    release = asyncio.Event()
    original_switch = SessionAccountContext.switch_active
    async def held_switch(self, *args: object, **kwargs: object) -> None:
        entered.set()
        await asyncio.wait_for(release.wait(), 10)
        await original_switch(self, *args, **kwargs)

    monkeypatch.setattr(SessionAccountContext, "switch_active", held_switch)
    monkeypatch.setattr(
        "zeta.tui.slash_handlers.build_backend",
        lambda *_args, **_kwargs: (switched_backend, "codex"),
    )
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        app.accounts_picker_move(1)
        switch_task = app.accounts_picker_select()
        assert switch_task is not None
        await asyncio.wait_for(entered.wait(), 10)

        app._submit_input("hello")
        await wait_until(lambda: app._submissions.active)
        assert all(entry.state.value != "dispatched" for entry in app._submissions._entries.values())
        assert switched_backend.calls == []
        assert initial_backend.calls == []

        release.set()
        await asyncio.wait_for(switch_task, 10)
        await asyncio.sleep(0)
        assert not app.account_switch_pending
        assert loop.backend is switched_backend
        await wait_until(lambda: bool(switched_backend.calls))
        await wait_until(lambda: not app._submissions.active)
        assert await asyncio.to_thread(context.resolve, "codex") == second
        assert len(switched_backend.calls) == 1
        assert initial_backend.calls == []
    finally:
        release.set()
        await app.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_shutdown_with_switch_lock_held_exits_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    loop.tool_registry.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._accounts_picker = SimpleNamespace(highlighted=second)
    app._presenter.print_unit = lambda _renderable: None
    monkeypatch.setattr(
        account_session_module,
        "ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS",
        0.05,
        raising=False,
    )
    monkeypatch.setattr(
        "zeta.tui.slash_handlers.build_backend",
        lambda *_args, **_kwargs: (object(), "offline"),
    )
    lock_held = threading.Event()
    commit_entered = threading.Event()
    release = threading.Event()
    metadata_lock = manager._metadata_lock

    def hold_metadata_lock() -> None:
        with metadata_lock(opened.metadata.session_id):
            lock_held.set()
            assert release.wait(5)

    holder = threading.Thread(target=hold_metadata_lock)
    holder.start()
    assert await asyncio.to_thread(lock_held.wait, 1)

    @contextmanager
    def observed_metadata_lock(*args: object, **kwargs: object):
        commit_entered.set()
        with metadata_lock(*args, **kwargs) as directory_fd:
            yield directory_fd

    monkeypatch.setattr(manager, "_metadata_lock", observed_metadata_lock)
    task = app.accounts_picker_select()
    assert task is not None
    try:
        assert await asyncio.to_thread(commit_entered.wait, 1)
        await asyncio.wait_for(app.close(), 1)
        assert task.done()
    finally:
        release.set()
        holder.join(timeout=1)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        opened.store.close()


@pytest.mark.asyncio
async def test_account_switch_applies_prepared_compaction_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    home = tmp_path / "home"
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create,
        provider="codex",
        model="gpt-5.6-sol",
        cwd=tmp_path,
        compaction_budget=8_192,
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        token_budget=8_192,
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop.account_context = context
    original = manager._apply_account_selection

    def prepare_with_larger_budget(metadata, account, **kwargs):
        return replace(
            original(metadata, account, **kwargs), compaction_budget=1_000_000
        )

    # test-contract: seam this test replaces the manager boundary to verify budget propagation.
    monkeypatch.setattr(manager, "_apply_account_selection", prepare_with_larger_budget)
    try:
        await context.switch_active(
            loop,
            AccountId("codex", "work"),
            boundary=0,
            provider="codex",
            build_backend=lambda _account: OllamaBackend(
                model="big-model", token_budget=8_192
            ),
        )
        assert loop.context_assembler.token_budget == 1_000_000
        assert loop.context_assembler.trigger_token_budget == 900_000
        assert loop.context_assembler.delivery_notification_budget == 8_192
        assert loop.backend.token_budget == 1_000_000
        seed_completion_once(loop.store,
            "pending-child",
            child_session_path="/tmp/child",
            description="pending",
            status="completed",
            text="done",
        )
        flow = await loop._ensure_step_delivery()
        assert (await flow.prepare_request("after_tools", [])).notification_ids
    finally:
        await loop.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_session_account_switch_runs_store_off_loop() -> None:
    account = AccountId("codex", "work")
    switched: list[tuple[AccountId, int]] = []

    def checked_switch(selected: AccountId, *, boundary: int) -> None:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        switched.append((selected, boundary))

    async def checked_switch_active(
        _loop,
        selected: AccountId,
        *,
        boundary: int,
        provider: str,
        build_backend,
    ) -> None:
        del provider, build_backend
        await asyncio.to_thread(checked_switch, selected, boundary=boundary)

    async def switch_account(_account, context, _prepare_backend):
        await context.switch_active(
            None, _account, boundary=0, provider="claude", build_backend=None
        )

    app = SimpleNamespace(
        _accounts_picker=SimpleNamespace(highlighted=account),
        _account_switch_task=None,
        loop=SimpleNamespace(
            account_context=SimpleNamespace(
                switch_active=checked_switch_active,
                account_state_unknown=False,
            ),
            store=SimpleNamespace(active_branch_head_sequence=lambda: 0),
            context_assembler=SimpleNamespace(token_budget=100_000),
        ),
        provider="claude",
        model="offline",
        _dismiss_accounts_picker=lambda: None,
        _print_system=lambda _message: None,
        _switch_account=switch_account,
        _account_switch_done=lambda _task: None,
    )

    task = TUIApp.accounts_picker_select(app)
    assert task is not None
    await asyncio.wait_for(task, 10)

    assert switched == [(account, 0)]


@pytest.mark.asyncio
async def test_accounts_panel_does_not_block_on_held_lifecycle_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999, email="henry@example.com"),
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = Mock()
    locked = threading.Event()
    release = threading.Event()

    def hold_lifecycle_lock() -> None:
        with AccountStore(home).lifecycle_guard(account):
            locked.set()
            release.wait(10)

    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert locked.wait(10)
    publisher_waiting = threading.Event()
    original_lifecycle_guard = AccountStore._lifecycle_guard

    @contextmanager
    def waiting_lifecycle_guard(store, home_fd, guarded_account, *, wait=True):
        publisher_waiting.set()
        with original_lifecycle_guard(store, home_fd, guarded_account, wait=wait):
            yield

    monkeypatch.setattr(AccountStore, "_lifecycle_guard", waiting_lifecycle_guard)
    publisher_errors: list[BaseException] = []
    published_tokens = OAuthTokens(
        "new-access", "new-refresh", 9_999_999_999, email="henry@example.com"
    )

    def publish_credentials() -> None:
        try:
            # separate product bug: save merges email before verifying tokens.
            named_account_credentials(home, "codex", "work").save(
                published_tokens
            )
        except BaseException as exc:  # noqa: BLE001 - assert the thread outcome below
            publisher_errors.append(exc)

    publisher = threading.Thread(target=publish_credentials)
    publisher.start()
    assert publisher_waiting.wait(10)
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        assert app._accounts_picker is not None
        assert publisher.is_alive()
    finally:
        release.set()
        await asyncio.to_thread(holder.join, 10)
        await asyncio.to_thread(publisher.join, 10)
        opened.store.close()

    assert not holder.is_alive()
    assert not publisher.is_alive()
    assert publisher_errors == []
    assert (
        await asyncio.wait_for(
            asyncio.to_thread(named_account_credentials(home, "codex", "work").read),
            10,
        )
        == published_tokens
    )


def test_accounts_panel_labels_codex_primary_as_seven_day() -> None:
    account = AccountId("codex", "work")
    state = UsageState(
        UsageSnapshot(
            datetime.now(UTC),
            "usage_endpoint",
            (UsageWindow("primary", 6, 10_080, datetime.now(UTC)),),
        ),
        "now",
    )
    picker = AccountsPicker((account,), {}, {}, usages={account: state})
    output = StringIO()
    _test_console(output).print(picker.render())

    assert "7d 6%" in output.getvalue()


@pytest.mark.asyncio
async def test_accounts_panel_renders_usage_and_refresh_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("anthropic", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999, email="henry@example.com"),
    )
    store = AccountStore(home)
    reset = datetime.now(UTC).replace(microsecond=0) + timedelta(days=4)
    usage = {
        "version": 1,
        "captured_at": "2020-01-01T00:00:00Z",
        "source": "usage_endpoint",
        "windows": [
            {
                "kind": "five_hour",
                "used_percent": 42.0,
                "window_minutes": 300,
                "resets_at": reset.isoformat().replace("+00:00", "Z"),
            }
        ],
        "last_attempt_at": "2020-01-01T00:00:00Z",
        "last_error": "rate limited; retry later",
    }
    await asyncio.to_thread(
        store._write_usage_bytes, account, (json.dumps(usage) + "\n").encode()
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="claude", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)

    refreshed = False

    async def refresh_stale(self):
        nonlocal refreshed
        refreshed = True
        return {}

    monkeypatch.setattr(AccountUsage, "refresh_stale", refresh_stale)
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        app.accounts_picker_refresh()
        while app._accounts_picker and app._accounts_picker.refreshing:
            await asyncio.sleep(0.01)
        output = StringIO()
        Console(file=output, force_terminal=False, width=100).print(app._picker_card())
        plain = Text.from_ansi(output.getvalue()).plain
        local_reset = reset.astimezone().strftime("%b %d %H:%M").lower()
        assert refreshed
        assert "anthropic:work" in plain
        assert "henry@example.com" in plain
        assert "5h 42%" in plain
        assert f"resets {local_reset}" in plain
        assert "stale" in plain
        assert "refresh failed: rate limited; retry later" in plain
    finally:
        opened.store.close()


@pytest.mark.asyncio
async def test_accounts_refresh_renders_busy_lifecycle_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("anthropic", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="claude", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
    refresh_rendered = asyncio.Event()
    repaint = app._repaint_accounts_picker

    def repaint_and_signal() -> None:
        repaint()
        if app._accounts_picker is not None and not app._accounts_picker.refreshing:
            refresh_rendered.set()

    app._repaint_accounts_picker = repaint_and_signal
    monkeypatch.setattr("zeta.accounts.store.OAUTH_REFRESH_TIMEOUT_SECONDS", 0)
    locked = threading.Event()
    release = threading.Event()

    def hold_lifecycle_lock() -> None:
        with AccountStore(home).lifecycle_guard(account):
            locked.set()
            release.wait(10)

    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert locked.wait(1)
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        app.accounts_picker_refresh()
        await await_or_fail(
            refresh_rendered.wait(), what="busy account refresh render"
        )
        assert app._accounts_picker is not None
        assert app._accounts_picker.usages is not None
        assert app._accounts_picker.usages[account].error == (
            "account busy; retry after the other account operation finishes"
        )
        output = StringIO()
        Console(file=output, force_terminal=False, width=100).print(app._picker_card())
        plain = Text.from_ansi(output.getvalue()).plain
        assert "refresh failed: account busy" in plain
    finally:
        release.set()
        holder.join(10)
        opened.store.close()


@pytest.mark.asyncio
async def test_accounts_refresh_does_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="claude", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    app = TUIApp(loop, provider="claude", model="offline", zeta_home=home)
    # test-contract: seam no public headless presenter injection exists
    app._presenter.print_unit = Mock()
    # test-contract: seam no public headless transcript injection exists
    app._transcript.replace = lambda unit, replacement: replacement

    owner_thread = threading.get_ident()
    refresh_threads: list[int] = []
    refresh_done = asyncio.Event()
    # test-contract: seam no public account-picker repaint completion hook exists
    original_repaint = app._repaint_accounts_picker

    async def observed_refresh(self):
        refresh_threads.append(threading.get_ident())
        return {}

    def repaint_and_signal() -> None:
        original_repaint()
        picker = app._accounts_picker
        if picker is not None and not picker.refreshing:
            refresh_done.set()

    monkeypatch.setattr(AccountUsage, "refresh_stale", observed_refresh)
    # test-contract: seam no public account-refresh completion event exists
    monkeypatch.setattr(app, "_repaint_accounts_picker", repaint_and_signal)
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        app.accounts_picker_refresh()
        await asyncio.wait_for(refresh_done.wait(), timeout=10)
        # test-contract: seam no public account-refresh executor identity exists
        assert refresh_threads and refresh_threads[0] != owner_thread
    finally:
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_accounts_named_login_uses_supplied_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "first").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = lambda _renderable: None
    logins: list[tuple[str, str]] = []

    def login(_home: Path, provider: str, label: str) -> None:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        logins.append((provider, label))

    monkeypatch.setattr(slash_handlers_module, "login_named_account", login)
    try:
        assert (
            await app.slash_accounts("login codex personal")
            == "logged in as codex:personal"
        )
        assert logins == [("codex", "personal")]
    finally:
        await app.close()
        opened.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["anthropic", "codex"])
@pytest.mark.parametrize("invalid_response", [False, True])
async def test_tui_login_provider_failure_has_safe_cause_and_recovery(
    provider: str,
    invalid_response: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reject_provider_token_exchange(
        monkeypatch, provider, invalid_response=invalid_response
    )
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = lambda _renderable: None
    try:
        result = await app._slash_commands.dispatch_async(
            app, f"/accounts login {provider} work"
        )

        assert result == (
            "login failed: the provider rejected the login or returned an invalid "
            "callback; retry in a new browser window"
        )
        assert "secret-token-body" not in result
    finally:
        await app.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_login_lock_failure_has_safe_cause_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    holder = context.Process(
        target=hold_provider_login_lock,
        args=(str(account_home(home)), "anthropic", ready, release),
    )
    holder.start()
    try:
        # the holder bootstraps the fresh home; the test writer must not race its lease
        wait_ready(ready, what="provider login lock holder")
        manager = SessionManager(home)
        opened = await asyncio.to_thread(
            manager.create, provider="codex", model="offline", cwd=tmp_path
        )
        account_context = await asyncio.to_thread(
            SessionAccountContext.load, home, manager, opened.metadata
        )
        loop = AgentLoop(
            FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty()
        )
        loop.account_context = account_context
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
        app._presenter.print_unit = lambda _renderable: None
        try:
            result = await app._slash_commands.dispatch_async(
                app, "/accounts login anthropic work"
            )

            assert result == (
                "login failed: a login for this provider is already in progress; "
                "close the other login and retry"
            )
        finally:
            await app.close()
            opened.store.close()
    finally:
        release.set()
        holder.join(timeout=10)
    assert holder.exitcode == 0


@pytest.mark.asyncio
async def test_tui_login_callback_port_failure_has_safe_cause_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = lambda _renderable: None
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            monkeypatch.setattr(
                provider_login_module,
                "DEFAULT_CODEX_REDIRECT_URI",
                f"http://localhost:{port}/auth/callback",
            )
            result = await app._slash_commands.dispatch_async(
                app, "/accounts login codex work"
            )

        assert result == (
            f"login failed: port {port} is already in use for codex login — close "
            "any other Codex login and retry"
        )
    finally:
        await app.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_tui_accounts_logout_confirms_renders_and_runs_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    current = AccountId("codex", "current")
    removed = AccountId("codex", "removed")
    for account in (current, removed):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, current)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    context = await asyncio.to_thread(
        SessionAccountContext.load, home, manager, opened.metadata
    )
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    logout = AccountStore.logout
    off_loop_calls = 0

    def checked_logout(store: AccountStore, account: AccountId, *, sessions_root: Path):
        nonlocal off_loop_calls
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        off_loop_calls += 1
        return logout(store, account, sessions_root=sessions_root)

    monkeypatch.setattr(AccountStore, "logout", checked_logout)
    try:
        assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
        app.accounts_picker_move(1)
        assert app.accounts_picker_logout() is None
        confirmation = StringIO()
        Console(file=confirmation, force_terminal=False, width=160).print(app._picker_card())
        assert (
            "press x again to log out codex:removed"
            in Text.from_ansi(confirmation.getvalue()).plain
        )

        task = app.accounts_picker_logout()
        assert task is not None
        await asyncio.wait_for(task, 10)

        assert off_loop_calls == 1
        assert not await asyncio.to_thread(AccountStore(home).contains, removed)
    finally:
        await app.close()
        opened.store.close()


def test_accounts_picker_rename_and_email_render(tmp_path: Path) -> None:
    account = AccountId("codex", "work")
    picker = AccountsPicker(
        (account,),
        {"codex": account},
        {"codex": account},
        {account: "henry@example.com"},
        {account: "henry"},
        unavailable={account},
    )
    output = StringIO()
    Console(file=output, force_terminal=False, width=80).print(picker.render())
    plain = Text.from_ansi(output.getvalue()).plain

    assert "codex:henry" in plain
    assert "henry@example.com" in plain
    assert "unavailable: credentials missing" in plain
    assert "n rename" in plain


def _limit_tui(
    tmp_path: Path,
) -> tuple[TUIApp, SessionAccountContext, ConversationStore]:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        named_account_credentials(home, account.provider, account.name).save(
            OAuthTokens(account.name, "refresh", 9_999_999_999)
        )
    AccountStore(home).set_default(first)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    context = SessionAccountContext.load(home, manager, opened.metadata)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    loop.session_metadata = opened.metadata
    loop.account_context = context
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    app._presenter.print_unit = Mock()
    return app, context, opened.store


def test_tui_renders_account_state_unknown() -> None:
    rendered = render_event(StreamEvent(StreamEventType.ACCOUNT_STATE_UNKNOWN))
    assert "account state unknown" in renderable_plain(rendered)
    assert "/accounts" in renderable_plain(rendered)


@pytest.mark.asyncio
async def test_limit_notice_renders_and_switch_key_switches_session(
    tmp_path: Path,
) -> None:
    app, context, store = await asyncio.to_thread(_limit_tui, tmp_path)
    event = StreamEvent(
        StreamEventType.ACCOUNT_LIMIT,
        data={
            "account": "codex:first",
            "resets_at": "2026-10-27T18:31:48Z",
            "action": "switch",
            "alternative": "codex:second",
        },
    )
    assert "codex:first" in renderable_plain(render_event(event))
    await app._handle_account_limit(event)
    assert app._accounts_picker is not None
    assert app._accounts_picker.accounts == (AccountId("codex", "second"),)
    task = app.accounts_picker_select()
    assert task is not None
    await task
    assert await asyncio.to_thread(context.resolve, "codex") == AccountId(
        "codex", "second"
    )
    store.close()


@pytest.mark.asyncio
async def test_limit_without_single_alternative_opens_accounts(
    tmp_path: Path,
) -> None:
    app, _, store = await asyncio.to_thread(_limit_tui, tmp_path)
    await app._handle_account_limit(
        StreamEvent(
            StreamEventType.ACCOUNT_LIMIT,
            data={
                "account": "codex:first",
                "resets_at": "2026-10-27T18:31:48Z",
                "action": "accounts",
                "alternative": None,
            },
        )
    )
    assert app._accounts_picker is not None
    assert len(app._accounts_picker.accounts) == 2
    store.close()


@pytest.mark.asyncio
async def test_account_limit_event_lists_accounts_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, store = await asyncio.to_thread(_limit_tui, tmp_path)
    alternative = AccountId("codex", "second")
    locked = threading.Event()
    release = threading.Event()
    waiting = threading.Event()

    def hold_lifecycle_lock() -> None:
        with AccountStore(app.loop.account_context.home).lifecycle_guard(alternative):
            locked.set()
            assert release.wait(5)

    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert await asyncio.to_thread(locked.wait, 1)
    original_list_display = AccountStore.list_display

    def waiting_list_display(account_store):
        waiting.set()
        with account_store.lifecycle_guard(alternative):
            return original_list_display(account_store)

    monkeypatch.setattr(AccountStore, "list_display", waiting_list_display)
    ticks = 0
    stop = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            await asyncio.sleep(0)

    ticker_task = asyncio.create_task(ticker())
    try:
        task = app._handle_account_limit(
            StreamEvent(
                StreamEventType.ACCOUNT_LIMIT,
                data={
                    "account": "codex:first",
                    "resets_at": "2026-10-27T18:31:48Z",
                    "action": "switch",
                    "alternative": str(alternative),
                },
            )
        )
        assert task is not None
        assert await asyncio.to_thread(waiting.wait, 1)
        for _ in range(3):
            await asyncio.sleep(0.01)
        assert ticks > 1
        release.set()
        await asyncio.wait_for(task, 5)
        assert app._accounts_picker is not None
        assert app._accounts_picker.accounts == (alternative,)
    finally:
        release.set()
        stop.set()
        await ticker_task
        holder.join(timeout=1)
        store.close()


@pytest.mark.asyncio
async def test_low_capacity_notice_real_render_path(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    assembler = ContextAssembler(store, token_budget=8_192)
    minimum = assembler.estimator_token_budget
    low, high = 0, assembler.estimator_token_budget * 8
    while low < high:
        middle = (low + high + 1) // 2
        candidate = Message(MessageRole.SYSTEM, [TextContent("k" * middle)])
        if assembler.estimate_messages((candidate,)) <= (
            assembler.estimator_token_budget - minimum + 1
        ):
            low = middle
        else:
            high = middle - 1
    assembler.system_prompt = Message(MessageRole.SYSTEM, [TextContent("k" * low)])
    loop = AgentLoop(
        FakeBackend([]),
        store,
        context_assembler=assembler,
        skill_catalog=SkillCatalog.empty(),
    )
    output = StringIO()
    _app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=500),
    )
    assert loop.step_delivery is not None
    await loop.step_delivery.initialize()
    seed_completion_once(store,
        "c" * 80,
        child_session_path="p" * 200,
        description="d" * 120,
        status="completed",
        # the estimator counts each non-ASCII char as its 6-char escape, so this digest exceeds the 512-token notification budget.
        text="界" * 256,
        report={
            "status": "done",
            "verdict": "pass",
            "head_sha": "a" * 40,
            "summary": "界" * 256,
            "pr_number": 1_111_111_111,
        },
    )
    loop.step_delivery.wake("notification")

    _events = [event async for event in loop.run_notification_turn()]

    rendered = Text.from_ansi(output.getvalue()).plain
    expected = (
        f"1 background updates waiting; context too small to show them; full records: "
        f"{store.path}"
    )
    assert rendered.count(expected) == 1, rendered
    assert not getattr(loop.backend, "calls", [])
    await loop.close()


@pytest.mark.asyncio
async def test_history_finder_does_not_cross_session_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    first = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "first"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    first._record_prompt("only from the first session")
    await first.close()

    second = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "second"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    request = second._history_finder.open_finder(Buffer())
    assert request is not None
    batches = [
        batch
        async for batch, complete in second._history_finder.build_finder_candidate_batches(
            request
        )
        if complete
    ]

    assert len(batches) == 1
    assert [candidate.text for candidate in batches[0].candidates] == []
    await second.close()


@pytest.mark.asyncio
async def test_root_history_finder_pages_to_oldest_prompt(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    for index in range(300):
        store.append_message(
            Message(
                MessageRole.USER,
                [TextContent(f"prompt-{index}")],
                metadata={"zeta.origin": "user"},
            )
        )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    buffer = Buffer(document=Document("prompt-0"))

    async with owned_app(app):
        app._history_finder_open(buffer)
        await wait_until(
            lambda: (
                (state := app._history_finder.finder_state()) is not None
                and state.complete
                and state.selected == 0
                and state.rows
                and state.rows[0].excerpt == "prompt-0"
            )
        )
        assert app._history_finder.finder_accept()
        assert buffer.text == "prompt-0"
        assert len(app._agent_navigation.transcript_control.prompt_history.pages) <= 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "journey",
    ("up", "down", "edit", "in-flight", "in-flight-edit", "child-up", "child-down"),
)
async def test_cold_prompt_history_keys_follow_owned_navigation(
    tmp_path: Path,
    journey: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path / journey / "sessions")
    child_journey = journey.startswith("child-")
    prompts = (
        tuple(f"child prompt {index}" for index in range(260))
        if child_journey
        else ("oldest prompt", "middle prompt", "newest\nprompt")
    )
    prompt_store = (
        ConversationStore(store.session_dir / "agents", session_id="1")
        if child_journey
        else store
    )
    for prompt in prompts:
        prompt_store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(prompt)]),
                (
                    MessageOrigin.AGENT_PROMPT
                    if child_journey
                    else MessageOrigin.USER
                ),
            )
        )
        prompt_store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("agent notice")]),
                MessageOrigin.AGENT_SEND,
            )
        )
    child_path = prompt_store.session_dir if child_journey else None
    if child_journey:
        prompt_store.close()

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    started = asyncio.Event()
    release = asyncio.Event()
    if journey in {"in-flight", "in-flight-edit"}:
        prompt_page = app._history_source.prompt_page

        async def gated_prompt_page(*args: object, **kwargs: object):
            started.set()
            await await_or_fail(release.wait(), what="prompt history page release")
            return await prompt_page(*args, **kwargs)

        monkeypatch.setattr(app._history_source, "prompt_page", gated_prompt_page)

    with create_pipe_input() as pipe:
        session = app._make_session()
        session.app.input = pipe
        session.app.output = DummyOutput()
        app._active_session = session
        changes: list[str] = []
        session.default_buffer.on_text_changed += lambda buffer: changes.append(buffer.text)
        processed_keys = 0

        def key_processed(_event: object) -> None:
            nonlocal processed_keys
            processed_keys += 1

        session.app.key_processor.after_key_press += key_processed

        async with owned_app(app) as owner:
            prompt_task = owner.task(asyncio.create_task(session.prompt_async()))
            await wait_until(lambda: session.app.is_running)
            if child_path is not None:
                await navigate_to(app, child_path)
                session.app.layout.focus(session.default_buffer)
                if journey == "child-down":
                    session.default_buffer.text = "exact child draft"

            if journey in {"up", "down", "child-up", "child-down"}:
                for index, expected in enumerate(reversed(prompts)):
                    before = processed_keys
                    pipe.send_text("\x1b[A")
                    try:
                        await wait_until(
                            lambda expected=expected: (
                                session.default_buffer.text == expected
                            )
                        )
                    except AssertionError as exc:
                        raise AssertionError(
                            f"Up did not select prompt {expected!r}"
                        ) from exc
                    assert processed_keys > before
                    assert session.default_buffer.text == expected, (
                        f"Up did not select prompt {expected!r}"
                    )
                if journey in {"down", "child-down"}:
                    restored_draft = (
                        "exact child draft" if journey == "child-down" else ""
                    )
                    for expected in (*prompts[1:], restored_draft):
                        before = processed_keys
                        assert session.app.layout.has_focus(session.default_buffer)
                        pipe.send_text("\x1b[B")
                        try:
                            await wait_until(
                                lambda expected=expected: (
                                    session.default_buffer.text == expected
                                )
                            )
                        except AssertionError as exc:
                            raise AssertionError(
                                f"Down expected {expected!r}, got "
                                f"{session.default_buffer.text!r}; "
                                f"index={app._agent_navigation.transcript_control.prompt_history._index}"
                            ) from exc
            elif journey == "edit":
                pipe.send_text("\x1b[A")
                await wait_until(lambda: session.default_buffer.text == prompts[-1])
                pipe.send_text("x")
                edited = f"{prompts[-1]}x"
                await wait_until(lambda: session.default_buffer.text == edited)
                before = processed_keys
                pipe.send_text("\x1b[A")
                await wait_until(lambda: processed_keys > before)
                assert session.default_buffer.document.cursor_position_row == 0
                assert session.default_buffer.text == edited
            elif journey == "in-flight":
                pipe.send_text("\x1b[A")
                await await_or_fail(started.wait(), what="cold prompt history load")
                pipe.send_text("\x1b[A")
                await wait_until(lambda: processed_keys >= 2)
                release.set()
                await wait_until(lambda: session.default_buffer.text == prompts[-2])
                assert changes[-2:] == [prompts[-1], prompts[-2]]
            else:
                history_tasks: list[asyncio.Task[None]] = []
                create_task = asyncio.create_task

                def track_history_task(
                    coro: Coroutine[object, object, None],
                ) -> asyncio.Task[None]:
                    task = create_task(coro)
                    if coro.cr_code.co_qualname.endswith(
                        "TUIApp._history_previous.<locals>.load"
                    ):
                        history_tasks.append(task)
                    return task

                monkeypatch.setattr(asyncio, "create_task", track_history_task)
                pipe.send_text("\x1b[A")
                await await_or_fail(started.wait(), what="cold prompt history load")
                pipe.send_text("typed draft")
                await wait_until(lambda: session.default_buffer.text == "typed draft")
                release.set()
                await wait_until(lambda: bool(history_tasks))
                await await_or_fail(history_tasks[0], what="cold prompt history navigation")
                assert session.default_buffer.text == "typed draft"

            session.app.exit()
            await await_or_fail(prompt_task, what="prompt key journey")


@pytest.mark.asyncio
@pytest.mark.parametrize("journey", ("up", "finder"))
async def test_root_prompt_history_skips_non_user_pages_in_one_scan(
    tmp_path: Path,
    journey: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    prompts = ("old nightly wipe request", "middle prompt", "newest prompt")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent(prompts[0])]),
            MessageOrigin.USER,
        )
    )
    for prompt in prompts[1:]:
        for index in range(256):
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"child notice {index}")]),
                    MessageOrigin.AGENT_SEND,
                )
            )
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(prompt)]),
                MessageOrigin.USER,
            )
        )
    if journey == "finder":
        for index in range(300):
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"recent prompt {index}")]),
                    MessageOrigin.USER,
                )
            )

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        if journey == "up":
            buffer = Buffer()
            for expected in reversed(prompts):
                app._history_previous(buffer)
                await wait_until(lambda expected=expected: buffer.text == expected)
            assert buffer.text == prompts[0]
        else:
            branch_ref_reads = 0
            original_branch_refs = store.branch_refs

            def counted_branch_refs():
                nonlocal branch_ref_reads
                branch_ref_reads += 1
                return original_branch_refs()

            monkeypatch.setattr(store, "branch_refs", counted_branch_refs)
            buffer = Buffer()
            app._history_finder_open(buffer)
            assert app._agent_navigation.transcript_control.prompt_history.finder_task is not None
            await await_or_fail(
                app._agent_navigation.transcript_control.prompt_history.finder_task,
                what="initial empty ctrl+r prompt scan",
            )
            app._finder_input("nightly wipe")
            assert app._agent_navigation.transcript_control.prompt_history.finder_task is not None
            await await_or_fail(
                app._agent_navigation.transcript_control.prompt_history.finder_task,
                what="typed ctrl+r prompt scan",
            )
            if app._finder_prepare_task is not None:
                await await_or_fail(
                    app._finder_prepare_task,
                    what="ctrl+r candidate preparation",
                )
            await wait_until(
                lambda: (
                    (state := app._history_finder.finder_state()) is not None
                    and state.complete
                    and any("nightly wipe" in row.excerpt for row in state.rows)
                )
            )
            assert branch_ref_reads == 2, "ctrl+r rebuilt a prompt list within a scan"


def test_agent_transcript_source_keeps_snapshot_during_active_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = tmp_path / "sessions"
    store = ConversationStore(sessions, session_id="tui-observer")
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("complete")]))
    source = agent_sync.AgentTranscriptSource(store.session_dir)
    try:
        assert source.refresh().transcript(store.session_dir).messages[0][1] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "complete"}],
        }
        original_write_bytes = ConversationStore._write_bytes
        prefix_written = threading.Event()
        release_writer = threading.Event()

        def split_target_write(target: ConversationStore, data: bytes) -> None:
            if target is not store or prefix_written.is_set():
                original_write_bytes(target, data)
                return
            original_write_bytes(target, data[:-1])
            prefix_written.set()
            assert release_writer.wait(10)
            original_write_bytes(target, data[-1:])

        # test-contract: seam pauses one production append after its strict row prefix
        monkeypatch.setattr(ConversationStore, "_write_bytes", split_target_write)
        writer = threading.Thread(
            target=lambda: store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("next")])
            )
        )
        writer.start()
        assert prefix_written.wait(10)
        snapshot = source.refresh()
        assert snapshot.transcript(store.session_dir).messages[-1][1] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "complete"}],
        }
        release_writer.set()
        writer.join(10)
        assert not writer.is_alive()
        assert source.refresh().transcript(store.session_dir).messages[-1][1]["content"][0]["text"] == "next"
    finally:
        source.close()
        store.close()
@pytest.mark.asyncio
async def test_broken_sent_ledger_notice_uses_real_tui_transcript_render(
    tmp_path: Path,
) -> None:
    writer = await asyncio.to_thread(open_writer, tmp_path)
    projects = ProjectRegistry(tmp_path / "projects")
    project = await asyncio.to_thread(projects.create_project, "alpha", "alpha")
    store = ConversationStore(
        tmp_path / "sessions", session_id="a" * 32, cwd=tmp_path
    )
    ledger = store.session_dir / "project-inbox-sent.json"
    ledger.write_bytes(b"{")
    registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        project_id=project.project_id,
        project_registry=projects,
        inbox_enabled=True,
    )
    loop = AgentLoop(
        FakeBackend([]),
        store,
        registry=registry,
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
    )
    try:
        activation_error = None
        try:
            await loop.activate()
        except Exception as exc:  # noqa: BLE001 - base behavior is asserted below
            activation_error = exc
        assert activation_error is None
        app = TUIApp(loop, provider="codex", model="offline")
        async with owned_app(app):
            app._full_screen_active = lambda: True
            await app._rebuild_transcript_async()
            rendered = Text.from_ansi(app._transcript.render(120)).plain
            assert "sent history is incomplete (invalid_json)" in rendered
            assert "sessions/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/project-inbox-sent.json" in rendered
            assert "file was not changed" in rendered
            assert "unless the repaired ledger includes their IDs" in rendered
    finally:
        await loop.close()
        store.close()
        await asyncio.to_thread(writer.close)


@pytest.mark.parametrize(
    ("tool_name", "content", "structured_content"),
    [
        (
            "finish",
            "finish accepted",
            {
                "status": "done",
                "summary": "summary paragraph. " * 200,
                "verdict": "pass",
                "head_sha": "abcdef1234567",
            },
        ),
        (
            "agent_handoff",
            "background child agents handed off; reason: " + "reason paragraph. " * 200,
            None,
        ),
    ],
)
def test_finish_and_handoff_cards_cap_long_detail(
    tool_name: str, content: str, structured_content: dict[str, str] | None
) -> None:
    call = ToolCall(f"{tool_name}-detail", tool_name, {})
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, content, structured_content=structured_content),
    )
    rendered = render_event(event)
    assert rendered is not None

    output = StringIO()
    _test_console(output, width=38).print(rendered)
    snapshot = Text.from_ansi(output.getvalue()).plain.rstrip()
    body = [line[2:-2] for line in snapshot.splitlines()[2:-1]]
    if tool_name == "finish":
        assert any(line.startswith("summary: ") for line in body)
        start = next(index for index, line in enumerate(body) if line.startswith("summary: "))
        end = next(
            (index for index in range(start + 1, len(body)) if body[index].strip().startswith(("verdict:", "head_sha:"))),
            len(body),
        )
        body = body[start:end]
    visible = [line for line in body if "… +" not in line]
    assert len(visible) == MAX_CARD_LINES
    assert len([line for line in body if "… +" in line]) == 1
    expected_omitted = 185 if tool_name == "finish" else 120
    assert f"… +{expected_omitted} lines" in snapshot


def test_finish_and_handoff_cards_handle_fallback_detail() -> None:
    cases = (
        ("finish", "finish fallback", None),
        ("finish", "finish malformed", {"summary": object()}),
        ("agent_handoff", "handoff fallback", {"unexpected": "field"}),
    )
    for tool_name, content, structured in cases:
        call = ToolCall(f"{tool_name}-fallback", tool_name, {})
        rendered = render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(call.id, content, structured_content=structured),
            )
        )
        assert rendered is not None
        output = StringIO()
        _test_console(output, width=38).print(rendered)
        snapshot = Text.from_ansi(output.getvalue()).plain
        assert content in snapshot
        assert "object at 0x" not in snapshot


def test_finish_and_handoff_cards_do_not_mark_short_detail() -> None:
    for tool_name, content, structured in (
        ("finish", "finish accepted", {"summary": "short summary"}),
        ("agent_handoff", "short reason", None),
    ):
        call = ToolCall(f"{tool_name}-short", tool_name, {})
        rendered = render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(
                    call.id, content, structured_content=structured
                ),
            )
        )
        assert rendered is not None
        output = StringIO()
        _test_console(output, width=100).print(rendered)
        snapshot = Text.from_ansi(output.getvalue()).plain
        assert "… +" not in snapshot
        assert "short summary" in snapshot or "short reason" in snapshot

@pytest.mark.asyncio
async def test_root_tui_resume_keeps_unresolved_lifecycle_history_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall("long-open", "read", {"path": "old.txt"}))],
        )
    )
    parent_id = store.branch_refs()[-1].id
    log_path = store.path
    store.close()
    with log_path.open("a", encoding="utf-8") as handle:
        for index in range(50_000):
            entry_id = f"{index + 2:032x}"
            row = {
                "seq": index + 2,
                "id": entry_id,
                "parent_id": parent_id,
                "lane": "main",
                "type": "message",
                "data": {
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": f"history-{index}"}],
                        "metadata": {"zeta.origin": "user"},
                    }
                },
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            parent_id = entry_id
    store = ConversationStore(store.root_dir, session_id=store.session_id)
    child_store = ConversationStore(store.session_dir / "agents", session_id="1")
    child_ids: list[str] = []
    for index in range(700):
        entry = child_store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"child-history-{index}")]),
                MessageOrigin.USER,
            )
        )
        child_ids.append(entry.id)
    child_path = child_store.session_dir
    child_store.close()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        assert await app._rebuild_transcript_async()
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        assert "history-49999" in rendered
        assert "history-0" not in rendered
        assert len(app._transcript.units) <= 4 * 128
        assert len(app._agent_navigation.transcript_control.history_pager.pages) <= 4
        assert len(app._agent_navigation.transcript_control.history_pager.descriptors) <= 4
        assert len(app._agent_navigation.transcript_control.history_pager.scalar_tokens) == 6

        for page_number in range(5):
            app._transcript.scroll_to_top()
            anchor = app._transcript.durable_scroll_anchor
            app._scroll_history_up()
            await asyncio.sleep(0)
            reads = tuple(app._agent_navigation.transcript_control.history_pager._loads.values())
            assert len(reads) == 1
            await await_or_fail(
                asyncio.gather(*reads),
                what=f"older transcript page {page_number + 1}",
            )
            assert app._transcript.durable_scroll_anchor == anchor
            assert len(app._agent_navigation.transcript_control.history_pager.descriptors) <= 4

        matches = await app._agent_navigation.transcript_control.history_pager.search("history-0")
        assert [(match.entry_id, match.unit_ordinal) for match in matches]
        await app._agent_navigation.transcript_control.history_pager.reveal(matches[0].entry_id)
        app._render_resident_history()
        assert app._transcript.restore_durable_scroll_anchor(
            (matches[0].entry_id, matches[0].unit_ordinal, 0)
        )
        assert "history-0" in Text.from_ansi(app._transcript.render(120)).plain

        request = app._transcript.open_finder()
        app._active_finder = app._transcript
        app._start_finder_preparation(request)
        app._finder_input("history-")
        assert app._agent_navigation.transcript_control.search_task is not None
        await await_or_fail(
            app._agent_navigation.transcript_control.search_task,
            what="global transcript search",
        )
        assert len(app._agent_navigation.transcript_control.search_results) == 200
        app._agent_navigation.transcript_control.search_index = len(app._agent_navigation.transcript_control.search_results) - 1
        assert app._navigate_history_search(1)
        assert app._agent_navigation.transcript_control.search_task is not None
        await await_or_fail(app._agent_navigation.transcript_control.search_task, what="wrapped next search result")
        assert app._agent_navigation.transcript_control.search_index == 0
        assert app._navigate_history_search(-1)
        assert app._agent_navigation.transcript_control.search_task is not None
        await await_or_fail(
            app._agent_navigation.transcript_control.search_task,
            what="wrapped previous search result",
        )
        assert app._agent_navigation.transcript_control.search_index == len(app._agent_navigation.transcript_control.search_results) - 1

        app._append_transcript(Text("live-tail"))
        page_number = 0
        async with asyncio.timeout(120):
            while app._agent_navigation.transcript_control.history_pager.can_load_newer:
                page_number += 1
                assert page_number <= 500
                app._transcript.scroll_to_bottom()
                app._scroll_history_down()
                await asyncio.sleep(0)
                reads = tuple(app._agent_navigation.transcript_control.history_pager._loads.values())
                assert len(reads) == 1
                await await_or_fail(
                    asyncio.gather(*reads),
                    what=f"newer transcript page {page_number}",
                )
        app._transcript.scroll_to_bottom()
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        assert "live-tail" in rendered
        assert "history-49999" in rendered
        assert app._transcript.follow_tail

        from zeta.tui import agent_card as agent_card_module
        from zeta.tui import checkpoints as checkpoints_module

        provider_reads: list[int] = []
        main_thread = threading.get_ident()
        original_provider = checkpoints_module.session_replay_provider

        def tracked_provider(path: Path) -> str | None:
            provider_reads.append(threading.get_ident())
            return original_provider(path)

        monkeypatch.setattr(
            checkpoints_module, "session_replay_provider", tracked_provider
        )
        monkeypatch.setattr(
            agent_card_module,
            "session_replay_provider",
            tracked_provider,
            raising=False,
        )
        navigation = app._agent_navigation
        navigation.transcript_control.capture_root_view()
        child_load = navigation.transcript_control.activate(child_path)
        assert child_load is not None
        await await_or_fail(child_load, what="focused child newest page")
        child_transcript = navigation.transcript_control.transcript
        rendered = Text.from_ansi(child_transcript.render(120)).plain
        assert "child-history-699" in rendered
        assert "child-history-0" not in rendered
        assert all(
            unit.entry_id in child_ids
            or ":dependency:" in unit.entry_id
            for page in app._agent_navigation.transcript_control.history_pager.pages
            for unit in page.units
        )
        assert len(app._agent_navigation.transcript_control.history_pager.descriptors) <= 4
        app._render_active_resident_history()
        app._render_active_resident_history()
        assert len(provider_reads) == 1
        assert provider_reads[0] != main_thread

        matches = await app._agent_navigation.transcript_control.history_pager.search("child-history-0")
        assert matches
        await app._agent_navigation.transcript_control.history_pager.reveal(matches[0].entry_id)
        app._render_active_resident_history()
        assert child_transcript.restore_durable_scroll_anchor(
            (matches[0].entry_id, matches[0].unit_ordinal, 0)
        )
        assert "child-history-0" in Text.from_ansi(
            child_transcript.render(120)
        ).plain
        assert len(app._agent_navigation.transcript_control.history_pager.descriptors) <= 4
        assert len(app._agent_navigation.transcript_control.history_pager.scalar_tokens) == 6

        navigation.exit_navigation()
        root_load = app._agent_navigation.transcript_control._load_task
        assert root_load is not None
        await await_or_fail(root_load, what="return to root history")
        assert all(
            unit.entry_id not in child_ids
            for page in app._agent_navigation.transcript_control.history_pager.pages
            for unit in page.units
        )

@pytest.mark.parametrize(
    "journey",
    (
        "stale-anchor",
        "mixed-live-durable",
        "failed-turn-dependency",
        "tool-result-bound",
        "close-search",
        "unloaded-failed-search",
        "bounded-prompt-finder",
        "branch-prompt-reset",
        "branch-prompt-stale-fork",
        "branch-prompt-stale-tree",
        "child-cancel-replace-close",
        "child-stale-page",
        "child-live-refresh",
        "child-switch-mid-refresh",
        "child-deleted-activation",
        "child-commit-rollback",
        "child-old-search",
        "root-anchor-child-visit",
    ),
)
@pytest.mark.asyncio
async def test_root_tui_paging_render_path_table(
    tmp_path: Path, journey: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / journey / "sessions")
    failure_text = "needle-provider-failure"
    checkpoint = None

    if journey in {"stale-anchor", "root-anchor-child-visit"}:
        for index in range(300):
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"anchor-{index}")]),
                    MessageOrigin.USER,
                )
            )
    elif journey == "mixed-live-durable":
        durable = store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("durable-A")]),
                MessageOrigin.USER,
            )
        )
    elif journey in {"failed-turn-dependency", "unloaded-failed-search"}:
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("retry-target-user")]),
                MessageOrigin.USER,
            )
        )
        for index in range(130):
            store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"before-failure-{index}")])
            )
        failed = store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent("failed assistant text")],
                metadata={
                    FAILED_TURN_MARKER: True,
                    FAILED_TURN_ERROR: ErrorInfo(
                        "backend_error", failure_text
                    ).to_dict(),
                },
            )
        )
        if journey == "unloaded-failed-search":
            checkpoint = store.append_checkpoint("searchable-checkpoint")
            for index in range(180):
                store.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(f"tail-{index}")])
                )
    elif journey == "tool-result-bound":
        for index in range(128):
            call = ToolCall(f"bounded-{index}", "read", {"path": str(index)})
            store.append_message(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)])
            )
            store.append_message(
                Message(
                    MessageRole.TOOL_RESULT,
                    [],
                    tool_result=ToolResult(call.id, f"result-{index}"),
                )
            )
    elif journey == "bounded-prompt-finder":
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("oldest-needle")]),
                MessageOrigin.USER,
            )
        )
        for index in range(1, 300):
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"prompt-{index}")]),
                    MessageOrigin.USER,
                )
            )
    elif journey.startswith("branch-prompt-"):
        store.append_checkpoint("branch-base")
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("branch-a-prompt")]),
                MessageOrigin.USER,
            )
        )
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("branch-a-reply")])
        )
    else:
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("search-row")]),
                MessageOrigin.USER,
            )
        )

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        assert await app._rebuild_transcript_async()

        if journey == "child-old-search":
            child_store = ConversationStore(
                store.session_dir / "agents", session_id="1"
            )
            old = child_store.append_message(
                with_message_origin(
                    Message(
                        MessageRole.USER,
                        [TextContent("Henry's old child prompt")],
                    ),
                    MessageOrigin.AGENT_PROMPT,
                )
            )
            for index in range(300):
                child_store.append_message(
                    Message(
                        MessageRole.ASSISTANT,
                        [TextContent(f"child search tail {index}")],
                    )
                )
            child_path = child_store.session_dir
            child_store.agent_lifecycle_path.write_text(
                json.dumps({"description": "search child", "state": "running"})
            )
            child_store.close()
            navigation = app._agent_navigation
            await navigate_to(app, child_path)
            session = app._make_session()
            app._active_session = session
            app._install_full_screen_layout(session)
            navigation._switch_transcript()
            session.layout.focus(navigation.transcript_window)

            def press(key: Keys | str) -> None:
                keys = key if isinstance(key, Keys) else tuple(key)
                if isinstance(keys, Keys):
                    session.app.key_processor.feed(KeyPress(keys))
                else:
                    for character in keys:
                        session.app.key_processor.feed(
                            KeyPress(character, data=character)
                        )
                session.app.key_processor.process_keys()

            transcript = navigation.transcript_control.transcript
            with set_app(session.app):
                press(Keys.ControlF)
                await wait_until(lambda: app._active_finder.finder_active)
                press("Henry's old child prompt")
                await wait_until(lambda: app._agent_navigation.transcript_control.search_task is not None)
                await await_or_fail(
                    app._agent_navigation.transcript_control.search_task, what="old focused child search"
                )
                try:
                    await wait_until(
                        lambda: (
                            (state := transcript.finder_state()) is not None
                            and state.complete
                            and bool(state.rows)
                        )
                    )
                except AssertionError as exc:
                    raise AssertionError(
                        "focused-child ctrl+f did not finish with the unloaded match"
                    ) from exc
                assert old.id in {
                    match.entry_id for match in app._agent_navigation.transcript_control.search_results
                }, "focused-child ctrl+f did not select the unloaded old row"
                rendered = Text.from_ansi(transcript.render(120)).plain
                assert "Henry's old child prompt" in rendered, (
                    "selected old child row did not reach TranscriptWidget render"
                )

                app._finder_cancel()
                await wait_until(lambda: transcript.finder_state() is None)
                press(Keys.ControlF)
                await wait_until(lambda: app._active_finder.finder_active)
                previous_search = app._agent_navigation.transcript_control.search_task
                press("absent-focused-child-query")
                await wait_until(
                    lambda: app._agent_navigation.transcript_control.search_task is not previous_search
                )
                await await_or_fail(
                    app._agent_navigation.transcript_control.search_task, what="focused child no-match search"
                )
                await wait_until(
                    lambda: (
                        (state := transcript.finder_state()) is not None
                        and state.complete
                        and not state.rows
                    )
                )
                content = app._finder_control.create_content(80, None)
                overlay = "\n".join(
                    "".join(fragment[1] for fragment in content.get_line(row))
                    for row in range(content.line_count)
                )
                assert "no matches" in overlay, (
                    "focused-child no-match ctrl+f did not render no matches"
                )
                session.layout.focus(session.default_buffer)
        elif journey == "root-anchor-child-visit":
            from zeta.tui import agent_card as agent_card_module

            discovery_threads: list[int] = []
            main_thread = threading.get_ident()
            original_markers = agent_card_module.registered_child_markers
            original_paths = agent_card_module.agent_child_paths
            original_metadata = agent_card_module._agent_metadata

            def tracked_markers(path: Path):
                discovery_threads.append(threading.get_ident())
                return original_markers(path)

            def tracked_paths(path: Path, candidates):
                discovery_threads.append(threading.get_ident())
                return original_paths(path, candidates)

            def tracked_metadata(path: Path, fallback=None):
                discovery_threads.append(threading.get_ident())
                return original_metadata(path, fallback)

            monkeypatch.setattr(agent_card_module, "registered_child_markers", tracked_markers)
            monkeypatch.setattr(agent_card_module, "agent_child_paths", tracked_paths)
            # test-contract: seam prove navigation filesystem preparation stays off-loop
            monkeypatch.setattr(agent_card_module, "_agent_metadata", tracked_metadata)

            await app._agent_navigation.transcript_control.history_pager.load("older")
            app._render_resident_history()
            app._transcript.scroll_to_top()
            root_anchor = app._transcript.durable_scroll_anchor
            assert root_anchor is not None
            assert Text.from_ansi(app._transcript.render(120)).plain.strip()

            child_store = ConversationStore(
                store.session_dir / "agents", session_id="1"
            )
            for index in range(700):
                child_store.append_message(
                    Message(
                        MessageRole.ASSISTANT,
                        [TextContent(f"child visit {index}")],
                    )
                )
            child_path = child_store.session_dir
            child_store.close()
            navigation = app._agent_navigation
            activation = navigation.transcript_control.activate(child_path)
            assert activation is not None
            await await_or_fail(activation, what="child visit activation")
            assert "child visit 699" in Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain
            assert discovery_threads
            assert main_thread not in discovery_threads, (
                "child navigation discovery or metadata read ran on the TUI loop"
            )
            await navigation.transcript_control.history_pager.load("older")
            navigation.transcript_control.render_pages(
                navigation.transcript_control.history_pager.pages
            )
            navigation.transcript_control.transcript.scroll_to_top()
            child_anchor = navigation.transcript_control.transcript.durable_scroll_anchor
            assert child_anchor is not None

            session = app._make_session()
            app._active_session = session
            app._install_full_screen_layout(session)
            navigation._switch_transcript()
            session.layout.focus(navigation.transcript_window)
            with set_app(session.app):
                session.app.key_processor.feed(KeyPress("h", data="h"))
                session.app.key_processor.process_keys()
                await wait_until(lambda: not navigation.child_view_active)
                await navigation.wait_for_publication()
                assert app._transcript.durable_scroll_anchor == root_anchor, (
                    "returning from child moved the root viewport to the tail"
                )
                assert Text.from_ansi(app._transcript.render(120)).plain.strip()
                owner = navigation.transcript_control
                root_pages = owner.history_pager.descriptors
                assert 0 < len(root_pages) <= 4
                assert not owner._child_pager.descriptors

                session.layout.focus(session.default_buffer)
                session.app.key_processor.feed(KeyPress(Keys.Down))
                session.app.key_processor.process_keys()
                await wait_until(navigation.list_focused)
                while navigation.entries[navigation.selected_index].path != child_path:
                    session.app.key_processor.feed(KeyPress(Keys.Down))
                    session.app.key_processor.process_keys()
                session.app.key_processor.feed(KeyPress(Keys.Enter))
                session.app.key_processor.process_keys()
                await wait_until(lambda: navigation.child_view_active)
                await navigation.wait_for_publication()
                assert owner.transcript.durable_scroll_anchor == child_anchor, (
                    "returning to a child lost its parked durable anchor"
                )
                assert owner.history_pager.source is owner._source
                assert 0 < len(owner.history_pager.descriptors) <= 4
                assert app._root_pager.descriptors == root_pages
                assert app._transcript.durable_scroll_anchor == root_anchor
                assert app._transcript.units, "active child discarded the parked root paint"

                navigation.refresh(force=True)
                await navigation.wait_for_publication()
                assert discovery_threads
                assert main_thread not in discovery_threads, (
                    "open, return, or refresh discovery ran on the TUI loop thread"
                )
                rows = [
                    int(number)
                    for number in re.findall(
                        r"child visit (\d+)",
                        Text.from_ansi(owner.transcript.render(120)).plain,
                    )
                ]
                assert rows == list(range(rows[0], rows[-1] + 1)), (
                    "a refresh of a scrolled child dropped rows below the anchor"
                )
                assert owner.history_pager.can_load_newer, (
                    "a refresh of a scrolled child stopped newer paging"
                )
                assert owner.transcript.durable_scroll_anchor == child_anchor

                # A refresh tick after every scroll key must not move the view, and
                # PageUp must keep loading older rows; "k" makes blank lines reach the top.
                session.layout.focus(navigation.transcript_window)

                def child_view() -> tuple[str, list[int]]:
                    content = owner.create_content(120, 20)
                    top_line = "".join(text for _, text in content.get_line(owner.offset))
                    plain = Text.from_ansi(owner.transcript.render(120)).plain
                    numbers = [int(n) for n in re.findall(r"child visit (\d+)", plain)]
                    return top_line, numbers

                top_line, rows = child_view()
                for press in range(300):
                    if rows[0] == 0:
                        break
                    key = KeyPress("k", data="k") if press % 2 else KeyPress(Keys.PageUp)
                    session.app.key_processor.feed(key)
                    session.app.key_processor.process_keys()
                    if owner.offset == 0 and owner.history_pager.can_load_older:
                        await wait_until(
                            lambda top=rows[0]: child_view()[1][0] < top
                        )
                    top_line, rows = child_view()
                    navigation.refresh(force=True)
                    await navigation.wait_for_publication()
                    assert child_view() == (top_line, rows), (
                        "a refresh tick moved or reloaded the scrolled child view"
                    )
                assert rows == list(range(rows[-1] + 1)), (
                    "child page-up stopped loading older rows after refresh ticks"
                )
        elif journey == "child-cancel-replace-close":
            from zeta.tui.transcript.child_history_source import ChildLogHistorySource

            child_store = ConversationStore(store.session_dir / "agents", session_id="1")
            first_entry = child_store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("first search row")])
            )
            replacement_entry = child_store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("replacement search row")])
            )
            child_path = child_store.session_dir
            child_store.close()
            source = ChildLogHistorySource(child_path)
            started = threading.Event()
            cancel_seen = threading.Event()
            release = threading.Event()
            original_search = source._search_sync

            def blocked_search(*args: object):
                query = args[-3]
                cancel = args[-1]
                assert isinstance(cancel, type(threading.Event()))
                if query == "first":
                    started.set()
                    assert cancel.wait(10)
                    cancel_seen.set()
                    assert release.wait(10)
                return original_search(*args)

            # test-contract: seam force cancellation while the observer is open
            monkeypatch.setattr(source, "_search_sync", blocked_search)
            first = asyncio.create_task(source.search("first"))
            assert await asyncio.to_thread(started.wait, 10)
            first.cancel()
            replacement = asyncio.create_task(source.search("replacement"))
            closing = asyncio.create_task(source.close())
            assert await asyncio.to_thread(cancel_seen.wait, 10)
            await asyncio.sleep(0)
            assert not first.done(), (
                "cancelled search returned before its observer store closed"
            )
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(first, what="cancelled child search drain")
            matches = await await_or_fail(
                replacement, what="replacement child search"
            )
            await await_or_fail(closing, what="child source close")
            assert [match.entry_id for match in matches] == [replacement_entry.id]
            assert first_entry.id not in {match.entry_id for match in matches}
        elif journey == "child-stale-page":
            from zeta.tui.transcript.child_history_source import ChildLogHistorySource
            from zeta.tui.transcript.paged_history import PagedTranscriptHistory

            child_store = ConversationStore(store.session_dir / "agents", session_id="1")
            for index in range(300):
                child_store.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(f"child row {index}")])
                )
            child_path = child_store.session_dir
            child_store.close()
            source = ChildLogHistorySource(child_path)
            pager = PagedTranscriptHistory(source)
            first_page = await pager.load()
            anchor_id = first_page.units[0].entry_id
            pager.set_anchor(anchor_id, 0, 0)
            replacement = child_path / "conversation.replacement"
            shutil.copy2(source.path / "conversation.jsonl", replacement)
            os.replace(replacement, source.path / "conversation.jsonl")

            page = await pager.load("older")

            assert page.units
            assert len(pager.descriptors) == 1, (
                "stale child pages were mixed with the replacement log"
            )
            assert anchor_id in {unit.entry_id for unit in pager.pages[0].units}
            await source.close()
        elif journey == "child-live-refresh":
            child_store = ConversationStore(store.session_dir / "agents", session_id="1")
            entry_ids = []
            for index in range(300):
                entry_ids.append(
                    child_store.append_message(
                        Message(
                            MessageRole.ASSISTANT,
                            [TextContent(f"running child row {index}")],
                        )
                    ).id
                )
            child_path = child_store.session_dir
            child_store.close()
            navigation = app._agent_navigation
            await navigate_to(app, child_path)
            await app._agent_navigation.transcript_control.history_pager.reveal(entry_ids[0])
            app._render_active_resident_history()
            child_transcript = navigation.transcript_control.transcript
            assert child_transcript.restore_durable_scroll_anchor(
                (entry_ids[0], 0, 0)
            )
            anchor = child_transcript.durable_scroll_anchor

            appended = []
            for tick in range(3):
                text = f"running child refresh {tick}"
                child_store = ConversationStore(
                    store.session_dir / "agents", session_id="1"
                )
                child_store.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(text)])
                )
                child_store.close()
                appended.append(text)
                previous_task = app._agent_navigation.transcript_control._load_task
                navigation.refresh(force=True)
                assert app._agent_navigation.transcript_control._load_task is not None
                await await_or_fail(
                    app._agent_navigation.transcript_control._load_task,
                    what=f"running child live refresh {tick}",
                )
                assert app._agent_navigation.transcript_control._load_task is not previous_task, (
                    f"running child refresh {tick} was suppressed"
                )
                assert child_transcript.durable_scroll_anchor == anchor, (
                    f"running child refresh {tick} moved the scrolled-up viewport"
                )

            child_transcript.scroll_to_bottom()
            navigation.refresh(force=True)
            assert app._agent_navigation.transcript_control._load_task is not None
            await await_or_fail(
                app._agent_navigation.transcript_control._load_task, what="running child return to tail"
            )
            navigation.transcript_control.create_content(120, 20)
            rendered = Text.from_ansi(child_transcript.render(120)).plain
            assert all(text in rendered for text in appended), (
                "running child did not publish every refresh batch"
            )
        elif journey == "child-switch-mid-refresh":
            first = ConversationStore(store.session_dir / "agents", session_id="1")
            first.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("first child row")])
            )
            first_path = first.session_dir
            first.close()
            second = ConversationStore(store.session_dir / "agents", session_id="2")
            second.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("second child row")])
            )
            second_path = second.session_dir
            second.close()
            navigation = app._agent_navigation
            first_activation = navigation.transcript_control.activate(first_path)
            assert first_activation is not None
            await await_or_fail(first_activation, what="first child activation")

            from zeta.tui.transcript.child_history_source import ChildLogHistorySource

            original_page = ChildLogHistorySource.page
            refresh_started = asyncio.Event()
            refresh_release = asyncio.Event()
            held = False

            async def held_page(source, *args, **kwargs):
                nonlocal held
                if source.path == first_path and not held:
                    held = True
                    refresh_started.set()
                    await asyncio.wait_for(refresh_release.wait(), 10)
                return await original_page(source, *args, **kwargs)

            monkeypatch.setattr(ChildLogHistorySource, "page", held_page)
            navigation.refresh(force=True)
            first_refresh = app._agent_navigation.transcript_control._load_task
            assert first_refresh is not None
            await asyncio.wait_for(refresh_started.wait(), 10)
            second_activation = navigation.transcript_control.activate(second_path)
            assert second_activation is not None and second_activation is not first_refresh
            refresh_release.set()
            await await_or_fail(second_activation, what="second child activation")
            rendered = Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain
            assert "second child row" in rendered
            assert "first child row" not in rendered
            for tick in range(2):
                second = ConversationStore(
                    store.session_dir / "agents", session_id="2"
                )
                second.append_message(
                    Message(
                        MessageRole.ASSISTANT,
                        [TextContent(f"second child refresh {tick}")],
                    )
                )
                second.close()
                previous_task = app._agent_navigation.transcript_control._load_task
                navigation.refresh(force=True)
                assert app._agent_navigation.transcript_control._load_task is not None
                await await_or_fail(
                    app._agent_navigation.transcript_control._load_task,
                    what=f"second child refresh after switch {tick}",
                )
                assert app._agent_navigation.transcript_control._load_task is not previous_task, (
                    f"second child refresh {tick} after switch was suppressed"
                )
            rendered = Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain
            assert "second child refresh 1" in rendered
        elif journey == "child-deleted-activation":
            first = ConversationStore(store.session_dir / "agents", session_id="1")
            first.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("first child only")])
            )
            first_path = first.session_dir
            first.close()
            second = ConversationStore(store.session_dir / "agents", session_id="2")
            second_path = second.session_dir
            second.close()
            navigation = app._agent_navigation
            await navigate_to(app, first_path)
            assert "first child only" in Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain

            shutil.rmtree(second_path)
            failed_activation = navigation.transcript_control.activate(second_path)
            assert failed_activation is not None
            await await_or_fail(
                failed_activation, what="deleted child activation"
            )
            navigation.transcript_control.create_content(120, 20)
            rendered = Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain

            assert navigation.current_path == first_path
            assert "first child only" in rendered, (
                "failed target activation did not restore the leaving child"
            )
            assert "transcript unavailable" not in rendered

            retry = ConversationStore(store.session_dir / "agents", session_id="2")
            retry.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("retry child row")])
            )
            retry.close()
            retry_activation = navigation.transcript_control.activate(second_path)
            assert retry_activation is not None
            await await_or_fail(
                retry_activation, what="retry deleted child activation"
            )
            rendered = Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain
            assert "retry child row" in rendered
            assert "transcript unavailable" not in rendered
            for tick in range(2):
                retry = ConversationStore(
                    store.session_dir / "agents", session_id="2"
                )
                retry.append_message(
                    Message(
                        MessageRole.ASSISTANT,
                        [TextContent(f"retry child refresh {tick}")],
                    )
                )
                retry.close()
                previous_task = app._agent_navigation.transcript_control._load_task
                navigation.refresh(force=True)
                assert app._agent_navigation.transcript_control._load_task is not None
                await await_or_fail(
                    app._agent_navigation.transcript_control._load_task,
                    what=f"retry child refresh {tick}",
                )
                assert app._agent_navigation.transcript_control._load_task is not previous_task, (
                    f"retry child refresh {tick} was suppressed"
                )
            rendered = Text.from_ansi(
                navigation.transcript_control.transcript.render(120)
            ).plain
            assert "retry child refresh 1" in rendered
        elif journey == "child-commit-rollback":
            child = ConversationStore(store.session_dir / "agents", session_id="1")
            child.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("rollback child row")])
            )
            child_path = child.session_dir
            child.close()
            navigation = app._agent_navigation
            owner = navigation.transcript_control
            root_entries = tuple(navigation.entries)
            root_focus = app._active_session.layout.current_control
            original_commit = owner._commit_path
            assert original_commit is not None

            def failing_commit(path, prepared, generation):
                assert original_commit(path, prepared, generation)
                raise RuntimeError("forced navigation commit failure")

            owner._commit_path = failing_commit
            activation = owner.activate(child_path)
            assert activation is not None
            with pytest.raises(RuntimeError, match="forced navigation commit failure"):
                await await_or_fail(
                    activation, what="forced child navigation commit failure"
                )
            owner._commit_path = original_commit

            assert navigation.current_path == store.session_dir
            assert navigation._path_stack == [store.session_dir]
            assert tuple(navigation.entries) == root_entries
            assert app._active_session.layout.current_control is root_focus
            assert owner.history_pager.source is app._history_source
            assert owner._source is None
        elif journey == "stale-anchor":
            app._transcript.scroll_to_top()
            original_page = app._history_source.page
            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed_page(cursor=None, *, direction="older"):
                started.set()
                await asyncio.wait_for(release.wait(), 10)
                return await original_page(cursor, direction=direction)

            app._history_source.page = delayed_page
            load = asyncio.create_task(app._load_transcript_page(direction="older"))
            await asyncio.wait_for(started.wait(), 10)
            app._transcript.scroll_down()
            moved_anchor = app._transcript.durable_scroll_anchor
            release.set()
            await await_or_fail(load, what="stale-anchor page read")
            assert app._transcript.durable_scroll_anchor == moved_anchor
        elif journey == "mixed-live-durable":
            app._agent_navigation.transcript_control.history_pager.reset(endpoint_id=durable.id)
            pager = app._agent_navigation.transcript_control.history_pager
            tail = app.loop.store.active_branch_length()
            pager.append_live(durable.id, Text("live-A"), position=tail - 1)
            pager.append_live("live-B", Text("live-B"), position=tail)
            pager.append_live("live-C", Text("live-C"), position=tail)
            page = await app._history_source.reveal(durable.id)
            app._agent_navigation.transcript_control.history_pager.adopt(page, direction="newer")
            app._render_resident_history()
            rendered = Text.from_ansi(app._transcript.render(120)).plain
            assert "durable-A" in rendered
            assert "live-B" in rendered
            assert "live-C" in rendered
        elif journey == "failed-turn-dependency":
            rendered = Text.from_ansi(app._transcript.render(120)).plain
            assert failure_text in rendered
            assert app._failed_turn is not None
            assert app._failed_turn[0] == "retry-target-user"
        elif journey == "tool-result-bound":
            assert sum(
                len(page.units) for page in app._agent_navigation.transcript_control.history_pager.pages
            ) <= app._agent_navigation.transcript_control.history_pager.max_segment_rows
            rendered = Text.from_ansi(app._transcript.render(120)).plain
            assert "⏺ read 127 · lines 1-1" in rendered
            assert app._transcript.toggle_all_folds()
            assert "result-127" in Text.from_ansi(app._transcript.render(120)).plain
        elif journey == "close-search":
            started = threading.Event()
            release = threading.Event()
            finished = threading.Event()
            original_search = store.tui_history_search

            def blocked_search(*args, **kwargs):
                started.set()
                release.wait(10)
                try:
                    return original_search(*args, **kwargs)
                finally:
                    finished.set()

            store.tui_history_search = blocked_search
            task = asyncio.create_task(app._agent_navigation.transcript_control.history_pager.search("search-row"))
            app._agent_navigation.transcript_control.search_task = task
            assert await asyncio.to_thread(started.wait, 10)
            await await_or_fail(
                app._close_history_search(), what="close during history search"
            )
            release.set()
            assert await asyncio.to_thread(finished.wait, 10)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)
        elif journey == "unloaded-failed-search":
            matches = await app._agent_navigation.transcript_control.history_pager.search(failure_text)
            target = next(match for match in matches if match.entry_id == failed.id)
            assert target.unit_ordinal == 1
            checkpoint_matches = await app._agent_navigation.transcript_control.history_pager.search(
                "searchable-checkpoint"
            )
            checkpoint_target = checkpoint_matches[0]
            assert checkpoint is not None
            assert checkpoint_target.entry_id == checkpoint.id
            assert checkpoint_target.unit_ordinal == 0

            for search_target, expected_text in (
                (target, failure_text),
                (checkpoint_target, "searchable-checkpoint"),
            ):
                await app._agent_navigation.transcript_control.history_pager.reveal(search_target.entry_id)
                app._render_resident_history()
                assert app._transcript.restore_durable_scroll_anchor(
                    (search_target.entry_id, search_target.unit_ordinal, 0)
                )
                anchor_unit, _offset = app._transcript.scroll_anchor
                assert anchor_unit is not None
                anchor_text = Text.from_ansi(
                    app._transcript._render_unit(anchor_unit, 120)
                ).plain
                expected_unit = next(
                    unit
                    for unit in app._transcript._units
                    if unit is not None
                    and unit.history_identity is not None
                    and unit.history_identity[0] == search_target.entry_id
                    and expected_text in Text.from_ansi(
                        app._transcript._render_unit(unit, 120)
                    ).plain
                )
                assert anchor_unit is expected_unit
                assert anchor_text == Text.from_ansi(
                    app._transcript._render_unit(expected_unit, 120)
                ).plain
            # The reveal also pages in the rows after the failure, so the view
            # agrees with a full replay: later rows close the retry offer.
            assert app._failed_turn is None
            await app._agent_navigation.transcript_control.history_pager.reveal(target.entry_id)
            app._render_resident_history()
            assert "retry-target-user" in Text.from_ansi(app._transcript.render(120)).plain
        elif journey == "branch-prompt-reset":
            app._agent_navigation.transcript_control.prompt_history.bind(
                app._viewed_session_path(), app._history_source
            )
            await app._agent_navigation.transcript_control.prompt_history.load_older()
            assert "branch-a-prompt" in app._agent_navigation.transcript_control.prompt_history.snapshot(
                app._viewed_session_path()
            )
            assert await app.slash_fork("branch-base") == (
                "forked to checkpoint 'branch-base' at seq 1"
            )
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent("branch-b-prompt")]),
                    MessageOrigin.USER,
                )
            )
            assert await app._rebuild_transcript_async()

            await app._agent_navigation.transcript_control.prompt_history.load_older()
            buffer = Buffer()
            app._history_previous(buffer)
            assert buffer.text == "branch-b-prompt"
            finder_buffer = Buffer(document=Document("branch-a-prompt"))
            app._history_finder_open(finder_buffer)
            assert app._agent_navigation.transcript_control.prompt_history.finder_task is not None
            await await_or_fail(
                app._agent_navigation.transcript_control.prompt_history.finder_task, what="branch prompt finder reset"
            )
            state = app._history_finder.finder_state()
            assert state is not None
            assert all("branch-a-prompt" not in row.excerpt for row in state.rows)
        elif journey.startswith("branch-prompt-stale-"):
            if journey.endswith("tree"):
                assert await app.slash_fork("branch-base") == (
                    "forked to checkpoint 'branch-base' at seq 1"
                )
                store.append_message(
                    with_message_origin(
                        Message(MessageRole.USER, [TextContent("branch-b-prompt")]),
                        MessageOrigin.USER,
                    )
                )
                assert await app._rebuild_transcript_async()
                old_branch = next(
                    index
                    for index, branch in enumerate(store.list_branches(), 1)
                    if not branch.is_current
                )
                assert str(await app.slash_tree(str(old_branch))).startswith(
                    "switched to branch"
                )

            original_prompt_pages = app._history_source.prompt_pages
            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed_prompt_pages():
                async for page in original_prompt_pages():
                    started.set()
                    await asyncio.wait_for(release.wait(), 10)
                    yield page

            monkeypatch.setattr(app._history_source, "prompt_pages", delayed_prompt_pages)
            published: list[tuple[str, ...]] = []
            original_set_snapshot = app._history_finder.set_snapshot

            def record_snapshot(snapshot: tuple[str, ...]) -> object | None:
                published.append(snapshot)
                return original_set_snapshot(snapshot)

            monkeypatch.setattr(app._history_finder, "set_snapshot", record_snapshot)
            app._history_finder_open(Buffer(document=Document("branch-a-prompt")))
            scan = getattr(app._agent_navigation.transcript_control.prompt_history, "finder_task", None) or getattr(
                app, "_history_prompt_task", None
            )
            assert scan is not None
            await asyncio.wait_for(started.wait(), 10)

            if journey.endswith("fork"):
                assert await app.slash_fork("branch-base") == (
                    "forked to checkpoint 'branch-base' at seq 1"
                )
                store.append_message(
                    with_message_origin(
                        Message(MessageRole.USER, [TextContent("branch-b-prompt")]),
                        MessageOrigin.USER,
                    )
                )
                assert await app._rebuild_transcript_async()
            else:
                new_branch = next(
                    index
                    for index, branch in enumerate(store.list_branches(), 1)
                    if not branch.is_current
                )
                assert str(await app.slash_tree(str(new_branch))).startswith(
                    "switched to branch"
                )

            release.set()
            try:
                await asyncio.wait_for(scan, 10)
            except asyncio.CancelledError:
                pass
            assert all("branch-a-prompt" not in snapshot for snapshot in published)

            monkeypatch.setattr(app._history_source, "prompt_pages", original_prompt_pages)
            published.clear()
            finder_buffer = Buffer(document=Document("branch-b-prompt"))
            app._history_finder_open(finder_buffer)
            new_scan = getattr(app._agent_navigation.transcript_control.prompt_history, "finder_task", None) or getattr(
                app, "_history_prompt_task", None
            )
            assert new_scan is not None
            await await_or_fail(new_scan, what="new branch prompt finder")
            assert all("branch-a-prompt" not in snapshot for snapshot in published)
            assert any("branch-b-prompt" in snapshot for snapshot in published)
        else:
            buffer = Buffer(document=Document("oldest-needle"))
            app._history_finder_open(buffer)
            assert app._agent_navigation.transcript_control.prompt_history.finder_task is not None
            await await_or_fail(
                app._agent_navigation.transcript_control.prompt_history.finder_task, what="bounded ctrl+r source scan"
            )
            if app._finder_prepare_task is not None:
                await await_or_fail(
                    app._finder_prepare_task, what="bounded ctrl+r candidates"
                )
            if app._finder_rank_task is not None:
                await await_or_fail(
                    app._finder_rank_task, what="bounded ctrl+r ranking"
                )
            state = app._history_finder.finder_state()
            assert state is not None
            assert state.total <= 200
            assert any("oldest-needle" in row.excerpt for row in state.rows)
            assert len(app._agent_navigation.transcript_control.prompt_history.pages) <= 2


@pytest.mark.asyncio
async def test_root_tui_page_uses_nearest_duplicate_tool_call_dependency(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall("same-call", "read", {"path": "old.txt"}))],
        )
    )
    for index in range(10):
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent(str(index))]))
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall("same-call", "read", {"path": "new.txt"}))],
        )
    )
    for index in range(140):
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"gap-{index}")]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult("same-call", "nearest result"),
        )
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        assert await app._rebuild_transcript_async()
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        assert "new.txt" in rendered
        assert "old.txt" not in rendered
        assert rendered.count("new.txt") == 1
        assert app._transcript.toggle_all_folds()
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        assert rendered.count("nearest result") == 1


@pytest.mark.asyncio
async def test_root_tui_page_names_every_parallel_call_of_an_older_owner(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    names = ("alpha.txt", "bravo.txt", "charlie.txt")
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                TextContent("owner text"),
                *(
                    ToolUseContent(ToolCall(f"call-{name}", "read", {"path": name}))
                    for name in names
                ),
            ],
        )
    )
    for index in range(140):
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"gap-{index}")]))
    for name in names:
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=ToolResult(f"call-{name}", f"result {name}"),
            )
        )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()

    async with owned_app(app):
        assert await app._rebuild_transcript_async()
        rendered = Text.from_ansi(app._transcript.render(120)).plain
        for name in names:
            assert name in rendered, f"a parallel call's result lost its name: {name}"


@pytest.mark.asyncio
async def test_child_activation_discards_stale_slow_target_and_returns_to_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("root owner row")]),
            MessageOrigin.USER,
        )
    )
    first = ConversationStore(store.session_dir / "agents", session_id="1")
    first.append_message(Message(MessageRole.ASSISTANT, [TextContent("first row")]))
    first_path = first.session_dir
    first.close()
    second = ConversationStore(store.session_dir / "agents", session_id="2")
    second.append_message(Message(MessageRole.ASSISTANT, [TextContent("second row")]))
    second_path = second.session_dir
    second.close()

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    app._active_session = app._make_session()
    started = asyncio.Event()
    release = asyncio.Event()
    from zeta.tui.transcript.child_history_source import ChildLogHistorySource

    original_page = ChildLogHistorySource.page

    async def held_second_page(self, *args, **kwargs):
        if self.path == second_path:
            started.set()
            await asyncio.wait_for(release.wait(), 10)
        return await original_page(self, *args, **kwargs)

    monkeypatch.setattr(ChildLogHistorySource, "page", held_second_page)
    async with owned_app(app):
        assert await app._rebuild_transcript_async()
        navigation = app._agent_navigation
        first_activation = navigation.transcript_control.activate(first_path)
        assert first_activation is not None
        await await_or_fail(first_activation, what="first child activation")

        second_activation = navigation.transcript_control.activate(second_path)
        assert second_activation is not None
        await asyncio.wait_for(started.wait(), 10)
        root_activation = navigation.transcript_control.activate(navigation.root_path)
        assert root_activation is not None
        release.set()
        await await_or_fail(root_activation, what="root activation over slow child")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(second_activation, 10)

        rendered = Text.from_ansi(app._transcript.render(120)).plain
        assert navigation.current_path == navigation.root_path
        assert navigation._path_stack == [navigation.root_path]
        assert navigation.transcript_control.history_pager.source is app._history_source
        assert "root owner row" in rendered
        assert "first row" not in rendered and "second row" not in rendered


def _openai_visible(session, width=120, height=40):
    screen = _render_full_screen(session, width, height)
    return "\n".join(
        "".join(screen.data_buffer[y][x].char for x in range(width)) for y in range(height)
    )


@pytest.mark.asyncio
async def test_openai_tui_login_mask_cancel_and_oauth_receipts(tmp_path, monkeypatch, caplog):
    from secrets import token_hex
    from urllib.parse import parse_qs, urlsplit

    from zeta.accounts.static import StaticCredentials
    from zeta.core.login_flow import LoginError
    from zeta.providers.openrouter_login import BASE_URL

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(
        f'[openai.endpoints.openrouter]\nbase_url="{BASE_URL}"\nauth="key"\ncatalog="openrouter"\n'
        '[openai.endpoints.local]\nbase_url="http://127.0.0.1:1/v1"\nauth="none"\n'
    )
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="openai", model="openai:local/vendor/model", cwd=tmp_path)
    context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    loop.account_context = context
    app = TUIApp(loop, provider="openai", model=opened.metadata.model, zeta_home=home)
    key = token_hex(24)
    callback_ready = asyncio.Event()
    callback_url = ""
    fail_oauth = False

    async def intercept_browser(url):
        nonlocal callback_url
        callback_url = parse_qs(urlsplit(url).query)["callback_url"][0]
        callback_ready.set()

    async def exchange(*args):
        if fail_oauth:
            raise LoginError(key)
        return key

    # test-contract: seam intercept browser launch without running a real browser
    monkeypatch.setattr(app, "_open_login_browser", intercept_browser)
    monkeypatch.setattr(provider_login_module.openrouter_login, "exchange_key", exchange)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with owned_app(app) as owner:
            session = app._make_session()
            owner.task(asyncio.create_task(app.run(session)))
            await wait_until(lambda: app._input_loop_active)
            pipe.send_text("/model\r")
            await wait_until(lambda: "no openai models in the catalog" in _openai_visible(session))

            pipe.send_text("/accounts login openai cancelled --paste\r\x1b[200~" + key + "\x1b[201~")
            await wait_until(lambda: "*****" in _openai_visible(session))
            if key in _openai_visible(session) or session.default_buffer.text:
                pytest.fail("the key reached the screen or composer", pytrace=False)
            pipe.send_text("\x03")
            await wait_until(lambda: "login cancelled; no key saved" in _openai_visible(session))
            assert not await asyncio.to_thread(context.store.list)

            pipe.send_text("/accounts login openai pasted --paste\r\x1b[200~" + key + "\x1b[201~\r")
            await wait_until(lambda: "logged in as openai:pasted" in _openai_visible(session))
            saved = StaticCredentials(context.store, AccountId("openai", "pasted"))
            if await await_or_fail(asyncio.to_thread(saved.read), what="read checked key") != key:
                pytest.fail("the key was not published", pytrace=False)
            assert not app._key_prompt.field.text

            for label in ("browser", "rejected"):
                fail_oauth = label == "rejected"
                callback_ready.clear()
                pipe.send_text(f"/accounts login openai {label}\r")
                await await_or_fail(callback_ready.wait(), what="local OAuth callback URL")
                assert "OpenRouter login · pending" in _openai_visible(session)
                callback = urlsplit(callback_url)
                async with asyncio.timeout(hang_guard(10)):
                    reader, writer = await asyncio.open_connection("127.0.0.1", callback.port)
                    try:
                        writer.write(f"GET {callback.path}?{callback.query}&code=offline-callback HTTP/1.1\r\n\r\n".encode())
                        assert (await reader.read()).startswith(b"HTTP/1.1 200\r\n")
                    finally:
                        writer.close()
                        await writer.wait_closed()
                receipt = "login failed:" if fail_oauth else "logged in as openai:browser"
                await wait_until(lambda receipt=receipt: receipt in _openai_visible(session))
            assert set(await asyncio.to_thread(context.store.list)) == {
                AccountId("openai", "pasted"), AccountId("openai", "browser"),
            }
            disk = await asyncio.to_thread(lambda: b"".join(
                path.read_bytes() for path in opened.store.session_dir.rglob("*") if path.is_file()
            ))
            if key in _openai_visible(session) + caplog.text or key.encode() in disk:
                pytest.fail("the key reached output or session storage", pytrace=False)


@pytest.mark.asyncio
async def test_openai_provider_errors_reach_full_screen_as_safe_receipts(tmp_path):
    from zeta.providers.openai_errors import upstream_error

    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()),
        provider="openai", model="openai:local/custom",
    )
    async with owned_app(app):
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        for status in (401, 402):
            error = upstream_error({"code": status, "message": "provider body must stay private"})
            event = StreamEvent(StreamEventType.ERROR, error=ErrorInfo(error.code, error.message, status, True))
            await app._print_special_event(
                event, render_event(event), suppress_errors=False, user_text="offline",
                retry_message=Message(MessageRole.USER, [TextContent("offline")]),
            )
        visible = _openai_visible(session)
        assert "login required · auth_error" in visible
        assert "insufficient_credits" in visible
        assert "provider body must stay private" not in visible


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [False, True])
async def test_panel_command_output_sent_during_startup_replay_stays_visible(tmp_path, monkeypatch, stored):
    """ZETA-608: a panel command answered while startup replay runs keeps its answer on screen."""

    store = ConversationStore(tmp_path / "sessions")
    if stored:
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("remembered")]), MessageOrigin.USER))
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="openai", model="openai:local/custom",
    )
    replay_started = asyncio.Event()
    release_replay = asyncio.Event()
    rebuild = app._rebuild_transcript_async

    async def held_rebuild(*, batch_size: int = 1) -> bool:
        replay_started.set()
        await await_or_fail(release_replay.wait(), what="release startup replay")
        return await rebuild(batch_size=batch_size)

    # test-contract: seam hold startup replay before its first history read; the real rebuild runs after.
    monkeypatch.setattr(app, "_rebuild_transcript_async", held_rebuild)
    answer = "no openai models in the catalog"
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        async with owned_app(app) as owner:
            session = app._make_session()
            owner.task(asyncio.create_task(app.run(session)))
            try:
                await await_or_fail(replay_started.wait(), what="startup replay")
                await wait_until(lambda: app._input_loop_active)
                assert not app.interaction_ready()
                pipe.send_text("/model\r")
                await wait_until(lambda: answer in _openai_visible(session))
            finally:
                release_replay.set()
            await wait_until(lambda: app.interaction_ready() and (not stored or "remembered" in _openai_visible(session)))
            assert answer in _openai_visible(session), "the /model answer left the screen when startup replay ended"


@pytest.mark.asyncio
@pytest.mark.parametrize("child", [False, True])
async def test_codex_proxy_process_status_renders_separately_from_viewed_session(tmp_path, monkeypatch, child):
    from zeta.subscription_proxy.status import ProcessStatusSnapshot
    from zeta.tui.runtime import prompt

    monkeypatch.setattr(prompt.time, "monotonic_ns", lambda: 100_000_000_000)
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=tmp_path, codex_proxy_configured=True,
    )
    # test-contract: seam supply the latest process-only reading without filesystem polling.
    app._proxy_process_status = ProcessStatusSnapshot(4321, "a" * 32, 137_000_000_000)
    if child:
        app._agent_navigation.current_path = app._agent_navigation.root_path / "fake-child"
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    width, height = 120, 40
    payload = "subscription proxy (PID 4321): saving Codex token, up to 37s"

    def paint():
        screen = render_full_screen(session, width, height=height)
        with set_app(session.app):
            screen.draw_all_floats()
        return "\n".join("".join(screen.data_buffer[y][x].char for x in range(width)) for y in range(height))

    try:
        assert payload in paint()
        await asyncio.wait_for(app._slash_commands.dispatch_async(app, "/status"), 10)
        rendered = paint()
        assert rendered.count(payload) == 2
        assert ("parent codex_proxy: configured" in rendered) == child
        assert "codex_proxy: configured" in rendered
        assert "parent subscription proxy" not in rendered
    finally:
        await app.close()


@pytest.mark.parametrize(
    ("kind", "payload"),
    [
        (
            "agent_completion",
            {
                "origin": "notification",
                "kind": "agent_completion",
                "child_instance_id": "root:1:1",
                "child_session_path": "/tmp/child",
                "description": "worker",
                "status": "completed",
                "text": "worker finished",
            },
        ),
        (
            "child_idle",
            {
                "origin": "notification",
                "kind": "child_idle",
                "child_instance_id": "root:1:1",
                "child_session_path": "/tmp/child",
                "description": "worker",
                "status": "child_idle",
                "text": "worker idle",
            },
        ),
        (
            "child_question",
            {
                "origin": "notification",
                "kind": "child_question",
                "child_instance_id": "root:1:1",
                "question_id": "q-orphan",
                "question": "Continue?",
                "description": "child question",
                "agent_description": "worker",
                "status": "pending",
                "text": "child root:1:1 asks: Continue?",
            },
        ),
        (
            "child_hold",
            {
                "origin": "notification",
                "kind": "child_hold",
                "child_instance_id": "root:1:1",
                "child_session_path": "/tmp/child",
                "description": "worker",
                "status": "held",
                "reason": "rate_limit",
                "until": "2026-12-12T20:00:00+00:00",
                "provider": "codex",
                "account": "acct-1",
                "retry_after": 60.0,
                "text": "rate limited",
            },
        ),
        (
            "child_stall",
            {
                "origin": "notification",
                "kind": "child_stall",
                "child_instance_id": "root:1:1",
                "child_session_path": "/tmp/child",
                "description": "worker",
                "status": "stalled",
                "last_progress_at": "2026-12-12T19:00:00+00:00",
                "stalled_seconds": 600,
                "current_step": "waiting",
                "text": "no progress",
            },
        ),
    ],
    ids=["agent_completion", "child_idle", "child_question", "child_hold", "child_stall"],
)
def test_orphaned_notice_label_renders(kind: str, payload: dict[str, object]) -> None:
    del kind
    plain_labeled = _assert_readable_notification({**payload, "orphaned_from": "root:1"})
    assert "orphaned from :1" in plain_labeled

    plain_unlabeled = _assert_readable_notification(payload)
    assert "orphaned from" not in plain_unlabeled


@pytest.mark.platform
def test_generic_mcp_card_and_checkpoint_replay_show_auto_memory_exclusion(
    tmp_path: Path,
) -> None:
    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg=="
    )
    call = ToolCall("mcp-excl-1", "vault__read_note", {"id": "n-1"})
    blocks = [
        {
            "type": "text",
            "text": "visible normal output",
            "truncated": False,
            "full_size": 21,
            "_meta": dict(meta),
        },
        {
            "type": "image",
            "data": png_b64,
            "mimeType": "image/png",
            "caption": "private diagram",
            "_meta": dict(meta),
        },
    ]
    result = ToolResult(
        call.id,
        "visible normal output\n[image: image/png]",
        content_blocks=blocks,
        structured_content={"note": "visible normal output"},
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result
    )

    # Real live render_event path: both folded summary and expanded card show suffix & normal output.
    rendered = render_event(event)
    assert rendered is not None
    assert "auto-memory excluded: 2 spans" in renderable_plain(rendered)
    unfolded = renderable_plain(_unfolded(rendered))
    assert "auto-memory excluded: 2 spans" in unfolded
    assert "visible normal output" in unfolded

    # Single span uses singular "1 span"; unmarked omits suffix; error card keeps both markers.
    single = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id, "visible normal output", content_blocks=[blocks[0]], is_error=True
            ),
        )
    )
    assert single is not None
    single_plain = renderable_plain(_unfolded(single))
    assert "· error" in single_plain
    assert "auto-memory excluded: 1 span" in single_plain
    assert "visible normal output" in single_plain

    unmarked = render_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "plain output"),
        )
    )
    assert unmarked is not None
    assert "auto-memory excluded" not in renderable_plain(unmarked)
    assert "auto-memory excluded" not in renderable_plain(_unfolded(unmarked))

    # Real checkpoint replay path after store close/reopen.
    store = ConversationStore(tmp_path / "sessions", session_id="tui-mcp-excl")
    try:
        store.append_message(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)])
        )
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent(result.content)],
                tool_result=result,
            )
        )
    finally:
        store.close()

    reopened = ConversationStore(tmp_path / "sessions", session_id="tui-mcp-excl")
    try:
        replayed_units: list[object] = []
        tool_calls: dict[str, ToolCall] = {}
        for ref in reopened.branch_refs():
            entry = reopened.entry(ref)
            if entry.type != "message":
                continue
            render_replayed_message(
                Message.from_dict(entry.data["message"]),
                entry_id=entry.id,
                presenter=SimpleNamespace(render_event=render_event),
                print_user=lambda _msg: None,
                print_unit=replayed_units.append,
                tool_calls=tool_calls,
                replay_tool_start=lambda _cid: False,
                replay_tool_results=False,
            )
    finally:
        reopened.close()

    assert len(replayed_units) == 1
    replayed_folded = renderable_plain(replayed_units[0])
    replayed_open = renderable_plain(_unfolded(replayed_units[0]))
    assert "auto-memory excluded: 2 spans" in replayed_folded
    assert "auto-memory excluded: 2 spans" in replayed_open
    assert "visible normal output" in replayed_open


@pytest.mark.platform
def test_generic_mcp_card_and_checkpoint_replay_visible_response_receipt(
    tmp_path: Path,
) -> None:
    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    call = ToolCall("mcp-vis-1", "chat__send_reply", {"channel": "c-1"})
    blocks = [
        {
            "type": "text",
            "text": "delivered reply receipt",
            "truncated": False,
            "full_size": 23,
            "_meta": dict(meta),
        }
    ]
    result = ToolResult(
        call.id,
        "delivered reply receipt",
        content_blocks=blocks,
        visible_response=True,
    )
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result
    )

    # Real live render_event path: both folded summary and expanded card show the receipt.
    rendered = render_event(event)
    assert rendered is not None
    folded_plain = renderable_plain(rendered)
    open_plain = renderable_plain(_unfolded(rendered))
    assert "visible response delivered" in folded_plain
    assert "auto-memory excluded: 1 span" in folded_plain
    assert "visible response delivered" in open_plain
    assert "auto-memory excluded: 1 span" in open_plain
    assert "delivered reply receipt" in open_plain
    assert "io.github.hwang2409.zeta/visible_response" not in open_plain
    assert "_meta" not in open_plain

    # Failed, canceled, and unmarked results never show the visible-response label.
    for non_qualifying in (
        ToolResult(call.id, "failed", is_error=True, visible_response=True),
        ToolResult(
            call.id, "canceled", is_error=True, is_canceled=True, visible_response=True
        ),
        ToolResult(call.id, "plain", visible_response=False),
    ):
        rendered_other = render_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=non_qualifying,
            )
        )
        assert rendered_other is not None
        assert "visible response delivered" not in renderable_plain(rendered_other)
        assert "visible response delivered" not in renderable_plain(
            _unfolded(rendered_other)
        )

    # Real checkpoint replay path after store close/reopen: transient label is absent,
    # while persisted auto-memory exclusion remains intact.
    store = ConversationStore(tmp_path / "sessions", session_id="tui-mcp-vis")
    try:
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent(result.content)],
                tool_result=result,
            )
        )
    finally:
        store.close()

    reopened = ConversationStore(tmp_path / "sessions", session_id="tui-mcp-vis")
    try:
        replayed_units: list[object] = []
        tool_calls: dict[str, ToolCall] = {}
        for ref in reopened.branch_refs():
            entry = reopened.entry(ref)
            if entry.type != "message":
                continue
            render_replayed_message(
                Message.from_dict(entry.data["message"]),
                entry_id=entry.id,
                presenter=SimpleNamespace(render_event=render_event),
                print_user=lambda _msg: None,
                print_unit=replayed_units.append,
                tool_calls=tool_calls,
                replay_tool_start=lambda _cid: False,
                replay_tool_results=False,
            )
    finally:
        reopened.close()

    assert len(replayed_units) == 1
    replayed_folded = renderable_plain(replayed_units[0])
    replayed_open = renderable_plain(_unfolded(replayed_units[0]))
    assert "visible response delivered" not in replayed_folded
    assert "visible response delivered" not in replayed_open
    assert "auto-memory excluded: 1 span" in replayed_folded
    assert "delivered reply receipt" in replayed_open


@pytest.mark.asyncio
async def test_tui_wakes_for_child_decision_only(tmp_path: Path) -> None:
    from zeta.agent.pending_delivery import NotificationInput

    store = ConversationStore(tmp_path / "sessions", session_id="root")
    backend = FakeBackend([ScriptedTurn([TextContent("decision read")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    output = StringIO()
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=output, width=160))
    try:
        flow = await loop._ensure_step_delivery()
        channel = loop._background_owner.conversation_channel
        common = {
            "child_instance_id": "root:1", "child_session_path": str(tmp_path / "child"),
            "description": "worker", "status": "child_idle",
        }
        await channel.produce_to(None, NotificationInput(
            "child_idle", {**common, "child_category": "note", "text": "board marker only"},
        ))
        assert not flow.has_pending_edge
        assert not backend.calls
        await channel.produce_to(None, NotificationInput(
            "child_idle", {**common, "child_category": "decision", "text": "urgent decision marker"},
        ))
        await wait_until(lambda: bool(backend.calls) and not app._submissions.active)
        (messages, _), = backend.calls
        assert "urgent decision marker" in repr(messages)
        assert "urgent decision marker" in output.getvalue()
        assert "board marker only" not in repr(messages)
        # The board-only note never reaches the model, but its card shows once.
        assert output.getvalue().count("board marker only") == 1
    finally:
        await close_owned_app(app)


@pytest.mark.asyncio
@pytest.mark.platform
async def test_run_background_limits_render_live_and_after_resume(tmp_path: Path) -> None:
    launch = ToolCall("tui-launch", "run_background", {
        "command": "trap 'exit 0' TERM; printf abcdef; read -r line",
        "timeout": 5, "max_output": 4,
    })
    backend = FakeBackend([ScriptedTurn(tool_calls=[launch]), ScriptedTurn([TextContent("done")])])
    output = StringIO()
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    app = TUIApp(AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
                 provider="codex", model="offline",
                 console=Console(file=output, force_terminal=False, width=160))

    def tool_result(call_id):
        return next((msg.tool_result for msg in branch_messages(store)
                     if msg.tool_result and msg.tool_result.tool_call_id == call_id), None)

    try:
        with create_pipe_input() as pipe:
            running = asyncio.create_task(app.run(app_session(app, pipe)))
            try:
                pipe.send_text("launch with limits\r")
                await wait_until(lambda: tool_result("tui-launch") is not None and len(backend.calls) >= 2)
                started = tool_result("tui-launch")
                assert not started.is_error, "the tui provider must be able to launch with limits"
                task_id = started.structured_content["task_id"]
                tasks = app.loop.tool_registry.background_tasks
                await wait_until(lambda: tasks.snapshot()[0].output_bytes == 6)
                cursor = 0
                for index, expected in enumerate(("abcd", "ef")):
                    call_id = f"tui-page-{index}"
                    backend.turns.extend([ScriptedTurn(tool_calls=[ToolCall(call_id, "task_output", {
                        "task_id": task_id, "since": cursor,
                    })]), ScriptedTurn([TextContent("done")])])
                    pipe.send_text(f"page {index}\r")
                    await wait_until(lambda call_id=call_id, index=index: (
                        tool_result(call_id) is not None and len(backend.calls) >= 4 + index * 2
                    ))
                    page = tool_result(call_id)
                    assert page.structured_content["output"] == expected
                    assert any(msg.tool_result == page for msg in backend.calls[-1][0])
                    cursor = page.structured_content["cursor"]
                backend.turns.append(ScriptedTurn([TextContent("done")]))
                await asyncio.wait_for(tasks.wait(task_id), hang_guard())
                needle = f"task {task_id} timed out (0)"
                def live_text():
                    return Text.from_ansi(app._transcript.render(160)).plain + output.getvalue()
                await wait_until(lambda: needle in live_text())
                assert "next_cursor: 4" in live_text()
                assert f"started background task {task_id}" in live_text()
                assert "timed out" in app.slash_tasks("")
                await wait_until(lambda: len(backend.calls) >= 7)
                receipts = [entry for entry in store.agent_notifications(pending_only=False)
                            if entry.data.get("kind") == "task_exited"]
                assert len(receipts) == 1 and receipts[0].data["exit_code"] == 0
                assert len(backend.calls) == 7
            finally:
                app.request_exit()
                await asyncio.wait_for(running, hang_guard())
    finally:
        await app.close()
        store.close()

    reopened = ConversationStore(store.root_dir, session_id=store.session_id)
    resumed_output = StringIO()
    resumed = TUIApp(AgentLoop(FakeBackend([]), reopened, skill_catalog=SkillCatalog.empty()),
                     provider="codex", model="offline",
                     console=Console(file=resumed_output, force_terminal=False, width=160))
    try:
        await resumed._rebuild_transcript_async()
        replay = Text.from_ansi(resumed_output.getvalue()).plain
        assert replay.count(needle) == 1
        assert "timed out after 5s" in replay
        assert "timed out" in resumed.slash_tasks("")
    finally:
        await resumed.close()
        reopened.close()
