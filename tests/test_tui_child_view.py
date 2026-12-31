from __future__ import annotations

import asyncio
import os
import re
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
from io import StringIO
from pathlib import Path
from time import perf_counter

import pytest
from prompt_toolkit.application import create_app_session, set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding.vi_state import InputMode
from prompt_toolkit.layout.controls import BufferControl
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.text import Text

import zeta
from tests.support.approval_seed import seed_approval_request
from tests.support.fake_backend import FakeBackend, PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.storage_homes import initialize_storage_home
from tests.support.tui_child_view_home import (
    CHILD_ID,
    CHILD_PROMPT,
    CHILD_PROMPT_END,
    ROOT_MARKER,
    ROOT_PAIR_MARKER,
    VISIBLE_PROMPT,
    ChildViewHome,
    generate_child_view_home,
)
from zeta.core.approval import ApprovalPolicy
from zeta.core.checkpoints.mutation import AppendConversationRows, ConversationRow
from zeta.core.commands.custom_commands import CustomCommand
from zeta.core.hooks import HookManager
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._history_index import StaleHistorySnapshot
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.runtime.update_notice import process_update_monitor
from zeta.skills import SkillCatalog
from zeta.tools._shared.background_task_types import BackgroundTaskNotice
from zeta.tui import agent_card, theme
from zeta.tui.agent_card import AgentNavigation
from zeta.tui.app import TUIApp
from zeta.tui.fork_session import RuntimeResult
from zeta.tui.render import format_status


async def _wait_until(check: Callable[[], bool], *, what: str) -> None:
    try:
        async with asyncio.timeout(hang_guard(90)):
            while not check():
                # test-contract: latency real prompt-toolkit input processing
                await asyncio.sleep(0.01)
    except TimeoutError as exc:
        raise AssertionError(f"timed out waiting for {what}") from exc


async def _history_loads_settled(*, what: str) -> None:
    """Wait for the page loads a history edge started (they are fire-and-forget)."""

    loads = [
        task
        for task in asyncio.all_tasks()
        if not task.done()
        and getattr(task.get_coro(), "__name__", None) == "_load_transcript_page"
    ]
    if loads:
        await await_or_fail(asyncio.gather(*loads), timeout=90, what=what)


def _drawn_terminal_text(app: TUIApp) -> str:
    """Read the characters from the terminal's current completed screen."""

    screen = app._active_session.app.renderer._last_screen
    return "\n".join(
        "".join(screen.data_buffer[row][column].char for column in range(120))
        for row in range(42)
    )


async def _terminal_text(app: TUIApp) -> str:
    """Read the characters the terminal last drew."""

    session = app._active_session
    await _wait_until(lambda: not session.app.invalidated, what="drawn screen")
    return _drawn_terminal_text(app)


async def _wait_for_screen(app: TUIApp, text: str, what: str) -> None:
    try:
        async with asyncio.timeout(30):
            while text not in await _terminal_text(app):
                # test-contract: latency real prompt-toolkit redraw
                await asyncio.sleep(0.05)
    except TimeoutError as exc:
        raise AssertionError(f"{what} is not on the terminal screen") from exc


def _screen_text(app: TUIApp) -> str:
    """Read the active widget through the terminal's Rich render path."""

    return Text.from_ansi(app._viewed_transcript().render(120)).plain


async def _send(pipe, data: str) -> None:
    pipe.send_bytes(data.encode())
    await asyncio.sleep(0)


async def _click_composer(app: TUIApp, pipe) -> None:
    """Click the composer's last row where the terminal last drew it."""

    session = app._active_session
    await _wait_until(
        lambda: not session.app.invalidated, what="drawn screen before composer click"
    )
    screen = session.app.renderer._last_screen
    row = next(
        position.ypos + position.height
        for window, position in screen.visible_windows_to_write_positions.items()
        if isinstance(window.content, BufferControl)
        and window.content.buffer is session.default_buffer
    )
    await _send(pipe, f"\x1b[<0;10;{row}M\x1b[<0;10;{row}m")


async def _enter_child(app: TUIApp, pipe, *, child_id: str = CHILD_ID, expect_loading: bool = False) -> None:
    navigation = app._agent_navigation
    await _wait_until(
        lambda: any(entry.path.name == child_id for entry in navigation.entries),
        what=f"child {child_id} in the real agent picker",
    )
    await _wait_until(
        lambda: not navigation.transcript_control.transition_pending(),
        what="root history transition idle",
    )
    if not navigation.list_focused():
        await _wait_until(
            lambda: bool(navigation.entries), what="visible agent picker rows"
        )
        if not app._active_session.layout.has_focus(app._active_session.default_buffer):
            await _click_composer(app, pipe)
            await _wait_until(
                lambda: app._active_session.layout.has_focus(
                    app._active_session.default_buffer
                ),
                what="visible composer before picker key",
            )
        await _wait_until(app.interaction_ready, what="ready TUI interaction")
        await _wait_until(
            app.composer_can_focus_agent_list,
            what="composer ready to open the visible agent picker",
        )
        await _send(pipe, "\x1b[B")
        await _wait_until(navigation.list_focused, what="agent picker focus")
    await navigation.wait_for_publication()
    await _wait_until(navigation.list_focused, what="published focused agent picker")
    while navigation.entries[navigation.selected_index].path.name != child_id:
        before = navigation.selected_index
        await _send(pipe, "\x1b[B")
        await _wait_until(
            lambda before=before: navigation.selected_index != before,
            what="next visible child picker row",
        )
    await _send(pipe, "\r")
    if expect_loading:
        # The 23 MiB child takes a while to open; the picker row says so.
        await _wait_for_screen(
            app, "loading… ", "child-loading: no loading state while the child opens"
        )
    await _wait_until(
        lambda: navigation.child_view_active
        and navigation.current_path.name == child_id
        and bool(navigation.transcript_control.transcript.units),
        what="focused child transcript",
    )
    await navigation.wait_for_publication()


async def _return_to_root(app: TUIApp, pipe, *, key: str = "h") -> None:
    navigation = app._agent_navigation
    if not navigation.child_view_focused() and not navigation.list_focused():
        await _wait_until(
            lambda: bool(navigation.transcript_control.transcript.units),
            what="visible child transcript before transcript click",
        )
        await _send(pipe, "\x1b[<0;10;10M\x1b[<0;10;10m")
        await _wait_until(
            navigation.child_view_focused, what="visible child transcript focus"
        )
    await _wait_until(
        lambda: navigation.child_view_focused() or navigation.list_focused(),
        what="visible child navigation focus",
    )
    await navigation.wait_for_publication()
    await _send(pipe, key)
    await _wait_until(
        lambda: not app._agent_navigation.child_view_active,
        what=f"root transcript after back key {key!r}",
    )
    await navigation.wait_for_publication()


async def _leave_via_picker(app: TUIApp, pipe) -> None:
    navigation = app._agent_navigation
    session = app._active_session
    if not navigation.list_focused():
        await _click_composer(app, pipe)
        await _wait_until(
            lambda: session.layout.has_focus(session.default_buffer)
            and app.composer_can_focus_agent_list(),
            what="child composer ready to open the agent picker",
        )
        await _send(pipe, "\x1b[B")
        await _wait_until(navigation.list_focused, what="agent picker from the child")
    while navigation.entries[navigation.selected_index].path != navigation.root_path:
        before = navigation.selected_index
        await _send(pipe, "\x1b[A")
        await _wait_until(
            lambda before=before: navigation.selected_index != before,
            what="previous picker row toward root",
        )
    await _send(pipe, "\r")
    await _wait_until(
        lambda: not navigation.child_view_active, what="root transcript after picker"
    )
    await navigation.wait_for_publication()


async def _child_rows(app: TUIApp) -> list[str]:
    """Read the rows the terminal drew for the focused child transcript."""

    await _terminal_text(app)
    screen = app._active_session.app.renderer._last_screen
    control = app._agent_navigation.transcript_control
    position = next(
        position
        for window, position in screen.visible_windows_to_write_positions.items()
        if window.content is control
    )
    return [
        "".join(screen.data_buffer[row][column].char for column in range(120)).rstrip()
        for row in range(position.ypos, position.ypos + position.height)
    ]


async def _scroll_to_separator(app: TUIApp, pipe) -> list[str]:
    """Scroll the child up line by line until a blank separator is the top row.

    Child 651 in the real home parks with a separator on top (ux r5 M7).
    """

    navigation = app._agent_navigation
    if not navigation.child_view_focused():
        await _send(pipe, "\x1b[<0;10;10M\x1b[<0;10;10m")
        await _wait_until(navigation.child_view_focused, what="child transcript focus")
    rows = await _child_rows(app)
    for _press in range(40):
        # The prompt draws its own blank first line; any other blank top row
        # is a separator.
        if not rows[0] and rows[1] and VISIBLE_PROMPT not in rows[1]:
            return rows
        before = rows
        await _send(pipe, "k")
        try:
            async with asyncio.timeout(30):
                while (rows := await _child_rows(app)) == before:
                    # test-contract: latency real prompt-toolkit redraw
                    await asyncio.sleep(0.05)
        except TimeoutError as exc:
            raise AssertionError("child-keeps-place: k did not scroll the child") from exc
    raise AssertionError("child-keeps-place: no separator row reached the top")


async def _assert_child_keeps_place(app: TUIApp, rows: list[str], how: str) -> None:
    navigation = app._agent_navigation
    await _wait_until(
        lambda: not navigation.transcript_control.transition_pending(),
        what="published child re-entry",
    )
    # A refresh tick after the commit must not move the restored place.
    ticked_at = navigation._last_refresh_at
    await _wait_until(
        lambda: navigation._last_refresh_at > ticked_at, what="child refresh tick"
    )
    await navigation.wait_for_publication()
    after = await _child_rows(app)
    assert after == rows, (
        f"child-keeps-place ({how}): re-entry drew other rows; "
        f"before={rows[:3]!r} after={after[:3]!r}"
    )
    assert re.search(r"line \d+/~?\d+", await _terminal_text(app)), (
        f"child-keeps-place ({how}): no line label after re-entry"
    )


@pytest.fixture(scope="module")
def child_view_fixture(tmp_path_factory: pytest.TempPathFactory) -> ChildViewHome:
    return generate_child_view_home(tmp_path_factory.mktemp("child-view-home"))


@pytest.mark.asyncio
async def test_running_child_streams_text_in_real_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "hello from the live child"
    more = " and hello again"
    consumed, allow_more, more_consumed, allow_tool, tool_started, finish = (
        asyncio.Event() for _ in range(6)
    )
    run_turn = AgentLoop.run_turn

    async def gated_turn(loop, *args, **kwargs):
        async with aclosing(run_turn(loop, *args, **kwargs)) as events:
            async for event in events:
                yield event
                if loop.agent_instance_id:
                    if event.content == TextContent(text):
                        consumed.set()
                        await await_or_fail(allow_more.wait(), what="release next child delta")
                    elif event.content == TextContent(more):
                        more_consumed.set()
                        await await_or_fail(allow_tool.wait(), what="release child tool call")
                    elif event.type is StreamEventType.TOOL_EXECUTION_START:
                        tool_started.set()
                        await await_or_fail(finish.wait(), what="release tool execution")

    monkeypatch.setattr(AgentLoop, "run_turn", gated_turn)
    target = tmp_path / "live-tool-target.txt"
    target.write_text("tool output")
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[ToolCall("spawn", "agent", {
            "prompt": "child task", "description": "say hello", "background": True,
        })]), ScriptedTurn(content=[TextContent("delegated")])],
        {"child task": [
            ScriptedTurn(
                content=[TextContent(text), TextContent(more)],
                tool_calls=[ToolCall("read", "read", {"path": str(target)})],
            ),
            ScriptedTurn(content=[TextContent("read complete")]),
        ]},
        parent_prompt="start child", parent_waits_for_children=False, gated_child_prompts=(),
    )
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=tmp_path,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await await_or_fail(consumed.wait(), what="child delta reached its consumer")
            app._finish_background_invalidation()
            parent_screen = await _terminal_text(app)
            await _enter_child(app, pipe, child_id="1")
            screen = await _terminal_text(app)
            assert "child task" in screen
            assert text in screen, "child delta missing before completion"
            assert text in parent_screen, "main card did not show child preview"

            allow_more.set()
            await await_or_fail(more_consumed.wait(), what="second delta reached its consumer")
            await _wait_for_screen(app, text + more, "second delta in the open child view")
            allow_tool.set()
            await await_or_fail(tool_started.wait(), what="child tool started")
            # The tool row shows the full tmp path, which wraps at 120 columns at a
            # position set by the tmp dir length; match the row with wraps undone.
            await _wait_until(
                lambda: not session.app.invalidated and target.name in "".join(
                    row.strip() for row in _drawn_terminal_text(app).splitlines()
                ),
                what="tool activity before the child finishes on the terminal screen",
            )
            assert (await _terminal_text(app)).count(text + more) == 1
        finally:
            allow_more.set()
            allow_tool.set()
            finish.set()
            app.request_exit()
            await await_or_fail(task, what="live child TUI shutdown")


@pytest.mark.asyncio
async def test_child_view_status_bar_and_undo_leave_the_streaming_parent_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_streaming, parent_streaming, release = (asyncio.Event() for _ in range(3))
    run_turn = AgentLoop.run_turn

    async def gated_turn(loop, *args, **kwargs):
        async with aclosing(run_turn(loop, *args, **kwargs)) as events:
            async for event in events:
                yield event
                if event.content == TextContent("child-working"):
                    child_streaming.set()
                    await await_or_fail(release.wait(), what="release child")
                elif event.content == TextContent("parent-working"):
                    parent_streaming.set()
                    await await_or_fail(release.wait(), what="release parent")

    monkeypatch.setattr(AgentLoop, "run_turn", gated_turn)
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[ToolCall("spawn", "agent", {
            "prompt": "child task", "description": "bar child", "background": True,
        })]), ScriptedTurn(content=[TextContent("delegated")]),
         ScriptedTurn(content=[TextContent("parent-working")])],
        {"child task": [ScriptedTurn(content=[TextContent("child-working")])]},
        parent_prompt=("start child", "keep going"),
        parent_waits_for_children=False, gated_child_prompts=(),
    )
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="claude", model="claude-haiku-4-5", zeta_home=tmp_path,
    )
    root_id = store.session_id[:8]
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await await_or_fail(child_streaming.wait(), what="child streaming")
            assert app._submit_input("keep going")
            await await_or_fail(parent_streaming.wait(), what="parent streaming")
            await _enter_child(app, pipe, child_id="1")
            bar = (await _terminal_text(app)).splitlines()[-1]
            # The child records the fake backend's model; the root shows its own.
            assert f"{root_id}:1" in bar, bar
            assert " offline " in bar, bar
            assert "claude-haiku-4-5" not in bar, bar
            assert "running  parent: streaming" in bar, bar
            # ctrl+u from the agent list acts on the root's turn: it must refuse with a hint.
            navigation = app._agent_navigation
            await _send(pipe, "\x1b[B")
            await _wait_until(navigation.list_focused, what="agent list focus in child view")
            await _send(pipe, "\x15")
            await _wait_for_screen(
                app, "undo applies to the main session", "ctrl+u hint in child view"
            )
            assert navigation.child_view_active
            assert app._loop_state == "streaming", app._loop_state
            assert app._active_task is not None and not app._active_task.done()
        finally:
            release.set()
            app.request_exit()
            await await_or_fail(task, what="child bar TUI shutdown")


@pytest.mark.asyncio
async def test_a_child_view_shows_and_answers_only_its_own_approval(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    # Long enough that a page up moves each view's approval card off the screen.
    filler = "\n\n".join(f"filler paragraph {index}" for index in range(80))
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn-a", "agent", {
                "prompt": "approval task", "description": "asker", "background": True,
            })]),
            ScriptedTurn(tool_calls=[ToolCall("spawn-b", "agent", {
                "prompt": "quiet task", "description": "quiet", "background": True,
            })]),
            ScriptedTurn(content=[TextContent(f"{filler}\n\ndelegated")]),
        ],
        {
            "approval task": [
                ScriptedTurn(
                    content=[TextContent(filler)],
                    tool_calls=[ToolCall("one", "bash", {"command": "printf child-one"})],
                ),
                ScriptedTurn(tool_calls=[ToolCall("two", "bash", {"command": "printf child-two"})]),
                ScriptedTurn(content=[TextContent("asker done")]),
            ],
            "quiet task": [ScriptedTurn(content=[TextContent("quiet done")])],
        },
        parent_prompt="start children", parent_waits_for_children=False,
        gated_child_prompts={"quiet task"},
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    navigation = app._agent_navigation
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start children")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: app.pending_approvals, what="the asker's approval")
            first = app.pending_approvals[0]
            assert first.tool_call.id == "one"
            # A row can be listed before its description is on disk: wait on the labels.
            await _wait_until(
                lambda: {"asker", "quiet"} <= {
                    word for entry in navigation.entries for word in entry.label.split()
                },
                what="both children in the agent list",
            )
            asker = next(e.path.name for e in navigation.entries if "asker" in e.label)
            quiet = next(e.path.name for e in navigation.entries if "quiet" in e.label)

            # The quiet child's view does not show the asker's card, so y must not answer it.
            await _enter_child(app, pipe, child_id=quiet)
            assert "command=printf child-one" not in await _terminal_text(app)
            await _send(pipe, "y")
            # Keys run in order: the list focus proves y was handled first.
            await _send(pipe, "\x1b[B")
            await _wait_until(navigation.list_focused, what="agent list focus after y")
            for _ in range(40):
                assert [request.tool_call.id for request in app.pending_approvals] == ["one"], (
                    "y answered an approval the quiet child's view does not show"
                )
                # test-contract: latency an answered approval resolves asynchronously
                await asyncio.sleep(0.05)
            # A bare /approve answers only a card this view shows, and says so in this view.
            assert app._submit_input("/approve")
            await _wait_for_screen(
                app, "no approval on screen", "the bare /approve refusal in the child view"
            )
            for _ in range(40):
                assert [request.tool_call.id for request in app.pending_approvals] == ["one"], (
                    "a bare /approve answered an approval the quiet child's view does not show"
                )
                # test-contract: latency an answered approval resolves asynchronously
                await asyncio.sleep(0.05)

            await _return_to_root(app, pipe)
            await _enter_child(app, pipe, child_id=asker)
            await _wait_for_screen(
                app, "command=printf child-one", "the asker's approval card in its own view"
            )
            bar = (await _terminal_text(app)).splitlines()[-1]
            assert "approval" in bar and "parent: approval" not in bar, bar

            # Scrolled up, the card is off the screen: y must not answer it.
            await _send(pipe, "\x1b[5~\x1b[5~")
            await _wait_until(
                lambda: "printf child-one" not in _drawn_terminal_text(app),
                what="the asker's card scrolled off the screen",
            )
            await _send(pipe, "y")
            # Keys run in order: back at the tail proves y was handled first.
            await _send(pipe, "\x1b[F")
            await _wait_until(
                lambda: app._viewed_transcript().follow_tail, what="the child view at its tail"
            )
            for _ in range(40):
                assert [request.tool_call.id for request in app.pending_approvals] == ["one"], (
                    "y answered an approval card scrolled off the child view's screen"
                )
                # test-contract: latency an answered approval resolves asynchronously
                await asyncio.sleep(0.05)
            await _wait_for_screen(app, "command=printf child-one", "the asker's card at the tail")

            # One mouse-wheel notch up cuts the card: its command and y/n hint leave the screen.
            app._viewed_transcript().scroll_up()
            session.app.invalidate()
            await _wait_until(
                lambda: "y approve" not in _drawn_terminal_text(app),
                what="the asker's card cut by one wheel notch",
            )
            await _send(pipe, "y")
            await _send(pipe, "\x1b[F")
            await _wait_until(
                lambda: app._viewed_transcript().follow_tail, what="the child view at its tail"
            )
            for _ in range(40):
                assert [request.tool_call.id for request in app.pending_approvals] == ["one"], (
                    "y answered an approval card cut off at the bottom of the child view"
                )
                # test-contract: latency an answered approval resolves asynchronously
                await asyncio.sleep(0.05)
            await _wait_for_screen(app, "y approve", "the asker's whole card at the tail")

            await _send(pipe, "y")
            await _wait_for_screen(
                app, "command=printf child-two", "the asker's second approval card in its own view"
            )
            assert navigation.child_view_active and navigation.current_path.name == asker
            assert [request.tool_call.id for request in app.pending_approvals] == ["two"]

            # The root view scrolled up: its card is off the screen, so y must not answer it.
            await _return_to_root(app, pipe)
            await _wait_for_screen(app, "command=printf child-two", "the root card at the tail")
            await _send(pipe, "\x1b[5~\x1b[5~")
            await _wait_until(
                lambda: "printf child-two" not in _drawn_terminal_text(app),
                what="the root card scrolled off the screen",
            )
            await _send(pipe, "y")
            await _send(pipe, "\x1b[F")
            await _wait_until(
                lambda: app._viewed_transcript().follow_tail, what="the root view at its tail"
            )
            for _ in range(40):
                assert [request.tool_call.id for request in app.pending_approvals] == ["two"], (
                    "y answered an approval card scrolled off the root view's screen"
                )
                # test-contract: latency an answered approval resolves asynchronously
                await asyncio.sleep(0.05)
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="child approval TUI shutdown")


@pytest.mark.asyncio
async def test_a_child_view_shows_one_row_per_tool_call(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn-a", "agent", {
                "prompt": "two calls", "description": "caller", "background": True,
            })]),
            ScriptedTurn(content=[TextContent("delegated")]),
        ],
        {"two calls": [
            ScriptedTurn(
                content=[TextContent("zzprelude")],
                tool_calls=[ToolCall("one", "bash", {"command": "printf child-one"})],
            ),
            ScriptedTurn(tool_calls=[ToolCall("two", "bash", {"command": "printf child-two"})]),
            ScriptedTurn(content=[TextContent("caller done")]),
        ]},
        parent_prompt="start child", parent_waits_for_children=False,
        gated_child_prompts=(),
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: app.pending_approvals, what="the child's first approval")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "y approve", "the first approval card in the child view")
            screen = await _terminal_text(app)
            assert "running…" not in screen, f"a call waiting for approval says running:\n{screen}"

            await _send(pipe, "y")
            await _wait_for_screen(app, "command=printf child-two", "the second approval card")
            await _wait_for_screen(app, "bash printf child-one · exit 0", "the first result row")
            screen = await _terminal_text(app)
            assert "running…" not in screen, f"a stale running card stays in the child view:\n{screen}"
            assert screen.count("zzprelude") == 1, f"the child's reply shows twice:\n{screen}"

            await _send(pipe, "y")
            await _wait_for_screen(app, "caller done", "the child's final reply")
            await _wait_for_screen(app, "bash printf child-two · exit 0", "the second result row")
            screen = await _terminal_text(app)
            assert "running…" not in screen, f"a stale running card stays in the child view:\n{screen}"
            assert screen.count("bash printf child-one") == 1, screen
            assert screen.count("bash printf child-two") == 1, screen
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="child tool rows TUI shutdown")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("grants", "reply"),
    [(True, "approval · always allowed"), (False, "approval · cannot always allow")],
)
async def test_an_always_answer_in_a_child_view_shows_its_reply_there(
    tmp_path: Path, grants: bool, reply: str
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store, persistent_grants_allowed=grants)
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn-a", "agent", {
                "prompt": "one call", "description": "caller", "background": True,
            })]),
            ScriptedTurn(content=[TextContent("delegated")]),
        ],
        {"one call": [
            ScriptedTurn(tool_calls=[ToolCall("one", "bash", {"command": "printf child-one"})]),
            ScriptedTurn(content=[TextContent("caller done")]),
        ]},
        parent_prompt="start child", parent_waits_for_children=False,
        gated_child_prompts=(),
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: app.pending_approvals, what="the child's approval")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "y approve", "the approval card in the child view")
            assert app._submit_input("/always")
            # The root transcript the reply is printed to is hidden in this view.
            await _wait_for_screen(app, reply, "the /always reply in the child view")
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="child always TUI shutdown")


@pytest.mark.asyncio
async def test_an_always_answer_covers_a_later_call_from_the_same_child_reply(
    tmp_path: Path,
) -> None:
    # ZETA-491: all calls come in one model reply, so the request rows of calls
    # two and three are stored before the user answers call one with /always.
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store, always_ask={"bash(git push*)"})
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn-a", "agent", {
                "prompt": "three calls", "description": "caller", "background": True,
            })]),
            ScriptedTurn(content=[TextContent("delegated")]),
        ],
        {"three calls": [
            ScriptedTurn(tool_calls=[
                ToolCall("one", "bash", {"command": "printf always-one"}),
                ToolCall("two", "bash", {"command": "printf always-two"}),
                # An ask rule outranks the grant: this call still asks.
                ToolCall("three", "bash", {"command": "git push nowhere"}),
            ]),
            ScriptedTurn(content=[TextContent("caller done")]),
        ]},
        parent_prompt="start child", parent_waits_for_children=False,
        gated_child_prompts=(),
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: app.pending_approvals, what="the child's first approval")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "command=printf always-one", "the first approval card")
            assert app._submit_input("/always")
            await _wait_until(
                lambda: [r.tool_call.id for r in app.pending_approvals] not in ([], ["one"]),
                what="the next approval after /always",
            )
            asked = [r.tool_call.id for r in app.pending_approvals]
            assert asked == ["three"], f"a call covered by the /always grant asked again: {asked}"
            await _wait_for_screen(app, "bash printf always-two · exit 0", "the second result row")
            assert app._submit_input("/deny")
            await _wait_for_screen(app, "caller done", "the child's final reply")
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="child always batch TUI shutdown")


@pytest.mark.asyncio
async def test_a_child_view_shows_no_running_row_for_a_call_queued_behind_an_approval(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    # Call one runs until the test creates the gate file, so call two waits behind its run.
    gate = tmp_path / "gate"
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn-a", "agent", {
                "prompt": "two parallel calls", "description": "caller", "background": True,
            })]),
            ScriptedTurn(content=[TextContent("delegated")]),
        ],
        {"two parallel calls": [
            ScriptedTurn(tool_calls=[
                ToolCall("one", "bash", {
                    "command": f"printf par-one; until [ -e {gate} ]; do sleep 0.05; done",
                }),
                ToolCall("two", "bash", {"command": "printf par-two"}),
            ]),
            ScriptedTurn(content=[TextContent("caller done")]),
        ]},
        parent_prompt="start child", parent_waits_for_children=False,
        gated_child_prompts=(),
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: app.pending_approvals, what="the child's first approval")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "command=printf par-one", "the first call's approval card")
            screen = await _terminal_text(app)
            assert "running…" not in screen, (
                f"a call queued behind another call's approval says running:\n{screen}"
            )

            await _send(pipe, "y")
            await _wait_until(lambda: not app.pending_approvals, what="the first call approved")
            await _wait_for_screen(app, "running…", "the first call's running row")
            screen = await _terminal_text(app)
            assert screen.count("running…") == 1 and "par-two" not in screen, (
                f"a call queued behind another call's run says running:\n{screen}"
            )

            gate.touch()
            await _wait_for_screen(app, "command=printf par-two", "the second call's approval card")
            await _wait_for_screen(app, "exit 0", "the first result row")
            screen = await _terminal_text(app)
            assert "running…" not in screen, f"a call waiting for approval says running:\n{screen}"

            await _send(pipe, "y")
            # The live reply can paint before the periodic page refresh brings the
            # stored second result row (a running row can also come and go first).
            await _wait_for_screen(app, "bash printf par-one", "the first result row")
            await _wait_for_screen(app, "bash printf par-two · exit 0", "the second result row")
            await _wait_for_screen(app, "caller done", "the child's final reply")
            screen = await _terminal_text(app)
            assert screen.index("bash printf par-one") < screen.index("bash printf par-two"), screen
        finally:
            gate.touch()
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="queued child call TUI shutdown")


@pytest.mark.asyncio
async def test_a_root_turn_end_keeps_a_pending_child_approval_on_the_root(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn", "agent", {
                "prompt": "approval task", "description": "asker", "background": True,
            })]),
            ScriptedTurn(content=[TextContent("delegated")]),
            ScriptedTurn(content=[TextContent("second reply")]),
        ],
        {"approval task": [
            ScriptedTurn(tool_calls=[ToolCall("one", "bash", {"command": "printf child-one"})]),
            ScriptedTurn(content=[TextContent("asker done")]),
        ]},
        parent_prompt={"start child", "second message"}, parent_waits_for_children=False,
        gated_child_prompts=set(),
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: app.pending_approvals, what="the child's approval")
            await _wait_until(lambda: not app.active, what="idle root")

            assert app._submit_input("second message")
            await _wait_for_screen(app, "second reply", "second parent reply")
            await _wait_until(lambda: not app.active, what="the end of the second turn")
            assert [request.tool_call.id for request in app.pending_approvals] == ["one"]
            await _wait_until(
                lambda: re.search(r"^\s*>?\s*main · \S+", _drawn_terminal_text(app), re.MULTILINE),
                what="the main row in the agent list",
            )
            screen = await _terminal_text(app)
            assert re.search(r"^\s*>?\s*main · approval\s*$", screen, re.MULTILINE), (
                "the root turn end dropped the child's pending approval from the main row:\n" + screen
            )
            assert "approval" in screen.splitlines()[-1], screen.splitlines()[-1]
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="TUI shutdown")


async def _run_root_approval(
    tmp_path: Path, command: str, check: Callable[[TUIApp, object], object]
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(default="ask", store=store)
    filler = "\n\n".join(f"filler paragraph {index}" for index in range(80))
    backend = FakeBackend([
        ScriptedTurn(
            content=[TextContent(filler)],
            tool_calls=[ToolCall("one", "bash", {"command": command})],
        ),
        ScriptedTurn(content=[TextContent("done")]),
    ])
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), approval_policy=policy),
        provider="codex", model="offline", zeta_home=tmp_path, approval_policy=policy,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("run it")
            await _wait_until(lambda: app.pending_approvals, what="the root approval")
            await check(app, pipe)
        finally:
            app.request_exit()
            await await_or_fail(task, what="root approval TUI shutdown")


@pytest.mark.asyncio
async def test_a_bare_approve_refusal_shows_in_the_scrolled_up_view(tmp_path: Path) -> None:
    async def check(app: TUIApp, pipe) -> None:
        await _wait_for_screen(app, "command=printf root-one", "the root card at the tail")
        await _send(pipe, "\x1b[5~\x1b[5~")
        await _wait_until(
            lambda: "printf root-one" not in _drawn_terminal_text(app),
            what="the root card scrolled off the screen",
        )
        # The update notice holds the status bar on most long-running TUIs.
        process_update_monitor(zeta.__file__ or "")._notice = ("old", "new")
        app._invalidate_prompt()
        await _wait_for_screen(app, "zeta updated · /restart", "the update notice")
        assert app._submit_input("/approve")
        await _wait_for_screen(
            app, "no approval on screen", "the bare /approve refusal in the scrolled-up view"
        )
        assert not app._viewed_transcript().follow_tail, "the refusal moved the view"
        assert [request.tool_call.id for request in app.pending_approvals] == ["one"]

    await _run_root_approval(tmp_path, "printf root-one", check)


@pytest.mark.asyncio
async def test_a_card_taller_than_the_screen_names_its_key_not_y_n(tmp_path: Path) -> None:
    command = "\n".join(f"printf tall-{index}" for index in range(60))

    async def check(app: TUIApp, pipe) -> None:
        key = str(app.pending_approvals[0].key)
        await _wait_for_screen(app, "printf tall-59", "the tall card's last rows at the tail")
        screen = await _terminal_text(app)
        assert f"/approve {key}" in screen and "y approve" not in screen, screen
        # The card cannot be wholly on the screen, so y is not an answer.
        await _send(pipe, "y")
        await _wait_until(
            lambda: app._active_session.default_buffer.text == "y", what="y typed as text"
        )
        assert [request.tool_call.id for request in app.pending_approvals] == ["one"]

    await _run_root_approval(tmp_path, command, check)


def test_child_view_parent_state_uses_the_root_bar_state_words() -> None:
    # Startup replay sets the root state to "loading"; the root bar shows it as streaming.
    assert "streaming" in format_status("codex", "offline", "loading").plain
    child_bar = format_status("codex", "offline", "running", parent_state="loading").plain
    assert "parent: streaming" in child_bar, child_bar


@pytest.mark.parametrize(
    ("instance_id", "recorded_tail", "registered"),
    [
        (":1", "agents/2", True),
        (None, "agents/1", True),
        (None, "agents/../agents/1", False),
        (None, "other/1", False),
        ("wrong:1", "agents/1", False),
    ],
    ids=("run-id", "marker-only", "escape", "wrong-directory", "wrong-root"),
)
def test_tui_renders_relocated_child_registration(
    tmp_path: Path, instance_id: str | None, recorded_tail: str, registered: bool,
) -> None:
    original = tmp_path / "original"
    opened = SessionManager(original).create(provider="codex", model="offline", cwd=tmp_path)
    with opened.store as root:
        session_id = root.session_id
        call = ToolCall("call", "agent", {"prompt": "work", "description": "registered child"})
        if instance_id == ":1":
            instance_id = f"{session_id}:1"
        with ConversationStore(root.session_dir / "agents", session_id="1"):
            # Registration is visible in the picker before the first lifecycle write.
            root.register_agent_child(
                call, child_session_path=str(root.session_dir / recorded_tail), description="registered child",
                agent_type="general", background=True, child_instance_id=instance_id,
            )
    home = original.rename(tmp_path / "relocated")
    with SessionManager(home).open(session_id).store as store:
        content = AgentNavigation(store).list_control.create_content(120, 42)
        rows = ["".join(fragment[1] for fragment in content.get_line(i)) for i in range(content.line_count)]
        label = "registered child · general" if registered else "child 1 · child"
        assert any(f"{label} · running" in row for row in rows), rows


def _listed_running(screen: str, description: str) -> bool:
    return any(
        re.match(rf"\s*>?\s*{description} · \S+ · running\s*$", row)
        for row in screen.splitlines()
    )


@pytest.mark.asyncio
async def test_agent_list_shows_the_idle_root_and_drops_a_canceled_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1000.0
    # test-contract: seam stops the list poll, so only the child's end can refresh it
    monkeypatch.setattr(agent_card, "_monotonic", lambda: now)
    store = ConversationStore(tmp_path / "sessions")
    handle = f"{store.session_id}:1"
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("spawn", "agent", {
                "prompt": "child task", "description": "sleeper", "background": True,
            })]),
            ScriptedTurn(content=[TextContent("delegated")]),
            ScriptedTurn(tool_calls=[ToolCall("cancel", "agent_cancel", {"handle": handle})]),
            *(ScriptedTurn(content=[TextContent("canceled it")]) for _ in range(3)),
        ],
        {"child task": [ScriptedTurn(content=[TextContent("never")])]},
        parent_prompt={"start child", "cancel child"}, parent_waits_for_children=False,
    )
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=tmp_path,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        navigation = app._agent_navigation
        try:
            await _wait_until(
                lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
            )
            assert app._submit_input("start child")
            await _wait_for_screen(app, "delegated", "parent reply")
            await _wait_until(lambda: not app.active, what="idle root")
            now += 2
            await _wait_until(
                lambda: _listed_running(_drawn_terminal_text(app), "sleeper"),
                what="running child in the agent list",
            )
            screen = await _terminal_text(app)
            assert re.search(r"^\s*>?\s*main · idle\s*$", screen, re.MULTILINE), screen
            await navigation.wait_for_publication()

            assert app._submit_input("cancel child")
            await _wait_for_screen(app, "canceled it", "parent reply after the cancel")
            try:
                async with asyncio.timeout(10):
                    while _listed_running(await _terminal_text(app), "sleeper"):
                        # test-contract: latency real prompt-toolkit redraw
                        await asyncio.sleep(0.05)
            except TimeoutError:
                raise AssertionError(
                    "canceled child still listed as running:\n" + _drawn_terminal_text(app)
                ) from None
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="TUI shutdown")


@pytest.mark.asyncio
@pytest.mark.parametrize("producer", [
    "hook", "retry", "account", "notification", "thought", "failure",
    "cancel", "cancel-partial", "passthrough", "macro", "tool", "nested", "background", "approval", "fork", "sustained", "overlap", "stale-page", "shutdown", "rebuild",
])
async def test_root_paint_survives_child_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, producer: str,
) -> None:
    if producer in {"stale-page", "shutdown", "rebuild"}:
        await _run_root_paint_case(tmp_path, monkeypatch, producer, hidden=True)
        return
    visible = await _run_root_paint_case(tmp_path / "visible", monkeypatch, producer, hidden=False)
    hidden = await _run_root_paint_case(tmp_path / "hidden", monkeypatch, producer, hidden=True)
    assert hidden == visible, f"{producer}: hidden root must match the visible control"


async def _run_root_paint_case(
    home: Path, monkeypatch: pytest.MonkeyPatch, producer: str, *, hidden: bool,
) -> list[str] | tuple[int, int]:
    rows = ["root-B5R-first", f"root-B5R-{producer}", "root-B5R-last"]
    # Finished cards fold to one line, so the command names the row the test looks for.
    call = ToolCall("call", "bash", {"command": f"echo {rows[1]}"})
    with ConversationStore(home / "sessions", session_id="root") as store:
        with ConversationStore(store.session_dir / "agents", session_id="1") as child:
            child.start_agent_lifecycle(
                model="offline", handle="root:1", started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="worker 1",
            )
            child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child fixture")]))
        if producer == "rebuild":
            # More than one 128-row page, so Page Up must read older root history.
            for index in range(300):
                store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"root-B5R-history-{index:03d}")]))
        hooks = HookManager((), session_id="root")
        receipts: list[StreamEvent] = []
        policy = ApprovalPolicy(default="ask", store=store) if producer == "approval" else None
        loop = AgentLoop(FakeBackend([]), store, hooks=hooks, skill_catalog=SkillCatalog.empty(), approval_policy=policy)
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=home, approval_policy=policy)

        async def foreground_turn(*args, **kwargs):
            for receipt in receipts:
                yield receipt
            if producer == "retry":
                yield StreamEvent(StreamEventType.RETRY, data={"text": rows[1]})
            elif producer == "account":
                yield StreamEvent(StreamEventType.ACCOUNT_LIMIT, data={"account": rows[1]})
            elif producer == "thought":
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=ThinkingContent(rows[1]))
                answer = Message(MessageRole.ASSISTANT, [TextContent("root-B5R-answer")])
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=answer.content[0])
                store.append_message(answer)
                yield StreamEvent(StreamEventType.MESSAGE_END, message=answer)
            elif producer in {"cancel", "cancel-partial", "failure"}:
                body = TextContent("root-B5R-partial")
                if producer != "cancel":
                    yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=body)
                if producer == "cancel-partial":
                    loop._persist_partial_for_control([body], None)
                if producer != "failure":
                    raise asyncio.CancelledError
                error = ErrorInfo("backend_error", rows[1])
                loop._persist_partial_with_cancelled_tools(
                    [body, ToolUseContent(call)], None, failure=error,
                )
                yield StreamEvent(StreamEventType.ERROR, error=error)

        async def shell_macro(registry, call, log_path, *, lifecycle_sink, **kwargs):
            lifecycle_sink("execution_start")
            return ToolResult(call.id, rows[1], structured_content={"exit_code": 0})

        monkeypatch.setattr(loop, "run_turn", foreground_turn)
        monkeypatch.setattr("zeta.tui.slash_handlers.command_runtime.run_shell_macro", shell_macro)
        output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            session = app._make_session()
            run_task = asyncio.create_task(app.run(session))
            release_marker = asyncio.Event()
            try:
                await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")

                def notice(text: str) -> None:
                    loop._publish_background_event(StreamEvent(
                        StreamEventType.CONFIG_CHANGED, data={"message": text},
                    ))

                def tool_event(kind: StreamEventType, tool_call: ToolCall, **kwargs) -> None:
                    loop._publish_background_event(StreamEvent(kind, tool_call=tool_call, **kwargs))

                with set_app(session.app):
                    if producer != "sustained":
                        notice(rows[0])
                    if producer in {"tool", "nested", "background"}:
                        tool_event(StreamEventType.TOOL_EXECUTION_START, call)
                    if producer == "shutdown":
                        app._transcript.start_tool(call.id, call, Text("running root card"))
                        app._transcript.set_tool_child_session_path(call.id, str(store.session_dir / "agents" / "1"))
                        card = next(iter(app._transcript._card_units.values())).card
                        assert card.transcript_source is not None
                        await card.refresh_tail(final=True)
                    if producer == "rebuild":
                        await _rebuild_during_child_view(app, pipe, monkeypatch)
                        return []
                    if hidden:
                        await _enter_child(app, pipe, child_id="1")
                    if producer == "stale-page":
                        await _exercise_stale_page(app, pipe, monkeypatch)
                        return []
                    if producer == "shutdown":
                        app.request_exit()
                        await await_or_fail(run_task, what="child-focused shutdown")
                        assert card.transcript_source is None, "shutdown left the parked root card reader attached"
                        return []
                    if producer == "fork":
                        await _visit_discussion_fork(app, run_task, home, lambda: notice(rows[1]))
                        navigation = app._agent_navigation
                        with monkeypatch.context() as held_clock:
                            # Hold the agent-list refresh, so the first read sees the new layout itself.
                            held_at = navigation._last_refresh_at
                            # test-contract: seam the 1 s refresh clock is the only way to order the read before the refresh
                            held_clock.setattr("zeta.tui.agent_card._monotonic", lambda: held_at)
                            session = app._make_session()

                            run_task = asyncio.create_task(app.run(session, resume_ui=True))
                            await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="main resumed")
                            if hidden:
                                assert not re.findall(r"root-B5R-[a-z]+", await _terminal_text(app)), "main must resume in the child view it left"
                            # A slow runner: the refresh lands on the resumed session and must not flip the view.
                            navigation.refresh(force=True)
                            await navigation.wait_for_publication()
                    elif producer == "hook":
                        hooks.notice_sink(rows[1])
                    elif producer == "notification":
                        delta = await store.commit_async(AppendConversationRows((
                            ConversationRow("notification", {
                                "kind": "task_exited", "origin": "notification", "task_id": "b5r",
                                "headline": rows[1], "exit_code": 0, "output_tail": "",
                            }),
                        )), store.conversation_generation)
                        entry = delta.committed_entries[-1]
                        event = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
                            **entry.data, "notification_id": entry.id,
                        })
                        marker = store.mark_agent_notifications_presented_to_tui_async
                        marker_started = asyncio.Event()

                        async def delayed_marker(ids):
                            if entry.id in ids:
                                marker_started.set()
                                await await_or_fail(release_marker.wait(), what="release receipt marker")
                            return await marker(ids)

                        monkeypatch.setattr(store, "mark_agent_notifications_presented_to_tui_async", delayed_marker)
                        loop._publish_background_event(event)
                    elif producer == "passthrough":
                        await app._run_shell_passthrough(f"printf {rows[1]}")
                    elif producer == "macro":
                        command = CustomCommand(rows[1], "", "true", home / "fixture.md", "test", kind="exec")
                        await app.slash_exec_macro(command, "")
                    elif producer in {"tool", "nested", "background"}:
                        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
                        if producer == "background":
                            running = ToolResult(call.id, "started", structured_content={"status": "running", "task_id": "offline-task"})
                            store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=running))
                            tool_event(StreamEventType.TOOL_EXECUTION_END, call, tool_result=running)
                        if producer == "nested":
                            nested = ToolCall("nested", "bash", {"command": "echo root-B5R-inner"})
                            data = {"code_parent_id": call.id}
                            tool_event(StreamEventType.TOOL_EXECUTION_START, nested, data=data)
                            seed_approval_request(store, nested.id, nested)
                            inner = ToolResult(nested.id, "root-B5R-inner")
                            store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=inner))
                            tool_event(StreamEventType.TOOL_EXECUTION_END, nested, data=data, tool_result=inner)
                        result = ToolResult(call.id, rows[1])
                        store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=result))
                        tool_event(StreamEventType.TOOL_EXECUTION_END, call, tool_result=result)
                    elif producer == "approval":
                        request = ToolCall("approval-call", "bash", {"command": f"printf {rows[1]}"})
                        seed_approval_request(store, request.id, request)
                        tool_event(StreamEventType.TOOL_APPROVAL_START, request, data={"inline_shell": True})
                        await _wait_until(lambda: not app._agent_navigation.child_view_active, what="approval returns to root")
                    elif producer == "sustained":
                        # Count rows, not the blank separators between them.
                        initial_units = sum(unit is not None for unit in app._transcript.units)
                        for batch in range(20):
                            for index in range(75):
                                notice(f"fixture output {batch}/{index}")
                            await asyncio.sleep(0)  # let the runtime publish this batch
                        rows_now = sum(unit is not None for unit in app._transcript.units)
                        # At the tail the widget drops what the pager evicted: printed-only rows past it are gone.
                        assert initial_units < rows_now <= app._root_pager.max_pages * app._root_pager.max_segment_rows, (
                            f"live output grew the widget past the pager: {rows_now} rows"
                        )
                        assert app._transcript.follow_tail
                        assert 0 < len(app._root_pager.descriptors) <= 4
                        if hidden:
                            assert 0 < len(app._agent_navigation.transcript_control._child_pager.descriptors) <= 4
                        notice(rows[0])
                        notice(rows[1])
                    elif producer == "overlap":
                        delta = await store.commit_async(AppendConversationRows((
                            ConversationRow("notification", {
                                "kind": "task_exited", "origin": "notification", "task_id": "b5r",
                                "headline": rows[1], "exit_code": 0, "output_tail": "",
                            }),
                        )), store.conversation_generation)
                        entry = delta.committed_entries[-1]
                        receipts.append(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
                            **entry.data, "notification_id": entry.id,
                        }))
                        marker = store.mark_agent_notifications_presented_to_tui_async
                        marks: list[list[str]] = []

                        async def held_marker(ids):
                            marks.append(ids)
                            await await_or_fail(release_marker.wait(), what="release receipt marker")
                            return await marker(ids)

                        monkeypatch.setattr(store, "mark_agent_notifications_presented_to_tui_async", held_marker)
                        # Two foreground deliveries of one receipt overlap before its marker lands.
                        turns = [asyncio.create_task(app._consume_turn("offline receipt")) for _ in range(2)]
                        await _wait_until(lambda: len(marks) == 2 or any(turn.done() for turn in turns), what="both foreground receipts delivered")
                        release_marker.set()
                        for turn in turns:
                            await await_or_fail(turn, what="foreground receipt turn")
                    elif producer.startswith("cancel"):
                        with pytest.raises(asyncio.CancelledError):
                            await app._consume_turn("offline foreground fixture")
                    else:
                        await app._consume_turn("offline foreground fixture")
                    notice(rows[-1])
                    app._invalidate_prompt()

                # A finished thought shows folded: its header line marks its place.
                pattern = r"root-B5R-[a-z]+|\[aborted\]|✱ thought"
                if hidden and producer != "approval":
                    assert not re.findall(pattern, await _terminal_text(app))
                    # A fork resumes a new prompt app; the exited set_app above restored the first one.
                    with set_app(session.app):
                        await _return_to_root(app, pipe)
                    assert not app._agent_navigation.transcript_control._child_pager.descriptors
                drawn = re.findall(pattern, await _terminal_text(app))
                expected_middle = {
                    "thought": ["✱ thought", "root-B5R-answer"],
                    "cancel": ["[aborted]"],
                    "cancel-partial": ["root-B5R-partial", "[aborted]"],
                    "failure": ["root-B5R-partial", rows[1]],
                    "nested": [rows[1], "root-B5R-inner"],
                    # The open running start card and the folded result line each name the command.
                    "background": [rows[1], rows[1]],
                    "overlap": [rows[1]],
                }.get(producer, [rows[1]])
                if producer == "notification":
                    # The card prints after its held marker write; the notice after it waits behind it.
                    assert drawn == [rows[0]], f"the held card must hold back later rows: {drawn!r}"
                    await _repaint_notification(app, monkeypatch, marker_started, release_marker)
                    await _wait_for_screen(app, rows[-1], "the notice queued behind the card")
                    drawn = re.findall(pattern, await _terminal_text(app))
                    # The repaint ran before any stored row: the first notice has no anchor
                    # and does not come back, as on main. The card shows once.
                    assert drawn == [rows[1], rows[-1]], f"the card must show once in order: {drawn!r}"
                    return drawn
                assert drawn == [rows[0], *expected_middle, rows[-1]], f"{producer} row must return once in order: {drawn!r}"
                if producer == "sustained":
                    segments = len(app._root_pager.descriptors)
                    assert 0 < segments <= 4
                    counts = len(app._transcript.units), segments
                    await _check_sustained_scrollback(app, pipe)
                    return counts
                if producer == "notification":
                    return drawn
                if producer != "fork":
                    await _enter_child(app, pipe, child_id="1")
                    await _return_to_root(app, pipe)
                with set_app(session.app):
                    app._invalidate_prompt()
                assert re.findall(pattern, await _terminal_text(app)) == drawn
                if producer == "approval":
                    with set_app(session.app):
                        app._answer_first_pending("deny")
                        await _wait_until(lambda: (store.approval_resolution_now(request.id) or {}).get("decision") == "deny", what="approval resolved")
                        tool_event(StreamEventType.TOOL_APPROVAL_END, request, data={"inline_shell": True})
                    await _wait_until(lambda: not app._approval_units, what="approval row removed")
                    assert "y approve · n deny" not in await _terminal_text(app)
                return drawn
            finally:
                release_marker.set()
                with set_app(session.app):
                    app.request_exit()
                await await_or_fail(run_task, what="root paint regression TUI shutdown")


async def _visit_discussion_fork(app, run_task, home, publish_root_notice) -> None:
    app.request_open_fork("discussion")
    assert await await_or_fail(run_task, what="main suspends for discussion") is RuntimeResult.OPEN_CHILD
    assert app.take_open_fork() == "discussion"
    with ConversationStore(home / "sessions", session_id="discussion") as fork_store:
        fork = TUIApp(
            AgentLoop(FakeBackend([]), fork_store, skill_catalog=SkillCatalog.empty()),
            provider="codex", model="offline", zeta_home=home,
        )
        fork_session = fork._make_session()
        fork_task = asyncio.create_task(fork.run(fork_session))
        try:
            await _wait_until(lambda: fork_session.app.is_running and fork.interaction_ready(), what="discussion ready")
            publish_root_notice()
            assert not re.findall(r"root-B5R-[a-z]+", await _terminal_text(fork))
            fork.request_return_to_main()
            assert await await_or_fail(fork_task, what="discussion returns to main") is RuntimeResult.RETURN_TO_PARENT
        finally:
            if not fork_task.done():
                fork.request_exit()
                await await_or_fail(fork_task, what="discussion shutdown")
            await fork.leave_fork()

async def _check_sustained_scrollback(app, pipe) -> None:
    assert "fixture output 19/74" in await _terminal_text(app), "sustained tail sentinel is missing"
    # The oldest notices left with the pager's evicted segments; rows the pager still holds come back.
    for sentinel in ("fixture output 16/0",):
        for _ in range(60):
            previous = await _terminal_text(app)
            if sentinel in previous:
                break
            await _send(pipe, "\x1b[5~")
            await _wait_until(lambda previous=previous: _drawn_terminal_text(app) != previous, what="Page Up redraw")
        else:
            pytest.fail(f"Page Up never reached {sentinel}")


async def _repaint_notification(app, monkeypatch, marker_started, release_marker) -> None:
    repainted = asyncio.Event()
    render_resident = app._render_resident_history

    def observe_repaint():
        render_resident()
        repainted.set()

    # test-contract: seam wait for the real destructive repaint before releasing the marker
    monkeypatch.setattr(app, "_render_resident_history", observe_repaint)
    previous = theme.active_palette()
    try:
        palette = next(name for name in theme.list_available() if name != previous.name)
        with set_app(app._active_session.app):
            assert app.slash_theme(palette) == f"theme: {palette}"
        await await_or_fail(repainted.wait(), what="real theme repaint")
        await await_or_fail(marker_started.wait(), what="receipt marker started")
        release_marker.set()
        for task in tuple(app._history_marker_tasks):
            await await_or_fail(task, what="receipt marker committed")
    finally:
        theme.set_active_palette(previous)


async def _rebuild_during_child_view(app, pipe, monkeypatch) -> None:
    source = app._root_pager.source
    original_page = source.page
    started, release = asyncio.Event(), asyncio.Event()

    async def held_page(*args, **kwargs):
        started.set()
        await await_or_fail(release.wait(), what="release root rebuild read")
        return await original_page(*args, **kwargs)

    previous = theme.active_palette()
    try:
        monkeypatch.setattr(source, "page", held_page)
        palette = next(name for name in theme.list_available() if name != previous.name)
        with set_app(app._active_session.app):
            assert app.slash_theme(palette) == f"theme: {palette}"
        await await_or_fail(started.wait(), what="root rebuild read in flight")
        await _enter_child(app, pipe, child_id="1")
        release.set()
        await _return_to_root(app, pipe)
        await _wait_until(lambda: not app._root_pager._loads, what="root rebuild read settled")
        assert app._root_pager.can_load_older, "a /theme rebuild interrupted by a child view must keep the root's older edge"
        for _ in range(80):
            previous_screen = await _terminal_text(app)
            if "root-B5R-history-000" in previous_screen:
                break
            await _send(pipe, "\x1b[5~")
            await _wait_until(lambda previous_screen=previous_screen: _drawn_terminal_text(app) != previous_screen, what="Page Up redraw")
        else:
            pytest.fail("Page Up never reached the oldest root row after the rebuild")
    finally:
        release.set()
        theme.set_active_palette(previous)


async def _exercise_stale_page(app, pipe, monkeypatch) -> None:
    pager = app._agent_navigation.transcript_control.history_pager
    started, release = asyncio.Event(), asyncio.Event()

    class HeldSource:
        """The pager's own handle: child-view refresh reads use the real source and are never held."""

        def __init__(self, source) -> None:
            self.source = source
            self.reads = 0

        def __getattr__(self, name):
            return getattr(self.source, name)

        async def page(self, *args, **kwargs):
            self.reads += 1
            if self.reads == 1:
                raise StaleHistorySnapshot("fixture moved")
            page = await self.source.page(*args, **kwargs)
            started.set()
            try:
                await await_or_fail(release.wait(), what="release stale recovery")
            except asyncio.CancelledError:
                # Model a read that finished just as cancellation arrived.
                pass
            return page

    pager.source = HeldSource(pager.source)
    navigation = app._agent_navigation
    with monkeypatch.context() as held_clock:
        # Hold the child refresh timer, so no refresh publishes over the stale recovery.
        held_at = navigation._last_refresh_at
        # test-contract: seam the 1 s refresh clock is the only way to keep a timer refresh out of the recovery window
        held_clock.setattr("zeta.tui.agent_card._monotonic", lambda: held_at)
        # A reload's first read: the resident page holds the whole child, so no edge is open.
        pager.reset()
        task = asyncio.create_task(pager.load())
        try:
            await await_or_fail(started.wait(), what="stale recovery read in flight")
            await _return_to_root(app, pipe)
        finally:
            release.set()
            page = await await_or_fail(task, what="stale read completion")
    assert page.units == (), "old child recovery returned a page after the child view closed"
    assert not pager.descriptors, "old child recovery repopulated the inactive child pager"


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_via", ["h", "escape", "picker-after-child-switch"])
async def test_root_background_rows_arrive_in_order_after_child_view(
    tmp_path: Path, exit_via: str,
) -> None:
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        parent = store.session_dir
        for depth, child_id in enumerate(("1", "2"), start=1):
            with ConversationStore(parent / "agents", session_id=child_id) as child:
                child.start_agent_lifecycle(
                    model="offline", handle=f"{parent.name}:{child_id}", started_at="2026-01-01T00:00:00+00:00",
                    depth=depth, agent_type="worker", description=f"worker {child_id}",
                )
                child.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"child {child_id}")]))
                parent = child.session_dir
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=tmp_path)
        output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            session = app._make_session()
            run_task = asyncio.create_task(app.run(session))
            try:
                await _wait_until(
                    lambda: session.app.is_running and app.interaction_ready(), what="ready TUI"
                )
                await _enter_child(app, pipe, child_id="1")
                rows = ["root-B5-lifecycle", "root-B5-config", "root-B5-receipt", "root-B5-tail"]
                with set_app(session.app):
                    loop.tool_registry.background_tasks._notice(BackgroundTaskNotice(
                        message=rows[0], task_id="b5", phase="task_kill", owner="run_background",
                    ))
                    loop._publish_background_event(StreamEvent(
                        StreamEventType.CONFIG_CHANGED, data={"message": rows[1]},
                    ))
                    delta = await store.commit_async(AppendConversationRows((
                        ConversationRow("notification", {
                            "origin": "notification", "kind": "task_exited", "task_id": "b5",
                            "headline": rows[2], "exit_code": 0, "output_tail": "",
                        }),
                    )), store.conversation_generation)
                    notice = delta.committed_entries[-1]
                    event = StreamEvent(
                        StreamEventType.AGENT_NOTIFICATION,
                        data={"notification_id": notice.id, **notice.data}, row_seq=notice.seq,
                    )
                    loop._publish_background_event(event)
                    loop._publish_background_event(event)
                assert not re.findall(r"root-B5-[a-z]+", await _terminal_text(app))
                if exit_via == "picker-after-child-switch":
                    await _enter_child(app, pipe, child_id="2")
                with set_app(session.app):
                    loop._publish_background_event(StreamEvent(
                        StreamEventType.CONFIG_CHANGED, data={"message": rows[3]},
                    ))
                assert not re.findall(r"root-B5-[a-z]+", await _terminal_text(app))
                if exit_via == "picker-after-child-switch":
                    await _leave_via_picker(app, pipe)
                else:
                    await _return_to_root(app, pipe, key="\x1b" if exit_via == "escape" else "h")
                # The receipt prints after its marker write; the rows behind it wait for it.
                for task in tuple(app._history_marker_tasks):
                    await await_or_fail(task, what="receipt marker committed")
                await _wait_for_screen(app, rows[3], "the row queued behind the receipt")
                drawn_rows = re.findall(r"root-B5-[a-z]+", await _terminal_text(app))
                # A redelivered receipt prints once.
                assert drawn_rows == rows, "root background rows must retain delivery order"
            finally:
                with set_app(session.app):
                    app.request_exit()
                await await_or_fail(run_task, what="root background row regression TUI shutdown")


@pytest.mark.asyncio
async def test_root_notice_printed_in_child_view_survives_return_and_older_reload(
    tmp_path: Path,
) -> None:
    notice = "zz-child-view-notice"
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        with ConversationStore(store.session_dir / "agents", session_id="1") as child:
            child.start_agent_lifecycle(
                model="offline", handle="root:1", started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="worker 1",
            )
            child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child fixture")]))
        # More stored pages than the pager keeps, so reaching row 000 drops the live segment.
        for index in range(700):
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"zz-row-{index:03d}")]))
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=tmp_path)
        output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            session = app._make_session()
            run_task = asyncio.create_task(app.run(session))
            try:
                await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
                await _enter_child(app, pipe, child_id="1")
                with set_app(session.app):
                    app._handle_background_notice(notice)
                assert notice not in await _terminal_text(app)
                await _return_to_root(app, pipe)
                assert (await _terminal_text(app)).count(notice) == 1, "return to root must show the notice once"
                pager = app._root_pager
                for _ in range(120):
                    if "zz-row-000" in await _terminal_text(app):
                        break
                    await _send(pipe, "\x1b[5~")
                    await _wait_until(lambda: not pager._loads, what="Page Up load settled")
                else:
                    pytest.fail("Page Up never reached the oldest stored row")
                assert not any(d.key.startswith("live:") for d in pager.descriptors), "the older load kept the live segment"
                for _ in range(120):
                    screen = await _terminal_text(app)
                    if "zz-row-699" in screen and not pager.can_load_newer:
                        break
                    await _send(pipe, "\x1b[6~")
                    await _wait_until(lambda: not pager._loads, what="Page Down load settled")
                else:
                    pytest.fail("Page Down never reached the tail")
                lines = [line.strip() for line in screen.splitlines() if line.strip()]
                shown = [index for index, line in enumerate(lines) if notice in line]
                assert len(shown) == 1, f"the notice must come back once after the older reload:\n{screen}"
                assert lines[shown[0] - 1] == "zz-row-699", f"the notice is not under its row:\n{screen}"
            finally:
                with set_app(session.app):
                    app.request_exit()
                await await_or_fail(run_task, what="child-view notice TUI shutdown")


@pytest.mark.asyncio
@pytest.mark.parametrize("vim_mode", [True, False], ids=("vim", "emacs"))
async def test_child_view_keyboard_reaches_the_composer_and_escape_returns(
    tmp_path: Path, vim_mode: bool,
) -> None:
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        with ConversationStore(store.session_dir / "agents", session_id="1") as child:
            child.start_agent_lifecycle(
                model="offline", handle="root:1", started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="worker 1",
            )
            child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child fixture")]))
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=tmp_path, vim_mode=vim_mode)
        output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            session = app._make_session()
            buffer = session.default_buffer
            navigation = app._agent_navigation
            run_task = asyncio.create_task(app.run(session))
            try:
                await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
                await _enter_child(app, pipe, child_id="1")
                assert navigation.child_view_focused()
                await _send(pipe, "/approve x")
                await _wait_until(lambda: buffer.text == "/approve x", what="typed /approve in the child composer")
                assert session.layout.has_focus(buffer), "typing in a child view must focus the composer"
                if vim_mode:
                    await _send(pipe, "\x1b")
                    await _wait_until(
                        lambda: session.app.vi_state.input_mode is InputMode.NAVIGATION,
                        what="vim NORMAL mode after the first Escape",
                    )
                    assert navigation.child_view_active, "Escape in vim INSERT must only leave INSERT"
                    # The exit is requested inside the Escape handler and lands later,
                    # so count the requests made by the key that clears the selection.
                    exits: list[None] = []
                    exit_navigation = navigation.exit_navigation
                    navigation.exit_navigation = lambda: (exits.append(None), exit_navigation())[-1]
                    await _send(pipe, "v")
                    await _wait_until(lambda: buffer.selection_state is not None, what="vim VISUAL selection")
                    await _send(pipe, "\x1b")
                    await _wait_until(lambda: buffer.selection_state is None, what="VISUAL cleared by Escape")
                    assert exits == [], "Escape in vim VISUAL must only clear the selection"
                await _send(pipe, "\x1b")
                await _wait_until(
                    lambda: not navigation.child_view_active,
                    what="root view after Escape from the child composer",
                )
            finally:
                with set_app(session.app):
                    app.request_exit()
                await await_or_fail(run_task, what="child-view keyboard TUI shutdown")


@pytest.mark.skipif(
    bool(os.environ.get("CI")) and sys.version_info < (3, 14),
    reason="real-TUI finder regression runs once in the Python 3.14 PR job",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["scroll-first", "restore-first", "switch-first"])
async def test_finder_return_respects_new_navigation(
    child_view_fixture: ChildViewHome, monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    fixture = child_view_fixture
    store = await asyncio.to_thread(
        ConversationStore, fixture.home / "sessions", session_id=fixture.session_id
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=fixture.home,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    release = asyncio.Event()
    started = asyncio.Event()
    finished = asyncio.Event()
    restore = app._return_to_view
    restore_task = None

    async def held_restore(anchor):
        nonlocal restore_task
        restore_task = asyncio.current_task()
        restore_task.add_done_callback(lambda _: finished.set())
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        await restore(anchor)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        run_task = asyncio.create_task(app.run(session))

        async def next_frame(check, *, what, key=None):
            drawn = asyncio.Event()

            def after_render(_):
                if check():
                    drawn.set()

            session.app.after_render += after_render
            try:
                if key is None:
                    session.app.invalidate()
                else:
                    pipe.send_bytes(key)
                await await_or_fail(drawn.wait(), what=what)
            finally:
                session.app.after_render -= after_render

        try:
            await _wait_until(lambda: bool(app._transcript.units), what="root first paint")
            await _enter_child(app, pipe)
            navigation = app._agent_navigation
            control = navigation.transcript_control
            transcript = control.transcript
            child_path = navigation.current_path

            def anchor():
                return transcript.durable_scroll_anchor

            await next_frame(anchor, key=b"\x1b[5~", what="draw pre-finder PageUp")
            saved = anchor()
            pages = app._resident_page_keys()

            await next_frame(
                lambda: transcript.finder_active, key=b"\x06", what="draw open child finder"
            )
            pipe.send_bytes(b"visible assistant 95")
            await _wait_until(
                lambda: control.search_task is not None, what="child finder scan started"
            )
            await await_or_fail(control.search_task, timeout=90, what="child finder scan")
            await next_frame(
                lambda: app._resident_page_keys() != pages,
                what="draw child finder preview on different resident pages",
            )

            # test-contract: seam hold only the async return, not search or input
            monkeypatch.setattr(app, "_return_to_view", held_restore)
            pipe.send_bytes(b"\x03")
            await await_or_fail(started.wait(), what="finder closed and return held")
            await next_frame(lambda: not transcript.finder_active, what="draw closed finder")

            if order == "switch-first":
                await _return_to_root(app, pipe)
                root_rows = (await _terminal_text(app)).splitlines()[:3]
                root_anchor = app._transcript.durable_scroll_anchor
                root_pages = app._resident_page_keys()
                release.set()
                await await_or_fail(finished.wait(), what="old child restore completed")
                await next_frame(lambda: True, what="draw root after old child restore")
                assert app._resident_page_keys() == root_pages
                assert app._transcript.durable_scroll_anchor == root_anchor
                assert _drawn_terminal_text(app).splitlines()[:3] == root_rows
                return

            if order == "restore-first":
                release.set()
                await await_or_fail(finished.wait(), what="finder return completed before PageUp")
                await next_frame(lambda: anchor() == saved, what="draw restored bookmark")

            before_scroll = anchor()
            before_pages = app._resident_page_keys()
            await next_frame(
                lambda: anchor() is not None and anchor() != before_scroll,
                key=b"\x1b[5~", what="draw latest PageUp",
            )
            scrolled = anchor()
            rows = (await _child_rows(app))[:3]
            assert app._resident_page_keys() == before_pages
            assert not transcript.at_resident_top

            release.set()
            await await_or_fail(finished.wait(), what="finder return settled after PageUp")
            await next_frame(lambda: True, what="draw child after finder return settled")
            assert anchor() == scrolled, "finder return overwrote a newer drawn PageUp"
            assert (await _child_rows(app))[:3] == rows

            await _return_to_root(app, pipe)
            parked = control._saved_view(child_path)
            assert parked is not None and parked.anchor == scrolled
            await _enter_child(app, pipe)
            await next_frame(lambda: True, what="draw re-entered child")
            assert anchor() == parked.anchor
            assert (await _child_rows(app))[:3] == rows
        finally:
            release.set()
            try:
                if restore_task is not None:
                    await await_or_fail(finished.wait(), what="held finder return stopped")
                    if not restore_task.cancelled():
                        restore_task.result()
            finally:
                app.request_exit()
                await await_or_fail(run_task, what="real child-view TUI shutdown")


@pytest.mark.skipif(
    bool(os.environ.get("CI")) and sys.version_info < (3, 14),
    reason="real-TUI journey runs once in the Python 3.14 PR job",
)
@pytest.mark.asyncio
async def test_real_tui_child_view_journey(
    child_view_fixture: ChildViewHome, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = child_view_fixture
    store = await asyncio.to_thread(
        ConversationStore,
        fixture.home / "sessions",
        session_id=fixture.session_id,
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=fixture.home,
    )
    output_stream = StringIO()
    output = Vt100_Output(
        output_stream,
        lambda: Size(rows=42, columns=120),
        enable_cpr=False,
    )
    failures: list[str] = []
    journey_started = perf_counter()

    # CI 43788114830: prompt_toolkit postpones a redraw while input is ready,
    # so a PageUp can run before the first frame of the first page. Force that
    # order: hold the first page until frames are held, hold frames until the
    # key ran, and hold any older-page read it starts until the PageUp drew.
    source = app._history_source
    read_page = source.page
    first_page_gate = asyncio.Event()
    older_gate = asyncio.Event()
    older_reads: list[asyncio.Event] = []

    async def gated_page(cursor=None, *, direction="older"):
        if cursor is None:
            await await_or_fail(first_page_gate.wait(), what="held first root page")
            return await read_page(cursor, direction=direction)
        if direction != "older":
            return await read_page(cursor, direction=direction)
        finished = asyncio.Event()
        older_reads.append(finished)
        try:
            await await_or_fail(older_gate.wait(), what="held older root page")
            return await read_page(cursor, direction=direction)
        finally:
            finished.set()

    source.page = gated_page
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        redraw_events: list[str] = []
        invalidate = session.app.invalidate

        def record_invalidate() -> None:
            redraw_events.append(
                f"{sys._getframe(1).f_code.co_name}:"
                f"render={session.app.render_counter}:"
                f"pending={session.app.invalidated}"
            )
            del redraw_events[:-8]
            invalidate()

        session.app.invalidate = record_invalidate
        run_task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(lambda: session.app.is_running, what="running TUIApp")
            await _wait_until(
                lambda: app._transcript._viewport_height > 1, what="laid-out root"
            )
            assert not app._transcript.units, "the first root page was not held"
            session.app._redraw = lambda *args, **kwargs: None
            try:
                first_page_gate.set()
                await _wait_until(
                    lambda: bool(app._transcript.units), what="root first paint"
                )
                assert app._transcript.follow_tail
                await _send(pipe, "\x1b[5~")
                await _wait_until(
                    lambda: not app._transcript.follow_tail,
                    what="root PageUp handled before the first frame",
                )
            finally:
                del session.app._redraw
                session.app.invalidate()
            try:
                await _wait_until(
                    lambda: app._transcript.durable_scroll_anchor is not None,
                    what="complex root anchor after PageUp",
                )
                root_anchor = app._transcript.durable_scroll_anchor
                pager = app._agent_navigation.transcript_control.history_pager
                resident = pager.descriptors
                older_gate.set()
                if older_reads:
                    await await_or_fail(older_reads[0].wait(), what="older root page read")
                    # The load adopts the page and repaints in one step.
                    await _wait_until(
                        lambda: pager.descriptors != resident,
                        what="older root page adopted",
                    )
                await _terminal_text(app)
                assert app._transcript.durable_scroll_anchor == root_anchor, (
                    "root-early-pageup: the page load started by a PageUp before "
                    "the first frame moved the root view; "
                    f"expected={root_anchor!r} "
                    f"actual={app._transcript.durable_scroll_anchor!r}"
                )
            except AssertionError as exc:
                failures.append(str(exc))
            finally:
                older_gate.set()
            root_anchor = app._transcript.durable_scroll_anchor
            before = Text.from_ansi(app._transcript.render(120)).plain
            assert ROOT_MARKER in before, "root anchor fixture marker was not rendered"

            await _enter_child(app, pipe, expect_loading=True)
            await _wait_until(
                app._agent_navigation.child_view_focused,
                what="visible focused child before finder key",
            )

            # ux r5 M7: mid-window in the newest page, park on a separator row,
            # leave with h, and come back to the same rows.
            try:
                await _send(pipe, "\x1b[5~")
                await _wait_until(
                    lambda: not app._agent_navigation.transcript_control.transcript.follow_tail,
                    what="child mid-window after PageUp",
                )
                rows = await _scroll_to_separator(app, pipe)
                await _return_to_root(app, pipe)
                await _enter_child(app, pipe)
                await _assert_child_keeps_place(app, rows, "mid-window, h")
            except AssertionError as exc:
                failures.append(str(exc))

            # ux b4 / review T7: page up a few pages, let a real refresh tick
            # run, and keep paging older without a jump to the newest window.
            navigation = app._agent_navigation
            control = navigation.transcript_control
            pager = control.history_pager

            def oldest_resident() -> str:
                return pager.pages[0].units[0].entry_id

            def child_place() -> tuple[int, str, object]:
                # The pager generation moves on every reset, so it proves no pager
                # work; the durable anchor is the top row the user sees.
                return (
                    pager.generation,
                    oldest_resident(),
                    control.transcript.durable_scroll_anchor,
                )

            async def page_up_until_older_loads() -> None:
                oldest = oldest_resident()
                for _press in range(400):
                    await _send(pipe, "\x1b[5~")
                    await navigation.wait_for_publication()
                    await _terminal_text(app)
                    if oldest_resident() != oldest:
                        return
                    if control.transcript.scroll_offset == 0:
                        break
                else:
                    raise AssertionError("child-paging: PageUp never reached the top")
                # At the top, PageUp asks for the older page, as a user presses it.
                await _send(pipe, "\x1b[5~")
                try:
                    await _wait_until(
                        lambda: oldest_resident() != oldest,
                        what="older child page after PageUp at the top",
                    )
                except AssertionError as exc:
                    raise AssertionError(
                        "child-paging: PageUp at the top stopped loading older rows "
                        f"(can_load_older={pager.can_load_older})"
                    ) from exc

            try:
                for _page in range(5):
                    await page_up_until_older_loads()
                assert pager.can_load_newer, (
                    "child-paging: after five older loads the newest page came back "
                    "(the scrolled view jumped back to the newest window)"
                )
                await _terminal_text(app)
                before_tick = child_place()
                ticked_at = navigation._last_refresh_at
                await _wait_until(
                    lambda: navigation._last_refresh_at > ticked_at,
                    what="a real child refresh tick",
                )
                await navigation.wait_for_publication()
                assert child_place() == before_tick, (
                    "child-paging: a refresh tick moved the scrolled child view "
                    f"before={before_tick!r} after={child_place()!r}"
                )
                await page_up_until_older_loads()
                assert pager.can_load_newer, (
                    "child-paging: paging older after a refresh tick jumped to the newest window"
                )
            except AssertionError as exc:
                failures.append(str(exc))

            # ux r5 M7: after older loads, park on a separator row, leave via the
            # picker, and come back to the same rows.
            try:
                rows = await _scroll_to_separator(app, pipe)
                await _leave_via_picker(app, pipe)
                await _enter_child(app, pipe)
                await _assert_child_keeps_place(app, rows, "older loads, picker")
            except AssertionError as exc:
                failures.append(str(exc))

            await _send(pipe, "\x06")
            await _wait_until(
                lambda: app._active_finder.finder_active,
                what="focused child finder",
            )
            await _send(pipe, "Henry")
            await _wait_until(
                lambda: app._agent_navigation.transcript_control.search_task is not None,
                what="focused child history scan",
            )
            search_task = app._agent_navigation.transcript_control.search_task
            assert search_task is not None
            # A full scan of the 23 MiB fixture child can pass 10 s on a loaded CI runner.
            await await_or_fail(search_task, timeout=90, what="focused child history scan")
            try:
                await _wait_until(
                    lambda: (
                        (state := app._agent_navigation.transcript_control.transcript.finder_state())
                        is not None
                        and state.complete
                    ),
                    what="terminal focused child finder state",
                )
                selected = app._agent_navigation.transcript_control.search_results[
                    app._agent_navigation.transcript_control.search_index
                ]
                await _wait_until(
                    lambda: VISIBLE_PROMPT in _screen_text(app),
                    what="selected child search result paint",
                )
                rendered = _screen_text(app)
                assert selected.entry_id.endswith("1"), (
                    "child-search: seq 1 is not the selected visible Henry match"
                )
                assert VISIBLE_PROMPT in rendered, (
                    "child-search: seq 1 prompt is not on the rendered terminal screen"
                )
                assert CHILD_PROMPT_END in rendered, (
                    "child-long-message: the end of a long child message was cut"
                )
            except (AssertionError, IndexError) as exc:
                failures.append(str(exc))

            await _wait_until(
                lambda: VISIBLE_PROMPT in _screen_text(app),
                what="visible search result before finder close key",
            )
            await _send(pipe, "\x03")
            await _wait_until(
                lambda: not app._active_finder.finder_active,
                what="finder close",
            )
            await _wait_until(
                lambda: not app._active_finder.finder_active,
                what="visible closed finder before escape key",
            )
            await _send(pipe, "\x1b")
            await _wait_until(
                lambda: not app._viewed_transcript().search_active,
                what="transcript search close",
            )
            await _click_composer(app, pipe)
            await _wait_until(
                lambda: session.layout.has_focus(session.default_buffer),
                what="child composer focus from terminal click",
            )
            await _wait_until(
                lambda: session.layout.has_focus(session.default_buffer),
                what="visible child composer before clear key",
            )
            await _send(pipe, "\x15")
            await _wait_until(
                lambda: not session.default_buffer.text,
                what="empty child composer",
            )
            await _wait_until(
                lambda: session.layout.has_focus(session.default_buffer)
                and not session.default_buffer.text,
                what="visible empty composer before paste",
            )
            await _send(pipe, "\x1b[200~draft-child-ux1309\x1b[201~")
            await _wait_until(
                lambda: session.default_buffer.text == "draft-child-ux1309",
                what="typed child draft",
            )
            if (
                session.app.editing_mode is EditingMode.VI
                and session.app.vi_state.input_mode is not InputMode.INSERT
            ):
                await _send(pipe, "i")
                await _wait_until(
                    lambda: session.app.vi_state.input_mode is InputMode.INSERT,
                    what="vi insert mode for prompt history",
                )
            await _wait_until(
                lambda: session.default_buffer.text == "draft-child-ux1309",
                what="visible child draft before history-up key",
            )
            await _send(pipe, "\x1b[A")
            try:
                await _wait_until(
                    lambda: session.default_buffer.text == CHILD_PROMPT,
                    what="old child prompt in composer",
                )
                assert session.default_buffer.text == CHILD_PROMPT, (
                    "child-prompt-history: Up did not restore the exact old child prompt"
                )
            except AssertionError as exc:
                failures.append(
                    f"{exc}; composer={session.default_buffer.text[:80]!r} "
                    f"length={len(session.default_buffer.text)}"
                )

            control = app._agent_navigation.transcript_control
            child_path = app._agent_navigation.current_path
            child_transcript = control.transcript
            prior_child_anchor = child_transcript.durable_scroll_anchor
            await _wait_until(
                lambda: (
                    session.default_buffer.text == CHILD_PROMPT
                    and bool(child_transcript.units)
                ),
                what="visible selected child prompt and transcript before PageUp",
            )
            page_up = app._page_history_up
            page_up_handled = False
            page_up_drawn = asyncio.Event()

            def mark_page_up():
                nonlocal page_up_handled
                page_up()
                page_up_handled = True

            def after_page_up_frame(_):
                if page_up_handled:
                    page_up_drawn.set()

            # A redraw of the taller composer can move the tail anchor before PageUp.
            with monkeypatch.context() as patch:
                # test-contract: seam observe key handling without changing the scroll
                patch.setattr(app, "_page_history_up", mark_page_up)
                session.app.after_render += after_page_up_frame
                try:
                    pipe.send_text("\x1b[5~")
                    await await_or_fail(page_up_drawn.wait(), what="drawn child PageUp")
                finally:
                    session.app.after_render -= after_page_up_frame
            scrolled_rows = (await _child_rows(app))[:3]
            scrolled_anchor = child_transcript.durable_scroll_anchor
            assert scrolled_anchor is not None and scrolled_anchor != prior_child_anchor

            await _return_to_root(app, pipe)
            try:
                parked = control._saved_view(child_path)
                assert parked is not None and parked.anchor == scrolled_anchor, (
                    "child-park: durable anchor changed between drawn PageUp and park; "
                    f"scrolled={scrolled_anchor!r} parked={parked!r}"
                )
                await _wait_until(
                    lambda: bool(app._transcript.units),
                    what="restored root transcript",
                )
                after = Text.from_ansi(app._transcript.render(120)).plain
                assert app._transcript.durable_scroll_anchor == root_anchor, (
                    "root-anchor-return: durable complex-card anchor changed after child visit"
                )
                assert ROOT_MARKER in after, (
                    "root-anchor-return: complex root marker is not in the restored rendered widget"
                )
                anchor_before_reentry = child_transcript.durable_scroll_anchor
                await _enter_child(app, pipe)
                anchor_after_reentry = child_transcript.durable_scroll_anchor
                await _wait_until(
                    lambda: not app._agent_navigation.transcript_control.transition_pending(),
                    what="published child re-entry",
                )
                restored_rows = (await _child_rows(app))[:3]
                restored_anchor = child_transcript.durable_scroll_anchor
                assert restored_anchor == parked.anchor, (
                    "child-return: durable anchor changed; "
                    f"before_pageup={prior_child_anchor!r} "
                    f"parked={parked.anchor!r} "
                    f"before_reentry={anchor_before_reentry!r} "
                    f"after_reentry={anchor_after_reentry!r} "
                    f"at_check={restored_anchor!r}; "
                    f"redraws={redraw_events!r}; "
                    f"screen={_drawn_terminal_text(app)!r}"
                )
                assert restored_rows == scrolled_rows, (
                    "child-return: the drawn top rows changed from the parked view"
                )
                assert app._transcript.units, "child-return: root paint was not retained"
                assert len(app._root_pager.descriptors) <= 4
                assert len(control.history_pager.descriptors) <= 4
                assert session.default_buffer.text == CHILD_PROMPT, (
                    "child-return: selected prompt was not restored"
                )
                await _wait_until(
                    lambda: session.default_buffer.text == CHILD_PROMPT,
                    what="visible restored prompt before history-down key",
                )
                assert (
                    app._agent_navigation.transcript_control.prompt_history.navigating
                ), "child-return: prompt cursor was not restored"
                await _click_composer(app, pipe)
                await _wait_until(
                    lambda: session.layout.has_focus(session.default_buffer),
                    what="visible restored child composer before history-down key",
                )
                await _send(pipe, "\x1b[B")
                await _wait_until(
                    lambda: session.default_buffer.text == "draft-child-ux1309",
                    what="child draft restoration after re-entry",
                )
                assert session.default_buffer.text == "draft-child-ux1309", (
                    "child-return: parked draft was not restored after prompt navigation"
                )
            except AssertionError as exc:
                failures.append(str(exc))

            # ux b2: child ctrl+f finds the old seq-1 prompt and Enter shows it.
            try:
                await _click_composer(app, pipe)
                await _wait_until(
                    lambda: session.layout.has_focus(session.default_buffer),
                    what="child composer before finder key",
                )
                await _send(pipe, "\x06")
                await _wait_until(
                    lambda: app._active_finder.finder_active, what="child finder"
                )
                await _send(pipe, "Henry")
                owner = app._agent_navigation.transcript_control
                await _wait_until(
                    lambda: owner.search_task is not None, what="child history scan"
                )
                search_task = owner.search_task
                assert search_task is not None
                await await_or_fail(search_task, timeout=90, what="child history scan")
                await _wait_until(
                    lambda: (
                        (state := owner.transcript.finder_state()) is not None
                        and state.complete
                        and state.query == "Henry"
                    ),
                    what="terminal child finder state",
                )
                state = owner.transcript.finder_state()
                assert state is not None
                target = next(
                    (
                        index
                        for index, row in enumerate(state.rows)
                        if VISIBLE_PROMPT in row.candidate.text
                    ),
                    None,
                )
                assert target is not None, (
                    "child-search: the old seq-1 prompt has no finder row"
                )
                for _step in range(target):
                    await _send(pipe, "\x1b[B")
                await _wait_until(
                    lambda: (
                        (state := owner.transcript.finder_state()) is not None
                        and state.selected == target
                    ),
                    what="seq-1 finder row selected",
                )
                await _send(pipe, "\r")
                await _wait_until(
                    lambda: not app._active_finder.finder_active,
                    what="child finder closed after Enter",
                )
                await _wait_for_screen(
                    app, VISIBLE_PROMPT, "child-search: Enter on the old seq-1 match"
                )
                await _send(pipe, "\x1b")
            except AssertionError as exc:
                failures.append(str(exc))

            # ux b3 / m2: root ctrl+f reveals an old unloaded row, then n moves.
            await _return_to_root(app, pipe)
            try:
                await _send(pipe, "\x06")
                await _wait_until(
                    lambda: app._active_finder.finder_active, what="root finder"
                )
                await _send(pipe, ROOT_PAIR_MARKER)
                owner = app._agent_navigation.transcript_control
                await _wait_until(
                    lambda: owner.search_task is not None, what="root history scan"
                )
                search_task = owner.search_task
                assert search_task is not None
                await await_or_fail(search_task, timeout=90, what="root history scan")
                await _wait_until(
                    lambda: (
                        (state := app._transcript.finder_state()) is not None
                        and state.complete
                        and state.query == ROOT_PAIR_MARKER
                    ),
                    what="terminal root finder state",
                )
                await _send(pipe, "\r")
                await _wait_until(
                    lambda: not app._active_finder.finder_active,
                    what="root finder closed after Enter",
                )
                await _wait_for_screen(
                    app, "root row 20 ", "root-search: the newest old root match"
                )
                await _send(pipe, "n")
                await _wait_for_screen(
                    app, "root row 10 ", "root-search-next: n to the next old root match"
                )
            except AssertionError as exc:
                failures.append(str(exc))
        except AssertionError as exc:
            # A later step cannot run; keep the failures found before it.
            failures.append(f"journey stopped: {exc}")
        finally:
            first_page_gate.set()
            older_gate.set()
            vars(source).pop("page", None)
            app.request_exit()
            await await_or_fail(run_task, what="real child-view TUI shutdown")

    journey_seconds = perf_counter() - journey_started
    print(
        f"child-view fixture generation: {fixture.generation_seconds:.3f}s; "
        f"real TUI journey: {journey_seconds:.3f}s"
    )
    assert not failures, "real TUI child-view journey failures:\n- " + "\n- ".join(failures)


async def _top_rows_after(app: TUIApp) -> tuple[str, ...]:
    """Draw the child widget at the size of its window; return its top rows."""

    control = app._agent_navigation.transcript_control
    positions = app._active_session.app.renderer._last_screen.visible_windows_to_write_positions
    position = next(
        (position for window, position in positions.items() if window.content is control),
        None,
    )
    if position is None:
        rows = await _child_rows(app)
        return tuple(rows[:3])
    content = control.create_content(position.width, position.height)
    return tuple(
        "".join(fragment[1] for fragment in content.get_line(row)).rstrip()
        for row in range(3)
    )


@pytest.mark.skipif(
    bool(os.environ.get("CI")) and sys.version_info < (3, 14),
    reason="real-TUI sweep runs once in the Python 3.14 PR job",
)
@pytest.mark.parametrize("part", ["reentry", "pages"])
@pytest.mark.asyncio
async def test_child_keeps_every_top_row_across_park_and_reentry(
    child_view_fixture: ChildViewHome, part: str
) -> None:
    """ux r5 M7: for every top row from the last row before the tail up past a
    page boundary, and at the top of history, the parked anchor brings back the
    same rows: through show_pages with the source open at every row, and through
    the real re-entry transition at every 25th row.

    The two parts divide these checks between two apps, so CI can run them on
    two workers: ``reentry`` runs every real re-entry and the top of history,
    ``pages`` runs the show_pages check at every row of the sweep."""

    from zeta.tui.agent_view_state import _anchored_pages

    fixture = child_view_fixture
    store = await asyncio.to_thread(
        ConversationStore, fixture.home / "sessions", session_id=fixture.session_id
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=fixture.home,
    )
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    misses: list[str] = []
    rows_checked = 0
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        run_task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(lambda: session.app.is_running, what="running TUIApp")
            await _wait_until(lambda: bool(app._transcript.units), what="root first paint")
            await _enter_child(app, pipe)
            navigation = app._agent_navigation
            control = navigation.transcript_control
            pager = control.history_pager
            child_path = navigation.current_path
            pages_by_entry: dict[str, tuple[object, ...]] = {}

            async def check(where: str, *, transition: bool) -> None:
                nonlocal rows_checked
                rows_checked += 1
                before = await _top_rows_after(app)
                anchor = control.transcript.durable_scroll_anchor
                if anchor is None:
                    misses.append(f"{where}: no durable anchor while scrolled, top={before!r}")
                    return
                if transition:
                    assert control._park_active_view()
                    control._start_transition(child_path, refresh=False)
                    await _wait_until(
                        lambda: not control.transition_pending(), what="child re-entry"
                    )
                    await navigation.wait_for_publication()
                else:
                    # The re-entry's page load: the anchor's page and the next one
                    # (one read per entry; the rows of an entry share it).
                    if anchor[0] not in pages_by_entry:
                        pages_by_entry.clear()
                        pages_by_entry[anchor[0]] = await _anchored_pages(
                            control._source, anchor
                        )
                    control.show_pages(pages_by_entry[anchor[0]], anchor)
                after = await _top_rows_after(app)
                if after != before:
                    misses.append(f"{where}: before={before!r} after={after!r}")

            async def sweep(*, transition: bool) -> tuple[int, int]:
                """Return the rows scrolled inside the newest page and past its start."""

                control.bottom()
                await _top_rows_after(app)
                newest_page_start = pager.pages[-1].units[0].entry_id
                in_newest_page = past_boundary = 0
                for step in range(3_000):
                    control.scroll(-1)
                    if not transition or step % 25 == 0:
                        await check(f"line {step + 1} above the tail", transition=transition)
                        if misses:
                            return in_newest_page, past_boundary
                    anchor = control.transcript.durable_scroll_anchor
                    # Fixture ids sort by seq: go one screen past the newest page. The
                    # page is the one this part's own entry loaded (941 rows here); the
                    # unsplit test read the pages its last re-entry left (983 rows).
                    if anchor is not None and anchor[0] < newest_page_start:
                        past_boundary += 1
                        if past_boundary == 40:
                            return in_newest_page, past_boundary
                    else:
                        in_newest_page += 1
                raise AssertionError("child-sweep: the sweep never crossed a page boundary")

            if part == "pages":
                # Every row through the page load and paint that the transition ends with.
                in_newest_page, past_boundary = await sweep(transition=False)
                assert misses or (in_newest_page > 0 and past_boundary >= 40), (
                    f"child-sweep (pages): checked {in_newest_page} rows in the newest page "
                    f"and {past_boundary} past its start; expected both sides of it"
                )
            else:
                # Every 25th row through the real re-entry transition.
                await sweep(transition=True)
                assert not misses, (
                    f"child-sweep (transition): {len(misses)} of {rows_checked} top rows "
                    "moved:\n- " + "\n- ".join(misses[:8])
                )

                # The bound counts pages, not latency: each pass waits for the edge
                # load it started, however slow the history worker is (ZETA-593).
                for _load in range(400):
                    if not pager.can_load_older:
                        break
                    oldest = pager.pages[0].units[0].entry_id
                    control.top()
                    await _top_rows_after(app)
                    await _history_loads_settled(what="the older child history page")
                    await navigation.wait_for_publication()
                    if pager.pages[0].units[0].entry_id == oldest:
                        control.scroll(-1)
                assert not pager.can_load_older, "child-sweep: never reached the top of history"
                control.top()
                for step in range(4):
                    await check(f"line {step + 1} of history", transition=step == 0)
                    control.scroll(1)
        finally:
            app.request_exit()
            await await_or_fail(run_task, what="real child-view TUI shutdown")
    print(f"child-sweep: {rows_checked} top rows checked")
    assert not misses, (
        f"child-sweep: {len(misses)} of {rows_checked} top rows moved:\n- "
        + "\n- ".join(misses[:8])
    )


@pytest.mark.asyncio
async def test_child_source_validates_its_log_once_across_reads(
    child_view_fixture: ChildViewHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening a child store validates the whole log; each read only refreshes it."""

    from zeta.tui.transcript import child_history_source

    opened: list[ConversationStore] = []

    class CountingStore(ConversationStore):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)

    # test-contract: seam count store opens behind the source's page reads
    monkeypatch.setattr(child_history_source, "ConversationStore", CountingStore)
    source = child_history_source.ChildLogHistorySource(child_view_fixture.child_path)
    try:
        newest = await source.page()
        older = await source.page(newest.older)
        await source.reveal(older.segments[0].units[0].entry_id)
        await source.search("child", limit=1)
        assert len(opened) == 1, (
            f"child source opened {len(opened)} stores for 4 reads of an unchanged log"
        )
    finally:
        await source.close()
    assert all(store.closed for store in opened), "child source left its store open"


@pytest.mark.asyncio
async def test_child_source_closes_a_store_from_a_read_whose_caller_left(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second cancel lets a read's caller leave while its worker thread still
    holds a store. A later read keeps its own store; when the late thread ends it
    must close its store, not replace the kept one (2 leaked descriptors each)."""

    import threading

    from zeta.protocol.types import Message, MessageRole, TextContent
    from zeta.tui.transcript import child_history_source

    writer = ConversationStore(tmp_path / "agents", session_id="1")
    writer.append_message(Message(MessageRole.ASSISTANT, [TextContent("child reply")]))
    path = writer.session_dir
    writer.close()

    opened: list[ConversationStore] = []

    class CountingStore(ConversationStore):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)

    # test-contract: seam count store opens behind the source's reads
    monkeypatch.setattr(child_history_source, "ConversationStore", CountingStore)
    source = child_history_source.ChildLogHistorySource(path)
    started, release, late_done = threading.Event(), threading.Event(), threading.Event()
    run_sync = source._run_sync

    def tracked_run_sync(operation, *args):
        try:
            return run_sync(operation, *args)
        finally:
            if operation is held_read:
                late_done.set()

    def held_read(store: ConversationStore) -> None:
        started.set()
        release.wait(10)

    # test-contract: seam mark when the held read's worker thread returns
    monkeypatch.setattr(source, "_run_sync", tracked_run_sync)
    late = asyncio.create_task(source._run(held_read))
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 10), 10)
        late.cancel()
        # test-contract: one loop turn so the first cancel reaches the drain
        await asyncio.sleep(0)
        late.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(late, 10)
        await asyncio.wait_for(source.page(), 10)
        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(late_done.wait, 10), 10)
    finally:
        release.set()
        await source.close()
    assert len(opened) == 2, f"expected the late read and the next read to open stores: {opened}"
    leaked = [store for store in opened if not store.closed]
    assert not leaked, f"{len(leaked)} of 2 child stores left open after close"


def test_bounded_text_scans_each_character_a_bounded_number_of_times() -> None:
    """A many-line tool result is split in one pass, not one scan per line."""

    from zeta.tui.agent_view_state import _bounded_text

    scanned = 0

    class CountingText(str):
        def find(self, sub: str, start: int = 0, *rest: int) -> int:  # type: ignore[override]
            nonlocal scanned
            hit = str.find(self, sub, start, *rest)
            scanned += (hit + 1 if hit >= 0 else len(self)) - start
            return hit

    text = CountingText(("\n" + "h" * 99) * 2_000)
    assert _bounded_text(text) == _bounded_text(str(text))
    assert scanned <= 3 * len(text), (
        f"split scanned {scanned} characters of a {len(text)}-character text"
    )


@pytest.mark.parametrize(
    ("text", "lines"),
    [
        ("", [""]),
        ("a\r\nb", ["a", "b"]),
        ("a\rb\nc", ["a", "b", "c"]),
        ("a\n\rb", ["a", "", "b"]),
        ("a\r", ["a"]),
        ("\r\n\r\n", ["", ""]),
        ("a\n\nb\n", ["a", "", "b"]),
    ],
)
def test_text_lines_splits_on_cr_lf_and_crlf(text: str, lines: list[str]) -> None:
    from zeta.tui.agent_view_state import _text_lines

    assert list(_text_lines(text)) == lines


@asynccontextmanager
async def _one_child_tui(tmp_path: Path, *, vim_mode: bool) -> AsyncIterator[tuple[TUIApp, object, list[None]]]:
    """Run the real TUI on a root with one running child; yield a processed-key counter."""

    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        with ConversationStore(store.session_dir / "agents", session_id="1") as child:
            child.start_agent_lifecycle(
                model="offline", handle="root:1", started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="worker 1",
            )
            child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child fixture")]))
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=tmp_path, vim_mode=vim_mode)
        output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
            session = app._make_session()
            run_task = asyncio.create_task(app.run(session))
            try:
                await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
                processed: list[None] = []
                session.app.key_processor.after_key_press += lambda _processor: processed.append(None)
                yield app, pipe, processed
            finally:
                with set_app(session.app):
                    app.request_exit()
                await await_or_fail(run_task, what="one-child TUI shutdown")


async def _send_keys(pipe, processed: list[None], data: str, count: int) -> None:
    """Send keys and return once the key processor has handled ``count`` of them."""

    target = len(processed) + count
    await _send(pipe, data)
    await _wait_until(lambda: len(processed) >= target, what=f"processed keys {data!r}")


@pytest.mark.asyncio
@pytest.mark.parametrize("view", ["child", "root"])
async def test_emacs_escape_acts_at_once_and_keeps_the_next_typed_key(
    tmp_path: Path, view: str,
) -> None:
    async with _one_child_tui(tmp_path, vim_mode=False) as (app, pipe, processed):
        session = app._active_session
        buffer = session.default_buffer
        navigation = app._agent_navigation
        if view == "child":
            await _enter_child(app, pipe, child_id="1")
            await _send_keys(pipe, processed, "/\x7f", 2)
            assert session.layout.has_focus(buffer) and not buffer.text
            exits: list[None] = []
            exit_navigation = navigation.exit_navigation
            navigation.exit_navigation = lambda: (exits.append(None), exit_navigation())[-1]
        # Escape typed on its own, then "/help" as new keys, as a person types them.
        await _send_keys(pipe, processed, "\x1b", 1)
        if view == "child":
            assert exits == [None], "emacs Escape in the child composer must leave at once, not wait as a meta prefix"
            await _wait_until(lambda: not navigation.child_view_active, what="root view after Escape")
            await navigation.wait_for_publication()
        await _send_keys(pipe, processed, "/help", 5)
        assert buffer.text == "/help", f"the key typed after Escape was lost: {buffer.text!r}"
        # A terminal Alt chord (Escape and the key in one read) still runs its emacs command.
        buffer.text = "ab cd"
        await _send_keys(pipe, processed, "\x1bb", 2)
        assert buffer.cursor_position == 3, "Alt+b must still move back one word"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("vim_mode", "keys", "typed"),
    [(False, "ax", "ax"), (False, "xa", "xa"), (True, "ax", "x"), (True, "xa", "xa")],
    ids=("emacs-a", "emacs-x", "vim-a", "vim-x"),
)
async def test_child_transcript_types_unbound_printable_keys_into_the_composer(
    tmp_path: Path, vim_mode: bool, keys: str, typed: str,
) -> None:
    async with _one_child_tui(tmp_path, vim_mode=vim_mode) as (app, pipe, processed):
        session = app._active_session
        await _enter_child(app, pipe, child_id="1")
        assert app._agent_navigation.child_view_focused()
        await _send_keys(pipe, processed, keys, len(keys))
        assert session.layout.has_focus(session.default_buffer)
        assert session.default_buffer.text == typed, "a printable key typed in the child transcript was dropped"


@pytest.mark.asyncio
async def test_agent_list_enter_on_the_current_row_returns_to_the_composer(tmp_path: Path) -> None:
    async with _one_child_tui(tmp_path, vim_mode=False) as (app, pipe, processed):
        session = app._active_session
        buffer = session.default_buffer
        navigation = app._agent_navigation
        await _wait_until(lambda: bool(navigation.entries), what="agent list rows")
        await _wait_until(app.composer_can_focus_agent_list, what="composer ready for the agent list")
        await _send_keys(pipe, processed, "\x1b[B", 1)
        assert navigation.list_focused()
        assert navigation.entries[navigation.selected_index].path.name == "1", "first Down must land on the first child"
        await _send_keys(pipe, processed, "\x1b[A", 1)
        assert navigation.entries[navigation.selected_index].path == navigation.root_path
        await _send_keys(pipe, processed, "\r", 1)
        assert session.layout.has_focus(buffer), "Enter on the main row at root must return to the composer"
        await _send_keys(pipe, processed, "q", 1)
        assert buffer.text == "q"


@pytest.mark.asyncio
async def test_agent_list_down_from_the_composer_always_lands_on_the_first_child(tmp_path: Path) -> None:
    async with _one_child_tui(tmp_path, vim_mode=False) as (app, pipe, processed):
        session = app._active_session
        buffer = session.default_buffer
        navigation = app._agent_navigation
        await _wait_until(lambda: bool(navigation.entries), what="agent list rows")
        await _wait_until(app.composer_can_focus_agent_list, what="composer ready for the agent list")
        await _send_keys(pipe, processed, "\x1b[B\x1b[A", 2)
        assert navigation.entries[navigation.selected_index].path == navigation.root_path
        await _send_keys(pipe, processed, "\x1b", 1)
        assert session.layout.has_focus(buffer)
        await _send_keys(pipe, processed, "\x1b[B", 1)
        assert navigation.entries[navigation.selected_index].path.name == "1", "Down must land on the first child every time"
        await _send_keys(pipe, processed, "w", 1)
        assert session.layout.has_focus(buffer) and buffer.text == "w", "a letter typed in the agent list was dropped"


@pytest.mark.asyncio
@pytest.mark.parametrize("block_watch", [False, True])
async def test_child_status_bar_shows_parked_count_without_parking_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block_watch: bool,
) -> None:
    from zeta.agent.presets import GENERAL_PRESET, AgentPreset
    from zeta.skills.agent_catalog import AgentCatalog

    home = initialize_storage_home(tmp_path)
    preset = AgentPreset("parker", None, "Wait on owned work.", "park test", accepts_follow_ups=True, explicit_finish=True)
    owner_turns = [
        ScriptedTurn(tool_calls=[ToolCall("owned", "agent", {
            "prompt": "owned work", "description": "active child", "background": True,
        })]),
        ScriptedTurn(content=[TextContent("waiting")]),
    ]
    if block_watch:
        owner_turns.append(ScriptedTurn(content=[TextContent("follow-up ok")]))
        owner_turns.append(ScriptedTurn(content=[TextContent("watch resumed")]))
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[ToolCall("owner", "agent", {
            "prompt": "owner work", "description": "parked owner", "background": True, "preset": "parker",
        })]), ScriptedTurn(content=[TextContent("delegated")])],
        {
            "owner work": owner_turns,
            "owned work": [ScriptedTurn(content=[TextContent("done")])],
        },
        parent_prompt="start work", gated_child_prompts={"owned work"}, parent_waits_for_children=False,
    )
    opened = await asyncio.to_thread(SessionManager(home).create, provider="claude", model="claude-haiku-4-5", cwd=tmp_path)
    loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty(), agent_catalog=AgentCatalog((GENERAL_PRESET, preset)))
    loop.explicit_finish = True
    app = TUIApp(loop, provider="claude", model="claude-haiku-4-5", zeta_home=home)
    output = Vt100_Output(StringIO(), lambda: Size(rows=42, columns=120), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        session = app._make_session()
        task = asyncio.create_task(app.run(session))
        try:
            await _wait_until(lambda: session.app.is_running and app.interaction_ready(), what="ready TUI")
            assert app._submit_input("start work")
            await _wait_for_screen(app, "delegated", "parent reply")
            await await_or_fail(backend.child_started["owned work"].wait(), what="owned work in flight")
            await _enter_child(app, pipe, child_id="1")
            await _wait_for_screen(app, "parked on 1 item", "child parked status")
            bar = (await _terminal_text(app)).splitlines()[-1]
            assert "parked on 1 item" in bar, bar
            assert "parent: parked" not in bar, bar
            if block_watch:
                from dataclasses import replace
                from threading import get_ident
                from types import SimpleNamespace

                from tests.test_watch_authority import ATTEMPT, RUN_GRANT, Provider
                from tests.test_watch_reader_surfaces import install_offline_grant
                from zeta.agent.pending_delivery import send_to_run
                from zeta.core.store._async_writes import _ChildSuspensionCommand
                from zeta.protocol.types import MessageOrigin
                from zeta.server.handlers.watch import watch as serve_watch
                from zeta.watch.effects import WatchEffects
                from zeta.watch.ledger import new_operation_id
                from zeta.watch.service import WatchService

                run_id = app._agent_navigation.child_instance_id()
                child = loop._background_owner.loop_for_run(run_id)
                assert child is not None and child._runtime_watches is not None
                runtime = child._runtime_watches
                dispatch = runtime.flow.watch_dispatch
                assert dispatch is not None and runtime.service is not None
                provider = Provider(RUN_GRANT)
                effects = WatchEffects(lambda owner, selector: (
                    provider.issuer if (owner, selector) == (dispatch.owner, ATTEMPT) else None
                ))
                authorized = replace(runtime.service, effects=effects)
                # test-contract: enter through the existing protected watch-side hooks with a mock provider.
                monkeypatch.setattr(dispatch, "prepare", authorized.prepare)
                revoked = install_offline_grant(monkeypatch)
                child.set_token_budget(1)
                spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
                evidence = {
                    **spec, "head_sha": "a" * 40, "conclusion": "failure", "first_failing_test": "unavailable",
                    "jobs": [{"job_id": 40, "name": "job 40", "conclusion": "failure"}],
                }

                def settled_watch():
                    [row] = authorized.register(new_operation_id(), spec)
                    with dispatch.owner.open(dispatch.lease) as ledger:
                        assert ledger.settle(row, evidence)
                    return row.watch_id

                watch_id = await asyncio.to_thread(settled_watch)
                calls_before = backend.child_calls["owner work"]
                await dispatch.reconcile()
                await _wait_for_screen(app, "watch_no_capacity", "viewed child watch action card")
                assert "job 40" not in await _terminal_text(app)
                assert child.store.agent_lifecycle().get("current_step") != "watch_no_capacity"
                assert loop._background_owner.loop_for_run(run_id) is child
                controller = SimpleNamespace(runtime=SimpleNamespace(loop=loop, session_id=opened.metadata.session_id))
                projection = await serve_watch(None, None, {"action": "list", "child_run_id": run_id}, controller)
                assert projection == {"watches": [{"watch_id": watch_id, "state": "watch_no_capacity",
                    "spec": spec, "result": evidence}]}
                await dispatch.reconcile()
                assert not dispatch.ready and backend.child_calls["owner work"] == calls_before

                # Unrelated follow-up overwrites transient step/state, yet durable watch refusal stays visible.
                child.set_token_budget(32_000)
                await send_to_run(
                    loop.store, run_id, "status check",
                    owner=loop._background_owner, channel=loop._background_owner.conversation_channel,
                    origin=MessageOrigin.USER,
                )
                await _wait_for_screen(app, "follow-up ok", "unrelated child follow-up")
                await _wait_until(
                    lambda: (child.store.agent_lifecycle() or {}).get("state") in {"idle", "parked"},
                    what="child settled after unrelated follow-up",
                )
                await _wait_for_screen(app, "watch_no_capacity", "durable watch card after unrelated follow-up")
                assert child.store.agent_lifecycle().get("current_step") != "watch_no_capacity"

                # Suspension changes lifecycle state/step to suspended, yet durable watch refusal stays visible.
                suspended = await child.store._commit_storage_command(_ChildSuspensionCommand(reason="normal_exit"))
                assert suspended is not None and suspended["state"] == "suspended"
                session.app.invalidate()
                assert "watch_no_capacity" in await _terminal_text(app)
                await child.store._commit_storage_command(_ChildSuspensionCommand(activate=suspended["suspension_episode"]))

                # Exact viewed owner: root view does not show child's watch card; child view still does.
                await _return_to_root(app, pipe)
                assert "watch_no_capacity" not in await _terminal_text(app)
                await _enter_child(app, pipe, child_id="1")
                await _wait_for_screen(app, "watch_no_capacity", "viewed child watch card after returning")

                # Missing access hides status and never leaks result.
                revoked.set()
                app._schedule_watch_projection_refresh()
                await _wait_until(
                    lambda: "watch_no_capacity" not in _drawn_terminal_text(app),
                    what="unauthorized watch hidden from viewed child",
                )
                assert await serve_watch(None, None, {"action": "list", "child_run_id": run_id}, controller) == {
                    "watches": [],
                }
                assert "job 40" not in await _terminal_text(app)
                revoked.clear()
                app._schedule_watch_projection_refresh()
                await _wait_for_screen(app, "watch_no_capacity", "restored access watch card")

                # UI-loop read uses cached durable projection with zero blocking ledger I/O.
                with monkeypatch.context() as patch:
                    ui = get_ident()
                    project = WatchService.project

                    def no_ui_io(watches, render):
                        assert get_ident() != ui, "UI loop performed blocking watch ledger I/O"
                        return project(watches, render)

                    # test-contract: seam detect blocking projection on the UI loop.
                    patch.setattr(WatchService, "project", no_ui_io)
                    cached_rows = app._viewed_watch_rows()
                    assert cached_rows == tuple(projection["watches"])

                # Exact-run retry delivers the retried watch to the same child and clears the card.
                calls_before_retry = backend.child_calls["owner work"]
                await serve_watch(None, None, {"action": "retry", "child_run_id": run_id, "watch_id": watch_id}, controller)
                await _wait_for_screen(app, "watch resumed", "same child handled the retried watch")
                assert backend.child_calls["owner work"] == calls_before_retry + 1
                assert "watch_no_capacity" not in await _terminal_text(app)
        finally:
            backend.release_children.set()
            app.request_exit()
            await await_or_fail(task, what="parked TUI shutdown")
            opened.store.close()


@pytest.mark.asyncio
async def test_idle_root_agent_list_rereads_only_when_the_agent_tree_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _one_child_tui(tmp_path, vim_mode=False) as (app, _pipe, _processed):
        navigation = app._agent_navigation
        control = navigation.transcript_control
        await _wait_until(lambda: [entry.path.name for entry in navigation.entries] == ["root", "1"], what="agent list rows")
        root_path = navigation.root_path
        now = [agent_card._monotonic() + 100.0]
        # test-contract: complexity the recurring tick is driven by a frozen clock; reads are counted at the prepare and sync seams
        monkeypatch.setattr(agent_card, "_monotonic", lambda: now[0])
        prepares: list[Path] = []
        syncs: list[Path] = []
        prepare = control._prepare_path
        assert prepare is not None
        control._prepare_path = lambda path: (prepares.append(path), prepare(path))[1]
        request_sync = control.request_sync
        monkeypatch.setattr(control, "request_sync", lambda path, *args: (syncs.append(path), request_sync(path, *args))[1])

        async def tick() -> None:
            # One recurring tick: a second has passed since the last refresh.
            now[0] += 1.0
            navigation.refresh()
            await navigation.wait_for_publication()

        await tick()
        prepares.clear()
        syncs.clear()
        for _ in range(5):
            await tick()
        assert syncs == [] and prepares == [], "an idle root re-read its agent tree with no file changed"

        lifecycle = root_path / "agents" / "1" / "agent_lifecycle.json"
        stat = lifecycle.stat()
        os.utime(lifecycle, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        for _ in range(3):
            await tick()
        assert syncs == [root_path] and prepares == [root_path], "a changed lifecycle must re-read the tree exactly once"

        with ConversationStore(root_path / "agents", session_id="2") as second:
            second.start_agent_lifecycle(
                model="offline", handle="root:2", started_at="2026-01-01T00:00:00+00:00",
                depth=1, agent_type="worker", description="worker 2",
            )
        await tick()
        assert [entry.path.name for entry in navigation.entries] == ["root", "1", "2"], "a new child must list within one tick"

        with ConversationStore(root_path / "agents", session_id="1") as first:
            first.finish_agent_lifecycle("completed", final_result="done")
        await tick()
        assert [entry.path.name for entry in navigation.entries] == ["root", "2"], "a finished child must leave the list within one tick"

        now[0] += agent_card._AGENT_RECONCILE_INTERVAL_SECONDS
        syncs.clear()
        await tick()
        assert syncs == [root_path], "an unchanged tree is still re-read once per reconcile interval"
