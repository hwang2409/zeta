"""Per-card and per-thought fold state through the real transcript widget and replay paths."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Point
from prompt_toolkit.input import DummyInput
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from zeta.core.store import ConversationStore
from zeta.protocol.types import (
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
from zeta.tui import agent_card
from zeta.tui.cards.base import Fold
from zeta.tui.checkpoints import HistoryEntryRenderer
from zeta.tui.key_bindings import build_key_bindings
from zeta.tui.render import _tool_receipt, render_event, render_thought
from zeta.tui.transcript.paged_history import TUIHistoryUnit
from zeta.tui.transcript.transcript import TranscriptWidget, _StreamingText
from zeta.tui.transcript.transcript_presenter import TranscriptPresenter
from zeta.tui.user import user_message

WIDTH = 60
CALLS = tuple(ToolCall(f"call-{n}", "bash", {"command": f"echo {n}"}) for n in range(3))


def _result(call: ToolCall) -> ToolResult:
    n = call.id[-1]
    return ToolResult(call.id, f"out-{n}", structured_content={"stdout": f"out-{n}", "exit_code": 0})


def _entries(*, with_calls: bool = True) -> tuple[SimpleNamespace, ...]:
    entries = []
    for call in CALLS:
        if with_calls:
            message = Message(MessageRole.ASSISTANT, [ToolUseContent(call)])
            entries.append(SimpleNamespace(type="message", id=f"a-{call.id}", message=message))
        message = Message(MessageRole.TOOL_RESULT, [], tool_result=_result(call))
        entries.append(SimpleNamespace(type="message", id=f"r-{call.id}", message=message))
    return tuple(entries)


def _presenter() -> TranscriptPresenter:
    widget = TranscriptWidget()
    console = Console(file=StringIO(), width=WIDTH)
    return TranscriptPresenter(widget, console, lambda: True, widget.append)


def _live(presenter: TranscriptPresenter) -> None:
    for call in CALLS:
        presenter.handle_tool_event(
            StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False
        )
        end = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=_result(call))
        presenter.handle_tool_event(end, aborted=False)


def _root_repaint(presenter: TranscriptPresenter, entries: tuple[SimpleNamespace, ...]) -> None:
    """Rebuild the transcript the way the root pager repaints stored rows."""

    presenter.clear()
    renderer = HistoryEntryRenderer(
        entries,
        presenter=presenter,
        print_unit=presenter.print_unit,
        print_user=lambda message: None,
        print_system=lambda text: None,
        provider=None,
        offer_retry=False,
    )
    for entry in entries:
        renderer.render(entry)


def _plain(widget: TranscriptWidget) -> str:
    return Text.from_ansi(widget.render(WIDTH)).plain


def _shown(widget: TranscriptWidget) -> list[bool]:
    plain = _plain(widget)
    return [f"out-{n}" in plain for n in range(3)]


def test_click_opens_one_card_and_the_choice_survives_repaints() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    assert _shown(widget) == [False, False, False], "finished successful cards start folded"

    assert _paint_clicks(widget)("echo 1") is None
    assert _shown(widget) == [False, True, False]
    assert _paint_clicks(widget)("out-1") is NotImplemented, "a body click must not fold an open card"

    # live card -> static stored row, then a second repaint as a page reload
    for _ in range(2):
        _root_repaint(presenter, _entries())
        assert _shown(widget) == [False, True, False]

    _paint_clicks(widget)("echo 1")
    assert _shown(widget) == [False, False, False]


def test_replay_without_its_tool_call_keeps_the_fold() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    _paint_clicks(widget)("echo 1")
    # The assistant rows with the calls were evicted with an older page.
    _root_repaint(presenter, _entries(with_calls=False))
    assert _shown(widget) == [False, True, False]


def test_child_view_rerender_keeps_the_fold() -> None:
    control = agent_card.AgentTranscriptControl()
    control.presenter.console = Console(file=StringIO(), width=WIDTH)
    pages = (
        SimpleNamespace(units=tuple(TUIHistoryUnit(entry.id, entry) for entry in _entries())),
    )
    control.render_pages(pages)
    widget = control.transcript
    _paint_clicks(widget)("echo 2")
    assert _shown(widget) == [False, False, True]
    control.render_pages(pages)
    assert _shown(widget) == [False, False, True]


def test_keyboard_toggles_the_lowest_card_on_screen_and_all_cards() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    lines = _plain(widget).splitlines()
    middle_header = next(index for index, line in enumerate(lines) if "echo 1" in line)
    widget.scroll_to_top()
    widget.create_content(WIDTH, middle_header + 1)
    assert widget.toggle_fold_in_view()
    assert _shown(widget) == [False, True, False]

    assert widget.toggle_all_folds()
    assert _shown(widget) == [True, True, True]
    assert widget.toggle_all_folds()
    assert _shown(widget) == [False, False, False]


def test_search_match_in_a_folded_card_stays_open_after_search() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    call = ToolCall("code-1", "code", {"script": "const needle = 1;"})
    presenter.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False)
    end = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=ToolResult(call.id, '"ok"'))
    presenter.handle_tool_event(end, aborted=False)
    widget.create_content(WIDTH, 40)
    assert "needle" not in _plain(widget), "code cells start folded"

    widget.begin_search()
    widget.update_search("needle")
    assert "needle" in _plain(widget)
    widget.end_search()
    assert "needle" in _plain(widget)


def test_click_that_opens_a_card_at_the_tail_keeps_following_new_output() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    height = 6
    for opened, fresh in (([False, False, True], "echo fresh"), ([False, False, False], "echo later")):
        assert _paint_clicks(widget, height=40)("echo 2") is None
        assert _shown(widget) == opened
        widget.create_content(WIDTH, height)
        assert widget.follow_tail, "a toggle at the tail must keep following the tail"

        call = ToolCall(fresh, "bash", {"command": fresh})
        presenter.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False)
        content = widget.create_content(WIDTH, height)
        top = widget.vertical_scroll(None)
        screen = ["".join(fragment[1] for fragment in content.get_line(y)) for y in range(top, top + height)]
        assert any(fresh in row for row in screen), "new output must show below the toggled card"


def test_key_on_a_replayed_nested_call_toggles_its_code_cell() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    script = "const needle = 1;"
    cell = ToolCall("cell", "code", {"script": script})
    calls = [{"id": "cell:code:1", "name": "read", "summary": "nested-out", "state": "completed"}]
    result = ToolResult(cell.id, "done", structured_content={"code_mode": {
        "version": 1, "state": "completed", "calls": calls,
    }})
    entries = (
        SimpleNamespace(type="message", id="a", message=Message(MessageRole.ASSISTANT, [ToolUseContent(cell)])),
        SimpleNamespace(type="message", id="r", message=Message(MessageRole.TOOL_RESULT, [], tool_result=result)),
    )
    _root_repaint(presenter, entries)
    lines = _plain(widget).splitlines()
    nested = next(index for index, line in enumerate(lines) if "⏺ read" in line)
    assert script not in _plain(widget), "code cells start folded"
    widget.scroll_to_top()
    widget.create_content(WIDTH, nested + 1)
    assert widget.toggle_fold_in_view()
    assert script in _plain(widget), "the nested row must toggle its code cell"


def test_clicks_do_not_fold_while_search_shows_every_card_open() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    release = _paint_clicks(widget)
    widget.begin_search()
    widget.update_search("echo")
    assert release("echo 1") is NotImplemented
    widget.end_search()
    assert _shown(widget) == [True, False, False], "only the match search stopped on stays open"


def _thought_presenter(*lines: str) -> TranscriptPresenter:
    """Stream a thought into the full-screen widget, as the live turn does."""

    presenter = _presenter()
    for line in lines:
        presenter.append_thinking(line + "\n")
    return presenter


def test_finished_thought_is_one_line_and_a_click_opens_its_trace() -> None:
    presenter = _thought_presenter("plan a", "plan b")
    widget = presenter.transcript
    (streaming,) = widget._units
    assert isinstance(streaming.value, _StreamingText), "a streaming thought keeps the fast path"
    assert _plain(widget).splitlines() == ["plan a", "plan b"], "a streaming thought shows in full"

    presenter.finish_thinking(render_thought("plan a\nplan b", 1.2, key=object()))
    assert _plain(widget).splitlines() == ["✱ thought · 1.2s"]
    assert _paint_clicks(widget)("✱ thought") is None
    assert _plain(widget).splitlines()[:3] == ["✱ thought · 1.2s", "plan a", "plan b"]
    assert _paint_clicks(widget)("plan b") is NotImplemented, "a trace click keeps it open"
    assert _paint_clicks(widget)("✱ thought") is None
    assert _plain(widget).splitlines() == ["✱ thought · 1.2s"]
    widget.create_content(WIDTH, 10)
    assert widget.toggle_fold_in_view(), "the chord opens the thought on screen"
    assert "plan b" in _plain(widget)


def test_redacted_thought_stays_one_line_that_does_not_fold() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    presenter.finish_thinking(render_thought("redacted", 1.25, key=object()))
    assert _plain(widget).splitlines() == ["✱ thought · redacted · 1.2s"]
    assert _paint_clicks(widget)("✱ thought") is NotImplemented
    assert not widget.toggle_fold_in_view()


def test_child_view_thought_is_one_line_and_stays_open_across_rerender() -> None:
    control = agent_card.AgentTranscriptControl()
    control.presenter.console = Console(file=StringIO(), width=WIDTH)
    message = Message(MessageRole.ASSISTANT, [ThinkingContent("child plan"), TextContent("child answer")])
    entry = SimpleNamespace(type="message", id="child-a", message=message)
    pages = (SimpleNamespace(units=(TUIHistoryUnit(entry.id, entry),)),)
    control.render_pages(pages)
    widget = control.transcript
    assert "✱ thought" in _plain(widget).splitlines()
    assert "child plan" not in _plain(widget)

    _paint_clicks(widget)("✱ thought")
    control.render_pages(pages)
    assert "child plan" in _plain(widget), "the open thought must stay open after a re-render"


def test_opening_a_thought_at_the_tail_keeps_following_new_output() -> None:
    presenter = _thought_presenter(*(f"step {n}" for n in range(10)))
    widget = presenter.transcript
    presenter.finish_thinking(render_thought("\n".join(f"step {n}" for n in range(10)), 1.0, key=object()))
    height = 4
    assert _paint_clicks(widget, height)("✱ thought") is None
    widget.create_content(WIDTH, height)
    assert widget.follow_tail, "opening a thought at the tail must keep following the tail"

    presenter.print_unit(Text("fresh answer"))
    content = widget.create_content(WIDTH, height)
    top = widget.vertical_scroll(None)
    screen = ["".join(fragment[1] for fragment in content.get_line(y)) for y in range(top, top + height)]
    assert any("fresh answer" in row for row in screen), "new output must show below the opened thought"


def _finished(call: ToolCall, result: ToolResult, presenter: TranscriptPresenter | None = None) -> TranscriptWidget:
    """Run one tool through the live presenter into the transcript widget."""

    presenter = presenter or _presenter()
    presenter.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False)
    end = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result)
    presenter.handle_tool_event(end, aborted=False)
    return presenter.transcript


CODE_RUN = {"code_mode": {
    "version": 1, "state": "completed", "output_bytes": 5,
    "calls": [{"id": "c:code:1", "name": "read", "summary": "s", "state": "completed"}],
}}


@pytest.mark.parametrize(
    ("call", "result", "line"),
    [
        pytest.param(
            ToolCall("r", "read", {"path": "src/a.py", "offset": 4}), ToolResult("r", "x\ny\nz"),
            "⏺ read src/a.py · lines 5-7", id="read",
        ),
        pytest.param(
            ToolCall("r", "read", {"path": "e.txt"}), ToolResult("r", ""), "⏺ read e.txt · empty", id="read-empty",
        ),
        pytest.param(
            ToolCall("b", "bash", {"command": "cd src\nmake"}),
            ToolResult("b", "ok", structured_content={"exit_code": 0, "stdout": "ok"}),
            "⏺ bash cd src … · exit 0", id="bash",
        ),
        pytest.param(
            ToolCall("x", "exec", {"command": "cargo test"}),
            ToolResult("x", "ok", structured_content={"exit_code": 0}),
            "⏺ exec cargo test · exit 0", id="exec",
        ),
        pytest.param(
            ToolCall("c", "code", {"script": "x"}), ToolResult("c", "done", structured_content=CODE_RUN),
            "⏺ code · 1 calls · emitted 5 bytes", id="code",
        ),
        pytest.param(
            ToolCall("g", "grep", {"pattern": "needle", "path": "src"}), ToolResult("g", "a.py:1:needle\nb.py:2:needle"),
            '⏺ grep "needle" in src · 2 matches', id="grep",
        ),
        pytest.param(
            ToolCall("w", "websearch", {"query": "q"}),
            ToolResult("w", "{}", structured_content={"backend": "codex", "sources": [{"url": "u"}]}),
            '⏺ websearch "q" · codex · 1 results', id="websearch",
        ),
        pytest.param(
            ToolCall("t", "todo", {}),
            ToolResult("t", "todo", structured_content={"counts": {"in_progress": 1, "pending": 2, "completed": 3}}),
            "⏺ todo · 1 active · 2 pending · 3 done", id="todo",
        ),
        pytest.param(
            ToolCall("s", "skill", {"name": "review"}), ToolResult("s", "long prompt"), "⏺ skill review", id="skill",
        ),
        pytest.param(
            ToolCall("f", "fetch", {"url": "https://x"}), ToolResult("f", "body"), "⏺ fetch url=https://x", id="other",
        ),
    ],
)
def test_finished_successful_card_is_one_line_that_opens(call: ToolCall, result: ToolResult, line: str) -> None:
    widget = _finished(call, result)
    assert _plain(widget) == line

    assert _paint_clicks(widget)(line) is None
    assert len(_plain(widget).splitlines()) > 1, "a click opens the full card"


@pytest.mark.parametrize(
    ("call", "result", "shown"),
    [
        pytest.param(ToolCall("e", "fetch", {"url": "x"}), ToolResult("e", "boom", is_error=True), "· error", id="error"),
        pytest.param(
            ToolCall("d", "fetch", {"url": "x"}),
            ToolResult("d", "tool execution denied", is_error=True, structured_content={"error": {"kind": "denied"}}),
            "· denied", id="denied",
        ),
        pytest.param(
            ToolCall("c", "fetch", {"url": "x"}),
            ToolResult("c", "tool execution canceled", is_error=True, is_canceled=True), "· canceled", id="canceled",
        ),
        pytest.param(
            ToolCall("b", "bash", {"command": "false"}),
            ToolResult("b", "boom", structured_content={"exit_code": 1, "stderr": "boom"}), "· exit 1", id="bash-exit-1",
        ),
        pytest.param(
            ToolCall("t", "bash", {"command": "sleep 9"}),
            ToolResult("t", "late", structured_content={"exit_code": None, "timed_out": True}), "· timed out", id="timeout",
        ),
    ],
)
def test_failed_card_renders_in_full_and_does_not_fold(call: ToolCall, result: ToolResult, shown: str) -> None:
    card = render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result))
    assert not isinstance(card, Fold), "a failed card is the card itself, as on main"
    widget = _finished(call, result)
    full = _plain(widget)
    assert shown in full and result.content in full

    assert _paint_clicks(widget)(call.name) is NotImplemented
    widget.create_content(WIDTH, 40)
    assert not widget.toggle_fold_in_view() and not widget.toggle_all_folds()
    assert _plain(widget) == full


@pytest.mark.parametrize("header", [[], ["--- a.py", "+++ a.py", "@@ -0,0 +1,20 @@"]], ids=["bare", "headers"])
def test_long_edit_keeps_a_short_diff_and_a_click_shows_the_whole_card(header: list[str]) -> None:
    diff = "\n".join([*header, *(f"+line {n}" for n in range(20))])
    widget = _finished(ToolCall("e", "edit", {"path": "a.py"}), ToolResult("e", "edited", structured_content={"diff": diff}))
    rows = [row.strip("│ ") for row in _plain(widget).splitlines()]
    # The folded diff shows 8 change rows; header rows do not use that budget.
    end = 12 + len(header)
    assert rows[1:end] == ["edit a.py · diff", *header, *(f"+line {n}" for n in range(8)), "… +12 lines", "structured diff"]

    _paint_clicks(widget)("edit a.py")
    full = _plain(widget)
    # The open card is main's card: the diff up to the shared card line budget.
    shown = 15 - len(header)
    assert all(f"+line {n}" in full for n in range(shown)) and f"… +{20 - shown} diff lines" in full
    assert "… +12 lines" not in full


def test_folded_replace_shows_what_was_removed_and_what_was_written() -> None:
    old = "".join(f"line {n}\n" for n in range(1, 11))
    call = ToolCall("e", "edit", {"path": "notes.txt", "old_string": old, "new_string": old.upper()})
    widget = _finished(call, ToolResult("e", "edited"))
    rows = [row.strip("│ ") for row in _plain(widget).splitlines()]
    # The 8 change rows hold the head of both sides, not 8 removed rows and no written row.
    removed = [f"-line {n}" for n in range(1, 5)]
    added = [f"+LINE {n}" for n in range(1, 5)]
    assert rows[1:12] == ["edit notes.txt · diff", "@@", *removed, *added, "… +12 lines"]


def test_short_edit_is_its_card_and_does_not_fold() -> None:
    call = ToolCall("e", "edit", {"path": "a.py", "old_string": "a\nb\nc", "new_string": "a\nB\nc"})
    result = ToolResult("e", "edited")
    card = render_event(StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result))
    assert not isinstance(card, Fold)
    widget = _finished(call, result)
    assert "+B" in _plain(widget)
    widget.create_content(WIDTH, 40)
    assert not widget.toggle_fold_in_view()


def test_grep_line_is_the_receipt_and_opens_to_its_matches() -> None:
    call = ToolCall("g", "grep", {"pattern": "needle", "path": "src"})
    result = ToolResult("g", "a.py:1:needle\nb.py:2:needle")
    event = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result)
    widget = _finished(call, result)
    assert _plain(widget) == _tool_receipt(event).plain, "the folded line is the receipt main showed"

    _paint_clicks(widget)('grep "needle"')
    assert "b.py:2:needle" in _plain(widget)


def test_opened_cards_keep_main_borders_and_user_padding() -> None:
    presenter = _presenter()
    presenter.print_unit(user_message(Text("inspect the repo")))
    _finished(ToolCall("r1", "read", {"path": "a.py"}), ToolResult("r1", "x = 1\ny = 2"), presenter)
    widget = _finished(
        ToolCall("b1", "bash", {"command": "false"}),
        ToolResult("b1", "boom", is_error=True, structured_content={"exit_code": 1, "stderr": "boom"}),
        presenter,
    )
    assert widget.toggle_all_folds()
    # Captured from origin/main 65d7280bd, where these cards were open by default.
    assert _plain(widget).splitlines() == [
        " " * WIDTH, "inspect the repo" + " " * 44, " " * WIDTH, "",
        "╭" + "─" * 58 + "╮", "│ read a.py · lines 1-2" + " " * 36 + "│",
        "│ x = 1" + " " * 52 + "│", "│ y = 2" + " " * 52 + "│", "╰" + "─" * 58 + "╯", "",
        "╭" + "─" * 58 + "╮", "│ bash false · exit 1" + " " * 38 + "│",
        "│ boom" + " " * 53 + "│", "╰" + "─" * 58 + "╯",
    ]


AGENT = ToolCall("agent-1", "agent", {"prompt": "plan it", "description": "fg planner"})
ANSWER = "the plan has three steps"


def _agent_end(status: str, *, background: bool = False) -> StreamEvent:
    # Only a background agent's terminal event carries its completion notification id.
    result = ToolResult(AGENT.id, "running" if status == "running" else ANSWER,
                        structured_content={"status": status, "turns_used": 2})
    data = {"notification_id": "note-1"} if background else {}
    return StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=AGENT, tool_result=result, data=data)


@pytest.mark.parametrize("full_screen", [True, False])
def test_foreground_agent_answer_stays_visible_live_and_after_replay(full_screen: bool) -> None:
    widget = TranscriptWidget()
    scrollback = StringIO()
    console = Console(file=scrollback, width=WIDTH)
    presenter = TranscriptPresenter(widget, console, lambda: full_screen, widget.append if full_screen else console.print)
    presenter.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=AGENT), aborted=False)
    presenter.handle_tool_event(_agent_end("completed"), aborted=False)
    shown = _plain(widget) if full_screen else scrollback.getvalue()
    assert ANSWER in shown, "a foreground agent's card is the only place its answer shows"

    if full_screen:
        stored = _agent_end("completed")
        entries = (
            SimpleNamespace(type="message", id="a-agent", message=Message(MessageRole.ASSISTANT, [ToolUseContent(AGENT)])),
            SimpleNamespace(type="message", id="r-agent",
                            message=Message(MessageRole.TOOL_RESULT, [], tool_result=stored.tool_result)),
        )
        _root_repaint(presenter, entries)
        assert ANSWER in _plain(widget), "a replayed foreground agent card shows its answer"


def test_open_choice_on_a_running_background_agent_survives_its_finish() -> None:
    for choose_open in (False, True):
        presenter = _presenter()
        widget = presenter.transcript
        presenter.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=AGENT), aborted=False)
        presenter.handle_tool_event(_agent_end("running"), aborted=False)
        if choose_open:
            # Fold the running card, then open it again: the user chose open.
            assert widget.toggle_all_folds() and widget.toggle_all_folds()
        presenter.handle_tool_event(_agent_end("completed", background=True), aborted=False)
        assert (ANSWER in _plain(widget)) is choose_open, "the card folds unless the user chose it open"


def test_a_timed_result_shows_its_duration_live_and_after_reload() -> None:
    timed = ToolResult(
        "call-1", "out-1", structured_content={"stdout": "out-1", "exit_code": 0},
        started_at="2026-12-18T10:00:00.000000+00:00", ended_at="2026-12-18T10:00:01.250000+00:00",
    )
    failed = ToolResult(
        "call-2", "out-2", is_error=True, structured_content={"stdout": "out-2", "exit_code": 1},
        started_at="2026-12-18T10:00:00.000000+00:00", ended_at="2026-12-18T10:01:05.000000+00:00",
    )
    results = {"call-0": _result(CALLS[0]), "call-1": timed, "call-2": failed}
    presenter = _presenter()
    widget = presenter.transcript
    for call in CALLS:
        presenter.handle_tool_event(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False)
        end = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=results[call.id])
        presenter.handle_tool_event(end, aborted=False)
    entries = tuple(
        SimpleNamespace(type="message", id=f"{kind}-{call.id}", message=message)
        for call in CALLS
        for kind, message in (
            ("a", Message(MessageRole.ASSISTANT, [ToolUseContent(call)])),
            ("r", Message(MessageRole.TOOL_RESULT, [], tool_result=results[call.id])),
        )
    )
    for repaint in (False, True):
        if repaint:
            _root_repaint(presenter, entries)
        lines = _plain(widget).splitlines()
        folded = next(line for line in lines if "echo 1" in line)
        assert "1.2s" in folded, "a folded timed card shows its duration on its summary line"
        assert "⏺ bash echo 0 · exit 0" in [line.strip() for line in lines], "an untimed card shows no duration"
        assert "1m05s" in _plain(widget), "an open (failed) timed card shows its duration"
        _paint_clicks(widget)("echo 1")
        assert "1.2s" in _plain(widget) and "out-1" in _plain(widget), "the opened card keeps the duration"
        _paint_clicks(widget)("echo 1")


def _paint_window(window: Window, height: int, *, key_bindings=None):
    app = Application(
        layout=Layout(window), input=DummyInput(), output=DummyOutput(), key_bindings=key_bindings
    )
    screen, handlers = Screen(), MouseHandlers()
    with set_app(app):
        window.write_to_screen(screen, handlers, WritePosition(0, 0, WIDTH, height), "", False, None)
    rows = ["".join(screen.data_buffer[y][x].char for x in range(WIDTH)) for y in range(height)]

    def release(x: int, y: int):
        with set_app(app):
            return handlers.mouse_handlers[y][x](
                MouseEvent(Point(x, y), MouseEventType.MOUSE_UP, MouseButton.UNKNOWN, frozenset())
            )

    return app, rows, release


def _paint_clicks(widget: TranscriptWidget, height: int = 40):
    """Dispatch releases through the Window and row translation of a single paint."""
    _, rows, release = _paint_window(widget.window(), height)

    def release_text(text: str):
        y = next(y for y, row in enumerate(rows) if text in row)
        return release(rows[y].index(text), y)

    return release_text


def _fold(label: str) -> Fold:
    return Fold(label, Text(label), Text(f"{label}\nopen {label}"), default_open=False)


def test_painted_fold_click_after_noop_release() -> None:
    widget = TranscriptWidget()
    widget.append(_fold("offscreen card"))
    for i in range(20):
        widget.append(Text(f"history {i}"))
    widget.append(_fold("visible card"))
    widget.append(Text("plain text"))
    widget.append(_StreamingText(style="", palette_role="body"))

    release = _paint_clicks(widget, 12)
    assert release("plain text") is NotImplemented
    release("visible card")
    assert "open visible card" in _plain(widget), "the second release must open the painted card"
    assert "open offscreen card" not in _plain(widget)


def test_painted_fold_click_after_growth_below_header() -> None:
    widget = TranscriptWidget()
    for i in range(20):
        widget.append(Text(f"history {i}"))
    widget.append(_fold("clicked card"))
    widget.append(_fold("neighbor card"))
    later = widget.append(_fold("growing card"))
    call = ToolCall("worker", "agent", {"description": "worker"})
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    widget.start_tool(call.id, call, render_event(start), start)

    release = _paint_clicks(widget, 12)
    widget.replace(later, Fold("growing card", Text("growing card\nnew row"), Text("full"), False))
    release("clicked card")
    plain = _plain(widget)
    assert "open neighbor card" not in plain, "growth below the click must not open the neighbor"
    assert "open clicked card" in plain


def test_first_cell_of_busy_fold_header_is_not_a_blank_click() -> None:
    widget = TranscriptWidget()
    call = ToolCall("worker", "agent", {"description": "worker"})
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    widget.start_tool(call.id, call, render_event(start), start)
    widget.append(Text("clipped history"))
    widget.append(_fold("top card"))
    widget.append_blank()
    widget.append(Text("bottom row"))

    _, rows, release = _paint_window(widget.window(), 3)
    assert [row.rstrip() for row in rows] == ["top card", "", "bottom row"]
    assert release(0, 1) is NotImplemented
    assert "open top card" not in _plain(widget), "the blank row must not toggle the first card"
    release(0, 0)
    assert "open top card" in _plain(widget), "the mapped first cell must toggle the painted header"


def test_child_transcript_only_toggles_on_a_mapped_release(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    try:
        navigation = agent_card.AgentNavigation(store)
        widget = navigation.transcript_control.transcript
        widget.append(_fold("top card"))
        widget.append_blank()
        widget.append(Text("bottom row"))

        _, rows, release = _paint_window(navigation.transcript_window, 3)
        assert [row.rstrip() for row in rows] == ["top card", "", "bottom row"]
        release(0, 1)
        assert "open top card" not in _plain(widget), "a blank child row must not open the first card"
        release(0, 0)
        assert "open top card" in _plain(widget), "the mapped first cell must open the child card"

        stock_window = Window(navigation.transcript_control, wrap_lines=False)
        _, rows, release = _paint_window(stock_window, 4)
        assert rows[0].rstrip() == "top card"
        release(0, 0)
        assert "open top card" in _plain(widget), "a stock Window release must not reach folding"
    finally:
        store.close()


@pytest.mark.parametrize("open_at_paint", [False, True])
def test_toggle_agent_uses_painted_card_when_another_is_appended(open_at_paint: bool) -> None:
    widget = TranscriptWidget()
    widget.append(Fold("painted", Text("painted card"), Text("painted card\nopen painted card"), open_at_paint))
    bindings = build_key_bindings(
        on_interrupt=lambda: None,
        on_exit=lambda: None,
        on_history_previous=lambda _: None,
        on_history_next=lambda _: None,
        on_toggle_agent=widget.toggle_fold_in_view,
    )
    app, rows, _ = _paint_window(widget.window(), 1, key_bindings=bindings)
    # For the open card, only the body is on screen. It is a key target, not a click target.
    assert rows[0].rstrip() == ("open painted card" if open_at_paint else "painted card")
    widget.append(_fold("unseen card"))
    app.timeoutlen = None
    with set_app(app):
        app.key_processor.feed(KeyPress(Keys.ControlX))
        app.key_processor.feed(KeyPress(Keys.ControlO))
        app.key_processor.process_keys()

    plain = _plain(widget)
    assert ("open painted card" in plain) != open_at_paint, "the key must toggle the painted card"
    assert "open unseen card" not in plain, "the key must not toggle the unpainted card"
