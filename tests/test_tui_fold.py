"""Per-card and per-thought fold state through the real transcript widget and replay paths."""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace

from prompt_toolkit.data_structures import Point
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from rich.console import Console
from rich.text import Text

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
from zeta.tui.checkpoints import HistoryEntryRenderer
from zeta.tui.render import render_thought
from zeta.tui.transcript.paged_history import TUIHistoryUnit
from zeta.tui.transcript.transcript import TranscriptWidget, _StreamingText
from zeta.tui.transcript.transcript_presenter import TranscriptPresenter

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


def _row(widget: TranscriptWidget, text: str, height: int = 40) -> int:
    """Return the content row showing ``text`` in the frame the widget draws."""

    content = widget.create_content(WIDTH, height)
    rows = ["".join(fragment[1] for fragment in content.get_line(y)) for y in range(content.line_count)]
    return next(y for y, row in enumerate(rows) if text in row)


def _click(widget: TranscriptWidget, row: int) -> object:
    # Unknown button: X10/urxvt encodings report a release without one.
    return widget.mouse_handler(
        MouseEvent(Point(4, row), MouseEventType.MOUSE_UP, MouseButton.UNKNOWN, frozenset())
    )


def _shown(widget: TranscriptWidget) -> list[bool]:
    plain = _plain(widget)
    return [f"out-{n}" in plain for n in range(3)]


def test_click_opens_one_card_and_the_choice_survives_repaints() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    assert _shown(widget) == [False, False, False], "finished successful cards start folded"

    summary = _row(widget, "echo 1")
    assert summary > 0 and _click(widget, summary) is None
    assert _shown(widget) == [False, True, False]
    body = _row(widget, "out-1")
    assert _click(widget, body) is NotImplemented, "a body click must not fold an open card"

    # live card -> static stored row, then a second repaint as a page reload
    for _ in range(2):
        _root_repaint(presenter, _entries())
        assert _shown(widget) == [False, True, False]

    _click(widget, _row(widget, "echo 1"))
    assert _shown(widget) == [False, False, False]


def test_replay_without_its_tool_call_keeps_the_fold() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    _click(widget, _row(widget, "echo 1"))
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
    _click(widget, _row(widget, "echo 2"))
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
        assert _click(widget, _row(widget, "echo 2", height)) is None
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
    header = _row(widget, "echo 1")
    widget.begin_search()
    widget.update_search("echo")
    assert _click(widget, header) is NotImplemented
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
    assert _click(widget, _row(widget, "✱ thought")) is None
    assert _plain(widget).splitlines()[:3] == ["✱ thought · 1.2s", "plan a", "plan b"]
    assert _click(widget, _row(widget, "plan b")) is NotImplemented, "a trace click keeps it open"
    assert _click(widget, _row(widget, "✱ thought")) is None
    assert _plain(widget).splitlines() == ["✱ thought · 1.2s"]
    widget.create_content(WIDTH, 10)
    assert widget.toggle_fold_in_view(), "the chord opens the thought on screen"
    assert "plan b" in _plain(widget)


def test_redacted_thought_stays_one_line_that_does_not_fold() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    presenter.finish_thinking(render_thought("redacted", 1.25, key=object()))
    assert _plain(widget).splitlines() == ["✱ thought · redacted · 1.2s"]
    assert _click(widget, 0) is NotImplemented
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

    _click(widget, _row(widget, "✱ thought"))
    control.render_pages(pages)
    assert "child plan" in _plain(widget), "the open thought must stay open after a re-render"


def test_opening_a_thought_at_the_tail_keeps_following_new_output() -> None:
    presenter = _thought_presenter(*(f"step {n}" for n in range(10)))
    widget = presenter.transcript
    presenter.finish_thinking(render_thought("\n".join(f"step {n}" for n in range(10)), 1.0, key=object()))
    height = 4
    widget.create_content(WIDTH, height)
    assert _click(widget, _row(widget, "✱ thought", height)) is None
    widget.create_content(WIDTH, height)
    assert widget.follow_tail, "opening a thought at the tail must keep following the tail"

    presenter.print_unit(Text("fresh answer"))
    content = widget.create_content(WIDTH, height)
    top = widget.vertical_scroll(None)
    screen = ["".join(fragment[1] for fragment in content.get_line(y)) for y in range(top, top + height)]
    assert any("fresh answer" in row for row in screen), "new output must show below the opened thought"
