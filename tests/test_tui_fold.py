"""Per-card fold state through the real transcript widget and replay paths."""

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
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.tui import agent_card
from zeta.tui.checkpoints import HistoryEntryRenderer
from zeta.tui.transcript.paged_history import TUIHistoryUnit
from zeta.tui.transcript.transcript import TranscriptWidget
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


def test_click_folds_one_card_and_the_choice_survives_repaints() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    assert _shown(widget) == [True, True, True]

    body = _row(widget, "out-1")
    assert _click(widget, body) is NotImplemented, "a body click must not fold an open card"
    header = _row(widget, "echo 1")
    assert header > 0 and _click(widget, header) is None
    assert _shown(widget) == [True, False, True]

    # live card -> static stored row, then a second repaint as a page reload
    for _ in range(2):
        _root_repaint(presenter, _entries())
        assert _shown(widget) == [True, False, True]

    _click(widget, _row(widget, "echo 1"))
    assert _shown(widget) == [True, True, True]


def test_replay_without_its_tool_call_keeps_the_fold() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    _click(widget, _row(widget, "echo 1"))
    # The assistant rows with the calls were evicted with an older page.
    _root_repaint(presenter, _entries(with_calls=False))
    assert _shown(widget) == [True, False, True]


def test_child_view_rerender_keeps_the_fold() -> None:
    control = agent_card.AgentTranscriptControl()
    control.presenter.console = Console(file=StringIO(), width=WIDTH)
    pages = (
        SimpleNamespace(units=tuple(TUIHistoryUnit(entry.id, entry) for entry in _entries())),
    )
    control.render_pages(pages)
    widget = control.transcript
    _click(widget, _row(widget, "echo 2"))
    assert _shown(widget) == [True, True, False]
    control.render_pages(pages)
    assert _shown(widget) == [True, True, False]


def test_keyboard_toggles_the_lowest_card_on_screen_and_all_cards() -> None:
    presenter = _presenter()
    widget = presenter.transcript
    _live(presenter)
    lines = _plain(widget).splitlines()
    middle_header = next(index for index, line in enumerate(lines) if "echo 1" in line)
    widget.scroll_to_top()
    widget.create_content(WIDTH, middle_header + 1)
    assert widget.toggle_fold_in_view()
    assert _shown(widget) == [True, False, True]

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
