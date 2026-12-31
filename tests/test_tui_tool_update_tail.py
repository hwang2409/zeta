from __future__ import annotations

import io

import pytest
from rich.console import Console
from rich.text import Text

from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.tui.cards import base as cards_base
from zeta.tui.render import render_event
from zeta.tui.transcript import (
    MAX_TOOL_TAIL_CHARS,
    TranscriptPresenter,
    TranscriptWidget,
)

CHUNK = 65_536
WIDTH = 100


def _payloads() -> dict[str, str]:
    line = "x" * 79 + "\n"
    ten_mb = line * (10_000_000 // len(line))
    # The tail cut lands inside a color escape, a \r progress bar, and between a base and its accent.
    colored = "[31mred " + "\x1b[1mbold\x1b[0m " * 400
    ansi = "plain\n" * 20_000 + "\x1b" + colored[:MAX_TOOL_TAIL_CHARS - 1] + "\n"
    progress = "".join(f"\r[{'#' * (i % 40):<40}] {i}%" for i in range(4_000)) + "\rdone\n"
    cjk_tail = "\u0301" + "表示確認テスト" * 800
    cjk = "表示確認テスト" * 20_000 + "e" + cjk_tail[:MAX_TOOL_TAIL_CHARS]
    return {"10mb": ten_mb, "ansi": ansi, "progress": progress, "cjk": cjk}


def _events(output: str) -> tuple[ToolCall, list[StreamEvent], StreamEvent]:
    call = ToolCall("bash-1", "bash", {"command": "big"})
    updates = [
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_UPDATE,
            tool_call=call,
            delta=output[start:start + CHUNK],
            data={"stream": "stdout"},
        )
        for start in range(0, len(output), CHUNK)
    ]
    end = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, output[-10_000:]),
    )
    return call, updates, end


def _expected_widget(call: ToolCall, output: str, last: StreamEvent) -> TranscriptWidget:
    """Main's card: the eager update path fed the unit's bounded tail."""

    widget = TranscriptWidget()
    start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
    widget.start_tool(call.id, call, render_event(start), start)
    tail = StreamEvent(
        StreamEventType.TOOL_EXECUTION_UPDATE,
        tool_call=call,
        delta=output[-MAX_TOOL_TAIL_CHARS:],
        data={"stream": "stdout"},
    )
    widget.update_tool(call.id, render_event(last), tail)
    return widget


@pytest.mark.parametrize("kind", ["10mb", "ansi", "progress", "cjk"])
def test_running_and_finished_card_match_the_tail_render(kind: str) -> None:
    output = _payloads()[kind]
    call, updates, end = _events(output)
    widget = TranscriptWidget()
    console = Console(file=io.StringIO(), width=WIDTH, force_terminal=False)
    presenter = TranscriptPresenter(widget, console, lambda: True, console.print)
    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False
    )
    for update in updates:
        presenter.handle_tool_event(update, aborted=False)
    expected = _expected_widget(call, output, updates[-1])
    for view in (widget, expected):
        view.create_content(WIDTH, 40)
    assert widget.render(WIDTH) == expected.render(WIDTH)
    shown, = widget._tools.values()
    want, = expected._tools.values()
    assert shown.output == want.output == output[-MAX_TOOL_TAIL_CHARS:]
    # Search while running still reads the newest chunk's own render.
    assert isinstance(shown.search_renderable, Text)
    assert shown.search_renderable.plain == want.search_renderable.plain

    presenter.handle_tool_event(end, aborted=False)
    expected.finish_tool(call.id, render_event(end), end)
    assert widget.render(WIDTH) == expected.render(WIDTH)
    # A finished card's search reads the final result, not the last chunk.
    assert _ansi(shown.search_renderable) == _ansi(want.search_renderable)
    assert widget.toggle_fold_in_view() == expected.toggle_fold_in_view()
    assert widget.render(WIDTH) == expected.render(WIDTH)


def _ansi(renderable: object) -> str:
    console = Console(file=io.StringIO(), width=WIDTH, force_terminal=True, color_system="truecolor")
    console.print(renderable)
    return console.file.getvalue()


@pytest.mark.parametrize("kind", ["10mb", "ansi"])
def test_scrollback_tool_region_matches_the_tail_render(kind: str) -> None:
    output = _payloads()[kind]
    call, updates, _end = _events(output)
    console = Console(file=io.StringIO(), width=WIDTH, force_terminal=True, color_system="truecolor")
    presenter = TranscriptPresenter(TranscriptWidget(), console, lambda: False, console.print)
    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False
    )
    try:
        for update in updates:
            presenter.handle_tool_event(update, aborted=False)
        expected = _expected_widget(call, output, updates[-1])
        shown_card, = presenter._tool_region_units.values()
        want_card, = expected._tools.values()
        assert _ansi(shown_card.renderable) == _ansi(want_card.renderable)
    finally:
        presenter.commit_tool_region()


def test_update_render_work_is_bounded_by_the_shown_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    rendered: list[int] = []
    strip = cards_base.strip_terminal_controls

    def counting(value: str) -> str:
        rendered.append(len(value))
        return strip(value)

    # test-contract: seam count the characters each tool update sends to the text renderer.
    monkeypatch.setattr(cards_base, "strip_terminal_controls", counting)
    output = _payloads()["10mb"]
    call, updates, _end = _events(output)
    widget = TranscriptWidget()
    console = Console(file=io.StringIO(), width=WIDTH, force_terminal=False)
    presenter = TranscriptPresenter(widget, console, lambda: True, console.print)
    presenter.handle_tool_event(
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), aborted=False
    )
    rendered.clear()
    for update in updates:
        presenter.handle_tool_event(update, aborted=False)
    assert len(updates) > 100
    assert max(rendered, default=0) <= MAX_TOOL_TAIL_CHARS + 64, (
        f"an update rendered {max(rendered)} characters; the card shows {MAX_TOOL_TAIL_CHARS}"
    )
