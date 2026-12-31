"""The TUI scrolls moved rows instead of repainting them, with stock-equal screens.

Each test renders through prompt-toolkit's real renderer into a VT100 output,
replays the bytes through a small terminal emulator, and compares the emulated
terminal with a stock prompt-toolkit render of the same state.
"""

from __future__ import annotations

import re
from io import StringIO
from random import Random
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.input import DummyInput
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.utils import get_cwidth
from rich.console import Console
from rich.text import Text

from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.tui import hyperlinks
from zeta.tui.cards import agent
from zeta.tui.cards.base import Fold
from zeta.tui.key_bindings import FullScreenPromptSession
from zeta.tui.transcript.transcript import TranscriptWidget
from zeta.tui.transcript.transcript_presenter import TranscriptPresenter

_TOKEN = re.compile(
    r"\x1b\]8;[^;\x1b]*;([^\x1b\x07]*)(?:\x1b\\|\x07)"  # OSC 8 hyperlink
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # other OSC (title)
    r"|\x1b\[([?>=<]?)([0-9;:]*)([ -/]*)([@-~])"  # CSI
    r"|\x1b(.)"  # two-byte escape
    r"|([\x00-\x1f])"  # control
    r"|(.)",  # one printed code point
    re.DOTALL,
)
_IGNORED_PRIVATE = {"?h", "?l", ">m", "?u", ">u"}


class VtScreen:
    """Just enough of a VT100 for prompt-toolkit's output and the scroll path."""

    def __init__(self, width: int, height: int) -> None:
        self.resize(width, height)
        self.x = self.y = 0
        self.sgr, self.link, self.autowrap = "", "", True

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.cells = [[(" ", "", "")] * width for _ in range(height)]
        self.top, self.bottom = 0, height - 1
        self.x = self.y = 0

    def text(self) -> list[str]:
        return ["".join(c for c, _, _ in row) for row in self.cells]

    def _blank(self) -> list[tuple[str, str, str]]:
        return [(" ", self.sgr, "")] * self.width

    def _scroll(self, top: int, bottom: int, up: bool) -> None:
        if up:
            del self.cells[top]
            self.cells.insert(bottom, self._blank())
        else:
            del self.cells[bottom]
            self.cells.insert(top, self._blank())

    def _line_feed(self) -> None:
        if self.y == self.bottom:
            self._scroll(self.top, self.bottom, up=True)
        elif self.y < self.height - 1:
            self.y += 1

    def _put(self, char: str) -> None:
        width = get_cwidth(char)
        if width == 0:
            if self.x > 0:
                c, sgr, link = self.cells[self.y][self.x - 1]
                self.cells[self.y][self.x - 1] = (c + char, sgr, link)
            return
        if self.x + width > self.width:
            if not self.autowrap:
                self.x = self.width - width
            else:
                self.x = 0
                self._line_feed()
        row = self.cells[self.y]
        row[self.x] = (char, self.sgr, self.link)
        if width == 2:
            row[self.x + 1] = ("", self.sgr, self.link)
        self.x = min(self.x + width, self.width if self.autowrap else self.width - 1)

    def _erase(self, y: int, start: int, end: int) -> None:
        self.cells[y][start:end] = [(" ", self.sgr, "")] * (end - start)

    def feed(self, data: str) -> None:
        for m in _TOKEN.finditer(data):
            link, private, params, inter, final, esc, ctrl, char = m.groups()
            if m.group().startswith("\x1b]8;"):
                self.link = link
            elif m.group().startswith("\x1b]"):
                pass
            elif final is not None:
                self._csi(private, params, inter, final)
            elif esc is not None:
                if esc == "M":
                    if self.y == self.top:
                        self._scroll(self.top, self.bottom, up=False)
                    elif self.y > 0:
                        self.y -= 1
                elif esc == "D":
                    self._line_feed()
                else:
                    raise AssertionError(f"unexpected escape ESC {esc!r}")
            elif ctrl is not None:
                if ctrl == "\r":
                    self.x = 0
                elif ctrl == "\n":
                    self._line_feed()
                elif ctrl == "\b":
                    self.x = max(0, self.x - 1)
                elif ctrl != "\x07":
                    raise AssertionError(f"unexpected control {ctrl!r}")
            else:
                self._put(char)

    def _csi(self, private: str, params: str, inter: str, final: str) -> None:
        if inter == " " and final == "q":
            return  # cursor shape
        if private:
            if private + final == "?h" and params == "7":
                self.autowrap = True
            elif private + final == "?l" and params == "7":
                self.autowrap = False
            elif private + final not in _IGNORED_PRIVATE:
                raise AssertionError(f"unexpected CSI {private}{params}{final}")
            return
        assert not inter, f"unexpected CSI intermediate {inter!r}{final}"
        nums = [int(p) if p else 0 for p in params.split(";")] if params else []
        first = nums[0] if nums else 0
        if final == "m":
            if params in ("", "0"):
                self.sgr = ""
            elif params.startswith("0;"):
                self.sgr = params
            else:
                self.sgr = f"{self.sgr};{params}"
        elif final in "Hf":
            row = (nums[0] if nums else 1) or 1
            col = (nums[1] if len(nums) > 1 else 1) or 1
            self.y, self.x = min(row, self.height) - 1, min(col, self.width) - 1
        elif final == "A":
            self.y = max(0, self.y - (first or 1))
        elif final == "B":
            self.y = min(self.height - 1, self.y + (first or 1))
        elif final == "C":
            self.x = min(self.width - 1, self.x + (first or 1))
        elif final == "D":
            self.x = max(0, self.x - (first or 1))
        elif final == "J":
            if first == 0:
                self._erase(self.y, self.x, self.width)
                for y in range(self.y + 1, self.height):
                    self._erase(y, 0, self.width)
            else:
                for y in range(self.height):
                    self._erase(y, 0, self.width)
        elif final == "K":
            start, end = {0: (self.x, self.width), 1: (0, self.x + 1), 2: (0, self.width)}[first]
            self._erase(self.y, start, end)
        elif final == "r":
            top = (nums[0] if nums else 1) or 1
            bottom = (nums[1] if len(nums) > 1 else self.height) or self.height
            if top < bottom <= self.height:
                self.top, self.bottom = top - 1, bottom - 1
            self.x = self.y = 0
        elif final != "n":  # n: cursor position request
            raise AssertionError(f"unexpected CSI {params}{final}")


class Size2:
    """Mutable terminal size, read by the output on each draw."""

    def __init__(self, width: int, height: int) -> None:
        self.size = Size(rows=height, columns=width)

    def __call__(self) -> Size:
        return self.size


class Surface:
    """One transcript painted by one app into one emulated terminal."""

    def __init__(self, width: int, height: int, *, production: bool, lines: list | None = None) -> None:
        self.stream = StringIO()
        self.size = Size2(width, height)
        output = Vt100_Output(self.stream, self.size, term="xterm-256color", enable_cpr=False)
        self.widget = TranscriptWidget()
        self.status = ["ready"]
        if lines is None:
            body = self.widget.window()
        else:
            body = Window(FormattedTextControl(lambda: FormattedText(lines)), wrap_lines=False)
        root = HSplit([
            body,
            Window(FormattedTextControl(lambda: FormattedText([("reverse", f" {self.status[0]} ")])), height=1),
        ])
        hyperlinks.install(output, root)
        if production:
            # The real TUI app, with the output wiring it installs itself.
            session = FullScreenPromptSession(input=DummyInput(), output=output)
            self.app = session.app
            self.app.layout = Layout(root)
        else:
            self.app = Application(layout=Layout(root), full_screen=True, input=DummyInput(), output=output)
        self.presenter = TranscriptPresenter(self.widget, Console(file=StringIO()), lambda: True, self.widget.append)
        self.vt = VtScreen(width, height)
        self.bytes = 0

    def resize(self, width: int, height: int) -> None:
        self.size.size = Size(rows=height, columns=width)
        self.vt.resize(width, height)

    def paint(self) -> list[list[tuple[str, str, str]]]:
        with set_app(self.app):
            self.app.render_counter += 1
            self.app.renderer.render(self.app, self.app.layout)
        data = self.stream.getvalue()
        self.stream.seek(0)
        self.stream.truncate()
        self.bytes += len(data.encode())
        self.vt.feed(data)
        # test-contract: seam every frame must leave the scroll region reset
        assert (self.vt.top, self.vt.bottom) == (0, self.vt.height - 1), "scroll region left set"
        return [row[:] for row in self.vt.cells]

    def wheel(self, up: bool) -> None:
        y = self.size.size.rows // 2
        handler = self.app.renderer.mouse_handlers.mouse_handlers[y][0]
        kind = MouseEventType.SCROLL_UP if up else MouseEventType.SCROLL_DOWN
        with set_app(self.app):
            handler(MouseEvent(Point(0, y), kind, MouseButton.UNKNOWN, frozenset()))


def _same(pair: list[Surface], phase: str) -> None:
    head, stock = (surface.paint() for surface in pair)
    for y, (a, b) in enumerate(zip(head, stock, strict=True)):
        assert a == b, f"{phase}: row {y} differs\nhead : {''.join(c for c, _, _ in a)!r}\nstock: {''.join(c for c, _, _ in b)!r}"


_PROSE = (
    "## notes: café, 界🙂 and e\u0301\n"
    "The queue drains once the reader is ready. See https://example.test/guide?mode=fast "
    "for **details**, or try `status` first.\n\n"
    "- one item\n- two items with `code`\n\n"
    "```python\nprint('hello')\n```\n"
)


@pytest.mark.parametrize("size", [(80, 24), (200, 60), (300, 80)])
def test_scrolled_frames_match_stock_frames(size, monkeypatch):
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: 20.0))
    rng = Random(625)
    pair = [Surface(*size, production=True), Surface(*size, production=False)]
    for i in range(30):
        line = f"history {i}: " + "界🙂 café " * rng.randint(1, 30)
        for s in pair:
            s.widget.append(Text(line))
    _same(pair, "history")

    def stream(text: str, phase: str) -> None:
        offset = 0
        while offset < len(text):
            end = min(len(text), offset + rng.randint(1, 40))
            delta = text[offset:end]
            offset = end
            for s in pair:
                s.presenter.append_assistant(delta)
            _same(pair, f"{phase} at {end}")

    stream(_PROSE * 4, "stream")
    for i in range(6):
        call = ToolCall(f"agent-{i}", "agent", {"description": f"worker {i:02d}"})
        start = StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call)
        for s in pair:
            s.presenter.handle_tool_event(start, aborted=False)
        _same(pair, f"child {i}")
    bash = ToolCall("bash-1", "bash", {"command": "pytest -q"})
    result = ToolResult("bash-1", "\n".join(f"tests/test_{i}.py::case PASSED" for i in range(40)),
                        structured_content={"exit_code": 0})
    for event in (
        StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=bash),
        StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=bash, tool_result=result),
    ):
        for s in pair:
            s.presenter.handle_tool_event(event, aborted=False)
        _same(pair, "tool card")
    for s in pair:
        s.widget.append(Fold("folded card", Text("folded card"), Text("folded card\nopen body\nmore"), False))
    _same(pair, "fold closed")
    for s in pair:
        s.widget.toggle_fold(s.widget._units[-1])
    _same(pair, "fold open")
    for step in range(3):
        for s in pair:
            s.widget.page_up()
        _same(pair, f"page up {step}")
    for step in range(4):
        for s in pair:
            s.wheel(up=step % 2 == 0)
        _same(pair, f"wheel {step}")
    for s in pair:
        s.widget.scroll_to_top()
    _same(pair, "top")
    for s in pair:
        s.widget.page_down()
    _same(pair, "page down")
    for s in pair:
        s.widget.scroll_to_bottom()
    _same(pair, "bottom")
    for s in pair:
        s.status.__setitem__(0, "streaming")
    stream(_PROSE, "stream before resize")
    for s in pair:
        s.resize(size[0] - 10, size[1] - 4)
    stream(_PROSE, "stream after resize")
    for s in pair:
        s.resize(*size)
    stream(_PROSE * 2, "stream after restore")
    head, stock = pair
    assert head.bytes * 2 < stock.bytes, f"head {head.bytes} bytes vs stock {stock.bytes} bytes"


def test_streaming_text_scrolls_instead_of_repainting(monkeypatch):
    """Streaming 200 lines must not resend every transcript row per new line."""

    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: 20.0))
    pair = [Surface(200, 60, production=True), Surface(200, 60, production=False)]
    for i in range(80):
        for s in pair:
            s.widget.append(Text(f"history row {i} " + "x" * 120))
    _same(pair, "history")
    head, stock = pair
    head.bytes = stock.bytes = 0
    for i in range(200):
        line = f"streamed line {i}: the reader drains the queue and reports back\n"
        for s in pair:
            s.presenter.append_assistant(line)
        _same(pair, f"line {i}")
    assert head.bytes * 4 < stock.bytes, f"head {head.bytes} bytes vs stock {stock.bytes} bytes"


_POOL_STYLES = ("", "bold", "bg:#303030", "fg:ansired", "reverse", "underline")


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_random_row_shifts_and_edits_match_stock(seed):
    """Seeded property: any shift of any band, plus edits, paints like stock."""

    rng = Random(seed)
    width, height = rng.randint(8, 60), rng.randint(4, 30)
    # A small pool makes repeated rows common: blank runs, borders, echoes.
    pool = [
        [(rng.choice(_POOL_STYLES), "".join(rng.choice("ab -界é") for _ in range(rng.randint(0, width))))]
        for _ in range(rng.randint(3, 8))
    ] + [[("", "")]]
    rows = [rng.choice(pool) for _ in range(height)]
    lines: list = []
    head = Surface(width, height, production=True, lines=lines)
    stock = Surface(width, height, production=False, lines=lines)

    def show() -> None:
        lines[:] = [fragment for i, row in enumerate(rows) for fragment in ([("", "\n")] if i else []) + row]

    show()
    _same([head, stock], f"seed {seed} first frame")
    for step in range(300):
        top = rng.randrange(height - 1)
        bottom = rng.randrange(top + 1, height)
        k = rng.randint(1, bottom - top)
        band = rows[top:bottom + 1]
        fresh = [rng.choice(pool) for _ in range(k)]
        band = band[k:] + fresh if rng.random() < 0.6 else fresh + band[:-k]
        rows[top:bottom + 1] = band
        for _ in range(rng.randint(0, 2)):
            rows[rng.randrange(height)] = rng.choice(pool)
        show()
        _same([head, stock], f"seed {seed} step {step} band {top}-{bottom} by {k}")
    assert head.bytes < stock.bytes
