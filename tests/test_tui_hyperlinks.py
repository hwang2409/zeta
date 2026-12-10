"""Safety of the OSC 8 hyperlink owner: which targets link, and no link leaks."""

from __future__ import annotations

from io import StringIO

import pytest
from prompt_toolkit.application import Application, set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.style import Style
from rich.text import Text

from tests.support.terminal_links import written_links
from zeta.tui.cards.markdown import render_line
from zeta.tui.hyperlinks import (
    HyperlinkOutput,
    ansi_lines,
    install,
    link_style,
    link_wrapped,
    linkify,
    safe_url,
)
from zeta.tui.hyperlinks import _open as _open_sequence

URL = "https://github.com/hwang2409/zeta/pull/2178/files#diff-" + "0123456789abcdef" * 8


def _link_targets(text: Text) -> list[str]:
    return [
        span.style.link
        for span in text.spans
        if isinstance(span.style, Style) and span.style.link
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("see https://example.com/a_(b)).", ["https://example.com/a_(b)"]),
        ("file:///tmp/report.html", ["file:///tmp/report.html"]),
        # A character outside the URL ends it; the URL before it still links.
        ("https://x.com/a\u3002next", ["https://x.com/a"]),
        ("https://x.com/a|b", ["https://x.com/a"]),
        ("(https://x.com)\u2014next", ["https://x.com"]),
        ("https://x.com/a\uff0cnext", ["https://x.com/a"]),
        ("https://example.com/\x1b]8;;https://evil.test\x1b\\x", []),
        # A dropped URL drops its whole run, so no URL inside it links.
        ("https://a.com/\x1b]8;;https://evil.test x", []),
        # Whitespace controls end a URL like a space does.
        ("https://a.com/x\n", ["https://a.com/x"]),
        ("https://a.com/x\r\nnext", ["https://a.com/x"]),
        ("https://a.com/x\tnext", ["https://a.com/x"]),
        # rich drops BEL from text before it is linked, so no BEL reaches OSC 8.
        ("https://example.com/\x07ring", ["https://example.com/ring"]),
        ("https://example.com/\x9dosc", []),
        ("javascript:alert(1)", []),
        ("ftp://example.com/file", []),
        ("https://example.com/" + "a" * 2048, []),
    ],
)
def test_only_safe_urls_become_links(value: str, expected: list[str]) -> None:
    assert _link_targets(linkify(Text(value))) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/\x1b\\",
        "https://example.com/\x07",
        "https://example.com/\x9c",
        "https://example.com/\u00e9",
        "https://example.com/a b",
        'https://example.com/"',
        "javascript://example.com/%0aalert(1)",
        "data://text/html,x",
        "https://example.com/" + "a" * 2048,
    ],
)
def test_osc8_targets_are_printable_url_ascii(url: str) -> None:
    assert safe_url(url) is None
    assert link_style("body", url) == "body"


def test_markdown_and_rich_output_never_link_an_unsafe_target() -> None:
    assert _link_targets(render_line("[x](javascript:alert(1)) and [y](https://a.test/b)")) == [
        "https://a.test/b",
        "https://a.test/b",
    ]
    forged = "\x1b]8;id=1;javascript:alert(1)\x1b\\x\x1b]8;;\x1b\\"
    assert not any("[link:" in style for style, *_ in ansi_lines(forged)[0])


def _linked_app(lines: list) -> tuple[Application, StringIO]:
    stream = StringIO()
    output = Vt100_Output(stream, lambda: Size(rows=6, columns=40), enable_cpr=False)
    root = HSplit([Window(FormattedTextControl(lambda: lines), wrap_lines=False)])
    install(output, root)
    assert isinstance(output, HyperlinkOutput)
    return Application(layout=Layout(root), output=output, full_screen=True), stream


def _render(app: Application, stream: StringIO) -> str:
    stream.seek(0)
    stream.truncate()
    with set_app(app):
        app.renderer.render(app, app.layout)
    return stream.getvalue()


def test_every_frame_closes_each_link_it_opens() -> None:
    url = "https://example.com/" + "x" * 40
    rows = link_wrapped(url, [url[:38], url[38:]], "")
    counter = ["0"]
    lines: list = []

    def body() -> None:
        lines[:] = [*rows[0], ("", "\n"), *rows[1], ("", f" plain {counter[0]}")]

    body()
    app, stream = _linked_app(lines)
    frames = []
    for value in ("0", "1", "2"):
        counter[0] = value
        body()
        frames.append(_render(app, stream))
    first, *diffs = frames
    assert written_links(first) == {url: url}
    for raw in frames:
        assert raw.count("\x1b]8;id=") == raw.count("\x1b]8;;\x1b\\")
    # The diff frames redraw only the counter, outside the link.
    assert all(written_links(raw) == {} and "\x1b]8;id=" not in raw for raw in diffs)


@pytest.mark.parametrize(
    "operation",
    [
        lambda output: output.cursor_goto(1, 1),
        lambda output: output.cursor_forward(3),
        lambda output: output.erase_down(),
        lambda output: output.erase_end_of_line(),
        lambda output: output.reset_attributes(),
        lambda output: output.quit_alternate_screen(),
        lambda output: output.write("plain cell"),
        lambda output: output.flush(),
    ],
    ids=["cursor", "cursor-forward", "erase-down", "erase-eol", "reset", "exit", "write", "flush"],
)
def test_an_open_link_closes_before_any_other_output(operation) -> None:
    app, stream = _linked_app([(link_style("", URL), "x")])
    output = app.output
    output.track_links(True)
    # A frame stopped after one linked cell, as a failed render leaves it.
    output.write_raw(_open_sequence(URL))
    output.write("x")
    operation(output)
    output.flush()
    raw = stream.getvalue()
    assert raw.index("\x1b]8;;\x1b\\") == raw.index("x") + 1
    assert raw.count("\x1b]8;;\x1b\\") == raw.count("\x1b]8;id=") == 1


def test_suspend_and_exit_leave_no_open_link() -> None:
    app, stream = _linked_app([(link_style("", URL), "link")])
    with set_app(app):
        app.renderer.render(app, app.layout)
        # ctrl+z and exit both reset the renderer before the shell is back.
        app.renderer.reset(leave_alternate_screen=True)
    assert written_links(stream.getvalue()) == {URL: "link"}
