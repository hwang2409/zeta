"""Clickable URLs in the full-screen TUI (OSC 8 terminal hyperlinks).

The TUI paints every visual row on its own, so a URL wider than its row is
cut into separate terminal rows and the terminal's own URL detection sees
pieces. OSC 8 marks each cell with its target, so a wrapped URL stays one
link. This module is the one owner of that path:

1. :func:`linkify` marks URLs in a rich ``Text``; rich keeps the link through
   its own wrap and emits OSC 8 on each wrapped segment.
2. :func:`ansi_lines` turns rich's ANSI output into prompt-toolkit fragment
   lines and carries each link as a ``[link:<url>]`` style token. The token is
   ignored by prompt-toolkit styles, so fragment text, width, and search stay
   unchanged. :func:`link_wrapped` gives prompt-toolkit-only rows the token.
3. :class:`LinkedRoot` declares the link on every final screen cell after all
   floats are drawn, and :class:`HyperlinkOutput` turns those declarations
   into one open/close pair per run of written cells. Any other output
   operation closes an open link, so no link reaches cells it does not own.

URLs come from model and tool output, so only http, https, and file URLs made
of printable URL characters reach the terminal; anything else stays plain text.
"""

from __future__ import annotations

import re
import sys
import zlib
from collections.abc import Sequence

from prompt_toolkit.application import get_app
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.layout.containers import HSplit
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.output import Output
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.style import Style
from rich.text import Text

MAX_URL_LENGTH = 2048
# RFC 3986 characters only: no space, control, quote, backslash, or non-ASCII.
_URL_CLASS = r"[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]"
_URL_CHARS = re.compile(_URL_CLASS + "+")
_SCHEME = re.compile(r"(?:https?|file)://", re.IGNORECASE)
# A URL ends at the first other character (whitespace, CJK or full-width
# punctuation, ``|``, an em dash), but a non-whitespace control character right
# after it starts an escape sequence, not prose: the URL and the rest of its
# whitespace-delimited run are dropped, so no URL inside the sequence links.
URL_RE = re.compile(
    r"(?:https?|file)://" + _URL_CLASS
    + r"++(?P<escape>[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]\S*)?",
    re.IGNORECASE,
)
_TRAILING = ".,;:!?'\"*"
_CLOSERS = {")": "(", "]": "[", "}": "{"}
# rich's open and close sequences; the target is re-validated below.
_RICH_OSC8 = re.compile(r"\x1b\]8;[^;\x1b\x07]*;([^\x1b\x07]*)(?:\x1b\\|\x07)")
_TOKEN = re.compile(r"\[link:(\S+)\]")
_CLOSE = "\x1b]8;;\x1b\\"
_DECLARATION = re.compile(r"\x1b\]8;id=z[0-9a-f]{8};[!-~]+?\x1b\\\Z")
# style string -> OSC 8 open for its link, or None; bounded below.
_STYLE_OPENS: dict[str, str | None] = {}


def safe_url(url: str) -> str | None:
    """Return ``url`` when it may be written into an OSC 8 sequence."""

    if (
        len(url) <= MAX_URL_LENGTH
        and _SCHEME.match(url)
        and _URL_CHARS.fullmatch(url)
    ):
        return url
    return None


def _trim(url: str) -> str:
    while url:
        last = url[-1]
        if last in _TRAILING or last in _CLOSERS and url.count(last) > url.count(_CLOSERS[last]):
            url = url[:-1]
        else:
            return url
    return url


def url_spans(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, url)`` for every linkable URL in ``text``."""

    spans = []
    for match in URL_RE.finditer(text):
        if match.group("escape") is not None:
            continue
        url = safe_url(_trim(match.group()))
        if url is not None:
            spans.append((match.start(), match.start() + len(url), url))
    return spans


def linkify(text: Text) -> Text:
    """Mark every safe URL in ``text`` as a link and return ``text``."""

    for start, end, url in url_spans(text.plain):
        text.stylize(Style(link=url), start, end)
    return text


def link_style(style: str, url: str | None) -> str:
    """Add the link token for ``url`` to a prompt-toolkit style string."""

    url = safe_url(url) if url else None
    return f"{style} [link:{url}]" if url else style


def without_link(style: str) -> str:
    """Drop the link token, for cells that copy a linked cell's look only."""

    return _TOKEN.sub("", style) if "[link:" in style else style


def ansi_lines(ansi: str) -> list[StyleAndTextTuples]:
    """Split rich's ANSI output into fragment lines, keeping OSC 8 links."""

    if "\x1b]8;" not in ansi:
        return list(split_lines(to_formatted_text(ANSI(ansi))))
    marked = _RICH_OSC8.sub(lambda m: f"\x01\x1b]8;;{m.group(1)}\x1b\\\x02", ansi)
    fragments: StyleAndTextTuples = []
    url: str | None = None
    for style, text, *_ in to_formatted_text(ANSI(marked)):
        if "[ZeroWidthEscape]" in style:
            match = _RICH_OSC8.fullmatch(text)
            if match is not None:
                url = safe_url(match.group(1)) if match.group(1) else None
                continue
        fragments.append((link_style(style, url), text))
    return list(split_lines(fragments))


def link_segments(
    source: str, lines: Sequence[str]
) -> list[list[tuple[str, str | None]]]:
    """Split wrapped ``lines`` of ``source`` into ``(text, url)`` segments.

    Our wrappers only drop or add whitespace and a URL holds none, so the
    non-space characters of ``lines`` are those of ``source`` in order. That
    keeps a URL folded across lines linked to the whole URL on every line.
    """

    owners: list[str | None] = []
    spans = iter(url_spans(source))
    span = next(spans, None)
    for index, character in enumerate(source):
        while span is not None and index >= span[1]:
            span = next(spans, None)
        if not character.isspace():
            owners.append(span[2] if span and span[0] <= index else None)
    position = 0
    result = []
    for line in lines:
        segments: list[tuple[str, str | None]] = []
        for character in line:
            owner = None
            if not character.isspace() and position < len(owners):
                owner = owners[position]
                position += 1
            if segments and segments[-1][1] == owner:
                segments[-1] = (segments[-1][0] + character, owner)
            else:
                segments.append((character, owner))
        result.append(segments)
    return result


def link_wrapped(
    source: str, lines: Sequence[str], style: str
) -> list[StyleAndTextTuples]:
    """Prompt-toolkit fragments for wrapped ``lines`` of ``source``."""

    return [
        [(link_style(style, url), text) for text, url in segments] or [(style, "")]
        for segments in link_segments(source, lines)
    ]


def linked_lines(source: str, lines: Sequence[str], style: str) -> list[Text]:
    """Rich lines for wrapped ``lines`` of ``source``, URLs linked."""

    result = []
    for segments in link_segments(source, lines):
        line = Text(style=style, overflow="ellipsis", no_wrap=True)
        for text, url in segments:
            line.append(text, Style(link=url) if url else None)
        result.append(line)
    return result


def _open(url: str) -> str:
    return f"\x1b]8;id=z{zlib.crc32(url.encode()):08x};{url}\x1b\\"


def _style_open(style: str) -> str | None:
    if len(_STYLE_OPENS) > 4096:
        _STYLE_OPENS.clear()
    match = _TOKEN.search(style)
    url = safe_url(match.group(1)) if match else None
    _STYLE_OPENS[style] = _open(url) if url else None
    return _STYLE_OPENS[style]


def declare_links(screen: Screen) -> bool:
    """Give every linked cell of the final screen a zero-width OSC 8 open.

    Return whether any cell is linked.
    """

    opens = _STYLE_OPENS
    linked = False
    for y, row in screen.data_buffer.items():
        for x, char in row.items():
            style = char.style
            if "[link:" not in style:
                continue
            declaration = opens[style] if style in opens else _style_open(style)
            if declaration is not None:
                screen.zero_width_escapes[y][x] += declaration
                linked = True
    return linked


class LinkedRoot(HSplit):
    """The layout root: declares links once every float is drawn."""

    def write_to_screen(
        self,
        screen: Screen,
        mouse_handlers: MouseHandlers,
        write_position: WritePosition,
        parent_style: str,
        erase_bg: bool,
        z_index: int | None,
    ) -> None:
        super().write_to_screen(
            screen, mouse_handlers, write_position, parent_style, erase_bg, z_index
        )
        output = get_app().output
        if isinstance(output, HyperlinkOutput):
            screen.draw_with_z_index(
                sys.maxsize, lambda: output.track_links(declare_links(screen))
            )


class HyperlinkOutput(Vt100_Output):
    """VT100 output that keeps an OSC 8 link open only over its own cells.

    A declared cell is written as ``open + char``; consecutive cells of the
    same link share one open. Every other write and every raw sequence except
    SGR closes the link first, as do reset and flush, so cursor moves, erases,
    suspend, exit, and a failed render never leave a link open.

    A frame with no linked cell keeps prompt-toolkit's own methods, so plain
    frames pay nothing per cell; the renderer binds them after the screen is
    drawn, when :meth:`track_links` has already chosen.
    """

    _declared: str | None = None
    _open_link: str | None = None
    _LINKED = ("write", "write_raw", "reset_attributes", "flush")

    def track_links(self, linked: bool) -> None:
        """Install the link-aware methods only for a frame that holds a link."""

        if linked:
            for name in self._LINKED:
                setattr(self, name, getattr(self, f"_linked_{name}"))
            return
        self._close_link()
        for name in self._LINKED:
            self.__dict__.pop(name, None)

    def _close_link(self) -> None:
        self._declared = None
        if self._open_link is not None:
            self._open_link = None
            self._buffer.append(_CLOSE)

    def _linked_write_raw(self, data: str) -> None:
        if data is self._open_link:
            # The next cell of the open run (the screen pass shares one string).
            self._declared = data
            return
        if "\x1b]8;id=z" in data:
            declaration = _DECLARATION.search(data)
            if declaration is not None:
                if declaration.start():
                    self._linked_write_raw(data[: declaration.start()])
                self._declared = declaration.group()
                return
        if not (data.startswith("\x1b[") and data.endswith("m")):
            self._close_link()
        self._buffer.append(data)

    def _linked_write(self, data: str) -> None:
        declared = self._declared
        if declared is not None or self._open_link is not None:
            if declared != self._open_link:
                self._close_link()
                if declared is not None:
                    self._open_link = declared
                    self._buffer.append(declared)
            self._declared = None
        self._buffer.append(data.replace("\x1b", "?"))

    def _linked_reset_attributes(self) -> None:
        self._close_link()
        super().reset_attributes()

    def _linked_flush(self) -> None:
        self._close_link()
        super().flush()


def install(output: Output, root: HSplit) -> None:
    """Turn on hyperlinks for a full-screen app's VT100 output and root.

    Both classes are swapped in place: prompt-toolkit creates the objects and
    the rest of the TUI holds references to them.
    """

    if type(output) is Vt100_Output and type(root) is HSplit:
        output.__class__ = HyperlinkOutput
        root.__class__ = LinkedRoot


__all__ = [
    "MAX_URL_LENGTH",
    "HyperlinkOutput",
    "LinkedRoot",
    "ansi_lines",
    "declare_links",
    "install",
    "link_segments",
    "link_style",
    "link_wrapped",
    "linked_lines",
    "linkify",
    "safe_url",
    "url_spans",
    "without_link",
]
