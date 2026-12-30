"""Append-only Rich text optimized for a streaming transcript tail."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass
from typing import Literal

from rich._wrap import divide_line, words
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderResult
from rich.control import strip_control_codes
from rich.text import Text

from ..hyperlinks import URL_RE, linkify

# These can affect ANSI parsing or introduce a line break after Rich wraps.
_UNSAFE_TAIL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")
_COMPLETE_WORD = re.compile(r"\S+\s")


def _stable_wrap_break(text: str, width: int, offsets: list[int]) -> int | None:
    """Return the index of a Rich break that can start a fresh wrap."""

    word_break = None
    for index in range(len(offsets) - 1, -1, -1):
        cut = offsets[index]
        if text[cut - 1] != " ":
            continue
        word = _COMPLETE_WORD.match(text, cut)
        if word and cell_len(word[0][:-1]) <= width:
            word_break = index
            break

    if width < 2:
        return word_break  # A double-width grapheme can overflow a whole row.

    # Rich folds overlong words from a fresh row. Breaks strictly inside
    # one of its words are folds, not word moves. Keep two more internal
    # breaks: the retained word must still be overlong even if its final
    # grapheme or trailing whitespace changes on the next append.
    links = None
    for start, _end, word in reversed(list(words(text))):
        end = start + len(word.rstrip())
        stop = bisect_left(offsets, end)
        index = stop - 3
        if word_break is not None and index <= word_break:
            break
        if index < bisect_right(offsets, start):
            continue
        cut = offsets[index]
        if cell_len(text[cut:offsets[stop - 1]]) <= width:
            continue
        # Keep enough lookahead to recognize even a scheme starting just
        # before the cut (https://). A raw match can matter even when the
        # linkifier trims it or declines to style it (e.g. an overlong URL).
        if len(text) - cut < len("https://"):
            continue
        if links is None:
            links = [(match.start(), match.end()) for match in URL_RE.finditer(text)]
        before = bisect_left(links, (cut,)) - 1
        if before < 0 or links[before][1] <= cut:
            return index
    return word_break


@dataclass
class _TailWrap:
    width: int
    stable: deque[Text]
    consumed: int = 0
    stable_count: int = 0
    pending: str = ""
    cut_in_paragraph: bool = False
    first_ink: int | None = None

    def commit(self, rows: list[Text]) -> None:
        if self.first_ink is None:
            self.first_ink = next(
                (index for index, row in enumerate(rows, self.stable_count) if row.plain.rstrip(" ")),
                None,
            )
        self.stable_count += len(rows)
        self.stable.extend(rows)


class StreamingText:
    """Append-only styled text with an incremental Rich wrapping cache."""

    def __init__(
        self, style: str, *, palette_role: Literal["body", "thought"]
    ) -> None:
        self.style = style
        self.palette_role = palette_role
        self.revision = 0
        self._tail_safe = True
        self._tail_wrap: _TailWrap | None = None
        self._chunks: list[str] = []
        self._plain_chunks: list[str] = []
        self._text = Text("", style=style)
        self._tab_cell_position = 0
        self._wraps: dict[int, tuple[int, list[Text], str]] = {}

    @property
    def plain(self) -> str:
        return "".join(self._plain_chunks)

    def append(self, value: str) -> None:
        raw_value = value
        if self._tail_safe and _UNSAFE_TAIL.search(strip_control_codes(value)):
            self._tail_safe = False
            self._tail_wrap = None
        self._plain_chunks.append(raw_value)
        expanded: list[str] = []
        for character in value:
            if character == "\r":
                continue
            if character == "\n":
                self._tab_cell_position = 0
            elif character == "\t":
                character = " " * (8 - self._tab_cell_position % 8)
            self._tab_cell_position += cell_len(character)
            expanded.append(character)
        value = "".join(expanded)
        self._chunks.append(value)
        self._text.append(raw_value)
        self.revision += 1

    def restyle(self, style: str) -> None:
        """Apply a new palette style and invalidate cached wrapped lines."""

        if style != self.style:
            self.style = style
            self._text.style = style
            self._wraps.clear()
            self._tail_wrap = None
            self.revision += 1

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield linkify(self._text.copy())

    @staticmethod
    def _wrapped(console: Console, value: str, width: int, style: str) -> list[Text]:
        return list(linkify(Text(value, style=style)).wrap(console, width))

    def exact_tail(
        self, console: Console, width: int, height: int
    ) -> tuple[int, list[Text], bool] | None:
        """Wrap only unsettled text, returning rows and proof of earlier ink.

        LF ends a Rich paragraph and a link. Within a paragraph, keep only
        Rich word or fold breaks that don't depend on the unfinished suffix.
        """
        if not self._tail_safe:
            return None
        cache = self._tail_wrap
        if cache is None or cache.width != width or cache.stable.maxlen != height:
            cache = _TailWrap(width, deque(maxlen=height))
        delta = strip_control_codes("".join(self._plain_chunks[cache.consumed:]))
        prefix = delta.partition("\n")[0]
        if cache.cut_in_paragraph and "\t" in prefix:
            # A tab needs the original column. Rebuild with context.
            cache = _TailWrap(width, deque(maxlen=height))
            delta = strip_control_codes(self.plain)
        *completed, pending = (cache.pending + delta).split("\n")
        for paragraph in completed:
            cache.commit(self._wrapped(console, paragraph, width, self.style))
        if completed:
            cache.cut_in_paragraph = False

        wrapped = self._wrapped(console, pending, width, self.style)
        if len(wrapped) > 1 and "\t" not in pending:
            offsets = divide_line(pending, width)
            if len(offsets) == len(wrapped) - 1:
                index = _stable_wrap_break(pending, width, offsets)
                if index is not None:
                    cache.commit(wrapped[:index + 1])
                    cache.cut_in_paragraph = True
                    pending = pending[offsets[index]:]
                    wrapped = wrapped[index + 1:]
        cache.pending = pending
        cache.consumed = len(self._plain_chunks)
        self._tail_wrap = cache

        visible = [*cache.stable, *wrapped][-height:]
        start = cache.stable_count + len(wrapped) - len(visible)
        earlier_ink = cache.first_ink is not None and cache.first_ink < start
        return start, visible, earlier_ink

    def tail_with_offset(
        self, console: Console, width: int, height: int
    ) -> tuple[int, list[Text]]:
        """Return the wrapped tail and its line offset in the complete value."""

        consumed, stable, pending = self._wraps.get(width, (0, [], ""))
        pending += "".join(self._chunks[consumed:])
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            stable.extend(self._wrapped(console, line, width, self.style))
        wrapped = self._wrapped(console, pending, width, self.style)
        offsets = divide_line(pending, width)
        retained = height + 2
        if len(wrapped) > retained and len(offsets) >= retained:
            cut = offsets[-retained]
            stable.extend(wrapped[:-retained])
            pending = pending[cut:]
            wrapped = self._wrapped(console, pending, width, self.style)
        self._wraps[width] = (len(self._chunks), stable, pending)
        combined = [*stable[-height:], *wrapped]
        visible = combined[-height:] or [Text("", style=self.style)]
        return max(0, len(stable) + len(wrapped) - len(visible)), visible

    def tail(self, console: Console, width: int, height: int) -> list[Text]:
        """Return the visible wrapped tail, processing each appended chunk once."""

        return self.tail_with_offset(console, width, height)[1]
