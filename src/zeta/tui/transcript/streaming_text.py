"""Append-only Rich text optimized for a streaming transcript tail."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Literal

from rich._wrap import divide_line
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderResult
from rich.control import strip_control_codes
from rich.text import Text

from ..hyperlinks import linkify

# These can affect ANSI parsing or introduce a line break after Rich wraps.
_UNSAFE_TAIL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")
_COMPLETE_WORD = re.compile(r"\S+\s")
_ASCII_WORD = re.compile(r"[A-Za-z0-9]*")


@dataclass
class _TailWrap:
    width: int
    stable: deque[Text]
    consumed: int = 0
    stable_count: int = 0
    pending: str = ""
    cut_in_paragraph: bool = False
    cut_in_ascii_word: bool = False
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

        LF ends a Rich paragraph and a link. Within a paragraph, a Rich row
        break between complete words can also be kept; the unfinished word
        (including any unfinished URL) always stays in the mutable suffix.
        """
        if not self._tail_safe:
            return None
        cache = self._tail_wrap
        if cache is None or cache.width != width or cache.stable.maxlen != height:
            cache = _TailWrap(width, deque(maxlen=height))
        delta = strip_control_codes("".join(self._plain_chunks[cache.consumed:]))
        prefix = delta.partition("\n")[0]
        if (
            cache.cut_in_paragraph and "\t" in prefix
            or cache.cut_in_ascii_word and not _ASCII_WORD.fullmatch(prefix)
        ):
            # A tab needs the original column. A folded ASCII word is only
            # proven while it stays ASCII/alphanumeric. Rebuild with context.
            cache = _TailWrap(width, deque(maxlen=height))
            delta = strip_control_codes(self.plain)
        *completed, pending = (cache.pending + delta).split("\n")
        for paragraph in completed:
            cache.commit(self._wrapped(console, paragraph, width, self.style))
        if completed:
            cache.cut_in_paragraph = False
            cache.cut_in_ascii_word = False

        wrapped = self._wrapped(console, pending, width, self.style)
        if len(wrapped) > 1 and "\t" not in pending:
            offsets = divide_line(pending, width)
            # A single alphanumeric word folds at fixed columns. Otherwise
            # only cut between words, never through a (possibly linked) word.
            if len(offsets) == len(wrapped) - 1 and len(offsets) > 1 and _ASCII_WORD.fullmatch(pending):
                cut = offsets[-2]
                cache.commit(wrapped[:-2])
                cache.cut_in_paragraph = cache.cut_in_ascii_word = True
                pending = pending[cut:]
                wrapped = wrapped[-2:]
            elif len(offsets) == len(wrapped) - 1:
                for index in range(len(offsets) - 1, -1, -1):
                    cut = offsets[index]
                    word = _COMPLETE_WORD.match(pending, cut)
                    if pending[cut - 1] != " " or not word or cell_len(word[0][:-1]) > width:
                        continue
                    cache.commit(wrapped[:index + 1])
                    cache.cut_in_paragraph = True
                    pending = pending[cut:]
                    wrapped = wrapped[index + 1:]
                    break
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
