"""Append-only Rich text optimized for a streaming transcript tail."""

from __future__ import annotations

from typing import Literal

from rich._wrap import divide_line
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderResult
from rich.text import Text


class StreamingText:
    """Append-only styled text with an incremental Rich wrapping cache."""

    def __init__(
        self, style: str, *, palette_role: Literal["body", "thought"]
    ) -> None:
        self.style = style
        self.palette_role = palette_role
        self.revision = 0
        self._chunks: list[str] = []
        self._plain_chunks: list[str] = []
        self._text = Text("", style=style)
        self._tab_cell_position = 0
        self._wraps: dict[int, tuple[int, list[Text], str, list[Text] | None]] = {}

    @property
    def plain(self) -> str:
        return "".join(self._plain_chunks)

    def append(self, value: str) -> None:
        raw_value = value
        self._plain_chunks.append(raw_value)
        if "\r" not in value and "\t" not in value:
            if "\n" in value:
                tail = value.rsplit("\n", 1)[1]
                self._tab_cell_position = (
                    len(tail) if tail.isascii() and tail.isprintable() else cell_len(tail)
                )
            elif value.isascii() and value.isprintable():
                self._tab_cell_position += len(value)
            else:
                self._tab_cell_position += cell_len(value)
        else:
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
            self.revision += 1

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield self._text

    @staticmethod
    def _wrapped(console: Console, value: str, width: int, style: str) -> list[Text]:
        return list(Text(value, style=style).wrap(console, width))

    def _sync_wrap(
        self,
        console: Console,
        width: int,
        *,
        retain_fallback: int | None = None,
    ) -> tuple[list[Text], list[Text]]:
        entry = self._wraps.get(width)
        if entry is not None:
            consumed, stable, pending, cached_wrapped = entry
        else:
            consumed, stable, pending, cached_wrapped = 0, [], "", None

        if consumed < len(self._chunks) or cached_wrapped is None:
            if consumed < len(self._chunks):
                pending += "".join(self._chunks[consumed:])
                if "\n" in pending:
                    parts = pending.split("\n")
                    for line in parts[:-1]:
                        stable.extend(self._wrapped(console, line, width, self.style))
                    pending = parts[-1]
            wrapped = self._wrapped(console, pending, width, self.style)
            retained = 2
            if len(wrapped) > retained:
                offsets = divide_line(pending, width)
                if len(offsets) >= retained:
                    cut_index = len(offsets) - retained
                    cut_applied = False
                    while cut_index >= 0:
                        cut = offsets[cut_index]
                        if (
                            cut > 0
                            and pending[cut - 1] == " "
                            and not pending[cut : cut + 1].isspace()
                        ):
                            keep = len(offsets) - cut_index
                            stable.extend(wrapped[:-keep])
                            pending = pending[cut:]
                            wrapped = wrapped[-keep:]
                            cut_applied = True
                            break
                        cut_index -= 1
                    if (
                        not cut_applied
                        and retain_fallback is not None
                        and len(wrapped) > retain_fallback
                        and len(offsets) >= retain_fallback
                    ):
                        cut = offsets[-retain_fallback]
                        stable.extend(wrapped[:-retain_fallback])
                        pending = pending[cut:]
                        wrapped = wrapped[-retain_fallback:]
            self._wraps[width] = (len(self._chunks), stable, pending, wrapped)
        else:
            wrapped = cached_wrapped
        return stable, wrapped

    def wrapped_lines(self, console: Console, width: int) -> list[Text]:
        """Return all wrapped lines, reusing the incremental wrapping cache."""

        stable, wrapped = self._sync_wrap(console, width)
        return [*stable, *wrapped]

    def tail_with_offset(
        self, console: Console, width: int, height: int
    ) -> tuple[int, list[Text]]:
        """Return the wrapped tail and its line offset in the complete value."""

        stable, wrapped = self._sync_wrap(console, width, retain_fallback=height + 2)
        combined = [*stable[-height:], *wrapped]
        visible = combined[-height:] or [Text("", style=self.style)]
        return max(0, len(stable) + len(wrapped) - len(visible)), visible

    def tail(self, console: Console, width: int, height: int) -> list[Text]:
        """Return the visible wrapped tail, processing each appended chunk once."""

        return self.tail_with_offset(console, width, height)[1]
