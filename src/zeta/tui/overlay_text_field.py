"""Shared prompt-toolkit text input for full-screen overlays."""

from __future__ import annotations

from collections.abc import Callable

from prompt_toolkit.application.current import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.key_binding.vi_state import InputMode
from prompt_toolkit.layout import Dimension, Layout
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import BufferControl
from prompt_toolkit.utils import get_cwidth

from . import theme

_MAX_LINES = 4


def _cells(text: str) -> int:
    if not text:
        return 0
    if text.isascii() and text.isprintable():
        return len(text)
    cwidth = get_cwidth
    total = 0
    for character in text:
        w = cwidth(character)
        if w > 0:
            total += w
    return total


def _wrap(text: str, width: int) -> list[tuple[str, int, int, int]]:
    width = max(0, width)
    lines: list[tuple[str, int, int, int]] = []
    offset = 0
    cwidth = get_cwidth
    for source in text.split("\n"):
        if not source:
            lines.append(("", offset, offset, 0))
        elif source.isascii() and source.isprintable():
            length = len(source)
            if width == 0:
                for pos in range(offset, offset + length):
                    lines.append(("", pos, pos + 1, 0))
            elif length <= width:
                lines.append((source, offset, offset + length, length))
            else:
                for i in range(0, length, width):
                    chunk = source[i : i + width]
                    chunk_len = len(chunk)
                    lines.append((chunk, offset + i, offset + i + chunk_len, chunk_len))
            offset += length
        else:
            line_cells = 0
            start = offset
            seg_start = 0
            for idx, character in enumerate(source):
                character_cells = max(0, cwidth(character))
                if idx > seg_start and line_cells + character_cells > width:
                    lines.append((source[seg_start:idx], start, offset, line_cells))
                    line_cells = 0
                    start = offset
                    seg_start = idx
                if character_cells > width:
                    lines.append(("", offset, offset + 1, 0))
                    offset += 1
                    start = offset
                    seg_start = idx + 1
                    continue
                line_cells += character_cells
                offset += 1
            if seg_start < len(source) or start == offset:
                lines.append((source[seg_start:], start, offset, line_cells))
        offset += 1
    return lines or [("", 0, 0, 0)]


class OverlayTextField:
    """A bounded Buffer shared by overlay rendering and prompt-toolkit input."""

    def __init__(self, name: str, on_text_changed: Callable[[str], None] | None = None) -> None:
        self.buffer = Buffer(name=name)
        self._text_changed_handler = None
        self._suppress_text_changed = False
        if on_text_changed is not None:
            self._text_changed_handler = lambda buffer: (
                None if self._suppress_text_changed else on_text_changed(buffer.text)
            )
            self.buffer.on_text_changed += self._text_changed_handler
        self.control = BufferControl(buffer=self.buffer)
        self.window = Window(
            self.control,
            height=Dimension(min=0, max=0, preferred=0),
            dont_extend_height=True,
        )

    @property
    def text(self) -> str:
        return self.buffer.text

    def focus(self, layout: Layout) -> None:
        """Focus this field's window and start in vi insert mode when editing in VI."""
        try:
            layout.focus(self.window)
        except ValueError:
            return
        app = get_app()
        if app.editing_mode is EditingMode.VI:
            app.vi_state.input_mode = InputMode.INSERT

    def close(self) -> None:
        if self._text_changed_handler is not None:
            self.buffer.on_text_changed -= self._text_changed_handler
            self._text_changed_handler = None

    def reset(self, *, notify: bool = True) -> None:
        self._suppress_text_changed = not notify
        try:
            self.buffer.reset()
        finally:
            self._suppress_text_changed = False

    def set_text(self, text: str, *, notify: bool = True) -> None:
        self.set_document(Document(text, len(text)), notify=notify)

    def set_document(self, document: Document, *, notify: bool = True) -> None:
        self._suppress_text_changed = not notify
        try:
            self.buffer.set_document(document, bypass_readonly=True)
        finally:
            self._suppress_text_changed = False

    def lines(self, width: int, *, prefix: str = "❯ ", enter: str = "submit") -> list[list[tuple[str, str]]]:
        prefix_cells = _cells(prefix)
        available = max(1, width - prefix_cells)
        wrapped = _wrap(self.text, available - 1)
        cursor = self.buffer.cursor_position
        cursor_line = len(wrapped) - 1
        for index, (_, start, end, _) in enumerate(wrapped):
            if start <= cursor <= end:
                cursor_line = index
                break
        first_line = max(0, cursor_line - _MAX_LINES + 1)
        visible = wrapped[first_line : first_line + _MAX_LINES]
        vim = None
        try:
            app = get_app()
            if app.editing_mode is EditingMode.VI:
                vim = "normal" if app.vi_state.input_mode is InputMode.NAVIGATION else "insert"
        except RuntimeError:
            vim = None
        indent = " " * prefix_cells
        accent = theme.ACCENT
        body = theme.BODY
        result: list[list[tuple[str, str]]] = []
        for index, (line, start, _end, _line_cells) in enumerate(visible):
            lead = prefix if index == 0 else indent
            if first_line + index == cursor_line:
                point = min(max(0, cursor - start), len(line))
                fragments = [
                    (accent, lead),
                    (body, line[:point]),
                    (f"bold {accent}", "▌"),
                    (body, line[point:]),
                ]
            else:
                fragments = [(accent, lead), (body, line)]
            result.append(fragments)
        if vim == "insert":
            hint = f"insert · enter {enter} · esc normal"
        elif vim == "normal":
            hint = f"normal · enter {enter} · esc cancel"
        else:
            hint = f"enter {enter} · esc cancel"
        result.append([(theme.DIM, hint)])
        return result


__all__ = ["OverlayTextField"]
