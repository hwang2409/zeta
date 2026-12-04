"""Pinned todo-list control for the full-screen terminal UI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout.controls import (
    GetLinePrefixCallable,
    UIContent,
    UIControl,
)

from ..core.todo import todo_items_for_display
from . import theme

if TYPE_CHECKING:
    from ..core.store import ConversationStore
    from ..core.todo import TodoItem

VISIBLE_ROWS = 6
TODO_PAD_LEFT = 2
TODO_PAD_BOTTOM = 1
_ACTIVE_STATUSES = frozenset(("pending", "in_progress"))
_STATUS_PREFIXES = {
    "pending": "[ ] ",
    "in_progress": "[>] ",
    "completed": "[x] ",
    "canceled": "[-] ",
}
_PAD_CELL: tuple[str, str] = ("", " " * TODO_PAD_LEFT)


@dataclass(frozen=True, slots=True)
class TodoSnapshot:
    """Detached todo state safe to consume during TUI rendering."""

    items: tuple[TodoItem, ...]
    dismissed: bool
    unavailable: bool = False


class TodoWidget(UIControl):
    """Render the current session todo list without owning its state."""

    def __init__(
        self,
        store: ConversationStore,
        selected_snapshot: Callable[[], TodoSnapshot | None] | None = None,
    ) -> None:
        self.store = store
        self._selected_snapshot = selected_snapshot or self._root_snapshot

    def _root_snapshot(self) -> TodoSnapshot:
        return TodoSnapshot(tuple(self.store.todo_items()), self.store.todo_dismissed)

    def turn_boundary(self) -> None:
        """Hide a completed receipt when the next model turn begins."""

        # Turn-boundary dismissal belongs to the root session, not a read-only child.
        store = self.store
        if self._is_terminal(store.todo_items()):
            store.dismiss_todo()

    @property
    def visible(self) -> bool:
        """Return whether the widget has content to render."""

        snapshot = self._selected_snapshot()
        return snapshot is not None and (
            snapshot.unavailable or (bool(snapshot.items) and not snapshot.dismissed)
        )

    @staticmethod
    def _is_terminal(items: Sequence[TodoItem]) -> bool:
        if not items:
            return False
        for item in items:
            if item["status"] in _ACTIVE_STATUSES:
                return False
        return True

    def _render_lines(
        self, width: int, max_height: int | None = None
    ) -> list[StyleAndTextTuples]:
        snapshot = self._selected_snapshot()
        if snapshot is None or snapshot.dismissed:
            return []
        if snapshot.unavailable:
            return [[("fg:" + theme.DIM, "child todos unavailable")], []]
        items = snapshot.items
        if not items:
            return []
        content_height = None if max_height is None else max_height - TODO_PAD_BOTTOM
        if content_height is not None and content_height <= 0:
            return []
        if self._is_terminal(items):
            lines = [[(f"fg:{theme.DIM}", f"todos done ({len(items)})")]]
        else:
            content_width = max(1, width - TODO_PAD_LEFT)
            display_items = todo_items_for_display(items)
            visible_rows = min(VISIBLE_ROWS, len(display_items))
            if len(items) > VISIBLE_ROWS and content_height is not None:
                visible_rows = min(visible_rows, max(0, content_height - 1))
            lines = [
                self._render_item(item, content_width)
                for item in display_items[:visible_rows]
            ]
            remaining = len(display_items) - visible_rows
            if remaining > 0:
                lines.append([(f"fg:{theme.DIM}", f"+{remaining} more")])
        padded = [[_PAD_CELL, *line] for line in lines]
        for _ in range(TODO_PAD_BOTTOM):
            padded.append([])
        return padded

    @staticmethod
    def _render_item(item: TodoItem, width: int) -> StyleAndTextTuples:
        status = item["status"]
        glyph_style = theme.AGENT_MAIN if status == "in_progress" else theme.DIM
        prefix = _STATUS_PREFIXES[status]
        available = max(1, width - len(prefix))
        content = item["content"]
        if len(content) > available:
            content = content[: max(1, available - 1)] + "…"
        return [(f"fg:{glyph_style}", prefix), (f"fg:{theme.BODY}", content)]

    def create_content(self, width: int, height: int) -> UIContent:
        lines = self._render_lines(max(1, width), max_height=height)
        return UIContent(
            get_line=lines.__getitem__, line_count=len(lines), show_cursor=False
        )

    def preferred_width(self, max_available_width: int) -> int | None:
        return max_available_width

    def preferred_height(
        self,
        width: int,
        max_available_height: int,
        wrap_lines: bool,
        get_line_prefix: GetLinePrefixCallable | None,
    ) -> int | None:
        del width, wrap_lines, get_line_prefix
        snapshot = self._selected_snapshot()
        if snapshot is None or snapshot.dismissed:
            return 0
        if snapshot.unavailable:
            return min(max_available_height, 2)
        items = snapshot.items
        if not items:
            return 0
        if self._is_terminal(items):
            height = 1 + TODO_PAD_BOTTOM
        else:
            n_items = len(items)
            visible_rows = min(VISIBLE_ROWS, n_items)
            height = visible_rows + (1 if n_items > visible_rows else 0) + TODO_PAD_BOTTOM
        return min(max_available_height, height)
