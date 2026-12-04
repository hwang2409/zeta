"""Typed todo-list state and boundary validation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypedDict

from ..storage_format import reject_unknown_keys

TodoStatus = Literal["pending", "in_progress", "completed", "canceled"]


class TodoItem(TypedDict):
    content: str
    status: TodoStatus


TODO_STATUSES: tuple[TodoStatus, ...] = (
    "pending",
    "in_progress",
    "completed",
    "canceled",
)
_TODO_STATUS_SET: frozenset[str] = frozenset(TODO_STATUSES)
# Display-only order: active work first, terminal work last. ``sorted`` is
# stable, so each status group retains the order supplied by the tool/store.
TODO_DISPLAY_STATUS_ORDER: tuple[TodoStatus, ...] = (
    "in_progress",
    "pending",
    "completed",
    "canceled",
)
_TODO_DISPLAY_ORDER: dict[TodoStatus, int] = {
    status: index for index, status in enumerate(TODO_DISPLAY_STATUS_ORDER)
}
MAX_TODO_ITEMS = 50
MAX_TODO_CONTENT_LENGTH = 500


def _display_sort_key(item: TodoItem) -> int:
    return _TODO_DISPLAY_ORDER[item["status"]]


def parse_todo_items(value: object) -> list[TodoItem]:
    """Validate JSON-backed todo items and return a detached normalized list."""

    if type(value) is not list:
        raise ValueError("todo items must be an array")
    if len(value) > MAX_TODO_ITEMS:
        raise ValueError(f"todo list cannot contain more than {MAX_TODO_ITEMS} items")

    normalized: list[TodoItem] = []
    for index, item in enumerate(value):
        if type(item) is not dict:
            raise ValueError(f"todo item {index} must be an object")
        if len(item) != 2 or "content" not in item or "status" not in item:
            try:
                reject_unknown_keys(item, "todo_item")
            except ValueError:
                raise ValueError(f"todo item {index} must contain only content and status") from None
            raise ValueError(f"todo item {index} must contain only content and status")
        content = item["content"]
        if type(content) is not str or not content.strip():
            raise ValueError(f"todo item {index} content must be nonempty")
        if len(content) > MAX_TODO_CONTENT_LENGTH:
            raise ValueError(
                f"todo item {index} content cannot exceed "
                f"{MAX_TODO_CONTENT_LENGTH} characters"
            )
        status = item["status"]
        if type(status) is not str:
            raise ValueError(f"todo item {index} status must be a string")
        if status not in _TODO_STATUS_SET:
            raise ValueError(
                f"todo item {index} status must be one of: {', '.join(TODO_STATUSES)}"
            )
        normalized.append({"content": content, "status": status})

    return normalized


def todo_items_for_display(items: Sequence[TodoItem]) -> list[TodoItem]:
    """Return a stable, display-only active-first view of ``items``.

    In-progress items lead, followed by pending items. Completed and canceled
    items are terminal and stay at the bottom; canceled work is grouped with
    completed work rather than competing with actionable tasks. This never
    changes the persisted/tool order.
    """

    return sorted(items, key=_display_sort_key)


def todo_counts(items: Sequence[TodoItem]) -> dict[TodoStatus, int]:
    counts: dict[TodoStatus, int] = {
        "pending": 0,
        "in_progress": 0,
        "completed": 0,
        "canceled": 0,
    }
    for item in items:
        counts[item["status"]] += 1
    return counts


def todo_count_tuple(items: Sequence[TodoItem]) -> tuple[int, int, int, int]:
    pending = in_progress = completed = canceled = 0
    for item in items:
        status = item["status"]
        if status == "pending":
            pending += 1
        elif status == "in_progress":
            in_progress += 1
        elif status == "completed":
            completed += 1
        elif status == "canceled":
            canceled += 1
        else:
            raise KeyError(status)
    return (pending, in_progress, completed, canceled)
