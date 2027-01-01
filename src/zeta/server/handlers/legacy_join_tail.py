"""The bounded raw tail of a legacy join, before cursor-dependent frame fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from ...core.store import ConversationStore
from ...core.store._history_index import StaleHistorySnapshot
from ...core.store._row_history import starts_next_group
from ...core.store.notification_context import STAGED_CONTEXT
from ..protocol import MAX_FRAME_BYTES, FrameCodec
from .history_projection import (
    HistoryProjection,
    RawHistoryGroup,
    _history_entry_rows,
    _history_group_body_size,
    _history_raw_group,
)

# Retain one page, its first rejected group, and the open group. Empty or
# oversized groups still count against the footprint limits.
_MAX_GROUPS = 8192
_MAX_BYTES = 4 * MAX_FRAME_BYTES


@dataclass(frozen=True, slots=True)
class JoinPage:
    key: tuple
    page: tuple[dict, int, str | None]
    tail: JoinTail | None


@dataclass(frozen=True, slots=True)
class JoinTail:
    end: int
    endpoint: str | None
    groups: dict[int, RawHistoryGroup]  # contiguous, ordered oldest to newest

    @classmethod
    def from_page(cls, projection: HistoryProjection, page: dict, features: dict) -> Self | None:
        if projection.association_owners:
            return None
        validator = page["history_validator"]
        end = validator["end"]
        start = _oldest(page["next_before"])
        if end - start + 1 > _MAX_GROUPS:
            return None
        codec = FrameCodec()
        groups = {}
        total = 0
        wire_features = _wire_features(features)
        for index in range(start, end + 1):
            rows = _history_raw_group(projection, index, **wire_features)
            size = _history_group_body_size(codec, rows)
            total += size
            if total > _MAX_BYTES:
                return None
            groups[index] = rows, size
        return cls(end, validator["entry_id"], groups)

    def extend(self, store: object, old: tuple, new: tuple, features: dict) -> Self | None:
        if not isinstance(store, ConversationStore):
            return None
        try:
            entries = store.linear_history_append(old[0], old[2][1], new[0], new[2][1])
        except StaleHistorySnapshot:
            return None
        if not entries or not all(map(_independent_row, entries)):
            return None
        end, endpoint = self.end, self.endpoint
        groups = self.groups.copy()
        wire_features = _wire_features(features)
        codec = FrameCodec()
        for entry in entries:
            closes_group = starts_next_group(entry.type, entry.data)
            if closes_group or _joins_open_group(entry, features):
                rows = tuple(_history_entry_rows(
                    entry, {}, **wire_features, mirror_payload=store.completion_mirror_payload,
                ))
                if rows:
                    old_rows, size = groups[end]
                    groups[end] = (
                        old_rows + rows,
                        size + bool(old_rows) + _history_group_body_size(codec, rows),
                    )
            if closes_group:
                end += 1
                endpoint = entry.id
                groups[end] = (), 0
        return type(self)(end, endpoint, groups)

    def trim(self, before: int | None) -> Self | None:
        start = _oldest(before)
        groups = {i: group for i, group in self.groups.items() if i >= start}
        if len(groups) > _MAX_GROUPS or sum(size for _, size in groups.values()) > _MAX_BYTES:
            return None
        return type(self)(self.end, self.endpoint, groups)


def _independent_row(entry) -> bool:
    """Whether a row neither writes nor reads a cross-row projection dependency.

    The full fold has global approval and nested-tool lookups, notification
    settling, and accepted-steer lookups. A message's approval requests must
    anchor its own tool_use blocks, so rejecting tool_use rejects them too.
    `_approval_origins` reads `tool_result` on any role, so it stays checked.
    """
    kind, data = entry.type, entry.data
    if kind == "message":
        msg = data["message"]
        return (
            msg.get("role") in {"user", "assistant"} and not msg.get("tool_result")
            and STAGED_CONTEXT not in msg.get("metadata", {})
            and not any(block.get("type") == "tool_use" for block in msg.get("content", ()))
        )
    if kind == "client_delivery":
        return data.get("method") != "steer"
    return kind in {"turn_end", "warning"}


def _joins_open_group(entry, features: dict) -> bool:
    return entry.type == "client_delivery" or entry.type == "turn_end" and features["served_turn_end"]


def _oldest(before: int | None) -> int:
    return before - 1 if before else 0


def _wire_features(features: dict) -> dict:
    return {k: v for k, v in features.items() if k not in {"served_turn_end", "child_runs"}}
