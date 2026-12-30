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
        if not entries:
            return None
        end, endpoint = self.end, self.endpoint
        groups = self.groups.copy()
        wire_features = _wire_features(features)
        codec = FrameCodec()
        for entry in entries:
            # The full fold has global approval and nested-tool lookups,
            # notification settling, and accepted-steer lookups. Only admit
            # rows that neither write nor read those dependencies.
            kind, data = entry.type, entry.data
            if kind == "message":
                msg = data["message"]
                if (
                    msg.get("role") not in {"user", "assistant"}
                    or msg.get("tool_result") or data.get("approval_requests")
                    or STAGED_CONTEXT in msg.get("metadata", {})
                    or any(block.get("type") == "tool_use" for block in msg.get("content", ()))
                ):
                    return None
            elif kind == "client_delivery":
                if data.get("method") == "steer":
                    return None
            elif kind not in {"turn_end", "warning"}:
                return None

            closes_group = starts_next_group(kind, data)
            if closes_group or kind == "client_delivery" or kind == "turn_end" and features["served_turn_end"]:
                rows = tuple(_history_entry_rows(entry, {}, **wire_features))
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


def _oldest(before: int | None) -> int:
    return before - 1 if before else 0


def _wire_features(features: dict) -> dict:
    return {k: v for k, v in features.items() if k not in {"served_turn_end", "child_runs"}}
