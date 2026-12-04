"""Compaction-marker projection for provider context."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ...context_accounting import cooperative_pause
from ...context_eviction import (
    EVICTION_KIND,
    _fact_floor,
    normalize_evicted_tool_result,
    valid_eviction_view,
)
from ...protocol.types import Message, MessageRole, TextContent
from ..store import ConversationEntry
from ..store._client_delivery import without_client_delivery_marker
from .types import _ContextItem


class ContextMarkerMixin:
    """Project persisted compaction markers into provider messages."""

    @staticmethod
    def _marker_items(
        entry: ConversationEntry,
        active_source_seqs: set[int],
        source_entries: Sequence[ConversationEntry] = (),
        legacy_pinned_seq: int | None = None,
    ) -> list[_ContextItem]:
        sources: dict[int, Mapping[str, Any]] = {}
        if entry.data.get("kind") == EVICTION_KIND:
            view = entry.data["view"]
            valid = valid_eviction_view(entry, active_source_seqs)
            pinned_message = None
            pinned_seq = None
            if valid:
                pinned = entry.data.get("pinned_message")
                pinned_message = None if pinned is None else Message.from_dict(pinned)
                if pinned_message is not None:
                    pinned_seq = legacy_pinned_seq
                    if pinned_seq is None:
                        pinned_seq = ContextMarkerMixin._legacy_pinned_seq(
                            entry, pinned_message, source_entries
                        )
                    stored_seq = pinned_message.metadata.pop("source_seq", None)
                    if pinned_seq is None and type(stored_seq) is int:
                        pinned_seq = stored_seq
                messages = ContextMarkerMixin._eviction_view_messages(
                    view,
                    pinned_message,
                    _fact_floor.projected_fact_floor(entry.data.get("fact_floor")),
                    sources,
                    pinned_seq=pinned_seq,
                )
            else:
                messages = [
                    normalize_evicted_tool_result(
                        Message(
                            message.role,
                            list(message.content),
                            tool_result=message.tool_result,
                            metadata={
                                **message.metadata,
                                "eviction_view_invalid": True,
                            },
                        )
                    )
                    for item in view
                    if isinstance(item.get("message"), Mapping)
                    for message in [Message.from_dict(item["message"])]
                ]
            items = [
                _ContextItem(
                    entry, message, count_source=sources.get(id(message)),
                    pinned_source_seq=pinned_seq if message is pinned_message else None,
                )
                for message in messages
            ]
        else:
            messages = ContextMarkerMixin._marker_messages(
                entry.data["source_seq_start"],
                entry.data["source_seq_end"],
                entry.data["summary"],
            )
            items = [_ContextItem(entry, message, fixed=True) for message in messages]
        if entry.data.get("kind") != EVICTION_KIND:
            pinned = entry.data.get("pinned_message")
            if pinned is not None:
                items.append(_ContextItem(entry, Message.from_dict(pinned)))
        return items

    @staticmethod
    def _legacy_pinned_seq(
        entry: ConversationEntry,
        pinned: Message,
        source_entries: Sequence[ConversationEntry],
    ) -> int | None:
        start = entry.data["source_seq_start"]
        end = entry.data["source_seq_end"]
        pinned = without_client_delivery_marker(pinned)
        metadata = dict(pinned.metadata)
        stored_seq = metadata.pop("source_seq", None)
        normalized = replace(pinned, metadata=metadata)
        matches = (
            source.seq
            for source in source_entries
            if start <= source.seq <= end
            and source.type == "message"
            and without_client_delivery_marker(
                Message.from_dict(source.data["message"])
            )
            == normalized
        )
        return max(matches, key=lambda seq: (seq == stored_seq, seq), default=None)

    @staticmethod
    def _eviction_view_messages(
        view: Sequence[Mapping[str, Any]],
        pinned: Message | None = None,
        floor: Sequence[Message] = (),
        sources: dict[int, Mapping[str, Any]] | None = None,
        *,
        pinned_seq: int | None = None,
    ) -> list[Message]:
        """Project every evicted message once, at its source sequence."""
        if pinned is not None and pinned_seq is None:
            pinned_seq = pinned.metadata.get("source_seq")
        has_int_pinned_seq = type(pinned_seq) is int
        normalized_pinned: Message | None = None
        pinned_meta_without_seq: dict[str, Any] | None = None
        if pinned is not None:
            if has_int_pinned_seq:
                pinned = Message(
                    pinned.role,
                    list(pinned.content),
                    tool_result=pinned.tool_result,
                    metadata={
                        key: value
                        for key, value in pinned.metadata.items()
                        if key != "source_seq"
                    },
                )
            else:
                normalized_pinned = without_client_delivery_marker(pinned)
                pinned_meta_without_seq = {
                    key: value
                    for key, value in normalized_pinned.metadata.items()
                    if key != "source_seq"
                }
        messages: list[Message] = []
        pin_index: int | None = None
        for index, item in enumerate(view):
            seq = item["seq"]
            if (
                pinned is not None
                and has_int_pinned_seq
                and seq >= pinned_seq
                and pin_index is None
            ):
                pin_index = len(messages)
                messages.append(pinned)
                if seq == pinned_seq:
                    if index % 4 == 3:
                        cooperative_pause()
                    continue
            message = ContextMarkerMixin._eviction_view_message(item)
            if normalized_pinned is not None:
                candidate = without_client_delivery_marker(message)
                if (
                    candidate.role is normalized_pinned.role
                    and candidate.content == normalized_pinned.content
                    and candidate.tool_result == normalized_pinned.tool_result
                    and {
                        key: value
                        for key, value in candidate.metadata.items()
                        if key != "source_seq"
                    }
                    == pinned_meta_without_seq
                ):
                    continue
            messages.append(message)
            if sources is not None:
                sources[id(message)] = item
            if index % 4 == 3:
                cooperative_pause()
        if pinned is not None and pin_index is None:
            pin_index = len(messages)
            if not has_int_pinned_seq:
                last_user = -1
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i].role is MessageRole.USER:
                        last_user = i
                        break
                pin_index = last_user + 1
            messages.insert(pin_index, pinned)
        if floor:
            floor_index = len(messages) if pin_index is None else pin_index
            messages[floor_index:floor_index] = floor
        return messages

    @staticmethod
    def _eviction_view_message(item: Mapping[str, Any]) -> Message:
        message = Message.from_dict(item["message"])
        return normalize_evicted_tool_result(
            Message(
                message.role,
                list(message.content),
                tool_result=message.tool_result,
                metadata={**message.metadata, "source_seq": item["seq"]},
            )
        )

    @staticmethod
    def _marker_messages(
        source_start: int,
        source_end: int,
        summary: str,
    ) -> list[Message]:
        marker_text = f"[compaction marker: entries {source_start}–{source_end}]"
        metadata = {
            "source_seq_start": source_start,
            "source_seq_end": source_end,
        }
        return [
            Message(
                MessageRole.COMPACTION,
                [TextContent(marker_text)],
                metadata=metadata,
            ),
            Message(
                MessageRole.ASSISTANT,
                [TextContent(summary)],
                metadata={"compaction_summary": True, **metadata},
            ),
        ]
