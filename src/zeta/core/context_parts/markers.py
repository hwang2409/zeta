"""Compaction-marker projection for provider context."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from ...context_accounting import cooperative_pause
from ...context_eviction import (
    EVICTION_KIND,
    _fact_floor,
    normalize_evicted_receipt,
    summary_marker_header,
    valid_eviction_view,
)
from ...protocol.types import Message, MessageRole, TextContent
from ..store import ConversationEntry
from ..store._client_delivery import without_client_delivery_marker
from ..store.eviction_view import eviction_view_items
from .types import _ContextItem


def _fresh(message: Message) -> Message:
    """A copy whose content list and metadata dict the caller may mutate."""
    return Message(
        message.role, list(message.content), message.tool_result, dict(message.metadata)
    )


class _Projection:
    __slots__ = ("decoded", "entry", "marker", "provider", "tokens")

    def __init__(self, entry: ConversationEntry) -> None:
        self.entry = entry
        self.decoded: Message | None = None
        self.provider: Message | None = None
        self.tokens: tuple[Callable[[Message], int], int] | None = None
        # One tuple, so a concurrent pass never sees items of another key.
        self.marker: tuple[tuple[bool, int | None], tuple[_ContextItem, ...]] | None = None


class ProjectionCache:
    """Provider projections of stored entries, reused while the entry object lives.

    Entries are immutable rows and context preparation keeps their objects
    stable across requests, so a projection keyed by entry identity is exact.
    The cache keeps its messages private and hands out fresh copies, so a
    caller that mutates a returned message cannot change a later assembly.
    """

    def __init__(self) -> None:
        self._records: dict[int, _Projection] = {}

    def _record(self, entry: ConversationEntry) -> _Projection:
        record = self._records.get(id(entry))
        if record is None or record.entry is not entry:
            record = _Projection(entry)
            self._records[id(entry)] = record
        return record

    def decoded(self, entry: ConversationEntry) -> Message:
        """The entry's stored message, decoded once. Read it; never mutate it."""
        record = self._record(entry)
        if record.decoded is None:
            record.decoded = Message.from_dict(entry.data["message"])
        return record.decoded

    def stored_message(self, entry: ConversationEntry) -> Message:
        """The entry's stored message, decoded once."""
        return _fresh(self.decoded(entry))

    def provider_message(self, entry: ConversationEntry) -> Message:
        """The stored message without client delivery bookkeeping."""
        record = self._record(entry)
        if record.provider is None:
            record.provider = without_client_delivery_marker(self.decoded(entry))
        return _fresh(record.provider)

    def stored_tokens(
        self, entry: ConversationEntry, counter: Callable[[Message], int]
    ) -> int:
        """Count the stored message once per counter."""
        record = self._record(entry)
        if record.tokens is None or record.tokens[0] is not counter:
            record.tokens = (counter, counter(self.stored_message(entry)))
        return record.tokens[1]

    def marker_items(
        self,
        entry: ConversationEntry,
        key: tuple[bool, int | None],
        project: Callable[[], list[_ContextItem]],
    ) -> list[_ContextItem]:
        """Items projected for ``key`` (validity, pinned seq), projected once."""
        record = self._record(entry)
        cached = record.marker
        if cached is None or cached[0] != key:
            cached = record.marker = (key, tuple(project()))
        return [
            _ContextItem(
                item.entry, _fresh(item.message), item.fixed,
                item.count_source, item.pinned_source_seq,
            )
            for item in cached[1]
        ]

    def retain(self, entries: Sequence[ConversationEntry]) -> None:
        """Keep only projections of ``entries``; one projection pass bounds the cache."""
        records = self._records
        self._records = {
            id(entry): record
            for entry in entries
            if (record := records.get(id(entry))) is not None and record.entry is entry
        }


class ContextMarkerMixin:
    """Project persisted compaction markers into provider messages."""

    @staticmethod
    def _marker_items(
        entry: ConversationEntry,
        active_source_seqs: Collection[int],
        source_entries: Sequence[ConversationEntry] = (),
        legacy_pinned_seq: int | None = None,
        *,
        cache: ProjectionCache | None = None,
    ) -> list[_ContextItem]:
        evict = entry.data.get("kind") == EVICTION_KIND
        valid = not evict or valid_eviction_view(entry, active_source_seqs, source_entries)
        project = partial(
            ContextMarkerMixin._project_marker, entry, valid, source_entries, legacy_pinned_seq
        )
        # A pin with no known seq is matched against source_entries, which vary.
        if cache is None or (
            valid and legacy_pinned_seq is None and entry.data.get("pinned_message") is not None
        ):
            return project()
        return cache.marker_items(entry, (valid, legacy_pinned_seq), project)

    @staticmethod
    def _project_marker(
        entry: ConversationEntry,
        valid: bool,
        source_entries: Sequence[ConversationEntry],
        legacy_pinned_seq: int | None,
    ) -> list[_ContextItem]:
        sources: dict[int, Mapping[str, Any]] = {}
        evict = entry.data.get("kind") == EVICTION_KIND
        pinned = entry.data.get("pinned_message") if valid else None
        pinned_message = None if pinned is None else Message.from_dict(pinned)
        pinned_seq = None
        if pinned_message is not None:
            pinned_seq = legacy_pinned_seq
            if pinned_seq is None:
                pinned_seq = ContextMarkerMixin._legacy_pinned_seq(
                    entry, pinned_message, source_entries
                )
        if not evict:
            messages = ContextMarkerMixin._marker_messages(
                entry.data["source_seq_start"],
                entry.data["source_seq_end"],
                entry.data["summary"],
            )
            # Each projected message is its own count source: the marker cache
            # keeps it resident and hands out copies, so a summary is counted
            # once, not on every count of the context.
            items = [
                _ContextItem(entry, message, fixed=True, count_source=message)
                for message in messages
            ]
            if pinned_message is not None:
                items.append(
                    _ContextItem(
                        entry, pinned_message, count_source=pinned_message,
                        pinned_source_seq=pinned_seq,
                    )
                )
            return items
        view = eviction_view_items(entry, source_entries) or ()
        if valid:
            if pinned_message is not None:
                pin_metadata = dict(pinned_message.metadata)
                stored_seq = pin_metadata.pop("source_seq", None)
                pinned_message = replace(pinned_message, metadata=pin_metadata)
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
                normalize_evicted_receipt(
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
        return [
            _ContextItem(
                entry, message, count_source=sources.get(id(message)),
                pinned_source_seq=pinned_seq if message is pinned_message else None,
            )
            for message in messages
        ]

    @staticmethod
    def _source_range(entry: ConversationEntry) -> tuple[int, int]:
        """The transcript rows that an entry's eviction records stand for."""
        if entry.type != "compaction":
            return entry.seq, entry.seq
        if entry.data.get("kind") == EVICTION_KIND:
            return entry.data["source_seq_start"], entry.data["source_seq_end"]
        # A summary marker is recorded at its own seq (see _eviction_records).
        return entry.data["source_seq_start"], entry.seq

    @staticmethod
    def _eviction_records(
        candidates: Sequence[_ContextItem],
    ) -> list[tuple[int, Message]]:
        """Seq-ordered eviction records for the candidate items.

        A summary marker's header and summary share the marker's seq, so they
        become one record: the summary with the header text first.
        """
        headers = {
            item.entry.id: item.message.content
            for item in candidates
            if item.entry is not None and item.message.role is MessageRole.COMPACTION
        }
        return sorted(
            (
                (
                    item.source_seq,
                    replace(
                        item.message,
                        content=[*headers[item.entry.id], *item.message.content],
                    )
                    if item.message.metadata.get("compaction_summary")
                    and item.entry.id in headers
                    else item.message,
                )
                for item in candidates
                if item.entry is not None
                and item.message.role is not MessageRole.COMPACTION
            ),
            key=lambda record: record[0],
        )

    @staticmethod
    def _legacy_pinned_seq(
        entry: ConversationEntry,
        pinned: Message,
        source_entries: Sequence[ConversationEntry],
    ) -> int | None:
        pinned = without_client_delivery_marker(pinned)
        metadata = dict(pinned.metadata)
        stored_seq = metadata.pop("source_seq", None)
        normalized = replace(pinned, metadata=metadata)
        matches = (
            source.seq
            for source in source_entries
            if entry.data["source_seq_start"]
            <= source.seq
            <= entry.data["source_seq_end"]
            and source.type == "message"
            and without_client_delivery_marker(
                Message.from_dict(source.data["message"])
            ) == normalized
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
        messages: list[Message] = []
        pin_index: int | None = None
        for index, item in enumerate(view):
            seq = item["seq"]
            if (
                pinned is not None
                and type(pinned_seq) is int
                and seq >= pinned_seq
                and pin_index is None
            ):
                pin_index = len(messages)
                messages.append(pinned)
                if seq == pinned_seq:
                    if index % 4 == 3:
                        cooperative_pause()
                    continue
            if pinned is not None and type(pinned_seq) is not int:
                candidate = without_client_delivery_marker(
                    ContextMarkerMixin._eviction_view_message(item)
                )
                normalized_pinned = without_client_delivery_marker(pinned)
                if (
                    candidate.role is normalized_pinned.role
                    and candidate.content == normalized_pinned.content
                    and candidate.tool_result == normalized_pinned.tool_result
                    and {
                        key: value
                        for key, value in candidate.metadata.items()
                        if key != "source_seq"
                    }
                    == {
                        key: value
                        for key, value in normalized_pinned.metadata.items()
                        if key != "source_seq"
                    }
                ):
                    continue
            message = ContextMarkerMixin._eviction_view_message(item)
            messages.append(message)
            if sources is not None:
                sources[id(message)] = item
            if index % 4 == 3:
                cooperative_pause()
        if pinned is not None and pin_index is None:
            pin_index = len(messages)
            if type(pinned_seq) is not int:
                last_user = max(
                    (
                        i
                        for i, message in enumerate(messages)
                        if message.role is MessageRole.USER
                    ),
                    default=-1,
                )
                pin_index = last_user + 1
            messages.insert(pin_index, pinned)
        if floor:
            floor_index = len(messages) if pin_index is None else pin_index
            messages[floor_index:floor_index] = floor
        return messages

    @staticmethod
    def _eviction_view_message(item: Mapping[str, Any]) -> Message:
        message = Message.from_dict(item["message"])
        return normalize_evicted_receipt(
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
        marker_text = summary_marker_header(source_start, source_end)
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
