"""Bounded root-session history reads for the terminal UI."""

from __future__ import annotations

import asyncio
import copy
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

_MESSAGE_FACTS_TYPE: type[Any] | None = None
_COPIED_ENTRY_TYPES = frozenset({
    "checkpoint",
    "fork",
    "compaction",
    "notification",
    "notification_ack",
    "notification_tui_presented",
    "turn_end",
    "warning",
})


def _message_facts_type() -> type[Any]:
    global _MESSAGE_FACTS_TYPE
    if _MESSAGE_FACTS_TYPE is None:
        from ...core.store._rows import MessageFacts

        _MESSAGE_FACTS_TYPE = MessageFacts
    return _MESSAGE_FACTS_TYPE
from ...protocol.types import (
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    ToolUseContent,
)
from ..user import displayed_user_text
from .paged_history import (
    HistoryCursor,
    HistorySearchResult,
    TUIHistoryPage,
    TUIHistoryUnit,
    TUIPaintSegment,
)


@dataclass(frozen=True, slots=True)
class TUIReplayEntry:
    seq: int
    id: str
    type: str
    data: dict[str, Any]
    message: Message | None = None


_DEPENDENCY = ":dependency:"


def dependency_unit_id(dependency_id: str, owner_id: str) -> str:
    """Name a dependency card projected into its owning entry's bundle."""

    return f"{dependency_id}{_DEPENDENCY}{owner_id}"


def owning_entry_id(unit_id: str) -> str:
    """Return the store entry whose bundle holds this history unit."""

    return unit_id.rpartition(_DEPENDENCY)[2]


def _project_entry(entry: Any, parsed: Message | None = None) -> TUIReplayEntry:
    message = None
    if entry.type == "message":
        if parsed is None:
            parsed = Message.from_dict(entry.data["message"])
        content = [
            replace(
                block,
                tool_call=replace(
                    block.tool_call,
                    arguments=copy.deepcopy(block.tool_call.arguments)
                    if block.tool_call.arguments
                    else {},
                ),
            )
            if isinstance(block, ToolUseContent)
            else block
            for block in parsed.content
        ]
        tool_result = parsed.tool_result
        if tool_result is not None:
            tool_result = replace(
                tool_result,
                structured_content=copy.deepcopy(tool_result.structured_content)
                if tool_result.structured_content is not None
                else None,
            )
        message = replace(
            parsed,
            content=content,
            tool_result=tool_result,
            metadata=copy.deepcopy(parsed.metadata) if parsed.metadata else {},
        )
        data: dict[str, Any] = {}
    elif entry.type in _COPIED_ENTRY_TYPES:
        data = copy.deepcopy(entry.data)
    else:
        data = {}
    return TUIReplayEntry(entry.seq, entry.id, entry.type, data, message)


class RootTUIHistorySource:
    """Adapt the disposable root index to bounded, off-loop TUI reads."""

    prompt_limit = 128
    prompt_bytes = 256 * 1024

    def __init__(
        self,
        store: Any,
        *,
        replay_provider_loader: Callable[[], str | None] | None = None,
    ) -> None:
        self._store = store
        self._replay_provider_loader = replay_provider_loader
        self._replay_provider_loaded = False
        self.replay_provider: str | None = None

    def _page_sync(
        self,
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> TUIHistoryPage:
        if not self._replay_provider_loaded:
            loader = self._replay_provider_loader
            self.replay_provider = loader() if loader is not None else None
            self._replay_provider_loaded = True
        if direction == "newer":
            offset = int(cursor.value) if cursor is not None else 0
            request = {"offset": offset}
        else:
            before = int(cursor.value) if cursor is not None else None
            request = {"backward": True, "before": before}
        indexed = self._store.tui_history_index_page(request)
        if indexed is None:
            return TUIHistoryPage(())
        # Cursors count every indexed group, shown or not: a hidden row still
        # takes one position, so counting only kept rows makes pages overlap.
        window_stop = indexed.start + len(indexed.groups)
        entries = tuple(
            (position, entry)
            for position, group in enumerate(indexed.groups, indexed.start)
            for entry in group
            if entry.type != "notification"
            or (
                self._store.is_agent_notification_active(entry.id)
                and not self._store.is_agent_notification_presented_to_tui(entry.id)
            )
        )
        def bundle(entry: Any) -> tuple[list[TUIHistoryUnit], int]:
            projected: list[tuple[str, Any, Message | None]] = []
            parsed_message: Message | None = None
            if entry.type == "message":
                parsed_message = Message.from_dict(entry.data["message"])
                if (
                    parsed_message.role is MessageRole.ASSISTANT
                    and parsed_message.metadata.get(FAILED_TURN_MARKER)
                ):
                    dependency = self._store.tui_user_dependency(entry.seq)
                    if dependency is not None:
                        projected.append(
                            (dependency_unit_id(dependency.id, entry.id), dependency, None)
                        )
                result = parsed_message.tool_result
                if result is not None:
                    dependency = self._store.tui_tool_call_dependency(
                        result.tool_call_id, entry.seq
                    )
                    if dependency is not None:
                        projected.append(
                            (dependency_unit_id(dependency.id, entry.id), dependency, None)
                        )
            projected.append((entry.id, entry, parsed_message))
            units: list[TUIHistoryUnit] = []
            decoded_bytes = 0
            for entry_id, item, parsed in projected:
                value = _project_entry(item, parsed)
                units.append(TUIHistoryUnit(entry_id, value))
                decoded_bytes += len(str(value).encode("utf-8", errors="replace"))
            return units, decoded_bytes

        scan = reversed(entries) if direction == "older" else iter(entries)
        selected: list[tuple[list[TUIHistoryUnit], int]] = []
        row_count = decoded_bytes = 0
        edge = indexed.start if direction == "older" else window_stop
        for position, entry in scan:
            units, size = bundle(entry)
            if selected and (
                row_count + len(units) > 128
                or decoded_bytes + size > 1024 * 1024
            ):
                # The page ends just before the first row that does not fit.
                edge = position + 1 if direction == "older" else position
                break
            selected.append((units, size))
            row_count += len(units)
            decoded_bytes += size
        if direction == "older":
            selected.reverse()
            start, stop = edge, window_stop
        else:
            start, stop = indexed.start, edge
        units = tuple(unit for bundle_units, _size in selected for unit in bundle_units)
        segments = (TUIPaintSegment(units, decoded_bytes=decoded_bytes),) if units else ()
        return TUIHistoryPage(
            segments,
            older=HistoryCursor(str(start)) if start > 0 else None,
            newer=HistoryCursor(str(stop)) if stop < indexed.total else None,
            endpoint_id=indexed.endpoint,
            repair_generation=indexed.repair_generation,
        )

    async def page(
        self,
        cursor: HistoryCursor | None = None,
        *,
        direction: Literal["older", "newer"] = "older",
    ) -> TUIHistoryPage:
        return await self._store._to_thread_store(
            lambda: self._page_sync(cursor, direction)
        )

    def _entry_page_sync(self, entry_id: str) -> TUIHistoryPage:
        refs = self._store.branch_refs()
        position = next(
            (index for index, ref in enumerate(refs) if ref.id == entry_id), None
        )
        if position is None:
            return TUIHistoryPage(())
        return self._page_sync(HistoryCursor(str(position + 1)), "older")

    async def reveal(self, entry_id: str) -> TUIHistoryPage:
        owner = owning_entry_id(entry_id)
        return await self._store._to_thread_store(
            lambda: self._entry_page_sync(owner)
        )

    def _prompt_refs_sync(self) -> list[Any]:
        message_facts_type = _message_facts_type()
        return [
            ref for ref in self._store.branch_refs()
            if ref.type == "message"
            and isinstance(ref.facts, message_facts_type)
            and ref.facts.is_user
        ]

    def _prompt_page_from_refs(
        self,
        users: list[Any],
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]:
        boundary = len(users) if cursor is None else int(cursor.value)
        if direction == "older":
            start = max(0, boundary - self.prompt_limit)
            selected = users[start:boundary]
        else:
            start = boundary
            selected = users[start:start + self.prompt_limit]
        rows: list[tuple[str, str]] = []
        size = 0
        scanned = 0
        scan = reversed(selected) if direction == "older" else iter(selected)
        for ref in scan:
            message = Message.from_dict(self._store.entry(ref).data["message"])
            if message.metadata.get(MESSAGE_ORIGIN_METADATA) != MessageOrigin.USER:
                scanned += 1
                continue
            text = displayed_user_text(message)
            encoded = len(text.encode())
            if rows and size + encoded > self.prompt_bytes:
                break
            rows.append((ref.id, text))
            size += encoded
            scanned += 1
        if direction == "older":
            rows.reverse()
            start = boundary - scanned
            consumed = boundary
        else:
            consumed = start + scanned
        return (
            tuple(rows),
            HistoryCursor(str(start)) if start > 0 else None,
            HistoryCursor(str(consumed)) if consumed < len(users) else None,
        )

    def _prompt_page_sync(
        self,
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]:
        return self._prompt_page_from_refs(
            self._prompt_refs_sync(), cursor, direction
        )

    async def prompt_page(
        self,
        cursor: HistoryCursor | None = None,
        *,
        direction: Literal["older", "newer"] = "older",
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]:
        return await self._store._to_thread_store(
            lambda: self._prompt_page_sync(cursor, direction)
        )

    async def prompt_pages(
        self,
    ) -> AsyncIterator[tuple[tuple[str, str], ...]]:
        users = await self._store._to_thread_store(self._prompt_refs_sync)
        cursor: HistoryCursor | None = None
        while True:
            rows, older, _newer = await self._store._to_thread_store(
                lambda cursor=cursor: self._prompt_page_from_refs(
                    users, cursor, "older"
                )
            )
            if rows:
                yield rows
            if older is None:
                return
            cursor = older

    async def adjacent_visible_user(
        self, entry_id: str, *, direction: Literal["older", "newer"]
    ) -> str | None:
        """The nearest prompt before or after any row, prompt or not."""

        def read() -> str | None:
            refs = self._store.branch_refs()
            position = next(
                (index for index, ref in enumerate(refs) if ref.id == entry_id), None
            )
            if position is None:
                return None
            scan = reversed(refs[:position]) if direction == "older" else refs[position + 1:]
            message_facts_type = _message_facts_type()
            return next(
                (
                    ref.id
                    for ref in scan
                    if ref.type == "message"
                    and isinstance(ref.facts, message_facts_type)
                    and ref.facts.is_user_forkpoint
                ),
                None,
            )

        return await self._store._to_thread_store(read)

    async def search(
        self, query: str, *, limit: int = 200
    ) -> tuple[HistorySearchResult, ...]:
        cancel = threading.Event()
        worker = asyncio.get_running_loop().run_in_executor(
            None,
            lambda: self._store.tui_history_search(
                query, limit=limit, cancel=cancel
            ),
        )
        try:
            matches = await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancel.set()
            raise
        return tuple(
            HistorySearchResult(entry_id, unit_ordinal)
            for entry_id, unit_ordinal in matches
        )
