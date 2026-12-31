"""Bounded root-session history reads for the terminal UI."""

from __future__ import annotations

import asyncio
import copy
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from ...core.store._row_history import WATCH_RECEIPT, project_history_entry
from ...core.store._rows import MessageFacts
from ...core.store.notification_context import ASSOCIATED_EVENT, STAGED_CONTEXT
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


def shown_entry_id(unit_id: str) -> str:
    """Return the store entry a history unit shows: a dependency card shows its dependency."""

    return unit_id.partition(_DEPENDENCY)[0]


def owning_entry_id(unit_id: str) -> str:
    """Return the store entry whose bundle holds this history unit."""

    return unit_id.rpartition(_DEPENDENCY)[2]


def project_entry(entry: Any) -> TUIReplayEntry:
    entry = project_history_entry(entry)
    message = None
    if entry.type == "message":
        parsed = Message.from_dict(entry.data["message"])
        content = [
            replace(
                block,
                tool_call=replace(
                    block.tool_call,
                    arguments=copy.deepcopy(block.tool_call.arguments),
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
                structured_content=copy.deepcopy(tool_result.structured_content),
            )
        message = replace(
            parsed,
            content=content,
            tool_result=tool_result,
            metadata=copy.deepcopy(parsed.metadata),
        )
        data: dict[str, Any] = {}
    elif entry.type in {
        "approval_resolution", "checkpoint", "fork", "compaction", "notification",
        "notification_ack", "notification_tui_presented", "turn_end", "warning", "session_tree_budget_window_event",
        WATCH_RECEIPT,
    }:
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
        def association_units(entry: Any) -> tuple[list[TUIHistoryUnit], int]:
            data = (indexed.association_owners or {}).get(entry.id)
            if data is None:
                return [], 0
            row_id = f"{entry.id}:{ASSOCIATED_EVENT}"
            value = TUIReplayEntry(entry.seq, row_id, ASSOCIATED_EVENT, data)
            return [TUIHistoryUnit(row_id, value)], len(str(data).encode())

        def bundle(entry: Any) -> tuple[list[TUIHistoryUnit], int]:
            projected: list[tuple[str, Any]] = []
            if entry.type == "message":
                message = Message.from_dict(entry.data["message"])
                if STAGED_CONTEXT in message.metadata and indexed.association_owners is not None:
                    # The derived owner (if any), not the private staged frame, is public.
                    return association_units(entry)
                if (
                    message.role is MessageRole.ASSISTANT
                    and message.metadata.get(FAILED_TURN_MARKER)
                ):
                    dependency = self._store.tui_user_dependency(entry.seq)
                    if dependency is not None:
                        projected.append(
                            (dependency_unit_id(dependency.id, entry.id), dependency)
                        )
                result = message.tool_result
                if result is not None:
                    dependency = self._store.tui_tool_call_dependency(
                        result.tool_call_id, entry.seq
                    )
                    if dependency is not None:
                        projected.append(
                            (dependency_unit_id(dependency.id, entry.id), dependency)
                        )
            elif entry.type in {"notification_tui_presented", "notification_ack"}:
                # A delivered card shows at the row that settled it: where it printed live.
                # Only the settling marker (``settling_marker_ids``) carries it; the store
                # fold knows of a presentation marker on a page that is not loaded.
                notification_id = entry.data["notification_id"]
                if (
                    entry.type == "notification_tui_presented"
                    or not self._store.is_agent_notification_presented_to_tui(notification_id)
                ) and (
                    notification := self._store.tui_notification_dependency(
                        notification_id, entry.seq
                    )
                ) is not None:
                    entry = replace(entry, data={**entry.data, "notification": notification.data})
            elif entry.type == "approval_resolution":
                call = self._store.tui_approval_call(entry.data["request_id"], entry.seq)
                if call is not None:
                    entry = replace(entry, data={
                        **entry.data, "tool_name": call["name"],
                        "tool_arguments": call.get("arguments"),
                    })
            projected.append((entry.id, entry))
            units: list[TUIHistoryUnit] = []
            decoded_bytes = 0
            for entry_id, item in projected:
                value = project_entry(item)
                units.append(TUIHistoryUnit(entry_id, value))
                decoded_bytes += len(str(value).encode("utf-8", errors="replace"))
            association, size = association_units(entry)
            return units + association, decoded_bytes + size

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
        target = next((ref for ref in refs if ref.id == entry_id), None)
        if target is None:
            return TUIHistoryPage(())
        position = next(index for index, ref in enumerate(refs) if ref.id == entry_id)
        return self._page_sync(HistoryCursor(str(position + 1)), "older")

    async def reveal(self, entry_id: str) -> TUIHistoryPage:
        owner = owning_entry_id(entry_id)
        return await self._store._to_thread_store(
            lambda: self._entry_page_sync(owner)
        )

    async def first_entry_id(self) -> str | None:
        """The oldest entry on the active branch that the TUI can reveal."""

        def read() -> str | None:
            for ref in self._store.branch_refs():
                if ref.type != "notification" or (
                    self._store.is_agent_notification_active(ref.id)
                    and not self._store.is_agent_notification_presented_to_tui(ref.id)
                ):
                    return ref.id
            return None

        return await self._store._to_thread_store(read)

    def _prompt_refs_sync(self) -> list[Any]:
        return [
            ref for ref in self._store.branch_refs()
            if ref.type == "message"
            and isinstance(ref.facts, MessageFacts)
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
            return next(
                (
                    ref.id
                    for ref in scan
                    if ref.type == "message"
                    and isinstance(ref.facts, MessageFacts)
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
