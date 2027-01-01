"""Bounded, no-sidecar history reads for one focused child session."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from ...core.store import ConversationStore, ObserverSnapshotChanged
from ...core.store._history_index import StaleHistorySnapshot
from ...core.store._row_history import project_history_entry, searchable_units
from ...core.store._rows import MessageFacts
from ...core.store.notification_context import STAGED_CONTEXT
from ...protocol.types import (
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    ToolUseContent,
    is_passive_harness_message,
    is_visible_harness_notice,
)
from ..agent_view_state import _bounded_message
from ..user import displayed_user_text
from .paged_history import (
    HistoryCursor,
    HistorySearchResult,
    TUIHistoryPage,
    TUIHistoryUnit,
    TUIPaintSegment,
)
from .root_history_source import dependency_unit_id, owning_entry_id, project_entry
from .transcript_finder import finder_row_contains


class ChildLogHistorySource:
    """Adapt a read-only child log to the shared TUI history seam."""

    prompt_limit = 128
    prompt_bytes = 256 * 1024
    row_limit = 128
    byte_limit = 1024 * 1024

    def __init__(self, path: Path) -> None:
        self.path = path
        self.replay_provider: str | None = None
        self._replay_provider_loaded = False
        self._closed = False
        self._operation_lock = asyncio.Lock()
        # One read-only store for the source's life: opening validates the whole
        # log, while each operation's refresh() rereads only what changed.
        self._store: ConversationStore | None = None
        self._store_guard = threading.Lock()
        self.pending_prompts: tuple[str, ...] = ()

    async def close(self) -> None:
        # Shielded, so a cancelled close still closes the kept store.
        await asyncio.shield(self._close())

    async def _close(self) -> None:
        async with self._operation_lock:
            with self._store_guard:
                self._closed = True
                store, self._store = self._store, None
            if store is not None:
                await asyncio.to_thread(store.close)

    def _open_store(self) -> ConversationStore:
        return ConversationStore(
            self.path.parent,
            session_id=self.path.name,
            _read_only=True,
            _observer_snapshot=True,
            _must_exist=True,
        )

    def _run_sync(self, operation: Any, *args: Any) -> Any:
        with self._store_guard:
            store, self._store = self._store, None
        try:
            if store is None:
                store = self._open_store()
            if not self._replay_provider_loaded:
                from ..checkpoints import session_replay_provider

                self.replay_provider = session_replay_provider(self.path)
                self._replay_provider_loaded = True
            try:
                result = operation(store, *args)
            except ObserverSnapshotChanged:
                # The log was replaced during the read: reopen it once and retry.
                store.close()
                store = None
                store = self._open_store()
                result = operation(store, *args)
        except BaseException:
            if store is not None:
                store.close()
            raise
        with self._store_guard:
            keep = not self._closed and self._store is None
            if keep:
                self._store = store
        if not keep:
            store.close()
        return result

    async def _run(self, operation: Any, *args: Any) -> Any:
        async with self._operation_lock:
            worker = asyncio.create_task(
                asyncio.to_thread(self._run_sync, operation, *args)
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                await asyncio.shield(asyncio.gather(worker, return_exceptions=True))
                raise

    def _refresh_refs(self, store: ConversationStore) -> tuple[Any, ...]:
        if self._closed:
            return ()
        store.refresh()
        refs = store.branch_refs()
        pending_refs = [
            ref
            for ref in refs
            if ref.type in {"pending_prompt", "pending_prompt_ack"}
        ]
        pending: dict[str, str] = {}
        for entry in store.stream_rows(pending_refs):
            if entry.type == "pending_prompt":
                pending[entry.id] = str(entry.data.get("text", ""))
            else:
                pending.pop(str(entry.data.get("prompt_id", "")), None)
        self.pending_prompts = tuple(pending.values())
        return refs

    def _dependency(
        self,
        store: ConversationStore,
        refs: tuple[Any, ...],
        position: int,
        message: Message,
    ) -> Any | None:
        if message.role is MessageRole.ASSISTANT and message.metadata.get(FAILED_TURN_MARKER):
            for ref in reversed(refs[:position]):
                if (
                    ref.type == "message"
                    and isinstance(ref.facts, MessageFacts)
                    and ref.facts.is_user_forkpoint
                ):
                    return store.entry(ref)
        result = message.tool_result
        if result is None:
            return None
        for ref in reversed(refs[:position]):
            if ref.type != "message":
                continue
            entry = store.entry(ref)
            candidate = Message.from_dict(entry.data["message"])
            if any(
                isinstance(block, ToolUseContent)
                and block.tool_call.id == result.tool_call_id
                for block in candidate.content
            ):
                return entry
        return None

    def _bundle(
        self, store: ConversationStore, refs: tuple[Any, ...], position: int
    ) -> tuple[list[TUIHistoryUnit], int]:
        ref = refs[position]
        entry = project_history_entry(store.entry(ref))
        projected: list[tuple[str, Any]] = []
        if entry.type == "message":
            raw_message = entry.data["message"]
            if (
                is_passive_harness_message(raw_message) and not is_visible_harness_notice(raw_message)
                and STAGED_CONTEXT not in raw_message.get("metadata", {})
            ):
                return [], 0
            # The per-line bound main's child replay used; the message stays whole.
            bounded = _bounded_message(raw_message)
            entry = replace(entry, data={**entry.data, "message": bounded})
            message = Message.from_dict(bounded)
            dependency = self._dependency(store, refs, position, message)
            if dependency is not None:
                projected.append((dependency_unit_id(dependency.id, entry.id), dependency))
        projected.append((entry.id, entry))
        units: list[TUIHistoryUnit] = []
        decoded_bytes = 0
        for entry_id, item in projected:
            value = project_entry(item)
            units.append(TUIHistoryUnit(entry_id, value))
            decoded_bytes += len(str(value).encode("utf-8", errors="replace"))
        return units, decoded_bytes

    def _revision(
        self, store: ConversationStore, refs: tuple[Any, ...]
    ) -> tuple[int, int, int, int, str | None]:
        stat = os.stat(store.path)
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            refs[-1].id if refs else None,
        )

    def _cursor(
        self,
        refs: tuple[Any, ...],
        boundary: int,
        revision: tuple[int, int, int, int, str | None],
    ) -> HistoryCursor:
        if boundary < len(refs):
            side, entry_id = "before", refs[boundary].id
        else:
            side, entry_id = "after", refs[-1].id
        return HistoryCursor(json.dumps((revision, side, entry_id), separators=(",", ":")))

    def _boundary(
        self,
        refs: tuple[Any, ...],
        cursor: HistoryCursor | None,
        revision: tuple[int, int, int, int, str | None],
    ) -> int:
        if cursor is None:
            return len(refs)
        try:
            stored_revision, side, entry_id = json.loads(cursor.value)
        except (TypeError, ValueError) as exc:
            raise StaleHistorySnapshot("child history cursor is invalid") from exc
        if tuple(stored_revision) != revision:
            raise StaleHistorySnapshot("child history revision changed")
        position = next(
            (index for index, ref in enumerate(refs) if ref.id == entry_id), None
        )
        if position is None:
            raise StaleHistorySnapshot("child history cursor row changed")
        return position if side == "before" else position + 1

    def _page_from_refs(
        self,
        store: ConversationStore,
        refs: tuple[Any, ...],
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> TUIHistoryPage:
        revision = self._revision(store, refs)
        boundary = self._boundary(refs, cursor, revision)
        positions = (
            range(boundary - 1, -1, -1)
            if direction == "older"
            else range(boundary, len(refs))
        )
        selected: list[tuple[list[TUIHistoryUnit], int]] = []
        row_count = decoded_bytes = consumed = 0
        for position in positions:
            units, size = self._bundle(store, refs, position)
            if selected and (
                row_count + len(units) > self.row_limit
                or decoded_bytes + size > self.byte_limit
            ):
                break
            selected.append((units, size))
            row_count += len(units)
            decoded_bytes += size
            consumed += 1
        if direction == "older":
            selected.reverse()
            start = boundary - consumed
            stop = boundary
        else:
            start = boundary
            stop = boundary + consumed
        units = tuple(unit for bundle, _size in selected for unit in bundle)
        segments = (TUIPaintSegment(units, decoded_bytes=decoded_bytes),) if units else ()
        endpoint = refs[-1].id if refs else None
        return TUIHistoryPage(
            segments,
            older=self._cursor(refs, start, revision) if start > 0 else None,
            newer=self._cursor(refs, stop, revision) if stop < len(refs) else None,
            endpoint_id=endpoint,
            repair_generation=json.dumps(revision[:2], separators=(",", ":")),
        )

    def _page_sync(
        self,
        store: ConversationStore,
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> TUIHistoryPage:
        refs = self._refresh_refs(store)
        return self._page_from_refs(store, refs, cursor, direction)

    async def file_revision(self) -> tuple[int, int, int, int]:
        """Return the log's identity, size, and mtime: a cheap change check."""

        stat = await asyncio.to_thread(os.stat, self.path / "conversation.jsonl")
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    async def page(
        self,
        cursor: HistoryCursor | None = None,
        *,
        direction: Literal["older", "newer"] = "older",
    ) -> TUIHistoryPage:
        return await self._run(self._page_sync, cursor, direction)

    def _entry_page_sync(
        self, store: ConversationStore, entry_id: str
    ) -> TUIHistoryPage:
        refs = self._refresh_refs(store)
        position = next(
            (index for index, ref in enumerate(refs) if ref.id == entry_id), None
        )
        if position is None:
            return TUIHistoryPage(())
        revision = self._revision(store, refs)
        return self._page_from_refs(
            store, refs, self._cursor(refs, position + 1, revision), "older"
        )

    async def reveal(self, entry_id: str) -> TUIHistoryPage:
        return await self._run(self._entry_page_sync, owning_entry_id(entry_id))

    def _prompt_refs(self, refs: tuple[Any, ...]) -> list[Any]:
        return [
            ref
            for ref in refs
            if ref.type == "message"
            and isinstance(ref.facts, MessageFacts)
            and ref.facts.is_user
        ]

    def _prompt_page_from_refs(
        self,
        store: ConversationStore,
        refs: tuple[Any, ...],
        users: list[Any],
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]:
        revision = self._revision(store, refs)
        boundary = self._boundary(users, cursor, revision)
        if direction == "older":
            start = max(0, boundary - self.prompt_limit)
            selected = users[start:boundary]
        else:
            start = boundary
            selected = users[start : start + self.prompt_limit]
        rows: list[tuple[str, str]] = []
        size = scanned = 0
        scan = reversed(selected) if direction == "older" else iter(selected)
        for ref in scan:
            raw_message = store.entry(ref).data["message"]
            if is_passive_harness_message(raw_message):
                continue
            message = Message.from_dict(raw_message)
            scanned += 1
            if message.metadata.get(MESSAGE_ORIGIN_METADATA) not in {
                MessageOrigin.USER,
                MessageOrigin.AGENT_PROMPT,
            }:
                continue
            text = displayed_user_text(message)
            encoded = len(text.encode())
            if rows and size + encoded > self.prompt_bytes:
                scanned -= 1
                break
            rows.append((ref.id, text))
            size += encoded
        if direction == "older":
            rows.reverse()
            start = boundary - scanned
            consumed = boundary
        else:
            consumed = start + scanned
        return (
            tuple(rows),
            self._cursor(users, start, revision) if start > 0 else None,
            self._cursor(users, consumed, revision) if consumed < len(users) else None,
        )

    def _prompt_page_sync(
        self,
        store: ConversationStore,
        cursor: HistoryCursor | None,
        direction: Literal["older", "newer"],
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]:
        refs = self._refresh_refs(store)
        users = self._prompt_refs(refs)
        return self._prompt_page_from_refs(
            store, refs, users, cursor, direction
        )

    async def prompt_page(
        self,
        cursor: HistoryCursor | None = None,
        *,
        direction: Literal["older", "newer"] = "older",
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]:
        return await self._run(self._prompt_page_sync, cursor, direction)

    async def prompt_pages(self) -> AsyncIterator[tuple[tuple[str, str], ...]]:
        cursor: HistoryCursor | None = None
        while True:
            rows, older, _newer = await self.prompt_page(cursor, direction="older")
            if rows:
                yield rows
            if older is None:
                return
            cursor = older

    def _adjacent_user_sync(
        self,
        store: ConversationStore,
        entry_id: str,
        direction: Literal["older", "newer"],
    ) -> str | None:
        users = [
            ref
            for ref in self._refresh_refs(store)
            if ref.type == "message"
            and isinstance(ref.facts, MessageFacts)
            and ref.facts.is_user_forkpoint
        ]
        positions = {ref.id: index for index, ref in enumerate(users)}
        position = positions.get(entry_id)
        if position is None:
            return None
        target = position + (-1 if direction == "older" else 1)
        return users[target].id if 0 <= target < len(users) else None

    async def adjacent_visible_user(
        self, entry_id: str, *, direction: Literal["older", "newer"]
    ) -> str | None:
        return await self._run(self._adjacent_user_sync, entry_id, direction)

    def _search_sync(
        self,
        store: ConversationStore,
        query: str,
        limit: int,
        cancel: threading.Event,
    ) -> tuple[HistorySearchResult, ...]:
        matches: list[HistorySearchResult] = []
        refs = self._refresh_refs(store)
        for entry in store.stream_rows(reversed(refs), batch=256):
            if cancel.is_set():
                break
            raw_message = entry.data.get("message")
            if isinstance(raw_message, dict) and is_passive_harness_message(raw_message):
                continue
            # Root's unit projection, matched the way a finder row matches, so
            # every durable hit has a finder row.
            for ordinal, text in enumerate(searchable_units(entry.type, entry.data)):
                if finder_row_contains(text, query):
                    matches.append(HistorySearchResult(entry.id, ordinal))
                    if len(matches) == limit:
                        return tuple(matches)
        return tuple(matches)

    async def search(
        self, query: str, *, limit: int = 200
    ) -> tuple[HistorySearchResult, ...]:
        cancel = threading.Event()
        async with self._operation_lock:
            worker = asyncio.create_task(
                asyncio.to_thread(
                    self._run_sync, self._search_sync, query, limit, cancel
                )
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancel.set()
                await asyncio.shield(asyncio.gather(worker, return_exceptions=True))
                raise
