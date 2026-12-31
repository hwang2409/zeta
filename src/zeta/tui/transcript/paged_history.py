"""Bounded, asynchronous state for paged transcript and prompt history."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, Protocol, TypeVar

from ...core.store._history_index import StaleHistorySnapshot

logger = logging.getLogger(__name__)
_ReadResult = TypeVar("_ReadResult")


def _plain_bytes(value: Any) -> int:
    """UTF-8 bytes of the plain text a printed row shows, without a render.

    Text-like rows give ``plain``; Panel, Padding and Align wrap one ``renderable``;
    a Group holds ``renderables``. Any other renderable counts 0: the row cap bounds it.
    """

    if isinstance(value, str):
        return len(value.encode("utf-8", errors="replace"))
    plain = getattr(value, "plain", None)
    if isinstance(plain, str):
        return len(plain.encode("utf-8", errors="replace"))
    inner = getattr(value, "renderable", None)
    if inner is not None:
        return _plain_bytes(inner)
    return sum(_plain_bytes(child) for child in getattr(value, "renderables", ()))


@dataclass(frozen=True, slots=True)
class HistoryCursor:
    value: str


@dataclass(frozen=True, slots=True)
class HistorySearchResult:
    entry_id: str
    unit_ordinal: int = 0


@dataclass(frozen=True, slots=True)
class TUIHistoryUnit:
    entry_id: str
    value: Any
    unit_ordinal: int = 0
    text_offset: int = 0
    is_user: bool = False


@dataclass(frozen=True, slots=True)
class TUIPaintSegment:
    units: tuple[TUIHistoryUnit, ...]
    first_entry_id: str | None = None
    last_entry_id: str | None = None
    decoded_bytes: int = 0

    def __post_init__(self) -> None:
        if self.first_entry_id is None and self.units:
            object.__setattr__(self, "first_entry_id", self.units[0].entry_id)
        if self.last_entry_id is None and self.units:
            object.__setattr__(self, "last_entry_id", self.units[-1].entry_id)


@dataclass(frozen=True, slots=True)
class TUIHistoryPage:
    segments: tuple[TUIPaintSegment, ...]
    older: HistoryCursor | None = None
    newer: HistoryCursor | None = None
    endpoint_id: str | None = None
    repair_generation: str | None = None

    @property
    def units(self) -> tuple[TUIHistoryUnit, ...]:
        return tuple(unit for segment in self.segments for unit in segment.units)


class TUIHistorySource(Protocol):
    async def page(
        self,
        cursor: HistoryCursor | None = None,
        *,
        direction: Literal["older", "newer"] = "older",
    ) -> TUIHistoryPage: ...

    async def reveal(self, entry_id: str) -> TUIHistoryPage: ...

    async def prompt_page(
        self,
        cursor: HistoryCursor | None = None,
        *,
        direction: Literal["older", "newer"] = "older",
    ) -> tuple[tuple[tuple[str, str], ...], HistoryCursor | None, HistoryCursor | None]: ...

    def prompt_pages(
        self,
    ) -> AsyncIterator[tuple[tuple[str, str], ...]]: ...

    async def adjacent_visible_user(
        self, entry_id: str, *, direction: Literal["older", "newer"]
    ) -> str | None: ...

    async def search(
        self, query: str, *, limit: int = 200
    ) -> tuple[HistorySearchResult, ...]: ...


@dataclass(frozen=True, slots=True)
class PageDescriptor:
    key: str
    page: TUIHistoryPage


class PagedTranscriptHistory:
    """Own one contiguous, bounded deque of transcript paint segments."""

    max_pages = 4
    max_scalar_tokens = 6
    max_segment_rows = 128
    max_segment_bytes = 1024 * 1024

    def __init__(self, source: TUIHistorySource) -> None:
        self.source: TUIHistorySource | None = source
        self.generation = 0
        self.endpoint_id: str | None = None
        self._segments: deque[PageDescriptor] = deque()
        self._older: HistoryCursor | None = None
        self._newer: HistoryCursor | None = None
        self._frozen_endpoint: str | None = None
        # Positive while stored rows newer than the resident pages are missing
        # from them; a newer read that reaches the tail subtracts what it saw.
        self._unread_tail = 0
        self._anchor: tuple[str, int, int] | None = None
        self._reveal_target: str | None = None
        self._loads: dict[
            tuple[int, str | None, str, str | None], asyncio.Task[Any]
        ] = {}
        self._live_sequence = 0
        # Printed notices the store never holds, with the stored row each follows,
        # oldest first: a stored page shows them again after their live segment left.
        self._notices: deque[tuple[str, TUIHistoryUnit, int]] = deque()
        self._notice_bytes = 0

    @property
    def pages(self) -> tuple[TUIHistoryPage, ...]:
        notices: dict[str, list[TUIHistoryUnit]] = {}
        for after, notice, _size in self._notices:
            notices.setdefault(after, []).append(notice)
        seen: set[tuple[str, int]] = set()
        pages: list[TUIHistoryPage] = []
        for descriptor in self._segments:
            units: list[TUIHistoryUnit] = []
            for unit in descriptor.page.units:
                following = (
                    () if descriptor.key.startswith("live:") else notices.get(unit.entry_id, ())
                )
                for shown in (unit, *following):
                    identity = (shown.entry_id, shown.unit_ordinal)
                    if identity not in seen:
                        seen.add(identity)
                        units.append(shown)
            if units:
                pages.append(
                    TUIHistoryPage(
                        (TUIPaintSegment(tuple(units), decoded_bytes=descriptor.page.segments[0].decoded_bytes),),
                        older=descriptor.page.older,
                        newer=descriptor.page.newer,
                        endpoint_id=descriptor.page.endpoint_id,
                        repair_generation=descriptor.page.repair_generation,
                    )
                )
        return tuple(pages)

    @property
    def descriptors(self) -> tuple[PageDescriptor, ...]:
        return tuple(self._segments)

    @property
    def scalar_tokens(self) -> tuple[object | None, ...]:
        return (
            self._older,
            self._newer,
            self._frozen_endpoint,
            self._unread_tail,
            self._anchor,
            self._reveal_target,
        )

    @property
    def anchor(self) -> tuple[str, int, int] | None:
        return self._anchor

    @property
    def can_load_older(self) -> bool:
        return self._older is not None

    @property
    def can_load_newer(self) -> bool:
        return self._newer is not None or self._unread_tail > 0

    def set_anchor(self, entry_id: str, unit_ordinal: int, text_offset: int) -> None:
        self._anchor = (entry_id, unit_ordinal, text_offset)

    def cancel_pending(self) -> tuple[asyncio.Task[Any], ...]:
        """Cancel reads without dropping the active resident pages."""

        self.generation += 1
        tasks = tuple(self._loads.values())
        for task in tasks:
            task.cancel()
        self._loads.clear()
        return tasks

    async def close(self) -> None:
        """Invalidate publication without waiting for executor-backed reads."""

        self.reset()
        self.source = None
        await asyncio.sleep(0)

    def reset(self, *, endpoint_id: str | None = None, keep_live: bool = False) -> None:
        """Drop the resident pages; ``keep_live`` keeps the printed rows.

        A kept live segment pages older from its position, so the next read
        loads the stored rows before it.
        """

        self.generation += 1
        for task in self._loads.values():
            task.cancel()
        self._loads.clear()
        live = [d for d in self._segments if d.key.startswith("live:")] if keep_live else []
        self._segments.clear()
        self._segments.extend(live)
        self._unread_tail = 0
        self._frozen_endpoint = endpoint_id
        self.endpoint_id = endpoint_id
        self._anchor = None
        self._reveal_target = None
        self._refresh_edges()

    def _refresh_edges(self) -> None:
        if not self._segments:
            self._older = self._newer = None
            return
        self._older = self._segments[0].page.older
        newest_durable = next(
            (
                descriptor
                for descriptor in reversed(self._segments)
                if not descriptor.key.startswith("live:")
            ),
            None,
        )
        self._newer = (
            newest_durable.page.newer if newest_durable is not None else None
        )

    def _edge(self, direction: Literal["older", "newer"]) -> tuple[HistoryCursor | None, bool]:
        """The cursor of the next read, and whether it rereads the newest durable page.

        A newest page read at the old tail has no newer cursor; when rows were
        written after it, reading forward from its start finds that cursor.
        """

        if direction == "older":
            return self._older, False
        newest_durable = next(
            (d for d in reversed(self._segments) if not d.key.startswith("live:")), None
        )
        if self._newer is None and self._unread_tail and newest_durable is not None:
            return newest_durable.page.older, True
        return self._newer, False

    def _descriptor(self, page: TUIHistoryPage, index: int = 0) -> PageDescriptor:
        segment = page.segments[index]
        key = segment.first_entry_id or f"{page.endpoint_id}:{index}:{self.generation}"
        return PageDescriptor(
            key,
            TUIHistoryPage(
                (segment,),
                older=page.older if index == 0 else None,
                newer=page.newer if index == len(page.segments) - 1 else None,
                endpoint_id=page.endpoint_id,
                repair_generation=page.repair_generation,
            ),
        )

    def holds(self, entry_id: str) -> bool:
        """True when a resident page shows the row ``entry_id``."""

        return any(unit.entry_id == entry_id for page in self.pages for unit in page.units)

    def append_notice(self, value: Any, *, after: str | None, position: int) -> str:
        """Print a row the store never holds after the stored row ``after``; return its id.

        The newest notices stay known beyond the resident pages (bounded like one
        segment), so any page that shows ``after`` shows them again.
        """

        self._live_sequence += 1
        entry_id = f"notice:{self._live_sequence}"
        if after is not None:
            self.keep_notice(TUIHistoryUnit(entry_id, value), after=after)
        self.append_live(entry_id, value, position=position)
        return entry_id

    def keep_notice(self, unit: TUIHistoryUnit, *, after: str) -> None:
        """Keep the printed row ``unit`` as a notice after the stored row ``after``.

        Any page that shows ``after`` shows ``unit`` next; its printed copy shows once.
        """

        size = _plain_bytes(unit.value)
        self._notices.append((after, unit, size))
        self._notice_bytes += size
        while len(self._notices) > self.max_segment_rows or (
            self._notice_bytes > self.max_segment_bytes and len(self._notices) > 1
        ):
            self._notice_bytes -= self._notices.popleft()[2]

    def prints(self, units: list[tuple[str, int]]) -> bool:
        """True when every printed unit in ``units`` is still resident."""

        return {
            (unit.entry_id, unit.unit_ordinal)
            for descriptor in self._segments
            if descriptor.key.startswith("live:")
            for unit in descriptor.page.units
        }.issuperset(units)

    def mark_unread(self) -> None:
        """A stored row the resident pages miss: the newer edge reads it.

        With no stored page resident and no read in flight, the next page read
        starts at the tail. A read in flight may have read before the row was
        stored, so the row counts as unread once its page lands.
        """

        if self._loads or any(not descriptor.key.startswith("live:") for descriptor in self._segments):
            self._unread_tail += 1

    def drop_live(self, units: list[tuple[str, int]]) -> None:
        """Drop printed units that a resident page now shows in stored form."""

        self._segments = self._live_units_removed(set(units))
        self._refresh_edges()

    def collapse_live(self, units: list[tuple[str, int]], stored: TUIHistoryUnit) -> None:
        """The printed ``units`` become the stored row ``stored``, in the place of the first.

        A stored page that holds the row then drops it like any printed copy.
        """

        for index, descriptor in enumerate(self._segments):
            page_units = list(descriptor.page.units)
            at = next(
                (
                    position
                    for position, unit in enumerate(page_units)
                    if descriptor.key.startswith("live:")
                    and (unit.entry_id, unit.unit_ordinal) == units[0]
                ),
                None,
            )
            if at is None:
                continue
            page_units[at] = stored
            self._segments[index] = PageDescriptor(
                descriptor.key,
                TUIHistoryPage(
                    (
                        TUIPaintSegment(
                            tuple(page_units),
                            decoded_bytes=descriptor.page.segments[0].decoded_bytes,
                        ),
                    ),
                    older=descriptor.page.older,
                    newer=descriptor.page.newer,
                    endpoint_id=descriptor.page.endpoint_id,
                    repair_generation=descriptor.page.repair_generation,
                ),
            )
            break
        self.drop_live(units[1:])

    def next_ordinal(self, entry_id: str) -> int:
        """The first unit ordinal under ``entry_id`` that no printed unit uses."""

        return 1 + max(
            (
                unit.unit_ordinal
                for descriptor in self._segments
                if descriptor.key.startswith("live:")
                for unit in descriptor.page.units
                if unit.entry_id == entry_id
            ),
            default=-1,
        )

    def anchor_notice(self, notice_id: str, *, after: str) -> None:
        """Move the printed notice ``notice_id`` to follow the stored row ``after``."""

        self._notices = deque(
            (after if notice.entry_id == notice_id else anchor, notice, size)
            for anchor, notice, size in self._notices
        )

    async def load_past(
        self, direction: Literal["older", "newer"], edge_row: str | None
    ) -> TUIHistoryPage:
        """Load the page past the view's edge, whose row there is ``edge_row``.

        The view can still show rows the resident pages evicted (printed before
        newer pages arrived). An older load then reads the rows around that row:
        the page before the oldest resident row would not touch the view.
        """

        if direction == "older" and edge_row is not None and not self.holds(edge_row):
            page = await self.reveal(edge_row)
            if page.segments:
                return page
        return await self.load(direction)

    def append_live(
        self, entry_id: str, value: Any, *, position: int, unit_ordinal: int = 0
    ) -> None:
        """Rotate provisional tail rows through the same bounded segment deque.

        ``position`` is the branch position of the row: every stored row before
        it is older, so a live segment that starts here pages older from it.
        """

        size = _plain_bytes(value)
        unit = TUIHistoryUnit(entry_id, value, unit_ordinal=unit_ordinal)
        for index, descriptor in enumerate(self._segments):
            units = list(descriptor.page.units)
            for unit_index, existing in enumerate(units):
                if (existing.entry_id, existing.unit_ordinal) == (
                    entry_id,
                    unit_ordinal,
                ):
                    units[unit_index] = unit
                    self._segments[index] = PageDescriptor(
                        descriptor.key,
                        TUIHistoryPage(
                            (
                                TUIPaintSegment(
                                    tuple(units),
                                    decoded_bytes=descriptor.page.segments[0].decoded_bytes,
                                ),
                            ),
                            older=descriptor.page.older,
                            newer=descriptor.page.newer,
                            endpoint_id=descriptor.page.endpoint_id,
                            repair_generation=descriptor.page.repair_generation,
                        ),
                    )
                    return
        if self.can_load_newer and not entry_id.startswith(("live:", "notice:")):
            # The resident pages end before the session tail, so this stored
            # row would leave a gap: the newer edge reads it from the source.
            self._unread_tail += 1
            return
        tail = self._segments[-1] if self._segments else None
        if (
            tail is not None
            and tail.key.startswith("live:")
            and len(tail.page.units) < self.max_segment_rows
            and tail.page.segments[0].decoded_bytes + size <= self.max_segment_bytes
        ):
            units = (*tail.page.units, unit)
            self._segments[-1] = PageDescriptor(
                tail.key,
                TUIHistoryPage(
                    (TUIPaintSegment(units, decoded_bytes=tail.page.segments[0].decoded_bytes + size),),
                    older=tail.page.older,
                    newer=None,
                    endpoint_id=self.endpoint_id,
                ),
            )
        else:
            self._live_sequence += 1
            self._segments.append(
                PageDescriptor(
                    f"live:{self._live_sequence}",
                    TUIHistoryPage(
                        (TUIPaintSegment((unit,), decoded_bytes=size),),
                        older=HistoryCursor(str(position)) if position else None,
                        newer=None,
                        endpoint_id=self.endpoint_id,
                    ),
                )
            )
        self._evict_over_cap()
        self._refresh_edges()

    def _evict_over_cap(self) -> None:
        """Evict the oldest segments until the deque fits its page cap."""

        while len(self._segments) > self.max_pages:
            oldest, next_oldest = self._segments[0], self._segments[1]
            if (
                self.can_load_newer
                and not oldest.key.startswith("live:")
                and next_oldest.key.startswith("live:")
            ):
                # The window ends before the tail: keep its last stored page, which
                # holds the newer edge, and drop the oldest printed notices.
                del self._segments[1]
            else:
                self._segments.popleft()

    async def load(self, direction: Literal["older", "newer"] = "older") -> TUIHistoryPage:
        edge = self._edge(direction)
        cursor, reread = edge
        if cursor is None and not reread and (self._segments or direction == "newer"):
            # The edge ended after the caller saw it open, or no stored page is
            # resident yet to read forward from; a None cursor reads the far end.
            return TUIHistoryPage(())
        key = (
            self.generation,
            self.endpoint_id,
            "reread" if reread else direction,
            cursor.value if cursor else None,
        )
        task = self._loads.get(key)
        if task is None:
            generation = self.generation
            source = self.source
            if source is None:
                return TUIHistoryPage(())
            unread = self._unread_tail
            task = asyncio.create_task(source.page(cursor, direction=direction))
            self._loads[key] = task
            try:
                try:
                    page = await task
                finally:
                    if self._loads.get(key) is task:
                        del self._loads[key]
            except StaleHistorySnapshot:
                if generation != self.generation or source is not self.source:
                    return TUIHistoryPage(())
                return await self._recover_stale(source)
            if generation != self.generation or source is not self.source:
                return TUIHistoryPage(())
            if edge != self._edge(direction):
                # The edge moved while this page loaded, so it no longer
                # touches the resident pages: drop it and load the new edge.
                return await self.load(direction)
            if not self.adopt(page, direction=direction, replace_newest=reread):
                return TUIHistoryPage(())
            if direction == "newer" and self._newer is None:
                # The page was read after these rows were written.
                self._unread_tail -= unread
            return page
        return await task

    async def _recover_stale(self, source: TUIHistorySource) -> TUIHistoryPage:
        anchor = self._anchor
        self.reset()
        self._anchor = anchor
        generation = self.generation
        page = await self._read(
            ("recover", None), source.reveal(anchor[0]) if anchor else source.page()
        )
        if generation != self.generation or source is not self.source:
            return TUIHistoryPage(())
        self.adopt(page)
        return page

    def _live_units_removed(
        self, durable_units: set[tuple[str, int]]
    ) -> deque[PageDescriptor]:
        """The resident segments without the live units a stored page now holds."""

        reconciled: deque[PageDescriptor] = deque()
        for descriptor in self._segments:
            if not descriptor.key.startswith("live:"):
                reconciled.append(descriptor)
                continue
            retained = tuple(
                unit
                for unit in descriptor.page.units
                if (unit.entry_id, unit.unit_ordinal) not in durable_units
            )
            if not retained:
                continue
            decoded_bytes = sum(_plain_bytes(unit.value) for unit in retained)
            reconciled.append(
                PageDescriptor(
                    descriptor.key,
                    TUIHistoryPage(
                        (TUIPaintSegment(retained, decoded_bytes=decoded_bytes),),
                        older=descriptor.page.older,
                        newer=descriptor.page.newer,
                        endpoint_id=descriptor.page.endpoint_id,
                        repair_generation=descriptor.page.repair_generation,
                    ),
                )
            )
        return reconciled

    def adopt(
        self,
        page: TUIHistoryPage,
        *,
        direction: Literal["older", "newer"] = "older",
        replace_newest: bool = False,
    ) -> bool:
        """Attach ``page`` at one edge; False when it was empty or not adjacent.

        ``replace_newest`` swaps a reread of the newest durable page in place.
        """

        if not page.segments:
            return False
        if page.endpoint_id is not None:
            self.endpoint_id = page.endpoint_id
            self._frozen_endpoint = page.endpoint_id
        durable_units = {
            (unit.entry_id, unit.unit_ordinal) for unit in page.units
        }
        reconciled = self._live_units_removed(durable_units)
        descriptors = [self._descriptor(page, index) for index in range(len(page.segments))]
        evicted_live = 0
        if direction == "older":
            for descriptor in reversed(descriptors):
                reconciled.appendleft(descriptor)
            while len(reconciled) > self.max_pages:
                # An evicted live row leaves the newest page short of the tail.
                evicted_live += reconciled.pop().key.startswith("live:")
        else:
            live_index = next(
                (
                    index
                    for index, descriptor in enumerate(reconciled)
                    if descriptor.key.startswith("live:")
                ),
                len(reconciled),
            )
            if replace_newest:
                live_index -= 1
                del reconciled[live_index]
            for descriptor in descriptors:
                reconciled.insert(live_index, descriptor)
                live_index += 1
            while len(reconciled) > self.max_pages:
                reconciled.popleft()
        # Resident durable pages must stay adjacent and in order. A page that
        # breaks that is a bug; drop it so the resident pages stay usable.
        durable = [d for d in reconciled if not d.key.startswith("live:")]
        for older, newer in pairwise(durable):
            if older.page.newer != newer.page.older:
                logger.error(
                    "history pages not adjacent: %s ends at %s but %s starts at %s",
                    older.key,
                    older.page.newer,
                    newer.key,
                    newer.page.older,
                )
                return False
        self._segments = reconciled
        self._unread_tail += evicted_live
        self._refresh_edges()
        return True

    async def reveal(self, entry_id: str | None) -> TUIHistoryPage:
        """Replace resident pages around an entry, or at the tail if not specified.

        A notice is revealed with the stored row it follows.
        """

        entry_id = next(
            (after for after, notice, _size in self._notices if notice.entry_id == entry_id),
            entry_id,
        )
        self._reveal_target = entry_id
        source = self.source
        if source is None:
            return TUIHistoryPage(())
        # The latest reveal or reset wins; loads started before it belong to
        # the pages it replaces.
        self.generation += 1
        generation = self.generation
        if entry_id is None:
            # Keep the scrolled window live until a tail restore can publish.
            page = await self._read(("tail", None), source.page())
            if not page.segments or generation != self.generation or source is not self.source:
                return TUIHistoryPage(())
            self.reset(endpoint_id=self.endpoint_id)
            self.adopt(page)
            return page
        page = await self._read(("reveal", entry_id), source.reveal(entry_id))
        # The revealed page ends at the target; rows after it let the view put
        # the target on the top row. One huge row (a compaction) can fill a
        # whole page, so read until a page of rows follows. All reads finish
        # before any page is replaced, so keys pressed meanwhile page the old
        # view and never mix with the revealed pages.
        pages = [page] if page.segments else []
        while (
            pages
            and generation == self.generation
            and source is self.source
            and pages[-1].newer is not None
            and sum(len(read.segments) for read in pages) < self.max_pages
            and sum(len(read.units) for read in pages[1:]) < self.max_segment_rows
        ):
            cursor = pages[-1].newer
            newer = await self._read(
                ("newer", cursor.value), source.page(cursor, direction="newer")
            )
            if not newer.segments:
                break
            pages.append(newer)
        if not pages or generation != self.generation or source is not self.source:
            # A later reveal or reset owns the view now.
            return TUIHistoryPage(())
        self._segments.clear()
        for read in pages:
            self.adopt(read, direction="newer")
        return page

    async def reveal_first(self) -> str | None:
        """Replace resident pages at the oldest entry of the source."""

        source = self.source
        first_entry_id = getattr(source, "first_entry_id", None)
        if source is None or first_entry_id is None:
            return None
        generation = self.generation
        target = await self._read(("first", None), first_entry_id())
        if generation != self.generation or source is not self.source or target is None:
            return None
        return target if (await self.reveal(target)).segments else None

    async def _read(
        self, what: tuple[str, str | None], read: Coroutine[Any, Any, _ReadResult]
    ) -> _ReadResult:
        """Run one source read as a task that a reset cancels."""

        key = (self.generation, self.endpoint_id, *what)
        task = asyncio.create_task(read)
        self._loads[key] = task
        try:
            return await task
        finally:
            if self._loads.get(key) is task:
                del self._loads[key]

    async def navigate_user(
        self, entry_id: str, direction: Literal["older", "newer"]
    ) -> str | None:
        source = self.source
        if source is None:
            return None
        generation = self.generation
        target = await self._read(
            (f"user:{direction}", entry_id),
            source.adjacent_visible_user(entry_id, direction=direction),
        )
        if generation != self.generation or source is not self.source or target is None:
            return None
        return target if (await self.reveal(target)).segments else None

    async def search(self, query: str) -> tuple[HistorySearchResult, ...]:
        source = self.source
        return () if source is None else await source.search(query)
