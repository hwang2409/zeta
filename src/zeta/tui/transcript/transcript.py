"""Scrollable transcript control for the full-screen terminal UI."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.dimension import AnyDimension, Dimension
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from rich.console import Console, RenderableType
from rich.text import Text

from ...protocol.types import (
    RedactedThinkingContent,
    StreamEvent,
    TextContent,
    ThinkingContent,
    ToolCall,
)
from .. import theme
from ..agent_card import AgentCard
from ..cards.base import Fold
from ..cards.agent_sync import AgentTranscriptSource, refresh_agent_cards
from ..render import render_tool_progress
from ..theme import RICH_THEME
from ..user import mark_band, mark_bands
from .streaming_text import StreamingText
from .transcript_finder import TranscriptFinderMixin
from .transcript_virtual import TranscriptVirtualMixin
from .transcript_search import (
    HighlightCache,
    SearchMatch,
    find_matches,
)

if TYPE_CHECKING:
    from .message_finder import MessageFinder
    from .paged_history import TUIHistoryUnit
    from .transcript_finder import _FinderRestore


MAX_TOOL_TAIL_CHARS = 4_096
_LAZY_TAIL_MIN_UNITS = 128

_Line = TypeVar("_Line")


def stream_key(
    event: StreamEvent,
) -> tuple[str | None, tuple[str, object] | None]:
    content = event.content
    index = event.data.get("index")
    identity = ("index", index) if isinstance(index, (int, str, tuple)) else None
    if isinstance(content, ThinkingContent):
        return "thinking", identity or (
            ("signature", content.signature)
            if content.signature is not None
            else ("kind", "thinking")
        )
    if isinstance(content, RedactedThinkingContent):
        return "redacted-thinking", identity or ("data", content.data)
    if isinstance(content, TextContent) or event.delta is not None:
        return "assistant", ("kind", "assistant")
    return None, None


ToolLifecycleKey = tuple[str | None, str]


def _tool_lifecycle_key(
    call_id: str | ToolLifecycleKey,
    event: StreamEvent | None = None,
) -> ToolLifecycleKey:
    if isinstance(call_id, tuple):
        return call_id
    session_id = event.data.get("agent_instance_id") if event is not None else None
    return (session_id if type(session_id) is str else None, call_id)


def _event_tool_lifecycle_key(event: StreamEvent) -> ToolLifecycleKey | None:
    if event.tool_call is None:
        return None
    return _tool_lifecycle_key(event.tool_call.id, event)


class _ToolUnit:
    def __init__(
        self,
        call: ToolCall,
        initial: RenderableType,
        start_event: StreamEvent | None = None,
    ) -> None:
        self.call = call
        parent = start_event.data.get("code_parent_id") if start_event is not None else None
        self.code_parent_id = parent if isinstance(parent, str) else None
        self.output = ""
        self.finished = False
        self.revision = 0
        self.card = AgentCard(call)
        if start_event is not None:
            self.card.start(start_event)
        self.renderable = initial
        self.search_renderable = initial

    @property
    def active_card(self) -> bool:
        return self.card.active

    def update(
        self, rendered: RenderableType, event: StreamEvent | None = None
    ) -> None:
        if event is not None and event.delta is not None:
            # Raw deltas: pipe chunks are not line aligned.
            self.output = (self.output + event.delta)[-MAX_TOOL_TAIL_CHARS:]
        if not self.finished:
            self.search_renderable = rendered
            self.renderable = self.card.update(rendered, event) or render_tool_progress(
                self.call, self.output
            )
        self.revision += 1

    def refresh(self) -> None:
        rendered = self.card.refresh()
        if rendered is not None:
            self.search_renderable = rendered
            self.renderable = rendered
            self.revision += 1

    def finish(
        self, rendered: RenderableType, event: StreamEvent | None = None
    ) -> None:
        # Replayed approval cards can learn their code parent only at completion.
        parent = event.data.get("code_parent_id") if event is not None else None
        if isinstance(parent, str):
            self.code_parent_id = parent
        self.finished = True
        self.search_renderable = rendered.full if isinstance(rendered, Fold) else rendered
        self.renderable = self.card.finish(event) or rendered
        self.revision += 1

    def toggle(self) -> bool:
        rendered = self.card.toggle()
        if rendered is None:
            return False
        self.renderable = rendered
        self.revision += 1
        return True


class _StreamingText(StreamingText):
    """Internal alias retained for presenter and transcript type checks."""


class _TranscriptUnit:
    def __init__(
        self,
        key: int,
        value: RenderableType | _ToolUnit | None,
        history_identity: tuple[str, int] | None = None,
    ) -> None:
        self.key = key
        self.value = value
        self.history_identity = history_identity


class TranscriptWidget(TranscriptVirtualMixin, TranscriptFinderMixin, UIControl):
    """Render logical transcript units at the current width and stay at the bottom."""

    def __init__(
        self,
        *,
        max_lines: int | None = None,
    ) -> None:
        self._units: list[_TranscriptUnit] = []
        self._tools: dict[ToolLifecycleKey, _ToolUnit] = {}
        self._background_tools: set[ToolLifecycleKey] = set()
        self._card_units: dict[ToolLifecycleKey, _ToolUnit] = {}
        # The user's fold choices by card key. View state: nothing clears it, so
        # a choice survives repaint, paging, and child re-render; one entry per toggle.
        self._fold_open: dict[Hashable, bool] = {}
        self.invalidate_child_tails: Callable[[], None] | None = None
        self._pending_child_tails: set[Path | None] = set()
        self._child_tail_task: asyncio.Task[None] | None = None
        self._final_tail_tasks: set[asyncio.Task[None]] = set()
        self._render_cache: dict[int, tuple[int, int, str]] = {}
        self._parsed_cache: OrderedDict[int, list[list[tuple[str, str]]]] = (
            OrderedDict()
        )
        self._revision = 0
        self._next_key = 0
        self._history_entry_id: str | None = None
        self._history_unit_ordinal = 0
        self._follow_tail = True
        self.on_mouse_scroll: Callable[[], None] | None = None
        self._scroll_offset = 0
        self._viewport_height = 1
        self._content_width = 80
        self._line_locations: list[tuple[_TranscriptUnit | None, int]] = []
        self._locations_revision = -1
        self._locations_cache: OrderedDict[
            int, tuple[int, list[tuple[_TranscriptUnit | None, int]]]
        ] = OrderedDict()
        self._anchor: tuple[_TranscriptUnit | None, int] | None = None
        self._user_units: list[_TranscriptUnit] = []
        self._unit_set: set[_TranscriptUnit] = set()
        self._user_unit_set: set[_TranscriptUnit] = set()
        self._search_active = False
        self._search_query = ""
        self._search_index = 0
        self._search_anchor_key: int | None = None
        self._search_cache: OrderedDict[tuple[int, int, str], list[SearchMatch]] = (
            OrderedDict()
        )
        self._highlight_cache: tuple[tuple[int, int, str], HighlightCache] | None = None
        # Per-unit paint caches, validated by the identity of the unit's cached
        # render string: a streaming token re-renders one unit, so only that
        # unit is re-parsed and re-mapped instead of the whole transcript.
        self._unit_lines_cache: dict[int, tuple[str, list[list[tuple[str, str]]]]] = {}
        self._unit_locations_cache: dict[int, tuple[str, list[str], list[int]]] = {}
        self._unit_search_cache: dict[int, dict[int, tuple[int, str]]] = {}
        self._unit_search_widths: OrderedDict[int, None] = OrderedDict()
        self._prefix_lines = 0
        self._max_lines = max_lines
        self._line_limit_marker: str | None = None
        self._cache_palette = theme.active_palette()
        self._lazy_viewport = False
        self._mouse_coordinate_base = 0
        self._virtual_start: tuple[int, int] | None = None
        self._virtual_locations: list[tuple[_TranscriptUnit | None, int]] = []
        self._virtual_width = 0
        self._virtual_height = 0
        self._virtual_revision = -1
        self._virtual_unit_count = 0
        self._virtual_start_needs_clamp = False
        self._height_indexes: dict[int, object] = {}
        self._virtual_stream_lines = {}
        self._pending_virtual_scroll = 0
        self._virtual_search_key: tuple[int, int, str] | None = None
        self._virtual_search_occurrences = []
        self._virtual_search_by_unit = {}
        self._virtual_search_cursor = 0
        self._virtual_search_complete = True
        self._virtual_search_scheduled = False
        # Fuzzy message finder overlay. Built once when opened; the saved view
        # restores the pre-open scroll when the overlay is cancelled.
        self._finder: MessageFinder | None = None
        self._finder_generation = 0
        self._finder_preview = True
        self._finder_restore: _FinderRestore | None = None

    @property
    def units(self) -> tuple[RenderableType | None | _ToolUnit, ...]:
        return tuple(unit.value if unit is not None else None for unit in self._units)

    @property
    def has_active_agent(self) -> bool:
        return any(unit.active_card for unit in self._tools.values())

    @property
    def _agent_units(self) -> dict[ToolLifecycleKey, _ToolUnit]:
        """Keep the old diagnostic view while card selection stays generic."""

        return {
            call_id: unit
            for call_id, unit in self._card_units.items()
            if unit.card.supported
        }

    def _bump_revision(self) -> None:
        self._revision += 1
        self._parsed_cache.clear()
        self._locations_cache.clear()
        self._search_cache.clear()
        self._highlight_cache = None

    def _append_unit(self, value: RenderableType | _ToolUnit | None) -> _TranscriptUnit:
        history_identity = None
        if self._history_entry_id is not None and value is not None:
            history_identity = (self._history_entry_id, self._history_unit_ordinal)
            self._history_unit_ordinal += 1
        unit = _TranscriptUnit(self._next_key, value, history_identity)
        self._units.append(unit)
        self._unit_set.add(unit)
        self._next_key += 1
        self._bump_revision()
        self._prime_search_unit(unit)
        return unit

    def mark_user(self, unit: _TranscriptUnit | None) -> None:
        """Mark an existing full-screen unit as a user message."""

        if (
            unit is not None
            and unit in self._unit_set
            and unit not in self._user_unit_set
        ):
            self._user_units.append(unit)
            self._user_unit_set.add(unit)

    def append(self, renderable: RenderableType) -> _TranscriptUnit:
        return self._append_unit(renderable)

    def begin_history_entry(self, entry_id: str, unit_ordinal: int = 0) -> None:
        """Tag rendered units with one durable history identity."""

        self._history_entry_id = entry_id
        self._history_unit_ordinal = unit_ordinal

    def end_history_entry(self) -> None:
        self._history_entry_id = None
        self._history_unit_ordinal = 0

    def adopt_units(
        self, units: Sequence[RenderableType | _ToolUnit | None]
    ) -> tuple[_TranscriptUnit, ...]:
        """Adopt one already prepared page without exposing page ownership."""

        adopted = tuple(self._append_unit(value) for value in units)
        return adopted

    def replace(
        self, unit: _TranscriptUnit, renderable: RenderableType
    ) -> _TranscriptUnit:
        if unit not in self._unit_set:
            return self._append_unit(renderable)
        unit.value = renderable
        self._render_cache.pop(unit.key, None)
        self._bump_revision()
        self._prime_search_unit(unit)
        return unit

    def touch(self, unit: _TranscriptUnit) -> None:
        """Invalidate derived content after an append to a mutable unit."""

        self._render_cache.pop(unit.key, None)
        self._bump_revision()
        self._prime_search_unit(unit)

    def remove(self, unit: _TranscriptUnit, *, leading_blank: bool = False) -> None:
        if unit not in self._unit_set:
            return
        if leading_blank:
            index = self._units.index(unit)
            previous = self._units[index - 1] if index > 0 else None
            if previous is not None and previous.value is None:
                self.remove(previous)
        self._units.remove(unit)
        if unit not in self._units:
            self._unit_set.remove(unit)
        if self._anchor is not None and self._anchor[0] is unit:
            self._anchor = None
        if unit in self._user_unit_set:
            self._user_units.remove(unit)
            if unit not in self._user_units:
                self._user_unit_set.remove(unit)
        self._render_cache.pop(unit.key, None)
        self._unit_lines_cache.pop(unit.key, None)
        self._unit_locations_cache.pop(unit.key, None)
        self._unit_search_cache.pop(unit.key, None)
        self._height_indexes.clear()
        self._bump_revision()

    def append_blank(self) -> None:
        self._append_unit(None)

    def release_card_sources(self) -> None:
        for unit in self._card_units.values():
            unit.card.release_transcript_source()

    def clear(self) -> None:
        """Remove all rendered transcript units and release child sources."""

        for unit in self._card_units.values():
            # Scheduled final tails close their own sources, even before they start.
            if not unit.card.final_tail_pending:
                unit.card.release_transcript_source()
        self._pending_child_tails.clear()
        self._units.clear()
        self._unit_set.clear()
        self._tools.clear()
        self._background_tools.clear()
        self._card_units.clear()
        self._render_cache.clear()
        self._parsed_cache.clear()
        self._unit_lines_cache.clear()
        self._unit_locations_cache.clear()
        self._unit_search_cache.clear()
        self._unit_search_widths.clear()
        self._height_indexes.clear()
        self._virtual_stream_lines.clear()
        self._line_locations.clear()
        self._locations_cache.clear()
        self._anchor = None
        self._virtual_start = None
        self._pending_virtual_scroll = 0
        self._user_units.clear()
        self._user_unit_set.clear()
        self._search_cache.clear()
        self._highlight_cache = None
        self._scroll_offset = 0
        self._follow_tail = True
        self.end_history_entry()
        self._bump_revision()

    def set_line_limit_marker(self, marker: str | None) -> None:
        self._line_limit_marker = marker
        self._render_cache.clear()
        self._parsed_cache.clear()
        self._locations_cache.clear()

    def _limit_lines(
        self,
        lines: list[_Line],
        *,
        first_line: Callable[[_Line], str],
        marker: Callable[[str], _Line],
    ) -> list[_Line]:
        if self._max_lines is None:
            return lines
        content_limit = max(0, self._max_lines - 1)
        if self._line_limit_marker is None and len(lines) <= self._max_lines:
            return lines
        preserve_header = (
            len(lines) > content_limit
            and self._max_lines > 2
            and first_line(lines[0]).startswith("✱ thought")
        )
        tail_count = content_limit - 1 if preserve_header else content_limit
        tail = lines[-tail_count:] if tail_count else []
        kept = [lines[0], *tail] if preserve_header else tail
        omitted_count = len(lines) - len(kept)
        marker_text = self._line_limit_marker or (
            f"[{omitted_count} older lines omitted]"
        )
        return [marker(marker_text), *kept]

    def start_tool(
        self,
        call_id: str | ToolLifecycleKey,
        call: ToolCall,
        renderable: RenderableType,
        start_event: StreamEvent | None = None,
    ) -> None:
        unit = _ToolUnit(call, renderable, start_event)
        if unit.card.supported and self._fold_open.get(
            ("tool", call.id), unit.card.expanded
        ) != unit.card.expanded:
            unit.toggle()
        lifecycle_key = _tool_lifecycle_key(call_id, start_event)
        self._append_unit(unit)
        self._tools[lifecycle_key] = unit
        self._card_units[lifecycle_key] = unit

    def update_tool(
        self,
        call_id: str | ToolLifecycleKey,
        rendered: RenderableType,
        event: StreamEvent | None = None,
    ) -> None:
        unit = self._tools.get(_tool_lifecycle_key(call_id, event))
        if unit is not None:
            previous = unit.card.transcript_source
            unit.update(rendered, event)
            self._request_visible_child_tail(unit, previous)
            self._bump_revision()
            self._prime_search_value(unit)

    def refresh_active_agents(self) -> None:
        """Refresh active cards and invalidate derived transcript caches once."""

        refreshed = False
        for unit in self._tools.values():
            revision = unit.revision
            unit.refresh()
            if unit.revision != revision:
                refreshed = True
                self._prime_search_value(unit)
        if refreshed:
            self._bump_revision()

    def _request_visible_child_tail(
        self, unit: _ToolUnit, previous: AgentTranscriptSource | None = None
    ) -> None:
        source = unit.card.transcript_source
        if (
            self.invalidate_child_tails is not None
            and source is not None
            and source is not previous
            and unit.card.refresh_eligible
        ):
            self.request_child_tail(source.path.absolute())

    def request_child_tail(self, path: Path | None) -> asyncio.Task[None]:
        """Coalesce child refreshes; None requests the periodic fallback for all cards."""
        self._pending_child_tails.add(path)
        if self._child_tail_task is None:
            self._child_tail_task = asyncio.create_task(self._refresh_child_tails())
        return self._child_tail_task

    async def refresh_agent_transcripts(self) -> None:
        """Run the periodic fallback without cancelling shared reads when the spinner stops."""
        await asyncio.shield(self.request_child_tail(None))

    async def _refresh_child_tails(self) -> None:
        try:
            while self._pending_child_tails:
                # A commit during an in-flight read needs a later snapshot.
                paths, self._pending_child_tails = self._pending_child_tails, set()
                units = [
                    unit for unit in self._tools.values()
                    if None in paths or (
                        (source := unit.card.transcript_source) is not None
                        and source.path.absolute() in paths
                    )
                ]
                refreshed = await refresh_agent_cards(unit.card for unit in units)
                if any(refreshed):
                    for unit, changed in zip(units, refreshed):
                        if changed:
                            unit.refresh()
                    self._bump_revision()
                    if self.invalidate_child_tails is not None:
                        self.invalidate_child_tails()
        finally:
            self._child_tail_task = None

    def finish_tool(
        self,
        call_id: str | ToolLifecycleKey,
        rendered: RenderableType,
        event: StreamEvent | None = None,
    ) -> None:
        lifecycle_key = _tool_lifecycle_key(call_id, event)
        unit = self._tools.pop(lifecycle_key, None)
        if unit is not None:
            unit.finish(rendered, event)

            def publish() -> None:
                self._bump_revision()
                self._prime_search_value(unit)

            self._schedule_final_tail(
                unit, lambda: self._card_units.get(lifecycle_key) is unit, publish,
            )
            self._bump_revision()
            self._prime_search_value(unit)
        else:
            self.append(rendered)
        self._background_tools.discard(lifecycle_key)

    def _schedule_final_tail(
        self,
        unit: _ToolUnit,
        is_resident: Callable[[], bool],
        invalidate: Callable[[], None],
    ) -> None:
        if not unit.card.final_tail_pending:
            return

        async def publish() -> None:
            terminal = await unit.card.finish_tail()
            if terminal is not None and is_resident():
                unit.search_renderable = terminal
                unit.renderable = terminal
                unit.revision += 1
                invalidate()

        task = asyncio.create_task(publish())
        self._final_tail_tasks.add(task)
        task.add_done_callback(self._final_tail_done)

    def _final_tail_done(self, task: asyncio.Task[None]) -> None:
        self._final_tail_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            task.get_loop().call_exception_handler({
                "message": "Transcript final-tail task failed",
                "exception": error,
                "task": task,
            })

    async def drain_final_tails(self) -> None:
        """Wait for started refreshes and source closes without cancelling them."""
        while self._final_tail_tasks:
            await asyncio.wait(tuple(self._final_tail_tasks))

    def mark_tool_background(self, call_id: str | ToolLifecycleKey) -> None:
        """Keep a running child card after its parent tool call returns."""

        lifecycle_key = _tool_lifecycle_key(call_id)
        if lifecycle_key in self._tools:
            self._background_tools.add(lifecycle_key)

    def set_tool_child_session_path(
        self, call_id: str | ToolLifecycleKey, path: str
    ) -> None:
        unit = self._tools.get(_tool_lifecycle_key(call_id))
        if unit is not None:
            previous = unit.card.transcript_source
            unit.card.set_child_session_path(path)
            self._request_visible_child_tail(unit, previous)
            unit.refresh()
            self._bump_revision()
            self._prime_search_value(unit)

    def drop_older_than(self, front_units: Sequence[TUIHistoryUnit]) -> None:
        """Drop the units older than the pager's oldest resident segment ``front_units``.

        The pager owns what is resident; a scroll-up reloads what this drops.
        Running tool cards stay. Only at the tail, with no search or finder open:
        a skipped drop is caught up by the next one.
        """

        if not self._follow_tail or self._search_active or self.finder_active:
            return
        # A collapsed pending answer changes one row's id, so match the whole segment.
        ids = {(unit.entry_id, unit.unit_ordinal) for unit in front_units}
        values = {id(unit.value) for unit in front_units if unit.value is not None}
        start = next(
            (
                index
                for index, unit in enumerate(self._units)
                if unit.history_identity in ids or id(unit.value) in values
            ),
            0,
        )
        if not start:
            return
        running = {id(unit) for unit in self._tools.values()}
        dropped = [
            unit for unit in self._units[:start] if id(unit.value) not in running
        ]
        if not dropped:
            return
        self._units[:start] = [
            unit for unit in self._units[:start] if id(unit.value) in running
        ]
        dropped_values = {id(unit.value) for unit in dropped}
        for lifecycle_key, card in list(self._card_units.items()):
            if id(card) in dropped_values:
                del self._card_units[lifecycle_key]
                # Scheduled final tails close their own sources, as in clear().
                if not card.card.final_tail_pending:
                    card.card.release_transcript_source()
        self._unit_set.difference_update(dropped)
        self._user_units[:] = [unit for unit in self._user_units if unit in self._unit_set]
        self._user_unit_set.intersection_update(self._unit_set)
        for unit in dropped:
            for cache in (
                self._render_cache,
                self._unit_lines_cache,
                self._unit_locations_cache,
                self._unit_search_cache,
                self._virtual_stream_lines,
            ):
                cache.pop(unit.key, None)
        self._height_indexes.clear()
        self._virtual_start = None
        self._bump_revision()

    def discard_tools(self) -> None:
        if not self._tools:
            return
        active = {
            unit
            for call_id, unit in self._tools.items()
            if call_id not in self._background_tools
        }
        active_ids = {id(unit) for unit in active}
        for unit in active:
            unit.card.release_transcript_source()
        removed_keys = {
            unit.key
            for unit in self._units
            if (
                unit is not None
                and isinstance(unit.value, _ToolUnit)
                and id(unit.value) in active_ids
            )
        }
        self._units[:] = [
            unit
            for unit in self._units
            if (
                unit is None
                or not isinstance(unit.value, _ToolUnit)
                or id(unit.value) not in active_ids
            )
        ]
        self._unit_set.intersection_update(unit for unit in self._units if unit is not None)
        self._user_units[:] = [unit for unit in self._user_units if unit in self._unit_set]
        self._user_unit_set.intersection_update(self._unit_set)
        self._height_indexes.clear()
        if self._anchor is not None and self._anchor[0] not in self._unit_set:
            self._anchor = None
        for key in removed_keys:
            self._render_cache.pop(key, None)
        self._tools = {
            lifecycle_key: unit
            for lifecycle_key, unit in self._tools.items()
            if lifecycle_key in self._background_tools
        }
        self._bump_revision()

    def _fold_state(self, unit: _TranscriptUnit | None) -> tuple[Hashable, bool] | None:
        """Return a foldable unit's key and whether it shows open now."""

        value = unit.value if unit is not None else None
        if isinstance(value, _ToolUnit):
            if value.card.supported:
                return ("tool", value.call.id), value.card.expanded
            value = value.renderable
        if isinstance(value, Fold):
            return value.key, self._fold_open.get(value.key, value.default_open)
        return None

    def _set_fold(self, unit: _TranscriptUnit, key: Hashable, is_open: bool) -> None:
        self._fold_open[key] = is_open
        value = unit.value
        if (
            isinstance(value, _ToolUnit)
            and value.card.supported
            and value.card.expanded != is_open
        ):
            value.toggle()
            self._request_visible_child_tail(value)
        self._render_cache.pop(unit.key, None)
        self._prime_search_unit(unit)

    def toggle_fold(self, unit: _TranscriptUnit) -> bool:
        state = self._fold_state(unit)
        if state is None:
            return False
        self._set_fold(unit, state[0], not state[1])
        self._bump_revision()
        return True

    def _visible_locations(self) -> list[tuple[_TranscriptUnit | None, int]]:
        if self._uses_virtual_history():
            return self._virtual_locations[: self._viewport_height]
        self._materialize_for_interaction()
        start = self._scroll_offset
        return self._line_locations[start : start + self._viewport_height]

    def toggle_fold_in_view(self) -> bool:
        """Toggle the lowest foldable unit on screen; a code call means its code cell."""

        for unit, _offset in reversed(self._visible_locations()):
            value = unit.value if unit is not None else None
            if isinstance(value, _ToolUnit) and value.code_parent_id is not None:
                unit = next(
                    (
                        candidate
                        for candidate in self._units
                        if candidate is not None
                        and isinstance(candidate.value, _ToolUnit)
                        and candidate.value.call.id == value.code_parent_id
                    ),
                    unit,
                )
            if self.toggle_fold(unit):
                return True
        return False

    def toggle_all_folds(self) -> bool:
        """Open every loaded foldable unit, or fold them all when all are open."""

        states = [
            (unit, state)
            for unit in self._units
            if (state := self._fold_state(unit)) is not None
        ]
        if not states:
            return False
        is_open = not all(state[1] for _unit, state in states)
        for unit, (key, _current) in states:
            self._set_fold(unit, key, is_open)
        self._bump_revision()
        return True

    @property
    def follow_tail(self) -> bool:
        return self._follow_tail

    @property
    def scroll_offset(self) -> int:
        return self._scroll_offset

    @property
    def at_resident_top(self) -> bool:
        """Whether the first resident row is the top row the user sees."""

        if self._uses_virtual_history():
            # Only a frame or a jump places a virtual view; clear() and anchor
            # restores leave a stale line number behind (CI 43788114830).
            return self._virtual_start == (0, 0)
        return self._scroll_offset == 0

    @property
    def scroll_anchor(self) -> tuple[_TranscriptUnit | None, int]:
        """Return the current opaque unit anchor and its text offset."""

        if self._anchor is None:
            return None, 0
        return self._anchor

    @property
    def durable_scroll_anchor(self) -> tuple[str, int, int] | None:
        if self._anchor is None or self._anchor[0] is None:
            return None
        unit, text_offset = self._anchor
        if unit.history_identity is not None:
            return (*unit.history_identity, text_offset)
        if unit not in self._unit_set:
            return None
        # Separators and other rows without identity are named by the nearest
        # identified unit: -n means n units before the next one (ux r5 M7).
        index = self._units.index(unit)
        for distance, later in enumerate(self._units[index + 1 :], start=1):
            if later is not None and later.history_identity is not None:
                return (*later.history_identity, -distance)
        for earlier in reversed(self._units[:index]):
            if earlier is not None and earlier.history_identity is not None:
                return (*earlier.history_identity, 0)
        return None

    def restore_scroll_anchor(self, unit: _TranscriptUnit, text_offset: int) -> None:
        """Restore a non-tail viewport anchor after transcript reconstruction."""

        if unit not in self._unit_set:
            return
        self._follow_tail = False
        self._anchor = (unit, max(0, text_offset))
        # A virtual start from before the rebuild points at other units.
        self._virtual_start = None
        self._pending_virtual_scroll = 0
        self._bump_revision()
        if not self._uses_virtual_history():
            # The status row reads the offset before the next frame resolves the anchor.
            index = self._anchor_index(self._locations(self._content_width), self._anchor)
            if index is not None:
                self._scroll_offset = index

    def restore_durable_scroll_anchor(
        self, anchor: tuple[str, int, int]
    ) -> bool:
        """Restore a viewport anchor after durable rows are reconstructed."""

        entry_id, unit_ordinal, text_offset = anchor
        for index, unit in enumerate(self._units):
            if unit is not None and unit.history_identity == (entry_id, unit_ordinal):
                # Step back over the rows without identity that -n names.
                while text_offset < 0 and index:
                    previous = self._units[index - 1]
                    if previous is None or previous.history_identity is not None:
                        break
                    index, unit, text_offset = index - 1, previous, text_offset + 1
                text_offset = max(0, text_offset)
                self.restore_scroll_anchor(unit, text_offset)
                return True
        return False

    def _set_scroll_offset(self, value: int, *, allow_follow_tail: bool = True) -> None:
        line_count = len(self._parsed_lines(self._content_width))
        tail = max(0, line_count - self._viewport_height)
        self._scroll_offset = min(max(0, value), tail)
        self._set_follow_tail(allow_follow_tail and self._scroll_offset >= tail)
        locations = self._locations(self._content_width)
        if locations and not self._follow_tail:
            self._anchor = locations[min(self._scroll_offset, len(locations) - 1)]

    def _set_follow_tail(self, value: bool) -> None:
        # A view that follows the tail has no anchor: a rebuild would restore
        # an old tail top and leave the newest rows hidden (ZETA-356).
        self._follow_tail = value
        if value:
            self._anchor = None

    def _scroll_by(self, amount: int) -> None:
        if self._follow_tail and amount >= 0:
            return
        if self._uses_virtual_history():
            self._pending_virtual_scroll += amount
            if amount < 0:
                self._follow_tail = False
            return
        self._materialize_for_interaction()
        if self._follow_tail and amount < 0:
            line_count = len(self._parsed_lines(self._content_width))
            tail = max(0, line_count - self._viewport_height)
            self._set_scroll_offset(tail + amount)
            return
        self._set_scroll_offset(self._scroll_offset + amount)

    def page_up(self) -> None:
        self._scroll_by(-self._viewport_height)

    def page_down(self) -> None:
        self._scroll_by(self._viewport_height)

    def scroll_up(self) -> None:
        self._scroll_by(-3)

    def scroll_down(self) -> None:
        self._scroll_by(3)

    def scroll_lines(self, amount: int) -> None:
        """Move by logical lines while preserving the virtual viewport."""

        self._scroll_by(amount)

    def scroll_to_top(self) -> None:
        """Move to the first transcript line without materializing all history."""

        self._follow_tail = False
        self._pending_virtual_scroll = 0
        if self._uses_virtual_history():
            self._virtual_start = (0, 0)
            self._virtual_start_needs_clamp = True
            self._anchor = (self._units[0], 0) if self._units else None
            return
        self._set_scroll_offset(0, allow_follow_tail=False)

    def stop_following_tail(self) -> None:
        """Anchor the top row shown now, so rows added below do not move the view."""

        if not self._follow_tail:
            return
        if self._uses_virtual_history():
            if self._line_locations:
                self._follow_tail = False
                self._anchor = self._line_locations[0]
            return
        self._materialize_for_interaction()
        self._set_scroll_offset(self._scroll_offset, allow_follow_tail=False)

    def scroll_to_bottom(self) -> None:
        """Resume following the live transcript tail."""

        self._set_follow_tail(True)
        self._pending_virtual_scroll = 0
        self._virtual_start = None
        if not self._uses_virtual_history():
            self._set_scroll_offset(len(self._parsed_lines(self._content_width)))

    @property
    def search_active(self) -> bool:
        return self._search_active

    @property
    def search_query(self) -> str:
        return self._search_query

    def _transition_search(
        self, *, active: bool, query: str, anchor_key: int | None
    ) -> None:
        self._search_active = active
        self._search_query = query
        self._search_index = 0
        self._search_anchor_key = anchor_key
        self._render_cache.clear()
        self._parsed_cache.clear()
        self._search_cache.clear()
        self._highlight_cache = None

    def begin_search(self) -> None:
        self._transition_search(active=True, query="", anchor_key=None)

    def update_search(self, query: str, *, anchor_key: int | None = None) -> None:
        self._transition_search(active=True, query=query, anchor_key=anchor_key)
        self._focus_search_match()

    def end_search(self) -> None:
        # The match the user stopped on stays open when its fold closes the view.
        if self._search_query and self._search_matches():
            index = self._search_match_unit_index(self._search_index)
            unit = self._units[index] if index is not None else None
            state = self._fold_state(unit)
            if unit is not None and state is not None and not state[1]:
                self._set_fold(unit, state[0], True)
        self._transition_search(active=False, query="", anchor_key=None)
        if self._uses_virtual_history():
            return
        line_count = len(self._parsed_lines(self._content_width))
        tail = max(0, line_count - self._viewport_height)
        self._set_follow_tail(self._scroll_offset >= tail)

    def _base_render(self, width: int) -> str:
        rendered_units: list[str] = []
        for unit in self._units:
            if unit is None:
                rendered_units.append("")
                continue
            rendered_units.append(self._render_unit(unit, width))
        value = "\n".join(rendered_units).rstrip("\n")
        lines = value.splitlines()
        # Trim rows with no cells; a sent-message band's filled top row stays.
        while lines and not Text.from_ansi(lines[0]).plain:
            lines.pop(0)
        lines = self._limit_lines(
            lines,
            first_line=lambda line: Text.from_ansi(line).plain,
            marker=lambda marker_text: marker_text,
        )
        return "\n".join(lines)

    def _search_matches(self, width: int | None = None) -> list[SearchMatch]:
        if not self._search_query:
            self._search_index = 0
            return []
        if self._uses_virtual_history():
            return self._indexed_search_matches()
        actual_width = width or self._content_width
        cache_key = (actual_width, self._revision, self._search_query)
        matches = self._search_cache.get(cache_key)
        if matches is None:
            plain_lines = Text.from_ansi(
                self._base_render(actual_width)
            ).plain.splitlines()
            matches = find_matches(plain_lines, self._search_query)
            self._search_cache[cache_key] = matches
            self._search_cache.move_to_end(cache_key)
            while len(self._search_cache) > 3:
                self._search_cache.popitem(last=False)
        else:
            self._search_cache.move_to_end(cache_key)
        self._search_index = self._search_index % len(matches) if matches else 0
        return matches

    def _focus_search_match(self) -> None:
        matches = self._search_matches()
        if not matches or self._search_anchor_key is not None:
            return
        if self._uses_virtual_history():
            self._focus_virtual_search_match()
            return
        self._set_scroll_offset(
            matches[self._search_index].first_line,
            allow_follow_tail=False,
        )

    def _refresh_search_render_cache(self) -> None:
        cache = self._highlight_cache
        if cache is None or cache[0][0] != self._content_width:
            self._parsed_cache.clear()
            return
        cache[1].render(self._search_index)
        parsed = self._parsed_cache.get(self._content_width)
        if parsed is None:
            return
        for width in tuple(self._parsed_cache):
            if width != self._content_width:
                del self._parsed_cache[width]
        for line in cache[1].changed_lines:
            fragments = to_formatted_text(ANSI(cache[1].fragments[line]))
            updated = list(split_lines(fragments)) or [[]]
            if len(updated) != 1:
                self._parsed_cache.clear()
                return
            location = self._locations(self._content_width)[line : line + 1]
            parsed[line] = mark_bands(updated, location, self._user_unit_set)[0]

    def next_search_match(self) -> bool:
        matches = self._search_matches()
        if not matches:
            return False
        self._search_index = self._search_navigation_index(matches, forward=True)
        self._refresh_search_render_cache()
        self._focus_search_match()
        return True

    def previous_search_match(self) -> bool:
        matches = self._search_matches()
        if not matches:
            return False
        self._search_index = self._search_navigation_index(matches, forward=False)
        self._refresh_search_render_cache()
        self._focus_search_match()
        return True

    def _user_target(
        self, *, next_message: bool
    ) -> tuple[_TranscriptUnit, int, bool] | None:
        """Find the adjacent user unit and whether it can reach the top row."""

        if self._uses_virtual_history():
            if self._virtual_start is not None:
                current = self._virtual_start[0]
            elif self._anchor is not None and self._anchor[0] in self._unit_set:
                # A restored anchor sets the place before a frame resolves it.
                current = self._units.index(self._anchor[0])
            else:
                current = len(self._units)
            indexed = [(self._units.index(unit), unit) for unit in self._user_units]
            candidates = (
                (item for item in indexed if item[0] > current)
                if next_message
                else (item for item in reversed(indexed) if item[0] < current)
            )
            target = next(candidates, None)
            if target is None:
                return None
            tail = self._virtual_tail_start(self._content_width, self._viewport_height)
            return target[1], target[0], (target[0], 0) <= tail
        self._materialize_for_interaction()
        if self._locations_revision != self._revision:
            self.create_content(self._content_width, self._viewport_height)
        if self._locations_revision != self._revision:
            self._line_locations = self._locations(self._content_width)
            self._locations_revision = self._revision
        user_units = self._user_unit_set
        seen: set[_TranscriptUnit] = set()
        targets: list[tuple[int, _TranscriptUnit]] = []
        for index, (unit, _offset) in enumerate(self._line_locations):
            if unit in user_units and unit not in seen:
                seen.add(unit)
                targets.append((index, unit))
        if next_message:
            line = next(
                (item for item in targets if item[0] > self._scroll_offset), None
            )
        else:
            line = next(
                (item for item in reversed(targets) if item[0] < self._scroll_offset),
                None,
            )
        if line is None:
            return None
        tail = max(0, len(self._line_locations) - self._viewport_height)
        return line[1], line[0], line[0] <= tail

    def _jump_to_user(self, *, next_message: bool) -> bool:
        """Put the adjacent user unit on the top row; False when it cannot get there."""

        target = self._user_target(next_message=next_message)
        if target is None or not target[2]:
            return False
        unit, position, _reachable = target
        if self._uses_virtual_history():
            self._virtual_start = (position, 0)
            self._anchor = (unit, 0)
            self._scroll_offset = self._estimated_prefix(
                self._content_width, position, 0
            )
            self._follow_tail = False
            return True
        self._set_scroll_offset(position)
        return True

    def next_user_message(self) -> bool:
        return self._jump_to_user(next_message=True)

    def previous_user_message(self) -> bool:
        return self._jump_to_user(next_message=False)

    def next_user_entry(self) -> str | None:
        """Durable id of the next user unit below the top row, even near the tail."""

        target = self._user_target(next_message=True)
        identity = None if target is None else target[0].history_identity
        return None if identity is None else identity[0]

    def search_status(self) -> tuple[int, int] | None:
        if not self._search_active:
            return None
        matches = self._search_matches()
        if not matches:
            return (0, 0)
        return (self._search_index + 1, len(matches))

    def position_indicator(self) -> str | None:
        """Return the top visible line unless the viewport follows the tail."""

        if self._follow_tail:
            return None
        if self._uses_virtual_history():
            total = self._estimated_total(self._content_width)
            return f"line {min(self._scroll_offset + 1, total)}/~{total}"
        total = len(self._parsed_lines(self._content_width))
        if not total:
            return None
        return f"line {min(self._scroll_offset + 1, total)}/{total}"

    def _highlighted_render(self, width: int, base: str) -> str:
        matches = (
            find_matches(Text.from_ansi(base).plain.splitlines(), self._search_query)
            if self._uses_virtual_history() and self._search_query
            else self._search_matches(width)
        )
        if not matches:
            return base
        cache_key = (width, self._revision, self._search_query)
        if self._highlight_cache is None or self._highlight_cache[0] != cache_key:
            self._highlight_cache = (
                cache_key,
                HighlightCache(base, width, matches),
            )
        return self._highlight_cache[1].render(self._search_index)

    def _render_unit(self, unit: _TranscriptUnit, width: int) -> str:
        value = unit.value
        if value is None:
            return ""
        revision = (
            value.revision if isinstance(value, (_StreamingText, _ToolUnit)) else 0
        )
        key = unit.key
        cached = self._render_cache.get(key)
        if cached is not None and cached[0] == width and cached[1] == revision:
            return cached[2]
        output = StringIO()
        console = Console(
            file=output,
            force_terminal=True,
            color_system="truecolor",
            no_color=False,
            width=max(1, width),
            theme=RICH_THEME,
        )
        if isinstance(value, _ToolUnit):
            renderable = (
                value.search_renderable if self._search_active else value.renderable
            )
        else:
            renderable = value
        if isinstance(renderable, Fold):
            renderable = (
                renderable.full
                if self._search_active
                or self._fold_open.get(renderable.key, renderable.default_open)
                else renderable.summary
            )
        console.print(renderable)
        rendered = "\n".join(
            line.rstrip(" ") for line in output.getvalue().splitlines()
        )
        self._render_cache[key] = (width, revision, rendered)
        return rendered

    def render(self, width: int) -> str:
        return self._highlighted_render(width, self._base_render(width))

    def lines(self, width: int) -> list[str]:
        return self.render(width).splitlines()

    def _unit_parsed_lines(
        self, unit: _TranscriptUnit, width: int
    ) -> list[list[tuple[str, str]]]:
        """Parse one unit's render into fragment lines, reusing it while unchanged."""

        rendered = self._render_unit(unit, width)
        cached = self._unit_lines_cache.get(unit.key)
        if cached is not None and cached[0] is rendered:
            return cached[1]
        lines = (
            list(split_lines(to_formatted_text(ANSI(rendered)))) if rendered else [[]]
        )
        if unit in self._user_unit_set:
            lines = [mark_band(line) for line in lines]
        self._unit_lines_cache[unit.key] = (rendered, lines)
        return lines

    def _finish_assembled_lines(
        self, lines: list[list[tuple[str, str]]]
    ) -> list[list[tuple[str, str]]]:
        while lines and not lines[-1]:
            lines.pop()
        while lines and not "".join(fragment[1] for fragment in lines[0]):
            lines.pop(0)
        return self._limit_lines(
            lines or [[]],
            first_line=lambda line: "".join(fragment[1] for fragment in line),
            marker=lambda marker_text: [(theme.DIM, marker_text)],
        )

    def _assembled_lines(self, width: int) -> list[list[tuple[str, str]]]:
        """Concatenate per-unit fragment lines; mirrors ``_base_render`` trimming."""

        lines: list[list[tuple[str, str]]] = []
        for unit in self._units:
            if unit is None:
                lines.append([])
            else:
                lines.extend(self._unit_parsed_lines(unit, width))
        return self._finish_assembled_lines(lines)

    def _parsed_lines(self, width: int) -> list[list[tuple[str, str]]]:
        cached = self._parsed_cache.get(width)
        if cached is not None:
            self._parsed_cache.move_to_end(width)
            return cached
        if self._search_active and self._search_query:
            # Search highlights restyle matched lines across the whole render.
            fragments = to_formatted_text(ANSI(self.render(width)))
            lines = list(split_lines(fragments)) or [[]]
            lines = mark_bands(lines, self._locations(width), self._user_unit_set)
        else:
            lines = self._assembled_lines(width)
        self._parsed_cache[width] = lines
        self._parsed_cache.move_to_end(width)
        while len(self._parsed_cache) > 3:
            self._parsed_cache.popitem(last=False)
        return lines

    def _locations(self, width: int) -> list[tuple[_TranscriptUnit | None, int]]:
        cached = self._locations_cache.get(width)
        if cached is not None and cached[0] == self._revision:
            self._locations_cache.move_to_end(width)
            return cached[1]
        locations = self._compute_locations(width)
        self._locations_cache[width] = (self._revision, locations)
        self._locations_cache.move_to_end(width)
        while len(self._locations_cache) > 3:
            self._locations_cache.popitem(last=False)
        return locations

    def _unit_locations(
        self,
        unit: _TranscriptUnit,
        width: int,
        rendered: str | None = None,
    ) -> tuple[list[str], list[int]]:
        """Map one unit's rendered lines to source offsets, reusing while unchanged."""

        if rendered is None:
            rendered = self._render_unit(unit, width)
        cached = self._unit_locations_cache.get(unit.key)
        if cached is not None and cached[0] is rendered:
            return cached[1], cached[2]
        rendered_lines = self._plain_lines(rendered)
        renderable = (
            unit.value.renderable if isinstance(unit.value, _ToolUnit) else unit.value
        )
        source = getattr(renderable, "plain", None)
        if not isinstance(source, str):
            source = "\n".join(self._strip_padding(line) for line in rendered_lines)
        offsets: list[int] = []
        source_offset = 0
        for line in rendered_lines:
            content = self._strip_padding(line)
            offset = source.find(content, source_offset)
            matched_length = len(content)
            if offset < 0:
                match = re.search(r"[\w]+(?:[-'][\w]+)*", content)
                if match is not None:
                    offset = source.find(match.group(), source_offset)
                    matched_length = len(match.group())
                if offset < 0:
                    offset = source_offset
            offsets.append(offset)
            source_offset = offset + matched_length
        self._unit_locations_cache[unit.key] = (rendered, rendered_lines, offsets)
        return rendered_lines, offsets

    def _compute_locations(
        self, width: int
    ) -> list[tuple[_TranscriptUnit | None, int]]:
        raw_lines: list[tuple[str, _TranscriptUnit | None, int]] = []
        for unit in self._units:
            if unit is None:
                raw_lines.append(("", None, 0))
                continue
            rendered_lines, offsets = self._unit_locations(unit, width)
            raw_lines.extend(
                (line, unit, offset) for line, offset in zip(rendered_lines, offsets)
            )
        while raw_lines and not raw_lines[0][0]:
            raw_lines.pop(0)
        raw_lines = self._limit_lines(
            raw_lines,
            first_line=lambda line: line[0],
            marker=lambda marker_text: (marker_text, None, 0),
        )
        return [(unit, text_offset) for _, unit, text_offset in raw_lines]

    def _materialize_for_interaction(self) -> bool:
        was_lazy = self._lazy_viewport
        lines = self._parsed_lines(self._content_width)
        locations = self._locations(self._content_width)
        if self._follow_tail:
            self._scroll_offset = max(0, len(lines) - self._viewport_height)
        elif self._anchor is not None:
            # A restored anchor (after pages were rebuilt) owns the position
            # until a frame resolves it; the old line number points elsewhere.
            index = self._anchor_index(locations, self._anchor)
            if index is not None:
                self._scroll_offset = index
        self._line_locations = locations
        self._locations_revision = self._revision
        self._lazy_viewport = False
        return was_lazy

    def create_content(self, width: int, height: int | None) -> UIContent:
        palette = theme.active_palette()
        if palette is not self._cache_palette:
            self._cache_palette = palette
            stream_styles = {"body": theme.BODY, "thought": theme.THOUGHT}
            for unit in self._units:
                if unit is not None and isinstance(unit.value, _StreamingText):
                    unit.value.restyle(stream_styles[unit.value.palette_role])
            self._render_cache.clear()
            self._parsed_cache.clear()
            self._unit_lines_cache.clear()
            self._unit_locations_cache.clear()
            self._locations_cache.clear()
            self._locations_revision = -1
        width = max(1, width)
        height = max(1, height or 1)
        self._content_width = max(1, width)
        self._viewport_height = height
        if self._uses_virtual_history():
            return self._virtual_content(width, height)
        # Line-limited transcripts must apply the omission marker on their first
        # frame, so they use the normal eager path instead of the raw lazy tail.
        lazy_tail = (
            self._follow_tail
            and self._max_lines is None
            and not self._search_active
            and self._anchor is None
            and (
                len(self._units) >= _LAZY_TAIL_MIN_UNITS
                or bool(
                    self._units
                    and self._units[-1] is not None
                    and isinstance(self._units[-1].value, _StreamingText)
                )
            )
            and width not in self._parsed_cache
        )
        self._lazy_viewport = lazy_tail
        lines = (
            self._tail_lines(width, self._viewport_height)
            if lazy_tail
            else self._parsed_lines(width)
        )
        # Location data is only needed after an interaction leaves follow-tail.
        # Building it for the first frame would eagerly render all history.
        need_locations = (
            (self._locations_revision != self._revision and not lazy_tail)
            or not self._follow_tail
            or self._anchor is not None
        )
        locations = self._locations(width) if need_locations else []
        if self._follow_tail:
            self._scroll_offset = (
                0 if lazy_tail else max(0, len(lines) - self._viewport_height)
            )
        elif self._anchor is not None:
            anchor_index = self._anchor_index(locations, self._anchor)
            self._scroll_offset = (
                anchor_index
                if anchor_index is not None
                else min(
                    self._scroll_offset,
                    max(0, len(lines) - self._viewport_height),
                )
            )
        else:
            self._scroll_offset = min(
                self._scroll_offset,
                max(0, len(lines) - self._viewport_height),
            )
        tail = max(0, len(lines) - self._viewport_height)
        if (
            not self._search_active
            and not self._follow_tail
            and self._scroll_offset >= tail
        ):
            self._set_follow_tail(True)
        if self._follow_tail:
            self._scroll_offset = tail
        if need_locations:
            self._line_locations = locations
            self._locations_revision = self._revision
        else:
            self._line_locations = []
        prefix_lines = max(0, self._viewport_height - len(lines))
        self._prefix_lines = prefix_lines
        visible_lines = [[] for _ in range(prefix_lines)] + lines
        cursor_y = (
            len(visible_lines) - 1
            if lazy_tail
            else min(prefix_lines + self._scroll_offset, len(visible_lines) - 1)
        )
        def get_line(index: int) -> list[tuple[str, str]]:
            return visible_lines[index]

        return UIContent(
            get_line=get_line,
            line_count=len(visible_lines),
            cursor_position=Point(x=0, y=cursor_y),
            show_cursor=False,
        )

    def vertical_scroll(self, window: Window) -> int:
        del window
        return 0 if self._uses_virtual_history() else self._scroll_offset

    def _clicked_fold(self, position: Point) -> _TranscriptUnit | None:
        """Return the unit a click toggles: any row of a folded unit, or a header row."""

        if self._uses_virtual_history():
            locations, index = self._virtual_locations, position.y
        else:
            was_lazy = self._materialize_for_interaction()
            # A lazy frame drew only the tail, so its rows start at the scroll offset.
            index = position.y - self._prefix_lines + (self._scroll_offset if was_lazy else 0)
            locations = self._line_locations
        if not 0 <= index < len(locations):
            return None
        unit, offset = locations[index]
        state = self._fold_state(unit)
        if unit is None or state is None:
            return None
        if not state[1]:
            return unit
        lines, offsets = self._unit_locations(unit, self._content_width)
        row = offsets.index(offset) if offset in offsets else len(lines)
        header = next(
            (number for number, line in enumerate(lines) if re.search(r"\w", line)), 0
        )
        return unit if row <= header else None

    def mouse_handler(self, mouse_event: MouseEvent):
        """Scroll on the wheel, toggle a fold on click, and leave the rest to the terminal."""

        if mouse_event.event_type is MouseEventType.MOUSE_UP:
            # No button check: X10/urxvt encodings report a release as an
            # unknown button. (0, 0) is also prompt-toolkit's fallback for a
            # click on an empty row, so it cannot name a unit.
            if mouse_event.position != Point(0, 0):
                unit = self._clicked_fold(mouse_event.position)
                if unit is not None and self.toggle_fold(unit):
                    return None
            return NotImplemented
        if self.on_mouse_scroll is not None and mouse_event.event_type in (
            MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN
        ):
            self.on_mouse_scroll()
        if mouse_event.event_type is MouseEventType.SCROLL_UP:
            self.scroll_up()
            return None
        if mouse_event.event_type is MouseEventType.SCROLL_DOWN:
            self.scroll_down()
            return None
        return NotImplemented

    def window(self, *, height: AnyDimension | None = None) -> Window:
        return Window(
            self,
            height=height or Dimension(weight=1, min=1),
            wrap_lines=False,
            get_vertical_scroll=self.vertical_scroll,
        )


def __getattr__(name: str):
    if name == "TranscriptPresenter":
        from .transcript_presenter import TranscriptPresenter

        return TranscriptPresenter
    raise AttributeError(name)
