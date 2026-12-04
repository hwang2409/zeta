"""Scrollable transcript control for the full-screen terminal UI."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import lru_cache
from io import StringIO
from itertools import repeat
from typing import TYPE_CHECKING, TypeVar

from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.dimension import AnyDimension, Dimension
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from rich.color import ColorType
from rich.console import Console, RenderableType
from rich.style import Style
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
from ..cards.agent_sync import refresh_agent_cards
from ..render import render_tool_progress
from ..theme import RICH_THEME  # noqa: F401
from ..user import mark_band, mark_bands
from .streaming_text import StreamingText
from .transcript_finder import TranscriptFinderMixin
from .transcript_virtual import TranscriptVirtualMixin
from .transcript_search import (
    HighlightCache,
    SearchMatch,
    find_matches,
)

_ANSI_STANDARD_NAMES = (
    "ansiblack",
    "ansired",
    "ansigreen",
    "ansiyellow",
    "ansiblue",
    "ansimagenta",
    "ansicyan",
    "ansiwhite",
    "ansibrightblack",
    "ansibrightred",
    "ansibrightgreen",
    "ansibrightyellow",
    "ansibrightblue",
    "ansibrightmagenta",
    "ansibrightcyan",
    "ansibrightwhite",
)


@lru_cache(maxsize=512)
def _rich_style_to_pt(style: Style | None) -> str:
    if style is None or style == Style.null():
        return ""
    parts: list[str] = []
    color = style.color
    if color is not None:
        if color.type == ColorType.DEFAULT:
            parts.append("ansidefault")
        elif color.type == ColorType.STANDARD and color.number is not None and 0 <= color.number < 16:
            parts.append(_ANSI_STANDARD_NAMES[color.number])
        else:
            tc = color.get_truecolor()
            parts.append(f"#{tc.red:02x}{tc.green:02x}{tc.blue:02x}")
    bgcolor = style.bgcolor
    if bgcolor is not None:
        if bgcolor.type == ColorType.DEFAULT:
            parts.append("bg:ansidefault")
        elif bgcolor.type == ColorType.STANDARD and bgcolor.number is not None and 0 <= bgcolor.number < 16:
            parts.append(f"bg:{_ANSI_STANDARD_NAMES[bgcolor.number]}")
        else:
            tc = bgcolor.get_truecolor()
            parts.append(f"bg:#{tc.red:02x}{tc.green:02x}{tc.blue:02x}")
    if style.bold:
        parts.append("bold")
    if style.dim:
        parts.append("dim")
    if style.italic:
        parts.append("italic")
    if style.underline:
        parts.append("underline")
    if style.blink:
        parts.append("blink")
    if style.reverse:
        parts.append("reverse")
    if style.strike:
        parts.append("strike")
    return " ".join(parts)


if TYPE_CHECKING:
    from .message_finder import MessageFinder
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
        self.output: list[str] = []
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
        text = getattr(rendered, "plain", None)
        if isinstance(text, str):
            self.output.append(text)
            output = "".join(self.output)
            if len(output) > MAX_TOOL_TAIL_CHARS:
                self.output = [output[-MAX_TOOL_TAIL_CHARS:]]
        if not self.finished:
            self.search_renderable = rendered
            self.renderable = self.card.update(rendered, event) or render_tool_progress(
                self.call, "\n".join(self.output)
            )
        self.revision += 1

    def refresh(self) -> None:
        rendered = self.card.refresh()
        if rendered is not None:
            self.search_renderable = rendered
            self.renderable = rendered
            self.revision += 1

    def finish(
        self,
        rendered: RenderableType,
        event: StreamEvent | None = None,
        *,
        compact: bool = True,
        on_final_tail: Callable[[], None] | None = None,
    ) -> None:
        # Replayed approval cards can learn their code parent only at completion.
        parent = event.data.get("code_parent_id") if event is not None else None
        if isinstance(parent, str):
            self.code_parent_id = parent
        self.finished = True
        self.search_renderable = rendered
        self.renderable = (
            self.card.finish(event, rendered) if compact else self.card.finish(event)
        ) or rendered
        self.revision += 1
        if self.card.final_tail_pending:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            async def publish_final_tail() -> None:
                terminal = await self.card.finish_tail()
                if terminal is None:
                    return
                self.search_renderable = terminal
                self.renderable = terminal
                self.revision += 1
                if on_final_tail is not None:
                    on_final_tail()
            loop.create_task(publish_final_tail())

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
        self._units: list[_TranscriptUnit | None] = []
        self._tools: dict[ToolLifecycleKey, _ToolUnit] = {}
        self._background_tools: set[ToolLifecycleKey] = set()
        self._card_units: dict[ToolLifecycleKey, _ToolUnit] = {}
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
        self._unit_lines_cache: dict[
            int, tuple[tuple[int, int, bool], list[list[tuple[str, str]]], list[str]]
        ] = {}
        self._unit_locations_cache: dict[
            int,
            tuple[
                tuple[int, int, bool],
                list[str],
                list[int],
                list[tuple[_TranscriptUnit, int]],
            ],
        ] = {}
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
        self._unit_heights: dict[tuple[int, int, int], int] = {}
        self._height_indexes: dict[int, object] = {}
        self._virtual_stream_lines = {}
        self._pending_virtual_scroll = 0
        self._virtual_search_key: tuple[int, int, str] | None = None
        self._virtual_search_occurrences = []
        self._virtual_search_by_unit = {}
        self._virtual_search_cursor = 0
        self._virtual_search_complete = True
        self._virtual_search_scheduled = False
        self._virtual_content_cache: tuple[tuple[object, ...], UIContent] | None = None
        self._reusable_console: Console | None = None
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
        self._virtual_content_cache = None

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

    def begin_history_entry(self, entry_id: str) -> None:
        """Tag rendered units with one durable history identity."""

        self._history_entry_id = entry_id
        self._history_unit_ordinal = 0

    def end_history_entry(self) -> None:
        self._history_entry_id = None
        self._history_unit_ordinal = 0

    def adopt_units(
        self, units: Sequence[RenderableType | _ToolUnit | None]
    ) -> tuple[_TranscriptUnit, ...]:
        """Adopt one already prepared page without exposing page ownership."""

        adopted = tuple(self._append_unit(value) for value in units)
        return adopted

    def remove_units(self, units: Sequence[_TranscriptUnit]) -> None:
        """Remove a page in one caller-visible operation."""

        for unit in tuple(units):
            self.remove(unit)

    def replace(
        self, unit: _TranscriptUnit, renderable: RenderableType
    ) -> _TranscriptUnit:
        if unit not in self._unit_set:
            return self._append_unit(renderable)
        unit.value = renderable
        self._render_cache.pop(unit.key, None)
        self._unit_lines_cache.pop(unit.key, None)
        self._unit_locations_cache.pop(unit.key, None)
        self._bump_revision()
        self._prime_search_unit(unit)
        return unit

    def touch(self, unit: _TranscriptUnit) -> None:
        """Invalidate derived content after an append to a mutable unit."""

        self._render_cache.pop(unit.key, None)
        self._unit_lines_cache.pop(unit.key, None)
        self._unit_locations_cache.pop(unit.key, None)
        self._bump_revision()
        self._prime_search_unit(unit)

    def touch_renderable(self, renderable: RenderableType) -> None:
        for unit in reversed(self._units):
            if unit is not None and unit.value is renderable:
                self.touch(unit)
                return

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

    def clear(self) -> None:
        """Remove all rendered transcript units and release child sources."""

        for unit in self._card_units.values():
            unit.card.release_transcript_source()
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
        self._line_locations.clear()
        self._locations_cache.clear()
        self._anchor = None
        self._virtual_start = None
        self._pending_virtual_scroll = 0
        self._user_units.clear()
        self._user_unit_set.clear()
        self._search_cache.clear()
        self._highlight_cache = None
        self._virtual_content_cache = None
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
            unit.update(rendered, event)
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

    async def refresh_agent_transcripts(self) -> None:
        """Read active expanded child tails off-loop, then invalidate once."""
        units = list(self._tools.values())
        refreshed = await refresh_agent_cards(unit.card for unit in units)
        for unit, changed in zip(units, refreshed):
            if changed:
                unit.refresh()
        if any(refreshed):
            self._bump_revision()

    def finish_tool(
        self,
        call_id: str | ToolLifecycleKey,
        rendered: RenderableType,
        event: StreamEvent | None = None,
    ) -> None:
        lifecycle_key = _tool_lifecycle_key(call_id, event)
        unit = self._tools.pop(lifecycle_key, None)
        if unit is not None:
            unit.finish(
                rendered,
                event,
                on_final_tail=lambda: (
                    self._bump_revision(), self._prime_search_value(unit)
                ),
            )
            self._bump_revision()
            self._prime_search_value(unit)
        else:
            self.append(rendered)
        self._background_tools.discard(lifecycle_key)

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
            unit.card.set_child_session_path(path)
            unit.refresh()
            self._bump_revision()
            self._prime_search_value(unit)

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
            self._unit_lines_cache.pop(key, None)
            self._unit_locations_cache.pop(key, None)
        self._tools = {
            lifecycle_key: unit
            for lifecycle_key, unit in self._tools.items()
            if lifecycle_key in self._background_tools
        }
        self._bump_revision()

    def toggle_latest_agent(self) -> bool:
        """Toggle the newest card, treating each code cell as one card."""

        for (session_id, _), unit in reversed(self._card_units.items()):
            if unit.code_parent_id is not None:
                parent = self._card_units.get((session_id, unit.code_parent_id))
                if parent is not None and parent.call.name == "code":
                    unit = parent
            if unit.toggle():
                self._bump_revision()
                self._prime_search_value(unit)
                return True
        return False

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
        self._follow_tail = allow_follow_tail and self._scroll_offset >= tail
        locations = self._locations(self._content_width)
        if locations:
            self._anchor = locations[min(self._scroll_offset, len(locations) - 1)]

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

    def scroll_to_bottom(self) -> None:
        """Resume following the live transcript tail."""

        self._follow_tail = True
        self._anchor = None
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
        self._virtual_content_cache = None

    def begin_search(self) -> None:
        self._transition_search(active=True, query="", anchor_key=None)

    def update_search(self, query: str, *, anchor_key: int | None = None) -> None:
        self._transition_search(active=True, query=query, anchor_key=anchor_key)
        self._focus_search_match()

    def end_search(self) -> None:
        self._transition_search(active=False, query="", anchor_key=None)
        if self._uses_virtual_history():
            return
        line_count = len(self._parsed_lines(self._content_width))
        tail = max(0, line_count - self._viewport_height)
        self._follow_tail = self._scroll_offset >= tail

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
        console = self._get_render_console(output, max(1, width))
        if isinstance(value, _ToolUnit):
            renderable = (
                value.search_renderable if self._search_active else value.renderable
            )
        else:
            renderable = value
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
        """Render one unit directly into fragment lines, reusing it while unchanged."""

        value = unit.value
        if value is None:
            return [[]]
        revision = (
            value.revision if isinstance(value, (_StreamingText, _ToolUnit)) else 0
        )
        cache_key = (width, revision, self._search_active)
        cached = self._unit_lines_cache.get(unit.key)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        if isinstance(value, _ToolUnit):
            renderable = (
                value.search_renderable if self._search_active else value.renderable
            )
        else:
            renderable = value
        render_width = max(1, width)
        console = self._get_render_console(StringIO(), render_width)
        lines: list[list[tuple[str, str]]] = []
        plain_lines: list[str] = []
        has_embedded_ansi = False
        if isinstance(renderable, _StreamingText):
            style_str = _rich_style_to_pt(console.get_style(renderable.style))
            for text_line in renderable.wrapped_lines(console, render_width):
                plain = text_line.plain
                if "\x1b" in plain:
                    has_embedded_ansi = True
                    break
                if style_str == "":
                    plain = plain.rstrip(" ")
                lines.append(list(zip(repeat(style_str), plain)))
                plain_lines.append(plain)
        else:
            seg_lines = console.render_lines(
                renderable,
                console.options.update_width(render_width),
                pad=False,
                new_lines=False,
            )
            for seg_line in seg_lines:
                row: list[tuple[str, str]] = []
                plain_parts: list[str] = []
                for seg in seg_line:
                    if seg.control or not seg.text:
                        continue
                    text = seg.text
                    if "\x1b" in text:
                        has_embedded_ansi = True
                        break
                    style_str = _rich_style_to_pt(seg.style)
                    row.extend(zip(repeat(style_str), text))
                    plain_parts.append(text)
                if has_embedded_ansi:
                    break
                trimmed = 0
                while row and row[-1][0] == "" and row[-1][1] == " ":
                    row.pop()
                    trimmed += 1
                plain = "".join(plain_parts)
                if trimmed:
                    plain = plain[:-trimmed]
                lines.append(row)
                plain_lines.append(plain)
        if has_embedded_ansi:
            rendered = self._render_unit(unit, width)
            lines = (
                list(split_lines(to_formatted_text(ANSI(rendered))))
                if rendered
                else [[]]
            )
            plain_lines = ["".join(text for _, text in line) for line in lines] or [""]
        elif not lines:
            lines = [[]]
            plain_lines = [""]
        if unit in self._user_unit_set:
            lines = [mark_band(line) for line in lines]
        self._unit_lines_cache[unit.key] = (cache_key, lines, plain_lines)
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

        value = unit.value
        revision = (
            value.revision if isinstance(value, (_StreamingText, _ToolUnit)) else 0
        )
        cache_key = (width, revision, self._search_active)
        cached = self._unit_locations_cache.get(unit.key)
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]
        if rendered is not None:
            rendered_lines = self._plain_lines(rendered)
        else:
            line_entry = self._unit_lines_cache.get(unit.key)
            if line_entry is None or line_entry[0] != cache_key:
                self._unit_parsed_lines(unit, width)
                line_entry = self._unit_lines_cache.get(unit.key)
            rendered_lines = line_entry[2] if line_entry is not None else [""]
        renderable = (
            value.renderable if isinstance(value, _ToolUnit) else value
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
        self._unit_locations_cache[unit.key] = (
            cache_key,
            rendered_lines,
            offsets,
            [(unit, offset) for offset in offsets],
        )
        return rendered_lines, offsets

    def _compute_locations(
        self, width: int
    ) -> list[tuple[_TranscriptUnit | None, int]]:
        if self._max_lines is None:
            locations: list[tuple[_TranscriptUnit | None, int]] = []
            leading_blank = True
            for unit in self._units:
                if unit is None:
                    if not leading_blank:
                        locations.append((None, 0))
                    continue
                rendered_lines, _ = self._unit_locations(unit, width)
                pairs = self._unit_locations_cache[unit.key][3]
                if leading_blank:
                    first_non_empty = 0
                    while first_non_empty < len(rendered_lines) and not rendered_lines[first_non_empty]:
                        first_non_empty += 1
                    if first_non_empty < len(rendered_lines):
                        leading_blank = False
                        locations.extend(pairs[first_non_empty:])
                else:
                    locations.extend(pairs)
            return locations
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
            self._virtual_content_cache = None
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
            self._follow_tail = True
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

    def mouse_handler(self, mouse_event: MouseEvent):
        """Scroll on the wheel and leave other mouse events to the terminal."""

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
