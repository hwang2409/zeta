"""Bound the painted root transcript."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text

from .transcript.transcript import _ToolUnit, _TranscriptUnit

if TYPE_CHECKING:
    from .app import TUIApp


class RootNoticeRows:
    """Paint the same live rows whether the root is visible or parked.

    History-only rows such as compaction markers still come from explicit navigation.
    """

    # Completed groups are evictable; pinned history and active handles are not.
    # Completion schedules another trim even when it only mutates a handle.
    MAX_UNITS = 1024

    def __init__(self, app: TUIApp) -> None:
        self._app = app
        self._marker = Text("[older transcript rows omitted]")
        self._gap = Text("[unloaded history before live output]")
        self._gap_unit: _TranscriptUnit | None = None
        self._trim_scheduled = False
        app._transcript.bind_insert_owner(self._bind)

    def _bind(self, insert):
        self._insert = insert

        def append(value):
            app = self._app
            if (
                not app._rendering_history
                and app._root_pager.can_load_newer
                and self._gap_unit not in app._transcript._unit_set
            ):
                self._gap_unit = insert(self._gap)
            unit = insert(value)
            self.trim_after_update()
            return unit
        return append

    def detached_live_rows(self) -> tuple[_TranscriptUnit, ...]:
        """Reuse rows across explicit repaints without a second retained buffer."""
        return tuple(unit for unit in self._app._transcript._units if unit.detached_live_identity)

    def restore_detached_live_rows(self, rows: tuple[_TranscriptUnit, ...], durable_ids: set[str]) -> None:
        for unit in rows:
            identity, value = unit.detached_live_identity, unit.value
            if identity is not None and identity[0] not in durable_ids and value is not None:
                self._app._transcript.append(value).detached_live_identity = identity

    def trim_after_update(self) -> None:
        # Let the presenter register or finish its mutable handles first.
        if self._trim_scheduled or len(self._app._transcript._units) <= self.MAX_UNITS:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._trim()
        else:
            self._trim_scheduled = True
            loop.call_soon(self._trim)

    def _protected_units(self):
        app = self._app
        widget = app._transcript
        presenter = app._presenter
        protected = set(presenter._assistant_message_region)
        protected.update((presenter._assistant_unit, presenter._thinking_unit))
        protected.update(unit for unit, _ in app._approval_units.values())
        anchor, _ = widget.scroll_anchor
        if not widget.follow_tail and anchor in widget._unit_set:
            start = widget._units.index(anchor)
            protected.update(widget._units[start:start + widget._viewport_height + 1])
        if self._gap_unit in widget._unit_set:
            end = widget._units.index(self._gap_unit)
            protected.update(widget._units[:end + 1])
        return protected

    @staticmethod
    def _groups(units):
        # Separators belong to the following row; durable entries can own several rows.
        groups = []
        blanks = []
        previous = None
        for unit in units:
            if unit.value is None:
                blanks.append(unit)
                continue
            entry = unit.history_identity[0] if unit.history_identity else None
            if entry is not None and entry == previous:
                groups[-1].extend((*blanks, unit))
            else:
                groups.append([*blanks, unit])
            blanks.clear()
            previous = entry
        return groups

    def _trim(self) -> None:
        self._trim_scheduled = False
        widget = self._app._transcript
        excess = len(widget._units) - self.MAX_UNITS
        if excess <= 0:
            return
        protected = self._protected_units()
        start = 0
        for group in self._groups(widget._units):
            if excess <= 0:
                break
            if any(unit in protected or self._active_tool(unit.value) for unit in group):
                start += len(group)
                continue
            # Reuse an adjoining omission marker instead of growing a chain of markers.
            already_marked = start > 0 and widget._units[start - 1].value is self._marker
            if len(group) == 1 and group[0].value is self._marker:
                start += 1
                continue
            widget.remove_units(group)
            excess -= len(group)
            if not already_marked:
                self._insert(self._marker, start)
                start += 1
                excess += 1

    @staticmethod
    def _active_tool(value) -> bool:
        return isinstance(value, _ToolUnit) and (not value.finished or value.active_card)
