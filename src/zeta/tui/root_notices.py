"""Own insertion and bounded retention for the full-screen root transcript.

A parked root paints the same live rows as a visible root. History-only rows
(such as compaction markers) still come from explicit history navigation.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text

from .transcript.transcript import _ToolUnit

if TYPE_CHECKING:
    from .app import TUIApp


class RootNoticeRows:
    MAX_UNITS = 1024

    def __init__(self, app: TUIApp) -> None:
        self._app = app
        self._marker = Text("[older transcript rows omitted]")
        self._trim_scheduled = False
        app._transcript.bind_insert_owner(self._bind)

    def _bind(self, insert):
        def append(value):
            unit = insert(value)
            if len(self._app._transcript._units) > self.MAX_UNITS and not self._trim_scheduled:
                # Let the presenter register any new mutable handles first.
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    self._trim(insert)
                else:
                    self._trim_scheduled = True
                    loop.call_soon(self._trim, insert)
            return unit
        return append

    def _trim(self, insert) -> None:
        self._trim_scheduled = False
        app = self._app
        widget = app._transcript
        if len(widget._units) <= self.MAX_UNITS:
            return
        presenter = app._presenter
        protected = set(presenter._assistant_message_region)
        protected.update((presenter._assistant_unit, presenter._thinking_unit))
        protected.update(unit for unit, _ in app._approval_units.values())
        anchor, _ = widget.scroll_anchor
        if not widget.follow_tail and anchor in widget._unit_set:
            start = widget._units.index(anchor)
            protected.update(widget._units[start:start + widget._viewport_height + 1])
        # Separators belong to the following row; durable entries can own several rows.
        groups = []
        blanks = []
        previous = None
        for unit in widget._units:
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
        excess = len(widget._units) - self.MAX_UNITS
        start = 0
        for group in groups:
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
                insert(self._marker, start)
                start += 1
                excess += 1

    @staticmethod
    def _active_tool(value) -> bool:
        return isinstance(value, _ToolUnit) and (not value.finished or value.active_card)
