"""Per-card fold toggles for the transcript widget.

:class:`TranscriptFoldMixin` finds which card a key or click toggles and
applies one toggle or a toggle-all. The widget owns the fold state
(``_fold_state``/``_set_fold``) next to its unit types; this mixin is a base
class of :class:`TranscriptWidget` and reads its state through ``self``, the
same way the finder and virtual mixins do. Kept apart so the transcript
module stays within the module-size budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from prompt_toolkit.data_structures import Point
from rich.console import Console

from ..cards.base import TallFallback


@dataclass(frozen=True)
class PaintedFoldRow:
    unit: Any
    local_row: int
    value: Any
    revision: int
    state: tuple[Any, bool]
    header: int


class TranscriptFoldMixin:
    def toggle_fold(self, unit: Any) -> bool:
        state = self._fold_state(unit)
        if state is None:
            return False
        self._set_fold(unit, state[0], not state[1])
        self._bump_revision()
        return True

    def rekey_fold(self, fold: Any, key: Any) -> None:
        """``fold`` now keeps the user's choice under ``key``, the choice made so far included."""

        if fold.key in self._fold_open:
            self._fold_open[key] = self._fold_open.pop(fold.key)
        fold.key = key

    def _set_viewport_height(self, height: int) -> None:
        if height == self._viewport_height:
            return
        self._viewport_height = height
        # A card that chose its rows by the old height renders again.
        for unit in self._units:
            if unit is not None and isinstance(unit.value, TallFallback):
                self.touch(unit)

    def _print_fitting(self, console: Console, output: Any, renderable: Any) -> None:
        if not isinstance(renderable, TallFallback):
            console.print(renderable)
            return
        console.print(renderable.fits)
        if output.getvalue().count("\n") > self._viewport_height:
            output.seek(0)
            output.truncate()
            console.print(renderable.taller)

    def _visible_locations(self) -> list[tuple[Any, int]]:
        if self._uses_virtual_history():
            return self._virtual_locations[: self._viewport_height]
        self._materialize_for_interaction()
        start = self._scroll_offset
        return self._line_locations[start : start + self._viewport_height]

    def shows_unit(self, unit: Any) -> bool:
        """Whether every row of ``unit`` is on the screen, reading no more than one screen of rows."""

        height = self._viewport_height
        size = len(self._unit_parsed_lines(unit, self._content_width))
        if self._follow_tail:
            # The screen is the last rows: the rows below ``unit`` and ``unit`` itself must fit.
            rows = 0
            for shown in reversed(self._units):
                if shown is unit:
                    return rows + size <= height
                rows += 1 if shown is None else len(
                    self._unit_parsed_lines(shown, self._content_width)
                )
                if rows >= height:
                    return False
            return False
        if self._uses_virtual_history():
            # A scroll not drawn yet moves the last frame: nothing counts as shown until it is.
            if self._pending_virtual_scroll or self._virtual_start_needs_clamp:
                return False
            locations = self._virtual_locations[:height]
        else:
            start = self._scroll_offset
            locations = self._locations(self._content_width)[start : start + height]
        return sum(shown is unit for shown, _offset in locations) == size

    def _code_cell(self, key: object) -> Any:
        """Return the loaded code cell that owns a nested call's card, if any."""

        call_id = key[1] if isinstance(key, tuple) and key[0] == "tool" else ""
        parent, marker, _index = str(call_id).rpartition(":code:")
        if not marker:
            return None
        parent_key = ("tool", parent)
        return next(
            (
                unit
                for unit in self._units
                if (state := self._fold_state(unit)) is not None and state[0] == parent_key
            ),
            None,
        )

    def toggle_fold_in_view(self) -> bool:
        """Toggle the lowest foldable unit on screen; a code call means its code cell."""

        for unit, _offset in reversed(self._visible_locations()):
            if (state := self._fold_state(unit)) is not None:
                return self.toggle_fold(self._code_cell(state[0]) or unit)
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

    def _snapshot_fold_rows(self, width: int, first: int, rows: list[tuple[Any, int]]) -> None:
        """Record fold hits in UIContent coordinates, not live scroll coordinates."""

        hits: dict[int, PaintedFoldRow] = {}
        cards = {}
        if not self._search_active:
            for y, (unit, local) in enumerate(rows, first):
                if unit not in cards:
                    cards[unit] = self._painted_fold_card(unit, width)
                if (card := cards[unit]) is not None:
                    hits[y] = PaintedFoldRow(unit, local, *card)
        self._painted_fold_rows = hits

    def _painted_fold_card(
        self, unit: Any, width: int
    ) -> tuple[Any, int, tuple[Any, bool], int] | None:
        state = self._fold_state(unit)
        if state is None:
            return None
        header = 0
        if state[1]:
            lines = self._unit_parsed_lines(unit, width)
            header = next(
                (
                    number
                    for number, line in enumerate(lines)
                    if any(re.search(r"\w", text) for _, text in line)
                ),
                0,
            )
        return unit.value, self._unit_revision(unit), state, header

    def _clicked_fold(self, position: Point) -> Any:
        if self._search_active or (hit := self._painted_fold_rows.get(position.y)) is None:
            return None
        unit = hit.unit
        if (
            unit not in self._unit_set
            or unit.value is not hit.value
            or self._unit_revision(unit) != hit.revision
            or self._fold_state(unit) != hit.state
        ):
            return None
        return unit if not hit.state[1] or hit.local_row <= hit.header else None

    def _click_fold(self, position: Point) -> bool:
        """Toggle the clicked card; a view at the tail keeps following it."""

        unit = self._clicked_fold(position)
        if unit is None:
            return False
        return self.toggle_fold(unit)
