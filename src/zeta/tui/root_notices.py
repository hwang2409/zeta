"""Route root rows while a child owns the transcript."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from rich.console import RenderableType

if TYPE_CHECKING:
    from .app import TUIApp


_T = TypeVar("_T")


class RootNoticeRows:
    """Defer live-only rows in arrival order while a child owns the pager.

    An explicit entry id means history owns the completed row, so do not
    queue it. Mutable projections are only painted while root is visible.
    Receipt delivery is separate: its live copy owns presentation because
    a presentation marker can suppress the persisted notification.
    """

    def __init__(self, app: TUIApp) -> None:
        self._app = app
        self._pending: list[tuple[RenderableType, str | None, bool | None]] = []
        self._live_sequence = 0
        self._live_entry_id: str | None = None
        self._live_unit_ordinal = 0

    def preview(self, paint: Callable[[], _T]) -> _T | None:
        """Apply mutable projection work only while root owns the pager."""
        if not self._app._agent_navigation.child_view_active:
            return paint()
        return None

    def emit(
        self,
        row: RenderableType | None,
        *,
        entry_id: str | None = None,
        receipt_id: str | None = None,
        blank_before: bool | None = False,
        paint: Callable[[], _T] | None = None,
    ) -> _T | None:
        """Paint a row, or queue it if history will not render it on return."""
        if self._app._agent_navigation.child_view_active:
            if row is not None and entry_id is None:
                self._pending.append((row, receipt_id, blank_before))
        elif paint is not None:
            return paint()
        elif row is not None:
            self._print(row, blank_before)
        return None

    def pending_receipt_ids(self) -> set[str]:
        """History must leave these copies for live replay in arrival order."""
        return {receipt_id for _, receipt_id, _ in self._pending if receipt_id is not None}

    def replay(self) -> None:
        rows, self._pending = self._pending, []
        seen_receipts: set[str] = set()
        for row, receipt_id, blank_before in rows:
            if receipt_id is not None:
                if receipt_id in seen_receipts:
                    continue
                seen_receipts.add(receipt_id)
            self._print(row, blank_before)

    def paint_raw(self, row: RenderableType) -> None:
        """Full-screen root sink; never write to the child-owned pager."""
        app = self._app
        app._transcript.append(row)
        if app._rendering_history:
            return
        pager = app._agent_navigation.transcript_control.history_pager
        entry_id = app.loop.store.active_branch_head_id()
        if entry_id is None or entry_id == pager.endpoint_id:
            self._live_sequence += 1
            entry_id = f"live:{self._live_sequence}"
            unit_ordinal = 0
        else:
            if entry_id != self._live_entry_id:
                self._live_entry_id = entry_id
                self._live_unit_ordinal = 0
            unit_ordinal = self._live_unit_ordinal
            self._live_unit_ordinal += 1
        pager.append_live(entry_id, row, unit_ordinal=unit_ordinal)

    def _print(self, row: RenderableType, blank_before: bool | None) -> None:
        if blank_before is None:
            try:
                self._app._paint_raw(row)
            except (ValueError, BrokenPipeError, OSError):
                pass
        else:
            self._app._print_unit(row, blank_before=blank_before)
