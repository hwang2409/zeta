"""Route root rows while a child owns the transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import RenderableType

from ..protocol.types import ErrorInfo

RowKey = str | tuple[str, ErrorInfo]

if TYPE_CHECKING:
    from .app import TUIApp


class RootNoticeRows:
    """Defer live-only rows in arrival order while a child owns the pager.

    Skip mutable message and tool projections: root history rebuilds them.
    Keep notices with a receipt and errors with a matching history entry in
    delivery order instead; history leaves those copies for replay by key.
    """

    def __init__(self, app: TUIApp) -> None:
        self._app = app
        self._pending: list[tuple[RenderableType, RowKey | None, bool | None]] = []
        self._live_sequence = 0
        self._live_entry_id: str | None = None
        self._live_unit_ordinal = 0

    @property
    def showing_history_projection(self) -> bool:
        return not self._app._agent_navigation.child_view_active

    def hold(
        self,
        row: RenderableType,
        *,
        blank_before: bool | None = None,
        key: RowKey | None = None,
    ) -> bool:
        """Take ownership of a live row if root is hidden."""
        if self.showing_history_projection:
            return False
        self._pending.append((row, key, blank_before))
        return True

    def publish(
        self,
        row: RenderableType | None,
        *,
        receipt_id: str | None = None,
        error: ErrorInfo | None = None,
        blank_before: bool | None = False,
    ) -> None:
        """Print or hold a notice. None for blank_before keeps raw layout."""
        if row is None:
            return
        key: RowKey | None = receipt_id
        if error is not None and not self.showing_history_projection:
            entry_id = self._app.loop.store.active_branch_head_id()
            if entry_id is not None:
                key = (entry_id, error)
        if not self.hold(row, blank_before=blank_before, key=key):
            self._print(row, blank_before)

    def pending_keys(self) -> set[RowKey]:
        """History must leave these copies for live replay in arrival order."""
        return {key for _, key, _ in self._pending if key is not None}

    def replay(self) -> None:
        rows, self._pending = self._pending, []
        seen_receipts: set[str] = set()
        for row, key, blank_before in rows:
            if isinstance(key, str):
                if key in seen_receipts:
                    continue
                seen_receipts.add(key)
            self._print(row, blank_before)

    def append(self, row: RenderableType) -> None:
        """Full-screen root sink; never write to the child-owned pager."""
        if self.hold(row):
            return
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
                self._app._print(row)
            except (ValueError, BrokenPipeError, OSError):
                pass
        else:
            self._app._print_unit(row, blank_before=blank_before)
