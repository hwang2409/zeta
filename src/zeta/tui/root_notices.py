"""Hold live root notices while a child owns the transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import RenderableType

if TYPE_CHECKING:
    from .app import TUIApp


class RootNoticeRows:
    def __init__(self, app: TUIApp) -> None:
        self._app = app
        self._pending: list[tuple[RenderableType, str | None, bool | None]] = []

    def publish(
        self,
        row: RenderableType | None,
        *,
        receipt_id: str | None = None,
        blank_before: bool | None = False,
    ) -> None:
        """Print or hold a rendered notice. None for blank_before keeps raw layout."""
        if row is None:
            return
        if self._app._agent_navigation.child_view_active:
            self._pending.append((row, receipt_id, blank_before))
        else:
            self._print(row, blank_before)

    def pending_receipt_ids(self) -> set[str]:
        """History must leave these copies for live replay in arrival order."""
        if not self._pending:
            return set()
        return {receipt_id for _, receipt_id, _ in self._pending if receipt_id is not None}

    def replay(self) -> None:
        if not self._pending:
            return
        rows, self._pending = self._pending, []
        seen: set[str] = set()
        for row, receipt_id, blank_before in rows:
            if receipt_id is not None:
                if receipt_id in seen:
                    continue
                seen.add(receipt_id)
            self._print(row, blank_before)

    def _print(self, row: RenderableType, blank_before: bool | None) -> None:
        if blank_before is None:
            try:
                self._app._print(row)
            except (ValueError, BrokenPipeError, OSError):
                pass
        else:
            self._app._print_unit(row, blank_before=blank_before)
