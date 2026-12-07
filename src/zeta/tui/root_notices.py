"""Hold live root notices while a child owns the transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import RenderableType

if TYPE_CHECKING:
    from .app import TUIApp


class RootNoticeRows:
    def __init__(self, app: TUIApp) -> None:
        self._app = app
        self._pending: list[tuple[RenderableType, str | None, bool | None, bool]] = []

    def publish(
        self,
        row: RenderableType | None,
        *,
        receipt_id: str | None = None,
        blank_before: bool | None = False,
        notice: bool = False,
    ) -> None:
        """Print or hold a rendered row. None for blank_before keeps raw layout.

        ``notice``: the store never holds the row; otherwise it echoes a stored row.
        """
        if row is None:
            return
        if self._app._agent_navigation.child_view_active:
            self._pending.append((row, receipt_id, blank_before, notice))
        else:
            self._print(row, blank_before, notice)

    def pending_receipt_ids(self) -> set[str]:
        """History must leave these copies for live replay in arrival order."""
        return {receipt_id for _, receipt_id, _, _ in self._pending if receipt_id is not None}

    def replay(self) -> None:
        rows, self._pending = self._pending, []
        seen: set[str] = set()
        for row, receipt_id, blank_before, notice in rows:
            if receipt_id is not None:
                if receipt_id in seen:
                    continue
                seen.add(receipt_id)
            self._print(row, blank_before, notice)

    def _print(self, row: RenderableType, blank_before: bool | None, notice: bool) -> None:
        if notice:
            try:
                self._app._print_notice(row, blank_before=blank_before)
            except (ValueError, BrokenPipeError, OSError):
                # A raw background notice can arrive after the terminal closed.
                if blank_before is not None:
                    raise
        else:
            self._app._print_unit(row, blank_before=bool(blank_before))
