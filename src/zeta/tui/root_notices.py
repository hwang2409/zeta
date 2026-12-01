"""Own insertion into the root transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import TUIApp


class RootNoticeRows:
    """Paint the same live rows whether the root is visible or parked.

    History-only rows such as compaction markers still come from explicit navigation.
    """

    def __init__(self, app: TUIApp) -> None:
        app._transcript.bind_insert_owner(self._bind)

    def _bind(self, insert):
        self._insert = insert
        return self._append

    def _append(self, value):
        return self._insert(value)
