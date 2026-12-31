"""Local child-board provider; no wake, transport, or rendering behavior.

Refresh is bounded maintenance of a disposable index from validated committed
root history. A view never refreshes it. CI is an independent durable observation
ledger written only by the local CI adapter; the merge gate remains authoritative.
"""

from ._ci import (
    MAX_CI_CHECKS,
    CiCheck,
    CiCheckState,
    CiObservation,
    CiPublishResult,
    CiScope,
    CiSnapshot,
    publish_ci,
    read_ci,
    reserve_ci,
)
from ._projection import SourceWatermark, discard_board, refresh_board
from ._read import (
    BOARD_PAGE_LIMIT,
    BoardCursor,
    BoardPage,
    BoardStatus,
    ChildBoardEntry,
    Hold,
    Issue,
    Lifecycle,
    Question,
    RowSource,
    read_board,
)

__all__ = [
    'BOARD_PAGE_LIMIT', 'MAX_CI_CHECKS', 'BoardCursor', 'BoardPage', 'BoardStatus',
    'ChildBoardEntry', 'CiCheck', 'CiCheckState', 'CiObservation', 'CiPublishResult', 'CiScope',
    'CiSnapshot', 'Hold', 'Issue', 'Lifecycle', 'Question', 'RowSource', 'SourceWatermark',
    'discard_board', 'publish_ci', 'read_board', 'read_ci', 'refresh_board', 'reserve_ci',
]
