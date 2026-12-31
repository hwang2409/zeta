"""Local child-board provider; no wake, transport, or rendering behavior.

A pull projection: each off-loop read advances a disposable home-level index
from validated committed history within a bounded budget. Nothing else writes
it. CI is an independent durable observation ledger written only by the local
CI adapter; the merge gate remains authoritative.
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
from ._projection import ADVANCE_SECONDS, LOCK_SECONDS, SourceWatermark, discard_board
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
    'ADVANCE_SECONDS', 'BOARD_PAGE_LIMIT', 'LOCK_SECONDS', 'MAX_CI_CHECKS', 'BoardCursor', 'BoardPage', 'BoardStatus',
    'ChildBoardEntry', 'CiCheck', 'CiCheckState', 'CiObservation', 'CiPublishResult', 'CiScope',
    'CiSnapshot', 'Hold', 'Issue', 'Lifecycle', 'Question', 'RowSource', 'SourceWatermark',
    'discard_board', 'publish_ci', 'read_board', 'read_ci', 'reserve_ci',
]
