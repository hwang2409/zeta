"""The answer the TUI printed before the store holds its row: one owner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...protocol.types import MessageRole
from .paged_history import TUIHistoryUnit

if TYPE_CHECKING:
    from ...core.store import ConversationStore
    from .paged_history import PagedTranscriptHistory

# Notices printed under an answer that is not stored follow this until it is:
# no stored row has this id, so a page shows them only in their printed place.
UNSTORED_ANSWER = "unstored-answer"


class PendingAnswer:
    """Own a printed answer until the store holds its row.

    Any route that replaces the pages (a reset reload, a reveal) drops printed
    rows. While the answer is not stored, the paint that finds the pages at the
    tail without its printed rows puts them back after the pages. Once it is
    stored, a page read shows the stored row instead (a page never holds a row
    the loop has not installed), and notices printed under the answer move to
    that row. A stored answer with no printed copy left comes in through the
    newer edge.
    """

    def __init__(self, pager: PagedTranscriptHistory) -> None:
        self._pager = pager
        # Branch length at the first delta, where ``_stored_answer`` looks.
        self._position: int | None = None
        self._stored = False
        # The answer's printed rows and the notices under it, in print order.
        self._rows: list[TUIHistoryUnit] = []
        self._notices: list[str] = []

    @property
    def active(self) -> bool:
        """True while a printed answer is not stored and its turn goes on."""

        return self._position is not None

    def begin(self, position: int) -> None:
        if self._position is None:
            self._stored = False
            self._rows.clear()
            self._position = position

    def printed(self, entry_id: str, unit_ordinal: int, value: Any) -> None:
        if self._position is not None:
            self._rows.append(TUIHistoryUnit(entry_id, value, unit_ordinal))

    def noticed(self, notice_id: str, value: Any) -> None:
        self._notices.append(notice_id)
        self._rows.append(TUIHistoryUnit(notice_id, value))

    def discard(self) -> None:
        """The attempt was reset for a retry: its printed rows go, notices stay."""

        answer_rows = [
            (row.entry_id, row.unit_ordinal) for row in self._rows if row.entry_id not in self._notices
        ]
        self._pager.drop_live(answer_rows)
        self._rows = [row for row in self._rows if row.entry_id in self._notices]

    def _ids(self) -> list[tuple[str, int]]:
        return [(row.entry_id, row.unit_ordinal) for row in self._rows]

    def settle(self, store: ConversationStore) -> bool:
        """True when the pager's printed rows changed: a view painted before is stale."""

        position = self._position
        if position is None:
            return False
        answer = _stored_answer(store, position)
        if answer is None:
            return self._restore(position)
        # Rows printed from now on follow the stored answer: none is its copy.
        self._position, self._stored = None, True
        for notice_id in self._notices:
            self._pager.anchor_notice(notice_id, after=answer.id)
        # The notices now show under the stored row on any page that holds it.
        self._rows = [row for row in self._rows if row.entry_id not in self._notices]
        self._notices.clear()
        return False

    def _restore(self, position: int) -> bool:
        """Put the printed rows back after pages that reached the tail without them."""

        ids = self._ids()
        if not ids or self._pager.can_load_newer or self._pager.prints(ids):
            return False
        # Some rows may remain (an eviction): all go back in print order.
        self._pager.drop_live(ids)
        for row in self._rows:
            self._pager.append_live(
                row.entry_id, row.value, position=position, unit_ordinal=row.unit_ordinal
            )
        return True

    def end(self, store: ConversationStore) -> bool:
        """At a new answer or turn end: a row not stored by now never will be.

        A stored answer whose printed copy is resident shows as printed until a
        page read replaces it; with no copy resident, the newer edge reads it.
        Notices of an answer never stored follow the head. True as ``settle``.
        """

        changed = self.settle(store)
        self._position = None
        if not self._stored:
            head = store.active_branch_head_id()
            if head is not None:
                for notice_id in self._notices:
                    self._pager.anchor_notice(notice_id, after=head)
        elif self._rows and not self._pager.prints(self._ids()):
            # Printed behind the tail or evicted: the stored row replaces any rest.
            self._pager.drop_live(self._ids())
            self._pager.mark_unread()
            changed = True
        self._stored = False
        self._rows.clear()
        self._notices.clear()
        return changed


def _stored_answer(store: ConversationStore, position: int) -> Any:
    """The answer's stored row: the first assistant row at or after ``position``.

    Delivery turns store acknowledgement rows before the answer.
    """

    if store.active_branch_length() <= position:
        return None
    return next(
        (
            ref
            for ref in store.branch_refs()[position:]
            if ref.type == "message"
            and store.entry(ref).data["message"]["role"] == MessageRole.ASSISTANT
        ),
        None,
    )
