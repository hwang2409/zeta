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
    """Own a printed answer until a resident page shows its stored row.

    Any route that replaces the pages (a reset reload, a reveal) drops printed
    rows. While the answer is not stored, the paint that finds the pages at the
    tail without its printed rows puts them back after the pages. Notices
    printed under the answer move to its row once it is stored. A page read
    shows only rows the store holds, but a newer load that keeps the printed
    rows (after an older load evicted part of them) can bring in the stored
    row: the paint that first holds it drops the printed copy, so nothing shows
    twice. A stored answer with no printed copy left comes in through the
    newer edge.
    """

    def __init__(self, pager: PagedTranscriptHistory) -> None:
        self._pager = pager
        # Branch length at the first delta, where ``_stored_answer`` looks.
        self._position: int | None = None
        self._answer_id: str | None = None
        # The answer's printed rows and the notices under it, in print order.
        self._rows: list[TUIHistoryUnit] = []
        self._notices: list[str] = []

    @property
    def active(self) -> bool:
        """True while a printed answer is not stored and its turn goes on."""

        return self._position is not None

    def begin(self, position: int) -> None:
        if self._position is None:
            # The copy of an earlier answer that no page showed stays printed.
            self._answer_id = None
            self._rows.clear()
            self._position = position

    def printed(self, entry_id: str, unit_ordinal: int, value: Any) -> None:
        if self._position is not None:
            self._rows.append(TUIHistoryUnit(entry_id, value, unit_ordinal))

    def noticed(self, notice_id: str, value: Any) -> None:
        self._notices.append(notice_id)
        self._rows.append(TUIHistoryUnit(notice_id, value))

    def _ids(self) -> list[tuple[str, int]]:
        return [(row.entry_id, row.unit_ordinal) for row in self._rows]

    def settle(self, store: ConversationStore) -> bool:
        """True when the pager's printed rows changed: a view painted before is stale."""

        if self._answer_id is None:
            position = self._position
            if position is None:
                return False
            answer = _stored_answer(store, position)
            if answer is None:
                return self._restore(position)
            # Rows printed from now on follow the stored answer: none is its copy.
            self._position, self._answer_id = None, answer.id
            for notice_id in self._notices:
                self._pager.anchor_notice(notice_id, after=answer.id)
            # The notices now show under the stored row on any page that holds it.
            self._rows = [row for row in self._rows if row.entry_id not in self._notices]
            self._notices.clear()
        if not self._rows or not self._pager.stores(self._answer_id):
            return False
        self._pager.drop_live(self._ids())
        self._rows.clear()
        return True

    def discard(self) -> None:
        """The attempt was reset for a retry: its printed rows go, notices stay."""

        answer_rows = [
            (row.entry_id, row.unit_ordinal) for row in self._rows if row.entry_id not in self._notices
        ]
        self._pager.drop_live(answer_rows)
        self._rows = [row for row in self._rows if row.entry_id in self._notices]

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

        A stored answer whose printed copy is resident stays owned until the
        next answer begins, so a newer load that brings its row in drops the
        copy; with no copy resident, the newer edge reads it. Notices of an
        answer never stored follow the head. True as ``settle``.
        """

        changed = self.settle(store)
        self._position = None
        if self._answer_id is None:
            head = store.active_branch_head_id()
            if head is not None:
                for notice_id in self._notices:
                    self._pager.anchor_notice(notice_id, after=head)
            self._rows.clear()
        elif self._rows and not self._pager.prints(self._ids()):
            # Printed behind the tail or evicted: the stored row replaces any rest.
            self._pager.drop_live(self._ids())
            self._rows.clear()
            self._pager.mark_unread()
            changed = True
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
