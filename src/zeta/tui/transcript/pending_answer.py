"""The answer the TUI printed before the store holds its row: one owner."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...protocol.types import MessageRole

if TYPE_CHECKING:
    from ...core.store import ConversationStore
    from .paged_history import PagedTranscriptHistory

# Notices printed under an answer that is not stored follow this until it is:
# no stored row has this id, so a page shows them only in their printed place.
UNSTORED_ANSWER = "unstored-answer"


class PendingAnswer:
    """Own a printed answer until a resident page shows its stored row.

    A reset reload keeps the printed rows of an answer not stored yet (``units``)
    after the new page. The paint that first holds the stored row drops them, so
    nothing shows twice; notices printed under the answer move to its row once
    it is stored. A stored answer with no printed copy left comes in through the
    newer edge.
    """

    def __init__(self, pager: PagedTranscriptHistory) -> None:
        self._pager = pager
        # Branch length at the first delta: the answer is the first assistant
        # row stored at or after it (delivery turns store rows before it).
        self._position: int | None = None
        self._answer_id: str | None = None
        self._printed: list[tuple[str, int]] = []
        self._notices: list[str] = []

    @property
    def active(self) -> bool:
        """True while a printed answer is not stored and its turn goes on."""

        return self._position is not None

    @property
    def units(self) -> frozenset[tuple[str, int]]:
        """The printed rows a reset reload keeps: a stored answer is on its page."""

        if self._answer_id is not None:
            return frozenset()
        return frozenset((*self._printed, *((notice, 0) for notice in self._notices)))

    def begin(self, position: int) -> None:
        if self._position is None:
            # The copy of an earlier answer that no page showed stays printed.
            self._answer_id = None
            self._printed.clear()
            self._position = position

    def printed(self, entry_id: str, unit_ordinal: int) -> None:
        if self._position is not None:
            self._printed.append((entry_id, unit_ordinal))

    def noticed(self, notice_id: str) -> None:
        self._notices.append(notice_id)

    def settle(self, store: ConversationStore) -> bool:
        """True when the printed copy left the pager: a view painted before shows it."""

        if self._answer_id is None:
            position = self._position
            if position is None or store.active_branch_length() <= position:
                return False
            answer = next(
                (
                    ref
                    for ref in store.branch_refs()[position:]
                    if ref.type == "message"
                    and store.entry(ref).data["message"]["role"] == MessageRole.ASSISTANT
                ),
                None,
            )
            if answer is None:
                return False
            # Rows printed from now on follow the stored answer: none is its copy.
            self._position, self._answer_id = None, answer.id
            for notice_id in self._notices:
                self._pager.anchor_notice(notice_id, after=answer.id)
            self._notices.clear()
        if not self._printed or not self._pager.stores(self._answer_id):
            return False
        self._pager.drop_live(self._printed)
        self._printed.clear()
        return True

    def end(self, store: ConversationStore) -> bool:
        """At a new answer or turn end: a row not stored by now never will be.

        A stored answer whose printed copy is resident waits for a page that
        holds it; with no copy resident, the newer edge reads it. Notices of
        an answer never stored follow the head. True as ``settle``.
        """

        dropped = self.settle(store)
        self._position = None
        if self._answer_id is None:
            head = store.active_branch_head_id()
            if head is not None:
                for notice_id in self._notices:
                    self._pager.anchor_notice(notice_id, after=head)
            self._printed.clear()
        elif self._printed and not self._pager.prints(self._printed):
            # Printed behind the tail or evicted: the stored row replaces any rest.
            self._pager.drop_live(self._printed)
            self._printed.clear()
            self._pager.mark_unread()
            dropped = True
        self._notices.clear()
        return dropped
