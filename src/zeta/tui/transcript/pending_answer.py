"""The answer the TUI printed before the store holds its row: one owner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...protocol.types import MessageRole
from ..cards.base import Fold
from .paged_history import TUIHistoryUnit
from .root_history_source import project_entry

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ...core.store import ConversationStore
    from ...protocol.types import Message
    from .paged_history import PagedTranscriptHistory
    from .transcript import TranscriptWidget

# Notices printed under an answer that is not stored follow this until it is:
# no stored row has this id, so a page shows them only in their printed place.
UNSTORED_ANSWER = "unstored-answer"


class PendingAnswer:
    """Own a printed answer, and the prompt before it, until their stored rows take their place.

    Any route that replaces the pages (a reset reload, a reveal) drops printed
    rows. While the answer is not stored, the paint that finds the pages at the
    tail without its printed rows puts them back after the pages. Notices
    printed under the answer follow it, and move to its row once it is stored.
    Once the row is stored and the message ended, its printed text rows
    collapse into the stored row in their place. The stored row paints its
    thoughts above its text, so printed thoughts collapse into it too; a thought
    the store did not keep (no signature) becomes a kept notice after the row
    before the answer, so any page holding that row shows it above the answer.
    Tool rows stay printed; the tool result row paints them. From then on the pager's
    own rule (a stored page drops the printed copy it holds) shows it once on
    any page. A stored answer with no printed copy left comes in through the
    newer edge. The prompt prints before the store writes its row: once it
    does, the printed prompt becomes that row the same way.
    """

    def __init__(self, pager: PagedTranscriptHistory, transcript: TranscriptWidget) -> None:
        self._pager = pager
        self._transcript = transcript
        # The printed prompt not stored yet: its message, its row, and the first
        # branch row ``_stored_prompt`` has not read yet.
        self._prompt: tuple[dict[str, Any], TUIHistoryUnit, int] | None = None
        # Branch length at the first delta, where ``_stored_answer`` looks.
        self._position: int | None = None
        # The message ended: rows printed from now on are not part of it.
        self._ended = False
        # The answer's printed rows and the notices under it, in print order.
        self._rows: list[TUIHistoryUnit] = []
        self._notices: list[str] = []
        # The message's printed thoughts: kept above the answer if its row lacks them.
        self._thoughts: list[TUIHistoryUnit] = []
        # What each of ``_thoughts`` shows: a Fold keeps the user's choice under its key.
        self._thought_shown: list[Any] = []

    @property
    def active(self) -> bool:
        """True while a printed answer is not stored: notices print under it."""

        return self._position is not None

    @property
    def printing(self) -> bool:
        """True while the answer's own rows print: they are its copy."""

        return self._position is not None and not self._ended

    def begin(self, position: int) -> None:
        if self._position is None:
            self._ended = False
            self._rows.clear()
            self._thoughts.clear()
            self._thought_shown.clear()
            self._position = position

    def ended(self, answer_rows: tuple[Any, ...], thought_rows: Mapping[Any, Any]) -> None:
        """The message ended; ``answer_rows`` and ``thought_rows`` are what its text and thoughts printed.

        ``thought_rows`` maps each printed thought row to what it shows now.

        The text and thought rows become the stored row; a tool card comes with
        the tool result row, so those rows stay printed.
        """

        self._ended = True
        self._thoughts = [
            row for row in self._rows if any(row.value is value for value in thought_rows)
        ]
        self._thought_shown = [thought_rows[row.value] for row in self._thoughts]
        self._rows = [
            row
            for row in self._rows
            if row.entry_id in self._notices
            or row in self._thoughts
            or any(row.value is value for value in answer_rows)
        ]

    def printed(self, entry_id: str, unit_ordinal: int, value: Any) -> None:
        if self.printing:
            self._rows.append(TUIHistoryUnit(entry_id, value, unit_ordinal))

    def prompted(self, message: Message, row: TUIHistoryUnit, position: int) -> None:
        """The user's ``message`` printed as ``row`` before the store writes it."""

        self._prompt = (message.to_dict(), row, position)

    def noticed(self, notice_id: str, value: Any) -> None:
        self._notices.append(notice_id)
        self._rows.append(TUIHistoryUnit(notice_id, value))

    def _ids(self, *, notices: bool = True) -> list[tuple[str, int]]:
        return [
            (row.entry_id, row.unit_ordinal)
            for row in self._rows
            if notices or row.entry_id not in self._notices
        ]

    def settle(self, store: ConversationStore) -> bool:
        """True when the pager's printed rows changed: a view painted before is stale."""

        self._settle_prompt(store)
        position = self._position
        if position is None:
            return False
        answer = _stored_answer(store, position)
        if answer is None:
            return self._restore(position)
        if not self._ended:
            # The presenter still writes into the printed rows.
            return False
        for notice_id in self._notices:
            self._pager.anchor_notice(notice_id, after=answer.id)
        painted = _painted_thoughts(store.entry(answer).data["message"])
        if len(painted) == len(self._thoughts):
            # The stored row paints these thoughts: an open or folded choice made
            # on a printed one carries to the stored row's key.
            for shown, index in zip(self._thought_shown, painted, strict=True):
                if isinstance(shown, Fold):
                    self._transcript.rekey_fold(shown, ("thought", answer.id, index))
        if self._thoughts and not painted:
            self._rows = [row for row in self._rows if row not in self._thoughts]
            if position:
                before = store.branch_refs()[position - 1].id
                for thought in self._thoughts:
                    self._pager.keep_notice(thought, after=before)
        rows = self._ids(notices=False)
        changed = False
        if rows and self._pager.prints(rows):
            # The screen already shows the message: only later paints read the stored row.
            self._collapse(rows, TUIHistoryUnit(answer.id, project_entry(store.entry(answer))))
        elif rows:
            # Printed behind the tail or evicted: the stored row replaces any rest.
            self._pager.drop_live(rows)
            self._pager.mark_unread()
            changed = True
        self._position = None
        self._rows.clear()
        self._notices.clear()
        self._thoughts.clear()
        self._thought_shown.clear()
        return changed

    def _settle_prompt(self, store: ConversationStore) -> None:
        if self._prompt is None:
            return
        message, row, position = self._prompt
        refs = store.branch_refs()
        stored = _stored_prompt(store, message, refs[position:])
        if stored is None:
            # Each row is read once: the next look starts after the rows read now.
            self._prompt = (message, row, len(refs))
            return
        self._prompt = None
        self._collapse(
            [(row.entry_id, row.unit_ordinal)],
            TUIHistoryUnit(stored.id, project_entry(store.entry(stored))),
        )

    def _collapse(self, rows: list[tuple[str, int]], stored: TUIHistoryUnit) -> None:
        """The printed ``rows`` become the stored row ``stored``: the one owner of that id change.

        The pager pages the stored row in their place, and the rows on screen name
        it, so a rebuild restores a view on them to it.
        """

        if self._pager.prints(rows):
            self._pager.collapse_live(rows, stored)
        self._transcript.relabel(set(rows), (stored.entry_id, stored.unit_ordinal))

    def discard(self) -> None:
        """The attempt was reset for a retry: its printed rows go, notices stay."""

        self._pager.drop_live(self._ids(notices=False))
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

        Its printed rows stay printed under their printed ids, and its notices
        follow the head. True as ``settle``.
        """

        self._ended = True  # shortcut: a message cut before MESSAGE_END keeps all its rows as its copy
        changed = self.settle(store)
        if self._position is not None:
            head = store.active_branch_head_id()
            if head is not None:
                for notice_id in self._notices:
                    self._pager.anchor_notice(notice_id, after=head)
            self._position = None
            self._rows.clear()
            self._notices.clear()
            self._thoughts.clear()
            self._thought_shown.clear()
        return changed


def _stored_prompt(store: ConversationStore, message: dict[str, Any], refs: tuple[Any, ...]) -> Any:
    """The prompt's stored row: the row in ``refs`` holding ``message``."""

    return next(
        (
            ref
            for ref in refs
            if ref.type == "message" and store.entry(ref).data["message"] == message
        ),
        None,
    )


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


def _painted_thoughts(message: dict[str, Any]) -> list[int]:
    """The content index of each thought the stored row's replay paints."""

    return [
        index
        for index, block in enumerate(message["content"])
        if block.get("type") == "redacted_thinking"
        or (block.get("type") == "thinking" and block.get("text"))
    ]
