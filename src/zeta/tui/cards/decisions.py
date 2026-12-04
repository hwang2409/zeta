"""View model and bounded control for the decisions popup.

:class:`DecisionsPanel` is a pure, testable view model. It turns an immutable
tuple of :class:`~zeta.attention_decisions.DecisionItem` into finder-style
overlay lines and owns the small amount of interaction state the popup needs:
which item is selected and, while a custom answer is being typed, the answer
text. It never touches storage, the inbox, or a session; the surrounding mixin
performs delivery and fork navigation. Styling uses only the shared theme
tokens, so tool cards and the active palette are untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

from prompt_toolkit.utils import get_cwidth

from ...attention_decisions import DecisionItem
from ...attention_records import Broken
from .. import overlay, theme
from ..overlay_text_field import OverlayTextField
from .shared import wrap_by_cells

# The popup settles near, but not beyond, the shared overlay cap so the text
# screenshots stay stable regardless of the live terminal size.
CONTENT_WIDTH = 68
# A long custom answer is cut in the row; the staged reply keeps the full text.
_STAGED_REPLY_WIDTH = 16

Fragment = tuple[str, str]
FragmentLine = list[Fragment]


def _cells(text: str) -> int:
    if text.isascii() and text.isprintable():
        return len(text)
    return sum(max(0, get_cwidth(character)) for character in text)


def _truncate_text(text: str, width: int) -> str:
    if width <= 1:
        return "…"[:width]
    if text.isascii() and text.isprintable():
        return text[: width - 1] + "…"
    limit = width - 1
    cells = 0
    end = 0
    for index, character in enumerate(text):
        step = get_cwidth(character)
        if step > 0:
            if cells + step > limit:
                break
            cells += step
        end = index + 1
    return text[:end] + "…"


def _labelled_text(label: str, text: str, width: int, style: str) -> list[FragmentLine]:
    lines = wrap_by_cells(text, width - len(label) - 2)
    pad = overlay.value(" " * (len(label) + 2))
    return [
        [overlay.value(f"{label}: ", style), overlay.value(line)]
        if index == 0
        else [pad, overlay.value(line)]
        for index, line in enumerate(lines)
    ]


def _option_lines(index: int, text: str, width: int) -> list[FragmentLine]:
    prefix = f"{index}. "
    first = overlay.value(prefix, theme.ACCENT)
    pad = overlay.value(" " * len(prefix), theme.ACCENT)
    return [
        [first if line_index == 0 else pad, overlay.value(line)]
        for line_index, line in enumerate(wrap_by_cells(text, width - len(prefix)))
    ]


class DecisionsPanel:
    """Interactive state for the open-decisions list and the answer field."""

    def __init__(self, answer_field: OverlayTextField) -> None:
        self._snapshot: tuple[DecisionItem, ...] = ()
        self._fyi = False
        self._items: tuple[DecisionItem, ...] = ()
        self._by_id: dict[str, DecisionItem] = {}
        self._staged: dict[str, str] = {}
        self._selected_id: str | None = None
        self._mode: str = "list"
        self.answer_field = answer_field

    # -- snapshot ingestion -------------------------------------------------

    def set_items(
        self, items: Sequence[DecisionItem], staged: dict[str, str] | None = None
    ) -> None:
        """Show ``items``; ``staged`` maps an item id to its staged reply."""
        self._snapshot = tuple(items)
        self._staged = dict(staged or {})
        self._select_list()

    @property
    def fyi(self) -> bool:
        return self._fyi

    def show_fyi(self, show: bool) -> None:
        self._fyi = show
        self._select_list()

    def _select_list(self) -> None:
        self._items = tuple(item for item in self._snapshot if item.is_fyi == self._fyi)
        self._by_id = {item.record.id: item for item in self._items}
        if self._selected_id not in self._by_id:
            self._selected_id = self._items[0].record.id if self._items else None
            if self._mode == "answer":
                self._mode = "list"
                self.answer_field.reset()

    # -- read-only state ----------------------------------------------------

    @property
    def items(self) -> tuple[DecisionItem, ...]:
        return self._items

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def selected(self) -> DecisionItem | None:
        if self._selected_id is None:
            return None
        return self._by_id.get(self._selected_id)

    # -- navigation ---------------------------------------------------------

    def move(self, delta: int) -> None:
        if self._mode != "list" or not self._items:
            return
        index = 0
        for i, item in enumerate(self._items):
            if item.record.id == self._selected_id:
                index = i
                break
        index = min(max(0, index + delta), len(self._items) - 1)
        self._selected_id = self._items[index].record.id

    def pick_option(self, number: int) -> str | None:
        """Return the 1-based offered option for the selection, or ``None``."""

        item = self.selected
        if (
            item is None
            or isinstance(item.record, Broken)
            or number < 1
            or number > len(item.record.options)
        ):
            return None
        return item.record.options[number - 1]

    # -- answer field -------------------------------------------------------

    def enter_answer(self) -> bool:
        if self.selected is None or isinstance(self.selected.record, Broken):
            return False
        self._mode = "answer"
        self.answer_field.reset()
        return True

    def exit_answer(self) -> None:
        self._mode = "list"
        self.answer_field.reset()

    # -- rendering ----------------------------------------------------------

    def render_lines(self, *, loading: bool = False) -> list[FragmentLine]:
        lines: list[FragmentLine] = [
            overlay.title("FYI" if self._fyi else "Attention"),
            overlay.hint("f action list" if self._fyi else "f FYI list"),
            overlay.rule(),
        ]
        if loading or not self._items:
            empty = "No open FYI items." if self._fyi else "No open attention items."
            text = "loading…" if loading else empty
            lines.append([overlay.value(text, theme.DIM)])
            lines.append(overlay.rule())
            lines.append(overlay.hint("esc close"))
            return lines
        for item in self._items:
            lines.append(self._list_row(item))
        lines.append(overlay.rule())
        selection = self.selected
        if selection is not None:
            lines.extend(self._detail(selection))
        if (
            selection is not None
            and not isinstance(selection.record, Broken)
            and selection.record.kind != "decision"
        ):
            lines.append(overlay.hint("d dismiss"))
        if self._mode == "answer":
            lines.extend(self.answer_field.lines(CONTENT_WIDTH - 2, prefix="answer ❯ "))
        return lines

    def _list_row(self, item: DecisionItem) -> FragmentLine:
        selected = item.record.id == self._selected_id
        if isinstance(item.record, Broken):
            title = f"{item.record.path}: {item.record.reason}"
            return overlay.row([(theme.ERROR, title)], selected=selected)
        staged = self._staged.get(item.record.id)
        if staged is not None and _cells(staged) > _STAGED_REPLY_WIDTH:
            staged = _truncate_text(staged, _STAGED_REPLY_WIDTH)
        staged_label = "" if staged is None else f"staged: {staged} · "
        tail = f"{item.project_name} · {item.session_id[:8]}"
        label = f"{item.record.kind} · {staged_label}{tail}"
        title = item.record.title
        available = CONTENT_WIDTH - _cells(label) - 4
        if _cells(title) > available:
            title = _truncate_text(title, available)
        label_style = theme.ACCENT if item.record.kind == "decision" else theme.DIM
        fragments = [(theme.BODY, title), (label_style, f"  {item.record.kind} · ")]
        if staged_label:
            fragments.append((theme.SUCCESS, staged_label))
        fragments.append((label_style, tail))
        return overlay.row(fragments, selected=selected)

    def _detail(self, item: DecisionItem) -> list[FragmentLine]:
        width = CONTENT_WIDTH - 2
        if isinstance(item.record, Broken):
            return [
                overlay.blank(),
                *_labelled_text("State", "broken attention record", width, theme.ERROR),
                *_labelled_text("Id", item.record.id, width, theme.DIM),
                *_labelled_text("Path", item.record.path, width, theme.DIM),
                *_labelled_text("Reason", item.record.reason, width, theme.ERROR),
                overlay.rule(),
            ]
        lines: list[FragmentLine] = [overlay.blank()]
        lines.extend(
            _labelled_text(
                "Kind",
                item.record.kind,
                width,
                theme.ACCENT if item.record.kind == "decision" else theme.DIM,
            )
        )
        lines.extend(
            _labelled_text(
                "Question" if item.record.kind == "decision" else "Topic",
                item.record.title,
                width,
                theme.ACCENT,
            )
        )
        lines.append(overlay.blank())
        lines.extend(_labelled_text("Why", item.record.why, width, theme.DIM))
        if item.record.kind == "decision":
            lines.append(overlay.blank())
            lines.append([overlay.value("Options", theme.ACCENT)])
            for index, option in enumerate(item.record.options, start=1):
                lines.extend(_option_lines(index, option, width))
        if item.record.kind == "decision" and item.record.recommendation:
            lines.append(overlay.blank())
            lines.extend(
                _labelled_text(
                    "Recommendation", item.record.recommendation, width, theme.SUCCESS
                )
            )
        lines.append(overlay.rule())
        return lines



__all__ = ["CONTENT_WIDTH", "DecisionsPanel"]
