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
from datetime import datetime

from prompt_toolkit.utils import get_cwidth

from ...attention_decisions import (
    DecisionItem,
    ProjectAttentionItem,
    closed_reply_line,
    unverified_reply_lines,
)
from ...attention_records import Broken
from .. import overlay, theme
from ..hyperlinks import link_wrapped
from ..overlay_text_field import OverlayTextField
from .shared import wrap_by_cells

# The popup settles near, but not beyond, the shared overlay cap so the text
# screenshots stay stable regardless of the live terminal size.
CONTENT_WIDTH = 68
# A long custom answer is cut in the row; the staged reply keeps the full text.
_STAGED_REPLY_WIDTH = 16
_CLOSED_FOOTER_ROWS = 5

Fragment = tuple[str, str]
FragmentLine = list[Fragment]


def _expiry(row: dict) -> str:
    return datetime.fromtimestamp(row["expires_at"]).astimezone().strftime("%H:%M:%S %Z")


def _cells(text: str) -> int:
    return sum(max(0, get_cwidth(character)) for character in text)


def _truncate_text(text: str, width: int) -> str:
    if width <= 1:
        return "…"[:width]
    if text.isascii() and text.isprintable():
        return text[: width - 1] + "…"
    cells = _cells("…")
    for index, character in enumerate(text):
        cells += max(0, get_cwidth(character))
        if cells > width:
            return text[:index] + "…"
    return text + "…"


def _dim_line(text: str) -> FragmentLine:
    width = CONTENT_WIDTH - 2
    return [overlay.value(text if _cells(text) <= width else _truncate_text(text, width), theme.DIM)]


def _labelled_text(label: str, text: str, width: int, style: str, *, links: bool = True) -> list[FragmentLine]:
    wrapped = wrap_by_cells(text, width - len(label) - 2)
    lines = (link_wrapped(text, wrapped, overlay.value("")[0]) if links
             else [[overlay.value(line)] for line in wrapped])
    return [
        [overlay.value(f"{label}: ", style), *line]
        if index == 0
        else [overlay.value(" " * (len(label) + 2)), *line]
        for index, line in enumerate(lines)
    ]


def _option_lines(index: int, text: str, width: int) -> list[FragmentLine]:
    prefix = f"{index}. "
    lines = link_wrapped(
        text, wrap_by_cells(text, width - len(prefix)), overlay.value("")[0]
    )
    return [
        [
            overlay.value(
                prefix if line_index == 0 else " " * len(prefix), theme.ACCENT
            ),
            *line,
        ]
        for line_index, line in enumerate(lines)
    ]


class DecisionsPanel:
    """Interactive state for the open-decisions list and the answer field."""

    def __init__(self, answer_field: OverlayTextField) -> None:
        self._snapshot: tuple[DecisionItem, ...] = ()
        self._fyi = False
        self._items: tuple[DecisionItem, ...] = ()
        self._staged: dict[str, str] = {}
        self._closed: tuple[ProjectAttentionItem, ...] = ()
        self._selected_id: str | None = None
        self._mode: str = "list"
        self.answer_field = answer_field
        self.forms: tuple[dict, ...] = ()
        self.form: dict | None = None
        self.field_index = 0
        self.draft: dict[str, str] = {}
        self.form_error = ""

    # -- snapshot ingestion -------------------------------------------------

    def set_items(
        self,
        items: Sequence[DecisionItem],
        staged: dict[str, str] | None = None,
        *,
        closed: Sequence[ProjectAttentionItem] = (),
    ) -> None:
        """Show ``items``; ``staged`` maps an item id to its staged reply; ``closed`` feeds the footer."""
        self._snapshot = tuple(items)
        self._staged = dict(staged or {})
        self._closed = tuple(closed)
        self._select_list()

    @property
    def fyi(self) -> bool:
        return self._fyi

    def show_fyi(self, show: bool) -> None:
        self._fyi = show
        self._select_list()

    def _select_list(self) -> None:
        self._items = tuple(item for item in self._snapshot if item.is_fyi == self._fyi)
        ids = self._ids()
        if self._selected_id not in ids:
            self._selected_id = ids[0] if ids else None
            if self._mode in {"answer", "form"}:
                self.exit_answer()

    def _ids(self) -> list[str]:
        return [row["id"] for row in self.forms if not self._fyi] + [item.record.id for item in self._items]

    def set_forms(self, rows: tuple[dict, ...]) -> None:
        self.forms = rows
        self._select_list()

    @property
    def selected_form(self) -> dict | None:
        if not self._fyi:
            return next((row for row in self.forms if row["id"] == self._selected_id), None)
        return None

    def edit_form(self, detail: dict) -> None:
        self.exit_answer()
        self._mode = "form"
        self.form = detail

    def fields(self) -> tuple[str, ...]:
        return tuple(self.form["requested_schema"]["properties"]) if self.form else ()

    def bound_form_input(self) -> None:
        if self.form is None or not self.fields():
            return
        from prompt_toolkit.document import Document

        field = self.form["requested_schema"]["properties"][self.fields()[self.field_index]]
        limit = field.get("maxLength", 4096) if field["type"] == "string" else 64
        text = self.answer_field.text
        if len(text) > limit:
            cursor = self.answer_field.buffer.cursor_position
            self.answer_field.set_document(Document(text[:limit], min(cursor, limit)), notify=False)
            self.form_error = "Field length limit reached"

    def move_field(self, delta: int) -> None:
        keys = self.fields()
        if keys:
            self.draft[keys[self.field_index]] = self.answer_field.text
            self.field_index = (self.field_index + delta) % len(keys)
            self.answer_field.set_text(self.draft.get(keys[self.field_index], ""), notify=False)
        self.form_error = ""

    def answer_values(self) -> dict:
        from ...mcp.forms.schema import FormError

        keys = self.fields()
        if keys:
            self.draft[keys[self.field_index]] = self.answer_field.text
        schema = self.form["requested_schema"]
        answer = {}
        for key in keys:
            value = self.draft.get(key, "")
            field = schema["properties"][key]
            kind = field["type"]
            if not value and key not in schema.get("required", ()):
                continue
            try:
                if kind == "boolean":
                    value = {"true": True, "false": False}[value.strip().lower()]
                elif kind == "integer":
                    value = int(value)
                elif kind == "number":
                    value = float(value)
            except (ValueError, KeyError):
                self.field_index = keys.index(key)
                self.answer_field.set_text(self.draft.get(key, ""), notify=False)
                raise FormError("Check required fields, types, and allowed values") from None
            answer[key] = value
        return answer

    # -- read-only state ----------------------------------------------------

    @property
    def items(self) -> tuple[DecisionItem, ...]:
        return self._items

    def session_ids(self) -> tuple[str, ...]:
        """Sessions of every item in the snapshot, across both tabs."""
        return tuple({item.session_id for item in self._snapshot})

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def selected(self) -> DecisionItem | None:
        for item in self._items:
            if item.record.id == self._selected_id:
                return item
        return None

    # -- navigation ---------------------------------------------------------

    def move(self, delta: int) -> None:
        if self._mode != "list" or not self._ids():
            return
        ids = self._ids()
        index = ids.index(self._selected_id) if self._selected_id in ids else 0
        index = min(max(0, index + delta), len(ids) - 1)
        self._selected_id = ids[index]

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
        self.form = None
        self.field_index = 0
        self.draft.clear()
        self.form_error = ""
        self.answer_field.reset()

    def _form_lines(self) -> list[FragmentLine]:
        form = self.form
        schema = form["requested_schema"]
        lines = [overlay.title("Server form")]
        lines.extend(_labelled_text("server", form["server"], CONTENT_WIDTH, theme.DIM, links=False))
        lines.extend(_labelled_text("tool", form["tool"], CONTENT_WIDTH, theme.DIM, links=False))
        lines.extend(_labelled_text("request", form["message"], CONTENT_WIDTH, theme.DIM, links=False))
        lines.extend(_labelled_text("privacy", form["warning"], CONTENT_WIDTH, theme.DIM, links=False))
        lines.extend(_labelled_text("expires", _expiry(form), CONTENT_WIDTH, theme.DIM, links=False))
        for index, key in enumerate(self.fields()):
            field = schema["properties"][key]
            required = "required" if key in schema.get("required", ()) else "optional"
            label = field.get("title", key)
            lines.extend(_labelled_text(f"{index + 1}.", f"{label} ({field['type']}, {required})", CONTENT_WIDTH, theme.DIM, links=False))
            if index != self.field_index:
                if self.draft.get(key):
                    lines.extend(_labelled_text("draft", self.draft[key], CONTENT_WIDTH, theme.DIM, links=False))
                continue
            if field.get("description"):
                lines.extend(_labelled_text("about", field["description"], CONTENT_WIDTH, theme.DIM, links=False))
            if field["type"] == "boolean":
                lines.append(overlay.hint("enter true or false"))
            if "enum" in field:
                for value, label in zip(field["enum"], field.get("enumNames", field["enum"]), strict=True):
                    text = value if value == label else f"{value} ({label})"
                    lines.extend(_labelled_text("choice", text, CONTENT_WIDTH, theme.DIM, links=False))
            lines.extend(self.answer_field.lines(CONTENT_WIDTH - 2, prefix="value ❯ "))
        if self.form_error:
            lines.append(overlay.hint(self.form_error))
        lines.append(overlay.hint("tab next field · ctrl+s send · esc discard draft"))
        return lines

    # -- rendering ----------------------------------------------------------

    def render_lines(self, *, loading: bool = False) -> list[FragmentLine]:
        if self._mode == "form":
            return self._form_lines()
        lines: list[FragmentLine] = [
            overlay.title("FYI" if self._fyi else "Attention"),
            overlay.hint("f action list" if self._fyi else "f FYI list"),
            overlay.rule(),
        ]
        if loading or not self._ids():
            empty = "No FYI items." if self._fyi else "No open attention items."
            text = "loading…" if loading else empty
            lines.append([overlay.value(text, theme.DIM)])
            lines.append(overlay.rule())
            if not loading:
                lines.extend(self._closed_footer())
            lines.append(overlay.hint("esc close"))
            return lines
        if not self._fyi:
            for row in self.forms:
                selected = row["id"] == self._selected_id
                text = f"{'›' if selected else ' '} server form · {row['server']} · {row['tool']}"
                lines.append([overlay.value(_truncate_text(text, CONTENT_WIDTH), theme.DIM if not selected else theme.ACCENT)])
        group = None
        for item in self._items:
            if item.other_project and item.project_id != group:
                group = item.project_id
                lines.append([overlay.value(f"other project · {item.project_name}", theme.DIM)])
            lines.append(self._list_row(item))
            if not isinstance(item.record, Broken):
                lines.extend(_dim_line(f"  {line}") for line in unverified_reply_lines(item.record))
        lines.append(overlay.rule())
        lines.extend(self._closed_footer())
        if (row := self.selected_form) is not None:
            lines.extend(_labelled_text("expires", _expiry(row), CONTENT_WIDTH, theme.DIM))
            lines.append(overlay.hint("enter open · d decline · x cancel · esc close"))
        selection = self.selected
        if selection is not None:
            lines.extend(self._detail(selection))
        if (
            selection is not None
            and not isinstance(selection.record, Broken)
            and selection.record.kind != "decision"
            and selection.record.status == "open"
        ):
            lines.append(overlay.hint("d dismiss"))
        if self._mode == "answer":
            lines.extend(self.answer_field.lines(CONTENT_WIDTH - 2, prefix="answer ❯ "))
        return lines

    def _closed_footer(self) -> list[FragmentLine]:
        """Up to five items a reply closed recently; read-only, never selectable."""
        if not self._closed:
            return []
        rows = self._closed[:_CLOSED_FOOTER_ROWS]
        return [
            [overlay.value("closed by reply", theme.DIM)],
            *(_dim_line(f"  {closed_reply_line(item)}") for item in rows),
            overlay.rule(),
        ]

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
        # the ask, the choices, and the default come before the context
        if item.record.kind == "decision" and item.record.options:
            lines.append(overlay.blank())
            lines.append([overlay.value("Options", theme.ACCENT)])
            for index, option in enumerate(item.record.options, start=1):
                lines.extend(_option_lines(index, option, width))
        if item.record.kind == "decision" and item.record.default is not None:
            lines.extend(
                _labelled_text(
                    "Default", f"{item.record.default + 1}. {item.record.options[item.record.default]}",
                    width, theme.SUCCESS,
                )
            )
        if item.record.kind == "decision" and item.record.recommendation:
            lines.extend(
                _labelled_text("Recommendation", item.record.recommendation, width, theme.SUCCESS)
            )
        lines.append(overlay.blank())
        lines.extend(_labelled_text("Why", item.record.why, width, theme.DIM))
        lines.append(overlay.rule())
        return lines



__all__ = ["CONTENT_WIDTH", "DecisionsPanel"]
