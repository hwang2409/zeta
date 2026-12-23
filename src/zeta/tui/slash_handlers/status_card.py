"""Render the status projection in the TUI overlay, with bounded cell wrapping."""

from rich.cells import cell_len

from ...core.slash import SlashStatus, _format_status
from .. import overlay
from ..cards.shared import wrap_by_cells
from ..hyperlinks import link_wrapped


def _wrap_status_line(line: str, width: int) -> list[overlay.FragmentLine]:
    body = overlay.value("")[0]
    if cell_len(line) <= width:
        return link_wrapped(line, [line], body)
    label, separator, value = line.partition(": ")
    prefix = f"{label}{separator}" if separator else line[: -len(line.lstrip())]
    if cell_len(prefix) >= width:
        return link_wrapped(line, wrap_by_cells(line, width), body)
    source = value if separator else line.lstrip()
    wrapped = link_wrapped(
        source, wrap_by_cells(source, width - cell_len(prefix)), body
    )
    return [
        [overlay.value(prefix if index == 0 else " " * len(prefix)), *fragments]
        for index, fragments in enumerate(wrapped)
    ]


def status_card_lines(
    status: SlashStatus | None, width: int | None = None, *, process: str | None = None,
) -> list[overlay.FragmentLine]:
    # None: the card is open while its status is built.
    formatted = ["loading…"] if status is None else _format_status(status).splitlines()
    if process is not None:
        formatted.insert(0, process)
    body = (
        [[overlay.value(line)] for line in formatted]
        if width is None
        else [row for line in formatted for row in _wrap_status_line(line, width)]
    )
    return [
        overlay.title("Status"),
        overlay.rule(),
        *body,
        overlay.rule(),
        overlay.hint("↑/↓ or j/k scroll · pgup/pgdn page · home/end jump · esc close"),
    ]
