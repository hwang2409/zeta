"""Scroll-aware screen diff for the full-screen TUI.

prompt-toolkit's renderer diffs the new screen against the previous one cell
by cell, so one new transcript line shifts every transcript row and repaints
all of them. This module wraps that diff: when a contiguous band of rows moved
vertically between the two screens, it scrolls that band on the terminal
(``DECSTBM`` scroll region, ``LF`` or ``RI``, region reset, all in one write),
shifts prompt-toolkit's model of the previous screen the same way, and lets
the stock diff paint what is left.

Correctness does not depend on the shift detection: the terminal operation and
the model shift move the same rows, so the stock diff starts from a model that
matches the terminal. Detection only decides whether the scroll pays off.
Anything unusual (first or final draw, resize, no full screen, no clear win,
an output that cannot scroll, an unpinned prompt-toolkit) takes the stock diff
unchanged.
"""

from __future__ import annotations

import weakref
from itertools import repeat
from typing import Any

import prompt_toolkit
from prompt_toolkit import renderer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.layout.screen import Screen
from prompt_toolkit.output import Output
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.utils import is_dumb_terminal

# The wrapped function is private to prompt-toolkit; pyproject pins it exactly.
_SUPPORTED_VERSIONS = frozenset({"3.0.53"})
# Rows the scroll must save before it pays for its own escape sequence.
_MIN_ROWS_SAVED = 2
# A row seen more often than this in the old screen (blank or border rows)
# says nothing about where content moved.
_MAX_ROW_REPEATS = 2
RESET_SCROLL_REGION = "\x1b[r"

_outputs: weakref.WeakSet[Output] = weakref.WeakSet()
_row_keys: weakref.WeakKeyDictionary[Screen, tuple[int, int, list[Any]]] = (
    weakref.WeakKeyDictionary()
)
_stock_diff = renderer._output_screen_diff


def install(output: Output) -> None:
    """Scroll moved rows on this output instead of repainting them."""

    if (
        prompt_toolkit.__version__ not in _SUPPORTED_VERSIONS
        or not isinstance(output, Vt100_Output)
        or is_dumb_terminal(output.term)
    ):
        return
    _outputs.add(output)
    renderer._output_screen_diff = _scroll_aware_diff


def _scroll_aware_diff(
    app: Any,
    output: Output,
    screen: Screen,
    current_pos: Point,
    color_depth: Any,
    previous_screen: Screen | None,
    last_style: str | None,
    is_done: bool,
    full_screen: bool,
    attrs_for_style_string: Any,
    style_string_has_style: Any,
    size: Any,
    previous_width: int,
) -> tuple[Point, str | None]:
    if (
        full_screen
        and not is_done
        and previous_screen is not None
        and previous_width == size.columns
        and output in _outputs
    ):
        rows = min(max(screen.height, previous_screen.height), size.rows)
        shifted = _scroll(output, screen, previous_screen, rows, size.columns)
        if shifted is not None:
            previous_screen, current_pos, last_style = shifted, Point(x=0, y=0), None
    return _stock_diff(
        app,
        output,
        screen,
        current_pos,
        color_depth,
        previous_screen,
        last_style,
        is_done,
        full_screen,
        attrs_for_style_string,
        style_string_has_style,
        size,
        previous_width,
    )


def _keys(screen: Screen, rows: int, width: int) -> list[Any]:
    """One comparable key per row: cell identities plus injected escapes.

    prompt-toolkit interns ``Char`` objects, so equal cells are almost always
    the same object. Comparing identities can only miss a match, never invent
    one, and keeps the per-draw cost in C.
    """

    cached = _row_keys.get(screen)
    if cached is not None and cached[:2] == (rows, width):
        return cached[2]
    default = screen.data_buffer.default_factory().default_factory()
    blank = tuple(repeat(id(default), width))
    columns = range(width)
    data, escapes = screen.data_buffer, screen.zero_width_escapes
    keys: list[Any] = []
    for y in range(rows):
        row = data.get(y)
        cells = (
            tuple(map(id, map(row.get, columns, repeat(default, width))))
            if row
            else blank
        )
        injected = escapes.get(y)
        keys.append((cells, tuple(sorted(injected.items())) if injected else ()))
    _row_keys[screen] = (rows, width, keys)
    return keys


def _scroll(
    output: Output, screen: Screen, previous: Screen, rows: int, width: int
) -> Screen | None:
    """Scroll the best moved band on the terminal; return the matching model."""

    new = _keys(screen, rows, width)
    if rows < 3:
        return None
    old = _keys(previous, rows, width)
    changed = [y for y in range(rows) if new[y] != old[y]]
    if len(changed) <= _MIN_ROWS_SAVED:
        return None
    where: dict[Any, list[int]] = {}
    for y, key in enumerate(old):
        where.setdefault(key, []).append(y)
    votes: dict[int, int] = {}
    for y in changed:
        seen = where.get(new[y], ())
        if 0 < len(seen) <= _MAX_ROW_REPEATS:
            for source in seen:
                if source != y:
                    votes[source - y] = votes.get(source - y, 0) + 1
    if not votes:
        return None
    shift = max(votes, key=lambda k: (votes[k], -abs(k)))

    # The longest run of rows that are exactly the old rows moved by `shift`,
    # scored by how many of them the stock diff would repaint.
    best, start, score = (0, 0, -1), None, 0
    for y in range(rows + 1):
        if y < rows and 0 <= y + shift < rows and new[y] == old[y + shift]:
            if start is None:
                start, score = y, 0
            score += new[y] != old[y]
        elif start is not None:
            if score > best[2]:
                best = (start, y - 1, score)
            start = None
    first, last, _ = best
    if shift > 0:
        top, bottom, exposed = first, last + shift, range(last + 1, last + shift + 1)
    else:
        top, bottom, exposed = first + shift, last, range(first + shift, first)
    default = previous.data_buffer.default_factory().default_factory()
    blank = (tuple(repeat(id(default), width)), ())
    stock_rows = sum(new[y] != old[y] for y in range(top, bottom + 1))
    scroll_rows = sum(new[y] != blank for y in exposed)
    if stock_rows - scroll_rows < _MIN_ROWS_SAVED:
        return None

    model = Screen(default_char=default)
    model.data_buffer.update(previous.data_buffer)
    model.width, model.height = previous.width, previous.height
    for y in range(top, bottom + 1):
        source = None if y in exposed else previous.data_buffer.get(y + shift)
        if source is None:
            model.data_buffer.pop(y, None)
        else:
            model.data_buffer[y] = source
    if shift > 0:
        move = f"\x1b[{bottom + 1};1H" + "\n" * shift
    else:
        move = f"\x1b[{top + 1};1H" + "\x1bM" * -shift
    output.hide_cursor()
    # One write: the region is set and reset together, so no later draw or
    # failure can see it. Resetting the region homes the cursor.
    output.write_raw(
        f"\x1b[0m\x1b[{top + 1};{bottom + 1}r{move}{RESET_SCROLL_REGION}\x1b[H"
    )
    return model


__all__ = ["RESET_SCROLL_REGION", "install"]
