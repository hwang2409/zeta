"""Input-first redraw for keys typed into the TUI prompt."""

from __future__ import annotations

from typing import Final

from prompt_toolkit.application import get_app
from prompt_toolkit.key_binding.key_processor import KeyProcessor

# A key's own follow-up tasks (completer, suggestion, validation) finish within
# a few fast loop passes and invalidate again. This short postpone lets them
# join the key's draw (one draw per key; with no postpone a held key draws
# twice per key), but stops the 10 ms wait behind child streams or a history
# scan.
KEY_REDRAW_POSTPONE: Final = 0.0005


class InputFirstKeyProcessor(KeyProcessor):
    """Draw what the user typed without waiting behind background work.

    prompt-toolkit postpones a redraw for up to `max_render_postpone_time`
    while other loop callbacks are ready, so a key's glyph can wait 10 ms.
    Invalidations made while keys are processed use `KEY_REDRAW_POSTPONE`;
    background invalidations keep the default postpone and its coalescing.
    """

    def process_keys(self) -> None:
        app = get_app()
        postpone = app.max_render_postpone_time
        app.max_render_postpone_time = KEY_REDRAW_POSTPONE
        try:
            super().process_keys()
        finally:
            app.max_render_postpone_time = postpone
