"""First-screen resume rows: recent project sessions with running children.

TUI-only presentation. A serve client gets the same choice from ``list_sessions``
(``project_id``) and opens one with ``resume``; this view adds one key per row.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from prompt_toolkit.application import get_app
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout import ConditionalContainer, FormattedTextControl, Window

from ...core.resume_candidates import ResumeCandidate
from ...session_display import format_relative_age, preview_text
from .. import theme
from ..layout import CONTENT_MARGIN, content_width

logger = logging.getLogger(__name__)

# ctrl+x is the existing chord leader; a printable key alone would eat typing.
RESUME_KEY_LABEL = "ctrl+x"


class ResumeChoices:
    """Load candidates off the event loop, show them while the composer is empty
    and nothing was submitted, and record the one the user picks."""

    def __init__(self, loader: Callable[[], tuple[ResumeCandidate, ...]] | None = None) -> None:
        self._loader = loader
        self._candidates: tuple[ResumeCandidate, ...] = ()
        self._dismissed = False
        self.requested: str | None = None

    def start(self, invalidate: Callable[[], None]) -> asyncio.Task[None] | None:
        loader, self._loader = self._loader, None
        if loader is None or self._dismissed:
            return None

        async def load() -> None:
            try:
                candidates = await asyncio.to_thread(loader)
            except Exception as exc:  # noqa: BLE001 - optional view; never stops the TUI
                logger.warning("resume choices unavailable: %s", exc)
                return
            if not self._dismissed:
                self._candidates = candidates
                invalidate()

        return asyncio.create_task(load())

    def dismiss(self) -> None:
        """Any submission retires the rows for this session."""
        self._dismissed = True
        self._candidates = ()

    def count(self, composer_empty: bool) -> int:
        return len(self._candidates) if composer_empty and not self._dismissed else 0

    def choose(self, index: int, request_exit: Callable[[], None]) -> None:
        if not 0 <= index < len(self._candidates) or self._dismissed:
            return
        self.requested = self._candidates[index].session_id
        self.dismiss()
        request_exit()

    def lines(self, terminal_width: int) -> StyleAndTextTuples:
        indent = " " * CONTENT_MARGIN
        width = max(1, content_width(terminal_width) - 2)
        fragments: StyleAndTextTuples = [(f"fg:{theme.CHROME}", f"{indent}resume a session")]
        for number, candidate in enumerate(self._candidates, start=1):
            key = f"{RESUME_KEY_LABEL} {number}  "
            facts = (
                f"  {candidate.running_children} running · "
                f"{format_relative_age(candidate.updated_at)}"
            )
            label = candidate.name or candidate.session_id[:8]
            if candidate.latest_child:
                label = f"{label} · {candidate.latest_child}"
            room = max(8, width - len(indent) - len(key) - len(facts))
            fragments += [
                ("", "\n"),
                (f"fg:{theme.ACCENT}", f"{indent}{key}"),
                (f"fg:{theme.DIM}", preview_text(label, limit=room)),
                (f"fg:{theme.CHROME}", facts),
            ]
        return fragments

    def container(self, composer_empty: Callable[[], bool]) -> ConditionalContainer:
        return ConditionalContainer(
            Window(
                FormattedTextControl(lambda: self.lines(get_app().output.get_size().columns)),
                dont_extend_height=True,
            ),
            Condition(lambda: self.count(composer_empty()) > 0),
        )
