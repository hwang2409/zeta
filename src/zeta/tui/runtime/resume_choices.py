"""First-screen resume rows: recent project sessions with children a resume recovers.

The candidates come from ``zeta.core.resume_candidates``, the same projection serve
returns from ``resume_candidates``; this module adds the rows and one key per row.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable

from prompt_toolkit.application import get_app
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout import ConditionalContainer, FormattedTextControl, Window

from ...core.resume_candidates import ResumeCandidate, ResumeScan, ScanCancelled
from ...session_display import format_relative_age, preview_text
from .. import theme
from ..layout import CONTENT_MARGIN, content_width

logger = logging.getLogger(__name__)

# ctrl+x is the existing chord leader; a printable key alone would eat typing.
RESUME_KEY_LABEL = "ctrl+x"

Loader = Callable[[Callable[[], bool]], ResumeScan]


class ResumeChoices:
    """Load candidates off the event loop, show them while the composer is empty and
    nothing was submitted, and open a picked session before the current one exits.

    ``opener`` builds the picked session's app through the ``--resume`` bootstrap; it
    takes the target's execution lease, so a session another process claimed after the
    rows were painted fails here and the current session keeps running.
    """

    def __init__(self, loader: Loader | None = None) -> None:
        self._loader = loader
        self._candidates: tuple[ResumeCandidate, ...] = ()
        self._complete = True
        self._dismissed = False
        self._stop = threading.Event()
        self._tasks: set[asyncio.Task[None]] = set()
        self.opener: Callable[[str], object] | None = None
        # `/role <name>`: opens a role through the `--role` bootstrap, off the event loop
        self.role_opener: Callable[[str], object] | None = None
        self.opening: str | None = None
        self.opened: object | None = None
        self._opening_task: asyncio.Task[None] | None = None

    def start(self, invalidate: Callable[[], None]) -> asyncio.Task[None] | None:
        if self._loader is None or self._dismissed:
            return None
        loader = self._loader

        async def load() -> None:
            # The scan checks ``_stop`` between file reads, so an exit never waits on it.
            try:
                scan = await asyncio.to_thread(loader, self._stop.is_set)
            except ScanCancelled:
                return
            except Exception as exc:  # noqa: BLE001 - optional view; never stops the TUI
                logger.warning("resume choices unavailable: %s", exc)
                return
            if not self._dismissed:
                self._candidates, self._complete = scan.sessions, scan.complete
                invalidate()

        return self._track(load())

    async def aclose(self) -> None:
        """Stop a scan between sessions, and let an open in flight finish: a target app
        nobody will run is closed so it releases the target's lease."""
        self._stop.set()
        for task in self._tasks:
            if task is not self._opening_task:
                task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def dismiss(self) -> None:
        """The UI accepted a submission: retire the rows for this session."""
        self._dismissed = True
        self._candidates = ()

    def count(self, composer_empty: bool) -> int:
        """Rows a key can pick right now."""
        if not composer_empty or self._dismissed or self.opening is not None:
            return 0
        return len(self._candidates)

    def shown(self, composer_empty: bool) -> bool:
        """Rows, or the notice that a scan stopped early (also with no row and no key)."""
        return self.count(composer_empty) > 0 or (
            composer_empty and not self._dismissed and self.opening is None and not self._complete
        )

    def choose(
        self, index: int, *, request_exit: Callable[[], None], notice: Callable[[str], None],
        invalidate: Callable[[], None],
    ) -> None:
        opener = self.opener
        if opener is None or not 0 <= index < self.count(True):
            return
        target = self._candidates[index].session_id
        self.opening = target
        invalidate()

        async def open_target() -> None:
            try:
                opened = await asyncio.to_thread(opener, target)
            except Exception as exc:  # noqa: BLE001 - any failure keeps this session
                self.opening = None
                notice(f"resume {target[:8]} failed: {exc}")
                self.start(invalidate)  # refresh: the row may be gone or owned now
                invalidate()
                return
            if self._dismissed or self._stop.is_set():
                # A submission or an exit won the race: drop the target.
                self.opening = None
                await opened.close()
                return
            self.opened = opened
            self.dismiss()
            request_exit()

        self._opening_task = self._track(open_target())

    def take_opened(self) -> object | None:
        opened, self.opened = self.opened, None
        return opened

    def _track(self, coroutine) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def lines(self, terminal_width: int) -> StyleAndTextTuples:
        indent = " " * CONTENT_MARGIN
        width = max(1, content_width(terminal_width) - 2)
        if not self._candidates:
            return [(f"fg:{theme.DIM}", f"{indent}resume: the session scan stopped early; zeta --resume lists them")]
        fragments: StyleAndTextTuples = [(f"fg:{theme.CHROME}", f"{indent}resume a session")]
        for number, candidate in enumerate(self._candidates, start=1):
            key = f"{RESUME_KEY_LABEL} {number}  "
            children = candidate.unfinished_children
            facts = (
                f"  {children} unfinished child{'ren' if children != 1 else ''} · "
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
        if not self._complete:
            fragments += [("", "\n"), (f"fg:{theme.DIM}", f"{indent}older sessions not checked: zeta --resume lists them")]
        return fragments

    def container(self, composer_empty: Callable[[], bool]) -> ConditionalContainer:
        return ConditionalContainer(
            Window(
                FormattedTextControl(lambda: self.lines(get_app().output.get_size().columns)),
                dont_extend_height=True,
            ),
            Condition(lambda: self.shown(composer_empty())),
        )
